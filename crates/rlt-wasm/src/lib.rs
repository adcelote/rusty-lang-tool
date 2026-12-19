//! WebAssembly surface for the checker.
//!
//! Compiles to `wasm32-unknown-unknown` via `wasm-pack`. The runtime loads its rkyv artifact with
//! zero-copy views (no deserialization pass), which is what makes browser cold-start cheap — the
//! property nlprule lacked. `RltChecker::new` runs L1+L2; `RltChecker::with_neural` additionally
//! loads the L4 neural tagger (a pure-Rust `rten` int8 model) from in-memory bytes.

#![forbid(unsafe_code)]

use std::sync::Arc;

use rlt_core::{
    Checker, Clock, Composite, ConfusionChecker, Date, Diagnostic, Disambiguator, Engine,
    GrammarChecker, IrMatcher, NoGrammar, Synthesizer, WithConfusion, WithGrammar,
};
#[cfg(feature = "nlprule")]
use rlt_engine::VendoredEngine;
use rlt_native::{CompoundSplitter, DictSynthesizer, NativeEngine};
use rlt_tagger::Tagger;
use wasm_bindgen::prelude::*;

/// Object-safe handle over a concrete `Checker<B>`, so a checker with or without the L4 layer (which
/// have different concrete types) can be held behind one `RltChecker`.
trait CheckerHandle {
    fn run(&self, text: &str) -> Vec<Diagnostic>;
}

impl<B: Engine + GrammarChecker> CheckerHandle for Checker<B> {
    fn run(&self, text: &str) -> Vec<Diagnostic> {
        self.check(text)
    }
}

/// A reusable checker handle held across calls from JS, so the engine/artifacts load once.
#[wasm_bindgen]
pub struct RltChecker {
    inner: Box<dyn CheckerHandle>,
}

#[wasm_bindgen]
impl RltChecker {
    /// Construct an L1+L2 checker from the bytes of nlprule's `en_tokenizer.bin` and `en_rules.bin`
    /// (supplied by JS). Installs a panic hook so Rust panics surface as JS console errors.
    ///
    /// # Errors
    /// Returns a JS error if either buffer is not a valid nlprule binary.
    #[cfg(feature = "nlprule")]
    #[wasm_bindgen(constructor)]
    pub fn new(tokenizer_bin: &[u8], rules_bin: &[u8]) -> Result<RltChecker, JsValue> {
        console_error_panic_hook::set_once();
        let engine = load_engine(tokenizer_bin, rules_bin)?;
        Ok(Self {
            inner: Box::new(Checker::new(engine)),
        })
    }

    /// Construct a checker that also runs the **L4 neural tagger**, loading its artifact tuple
    /// (`model.int8.onnx` / `tokenizer.json` / `labels.json` / `meta.json` / `verb-form-vocab.txt`)
    /// from in-memory bytes. The tagger composes on top of L1+L2 via `WithGrammar`.
    ///
    /// # Errors
    /// Returns a JS error if any engine or L4 artifact buffer is invalid.
    #[cfg(feature = "nlprule")]
    pub fn with_neural(
        tokenizer_bin: &[u8],
        rules_bin: &[u8],
        l4_model: Vec<u8>,
        l4_tokenizer: &[u8],
        l4_labels: &[u8],
        l4_meta: &[u8],
        l4_verb: &[u8],
    ) -> Result<RltChecker, JsValue> {
        console_error_panic_hook::set_once();
        let engine = load_engine(tokenizer_bin, rules_bin)?;
        let tagger = Tagger::from_bytes(l4_model, l4_tokenizer, l4_labels, l4_meta, l4_verb)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(Self {
            inner: Box::new(Checker::new(WithGrammar::new(engine, tagger))),
        })
    }

    /// Construct an **L1-spelling-only** native checker — the first stage of the web demo's
    /// progressive load. Needs only `segment.srx` + `tagger.rkyv` (+ optional `disambig.rkyv`), so
    /// spelling lights up before the heavier `grammar.rkyv` finishes downloading. The grammar seam is
    /// left empty ([`NoGrammar`]); JS re-constructs with [`with_native`]/[`with_native_confusion`]
    /// once the remaining artifacts arrive.
    ///
    /// # Errors
    /// Returns a JS error if any artifact buffer is invalid.
    pub fn with_native_spelling(
        lang: &str,
        segment_srx: &str,
        tagger: &[u8],
        disambig: &[u8],
    ) -> Result<RltChecker, JsValue> {
        console_error_panic_hook::set_once();
        let (alphabet, spell_msg, spell_prio) = lang_spell(lang)?;
        let engine = load_native_engine(lang, segment_srx, tagger, disambig)?;
        Ok(Self {
            inner: Box::new(
                Checker::with_spell(Composite::new(engine, NoGrammar), alphabet, spell_msg)
                    .with_spell_priority(spell_prio),
            ),
        })
    }

    /// Construct a **fully-native** L1+L2 checker — the pure-Rust pipeline that needs no nlprule
    /// binary. `segment_srx` is LanguageTool's `segment.srx` text; `tagger` is the `tagger.rkyv`
    /// artifact; `disambig` is `disambig.rkyv` (pass an empty buffer to skip disambiguation);
    /// `ir_blob` is the converter's grammar artifact; `synth` is `synth.rkyv`, the word-form
    /// synthesizer for suggestions that ask for inflected forms (pass an empty buffer when the
    /// language ships none — such suggestions then render as without synthesis); `compound_rule` is
    /// `compound-rule.txt`, the lists of the language's compound rule (empty: no compound rule).
    ///
    /// # Errors
    /// Returns a JS error if any artifact buffer is invalid.
    pub fn with_native(
        lang: &str,
        segment_srx: &str,
        tagger: &[u8],
        disambig: &[u8],
        ir_blob: &[u8],
        synth: &[u8],
        compound_rule: &str,
    ) -> Result<RltChecker, JsValue> {
        console_error_panic_hook::set_once();
        let (alphabet, spell_msg, spell_prio) = lang_spell(lang)?;
        let engine = load_native_engine(lang, segment_srx, tagger, disambig)?;
        let ir = load_ir(
            lang,
            ir_blob,
            synth,
            compound_rule,
            engine.compound_splitter(),
        )?
        .with_lexicon(Arc::new(engine.lexicon(None, None)));
        Ok(Self {
            inner: Box::new(
                Checker::with_spell(Composite::new(engine, ir), alphabet, spell_msg)
                    .with_spell_priority(spell_prio),
            ),
        })
    }

    /// Like [`with_native`](Self::with_native) plus LanguageTool's spelling artifact `spell.rkyv`
    /// (empty buffer: same as [`with_native`]). The speller answers L1 and the grammar filters that
    /// ask whether a word is spelled correctly; frequency and replacement pairs live in that artifact.
    ///
    /// # Errors
    /// Returns a JS error if any artifact buffer is invalid.
    #[allow(
        clippy::too_many_arguments,
        reason = "wasm-bindgen flattens the artifact tuple"
    )]
    pub fn with_native_full(
        lang: &str,
        segment_srx: &str,
        tagger: &[u8],
        disambig: &[u8],
        ir_blob: &[u8],
        synth: &[u8],
        compound_rule: &str,
        spell: &[u8],
    ) -> Result<RltChecker, JsValue> {
        console_error_panic_hook::set_once();
        let (alphabet, spell_msg, spell_prio) = lang_spell(lang)?;
        let mut engine = load_native_engine(lang, segment_srx, tagger, disambig)?;
        if !spell.is_empty() {
            let spelling =
                rlt_native::load_spelling(spell).map_err(|e| JsValue::from_str(&e.to_string()))?;
            engine = engine.with_spelling(spelling);
        }
        let lexicon = engine.lexicon(None, engine.spelling().cloned());
        let ir = load_ir(
            lang,
            ir_blob,
            synth,
            compound_rule,
            engine.compound_splitter(),
        )?
        .with_lexicon(Arc::new(lexicon));
        Ok(Self {
            inner: Box::new(
                Checker::with_spell(Composite::new(engine, ir), alphabet, spell_msg)
                    .with_spell_priority(spell_prio),
            ),
        })
    }

    /// Like [`with_native`](Self::with_native) but also runs the **L3 confusion layer** — real-word
    /// error detection (their/there, affect/effect) from the `confusion.rkyv` artifact. Stacks on top
    /// of L1+L2 via `WithConfusion`; needs no input beyond the confusion blob (it reads the POS tags the
    /// engine already produced).
    ///
    /// # Errors
    /// Returns a JS error if any artifact buffer is invalid.
    #[allow(
        clippy::too_many_arguments,
        reason = "wasm-bindgen flattens the artifact tuple"
    )]
    pub fn with_native_confusion(
        lang: &str,
        segment_srx: &str,
        tagger: &[u8],
        disambig: &[u8],
        ir_blob: &[u8],
        synth: &[u8],
        compound_rule: &str,
        confusion_blob: &[u8],
    ) -> Result<RltChecker, JsValue> {
        console_error_panic_hook::set_once();
        let (alphabet, spell_msg, spell_prio) = lang_spell(lang)?;
        let engine = load_native_engine(lang, segment_srx, tagger, disambig)?;
        let ir = load_ir(
            lang,
            ir_blob,
            synth,
            compound_rule,
            engine.compound_splitter(),
        )?
        .with_lexicon(Arc::new(engine.lexicon(None, None)));
        let confusion = ConfusionChecker::from_rkyv_bytes(confusion_blob)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(Self {
            inner: Box::new(
                Checker::with_spell(
                    WithConfusion::new(Composite::new(engine, ir), confusion),
                    alphabet,
                    spell_msg,
                )
                .with_spell_priority(spell_prio),
            ),
        })
    }

    /// Like [`with_native`](Self::with_native) but also runs the **L4 neural tagger** on top.
    ///
    /// # Errors
    /// Returns a JS error if any engine or L4 artifact buffer is invalid.
    #[allow(
        clippy::too_many_arguments,
        reason = "wasm-bindgen flattens the artifact tuple"
    )]
    pub fn with_native_neural(
        lang: &str,
        segment_srx: &str,
        tagger: &[u8],
        disambig: &[u8],
        ir_blob: &[u8],
        synth: &[u8],
        compound_rule: &str,
        l4_model: Vec<u8>,
        l4_tokenizer: &[u8],
        l4_labels: &[u8],
        l4_meta: &[u8],
        l4_verb: &[u8],
    ) -> Result<RltChecker, JsValue> {
        console_error_panic_hook::set_once();
        let (alphabet, spell_msg, spell_prio) = lang_spell(lang)?;
        let engine = load_native_engine(lang, segment_srx, tagger, disambig)?;
        let ir = load_ir(
            lang,
            ir_blob,
            synth,
            compound_rule,
            engine.compound_splitter(),
        )?
        .with_lexicon(Arc::new(engine.lexicon(None, None)));
        let l4 = Tagger::from_bytes(l4_model, l4_tokenizer, l4_labels, l4_meta, l4_verb)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(Self {
            inner: Box::new(
                Checker::with_spell(
                    WithGrammar::new(Composite::new(engine, ir), l4),
                    alphabet,
                    spell_msg,
                )
                .with_spell_priority(spell_prio),
            ),
        })
    }

    /// Check `text` and return the diagnostics as a JS array of plain objects.
    ///
    /// # Errors
    /// Returns a JS error if the diagnostics cannot be serialized to a `JsValue`.
    pub fn check(&self, text: &str) -> Result<JsValue, JsValue> {
        let diagnostics = self.inner.run(text);
        serde_wasm_bindgen::to_value(&diagnostics).map_err(|e| JsValue::from_str(&e.to_string()))
    }
}

/// Build the nlprule engine (L0/L1 + L2 rules) from in-memory binaries.
#[cfg(feature = "nlprule")]
fn load_engine(tokenizer_bin: &[u8], rules_bin: &[u8]) -> Result<VendoredEngine, JsValue> {
    VendoredEngine::from_reader(tokenizer_bin)
        .and_then(|e| e.with_rules_reader(rules_bin))
        .map_err(|e| JsValue::from_str(&e.to_string()))
}

/// The language's L1 spell-check alphabet (Cyrillic for ru, ASCII for en/de), its localized
/// spelling-diagnostic message (LanguageTool's `spelling` string, so a German hit reads German),
/// and its overlap resolution priority.
fn lang_spell(lang: &str) -> Result<(&'static str, &'static str, i32), JsValue> {
    rlt_lang::config(lang)
        .map(|c| (c.spell.alphabet, c.spell.message, c.spell_priority()))
        .ok_or_else(|| JsValue::from_str(&format!("unknown language {lang:?}")))
}

/// Build the native engine from in-memory artifacts (disambiguation skipped if `disambig` is empty).
fn load_native_engine(
    lang: &str,
    segment_srx: &str,
    tagger: &[u8],
    disambig: &[u8],
) -> Result<NativeEngine, JsValue> {
    let cfg = rlt_lang::config(lang)
        .ok_or_else(|| JsValue::from_str(&format!("unknown language {lang:?}")))?;
    let mut engine = NativeEngine::from_bytes(cfg, segment_srx, tagger)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    if !disambig.is_empty() {
        let d = Disambiguator::from_rkyv_bytes(disambig)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        engine = engine.with_disambiguator(d);
    }
    Ok(engine)
}

/// Compile the IR grammar matcher from the grammar artifact bytes, with the language's word-form
/// synthesizer when `synth` holds one and its compound rule when `compound_rule` holds the lists
/// (empty: none).
fn load_ir(
    lang: &str,
    ir_blob: &[u8],
    synth: &[u8],
    compound_rule: &str,
    compounds: Option<CompoundSplitter>,
) -> Result<IrMatcher, JsValue> {
    let synthesizer: Option<Arc<dyn Synthesizer>> = if synth.is_empty() {
        None
    } else {
        let policy = rlt_lang::config(lang)
            .and_then(|c| c.synth)
            .ok_or_else(|| JsValue::from_str(&format!("{lang:?} has no synthesizer configured")))?
            .policy;
        let s = DictSynthesizer::from_bytes(synth, policy)
            .map_err(|e| JsValue::from_str(&e.to_string()))?
            .with_compounds(compounds);
        Some(Arc::new(s))
    };
    let mut ir = IrMatcher::from_rkyv_bytes_with(ir_blob, synthesizer)
        .map_err(|e| JsValue::from_str(&e.to_string()))?
        .with_clock(Arc::new(BrowserClock));
    if !compound_rule.is_empty() {
        let cfg = rlt_lang::config(lang)
            .ok_or_else(|| JsValue::from_str(&format!("unknown language {lang:?}")))?;
        if let Some(rule) = rlt_native::compound_rule(cfg, compound_rule)
            .map_err(|e| JsValue::from_str(&e.to_string()))?
        {
            ir = ir.with_compound_rule(Arc::new(rule));
        }
    }
    Ok(ir)
}

/// Today's date from the browser's `Date` (local time, as LanguageTool's `Calendar.getInstance()`
/// reads it), read at each check so a tab left open across midnight stays right.
struct BrowserClock;

impl Clock for BrowserClock {
    fn today(&self) -> Option<Date> {
        let now = js_sys::Date::new_0();
        Date::new(
            i32::try_from(now.get_full_year()).ok()?,
            u8::try_from(now.get_month() + 1).ok()?,
            u8::try_from(now.get_date()).ok()?,
        )
    }
}

/// Decompress Brotli-compressed bytes. Exposed so the web demo's **Fast (beta)** download track can
/// inflate `.br` artifacts (≈32% smaller than the gzip the reliable track uses) without shipping a
/// separate JS decoder — the browser already fetches this wasm, so brotli decode costs only the
/// incremental binary size, not an extra round-trip. The reliable track keeps using the browser's
/// native `DecompressionStream('gzip')` and never touches this.
///
/// # Errors
/// Returns a JS error if `data` is not a valid Brotli stream.
#[wasm_bindgen]
pub fn brotli_decompress(data: &[u8]) -> Result<Vec<u8>, JsValue> {
    let mut out = Vec::new();
    let mut input = std::io::Cursor::new(data);
    brotli_decompressor::BrotliDecompress(&mut input, &mut out)
        .map_err(|e| JsValue::from_str(&format!("brotli decompress: {e}")))?;
    Ok(out)
}
