//! Shared helpers for the fuzz targets.
//!
//! The per-language `engine_analyze` invariant check lives here so a new language is one entry in the
//! canonical `rlt_lang::LANGUAGES` (surfaced via [`codes`]) rather than another near-identical
//! `engine_analyze_<lang>.rs` (they only ever differed by the `LangConfig` and the `resources/<code>/`
//! subdir).

use std::path::Path;
use std::sync::OnceLock;

use rlt_core::Engine;
use rlt_native::NativeEngine;

/// The languages the `engine_analyze` target rotates through (each fuzz input selects one) — the
/// canonical [`rlt_lang::LANGUAGES`] codes, so adding a language is one entry there and no fuzz edit at
/// all. A language whose artifacts aren't built is skipped at runtime.
pub fn codes() -> &'static [&'static str] {
    static CODES: OnceLock<Vec<&'static str>> = OnceLock::new();
    CODES.get_or_init(|| rlt_lang::LANGUAGES.iter().map(|c| c.code).collect())
}

/// Load a language's native engine from its built `resources/<code>/` artifacts, or `None` if absent.
fn load(code: &str) -> Option<NativeEngine> {
    // Anchor to the workspace `resources/` via the fuzz crate's manifest dir, independent of cwd.
    const RES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../resources");
    let cfg = rlt_lang::config(code)?;
    let disambig = Path::new(RES).join(format!("{code}/disambig.rkyv"));
    let chunker = Path::new(RES).join(format!("{code}/chunker.rkyv"));
    NativeEngine::from_paths(
        cfg,
        &Path::new(RES).join("segment.srx"),
        &Path::new(RES).join(format!("{code}/tagger.rkyv")),
        disambig.exists().then_some(disambig.as_path()),
        chunker.exists().then_some(chunker.as_path()),
        None,
    )
    .ok()
}

/// The engine for `codes()[idx]`, loaded once and cached (`None` when its artifacts aren't built). One
/// `OnceLock` per language, allocated lazily so each engine still loads on first use (not eagerly) — a
/// runtime `Vec` because the language count comes from the canonical list, not a compile-time constant.
fn engine(idx: usize) -> Option<&'static NativeEngine> {
    static ENGINES: OnceLock<Vec<OnceLock<Option<NativeEngine>>>> = OnceLock::new();
    let engines = ENGINES.get_or_init(|| codes().iter().map(|_| OnceLock::new()).collect());
    engines[idx].get_or_init(|| load(codes()[idx])).as_ref()
}

/// Run `analyze` over `text` for the language picked by `selector` — or the one pinned by the
/// `RLT_FUZZ_LANG` env var, if set — and assert every token span is in-bounds, on a char boundary, and
/// equal to its source slice. Segmentation, tokenization (incl. elision), FST + structural tagging,
/// normalization and disambiguation all do byte-offset arithmetic over arbitrary Unicode; an
/// off-by-one surfaces here as a panic (a fuzz crash). A no-op when the chosen language is unbuilt.
pub fn fuzz_analyze(selector: u8, text: &str) {
    static PINNED: OnceLock<Option<usize>> = OnceLock::new();
    let pinned = PINNED.get_or_init(|| {
        std::env::var("RLT_FUZZ_LANG")
            .ok()
            .and_then(|c| codes().iter().position(|x| *x == c))
    });
    let idx = pinned.unwrap_or((selector as usize) % codes().len());
    let Some(engine) = engine(idx) else { return };
    for token in engine.analyze(text).tokens {
        let (start, end) = (token.span.start, token.span.end);
        assert!(
            start <= end && end <= text.len(),
            "span {start}..{end} OOB (len {})",
            text.len()
        );
        assert!(
            text.is_char_boundary(start) && text.is_char_boundary(end),
            "span {start}..{end} not on a char boundary",
        );
        // Tagging and disambiguation never alter a token's surface text. The one rewrite is the
        // English tokenizer's: `’` becomes `'` in tokens longer than one character, as LT's
        // `EnglishWordTokenizer` does (`rlt-native/src/en_tokenize.rs`, `emit`).
        let source = &text[start..end];
        let typographic = source.chars().nth(1).is_some() && token.text == source.replace('’', "'");
        assert!(
            token.text == source || typographic,
            "token surface {:?} must equal its source span {source:?}",
            token.text
        );
    }
}

/// A native-library checker for `codes()[idx]`, built once from `resources/` (`None` when unbuilt).
fn checker(idx: usize) -> Option<&'static rusty_lang_tool::Checker> {
    static CHECKERS: OnceLock<Vec<OnceLock<Option<rusty_lang_tool::Checker>>>> = OnceLock::new();
    let checkers = CHECKERS.get_or_init(|| codes().iter().map(|_| OnceLock::new()).collect());
    checkers[idx]
        .get_or_init(|| {
            const RES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../resources");
            let checker = rusty_lang_tool::Checker::from_resources(RES).ok()?;
            checker.load(codes()[idx]).ok()?;
            Some(checker)
        })
        .as_ref()
}

/// Check `text` through the native library for the language `selector` picks (or `RLT_FUZZ_LANG`)
/// and assert what its contract promises: every range lies inside the text on character boundaries,
/// the planned fixes are in document order without overlaps, and applying them gives a string that
/// differs from the text only inside the planned ranges. A no-op when the language is unbuilt.
pub fn fuzz_check(selector: u8, text: &str) {
    static PINNED: OnceLock<Option<usize>> = OnceLock::new();
    let pinned = PINNED.get_or_init(|| {
        std::env::var("RLT_FUZZ_LANG")
            .ok()
            .and_then(|c| codes().iter().position(|x| *x == c))
    });
    let idx = pinned.unwrap_or((selector as usize) % codes().len());
    let Some(checker) = checker(idx) else { return };
    let Ok(result) = checker.check(text) else {
        return;
    };
    for d in &result.diagnostics {
        let r = &d.range;
        assert!(
            r.start <= r.end && r.end <= text.len(),
            "range {r:?} outside a text of {}",
            text.len()
        );
        assert!(
            text.is_char_boundary(r.start) && text.is_char_boundary(r.end),
            "range {r:?} splits a character"
        );
    }
    let plan = rusty_lang_tool::plan_fixes(&result.diagnostics);
    for pair in plan.windows(2) {
        assert!(
            pair[0].range.end <= pair[1].range.start,
            "overlapping fixes {pair:?}"
        );
    }
    let fixed = rusty_lang_tool::apply_edits(text, &plan);
    let (first, last) = (
        plan.first().map_or(text.len(), |e| e.range.start),
        plan.last().map_or(0, |e| e.range.end),
    );
    assert!(
        fixed.starts_with(&text[..first.min(text.len())]),
        "text before the first fix changed"
    );
    if last <= text.len() {
        assert!(
            fixed.ends_with(&text[last..]),
            "text after the last fix changed"
        );
    }
}

/// One input of an artifact target: `[language byte] text NUL artifact`. The layout `cargo xtask
/// fuzz-seeds` writes its seeds in, so a seed pairs a small real artifact with text that uses it.
pub struct Seeded<'a> {
    /// Index into [`codes`] (the first byte, wrapped).
    pub lang: usize,
    /// The text before the first NUL (lossily decoded).
    pub text: String,
    /// Everything after the first NUL: the artifact bytes.
    pub blob: &'a [u8],
}

/// Split an input into its [`Seeded`] parts; an input with no NUL is all text and no artifact.
pub fn split_seeded(data: &[u8]) -> Option<Seeded<'_>> {
    let (&first, rest) = data.split_first()?;
    let nul = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
    Some(Seeded {
        lang: usize::from(first) % codes().len(),
        text: String::from_utf8_lossy(&rest[..nul]).into_owned(),
        blob: rest.get(nul + 1..).unwrap_or(&[]),
    })
}

/// The real engine's analysis of `text` for language `lang` (`None` when it is not built), as input
/// for a fuzzed grammar, confusion or disambiguation artifact.
pub fn analysis(lang: usize, text: &str) -> Option<rlt_core::Analysis> {
    engine(lang).map(|e| e.analyze(text))
}
