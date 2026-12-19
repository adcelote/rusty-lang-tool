//! Assemble one language's checker from its artifact bytes.
//!
//! The cascade is the one the CLI and the wasm build run: sentence segmentation and tagging
//! (`segment.srx`, `tagger.rkyv`, `disambig.rkyv`), the grammar matcher (`grammar.rkyv`, with the
//! word-form synthesizer `synth.rkyv` and the compound rule's lists `compound-rule.txt` where the
//! language has them), the L3 confusion layer
//! (`confusion.rkyv`, a no-op when absent) and spelling.

use std::sync::Arc;

use rlt_core::{
    Checker, Clock, Composite, ConfusionChecker, Disambiguator, IrMatcher, Synthesizer,
    WithConfusion,
};
use rlt_lang::LangConfig;
use rlt_native::{DictSynthesizer, NativeEngine};

use crate::error::{Error, ErrorKind, Result};

/// The raw (decompressed) artifacts of one language. Optional files are empty when absent.
#[derive(Debug, Clone, Default)]
pub struct LanguageBytes {
    /// `segment.srx`, shared by every language.
    pub segment_srx: String,
    pub tagger: Vec<u8>,
    pub disambig: Vec<u8>,
    pub grammar: Vec<u8>,
    pub synth: Vec<u8>,
    pub confusion: Vec<u8>,
    /// `compound-rule.txt`, the lists of the language's compound rule (UTF-8).
    pub compound_rule: Vec<u8>,
    /// `spell.rkyv`, LanguageTool's optional default spelling oracle (`rlt-spell`).
    pub spell: Vec<u8>,
}

type Stack = Checker<WithConfusion<Composite<NativeEngine, IrMatcher>>>;

/// A built language: the full cascade, ready to check text. `Send + Sync`, so one instance can
/// serve checks from several threads.
pub(crate) struct LanguageChecker {
    stack: Stack,
}

fn invalid(code: &str, what: &str, err: impl std::fmt::Display) -> Error {
    Error::new(
        ErrorKind::ArtifactInvalid,
        format!("{code}: {what} was rejected by the engine: {err}"),
    )
}

/// The language's configuration, for the codes this build knows.
pub(crate) fn config(code: &str) -> Result<&'static LangConfig> {
    rlt_lang::config(code).ok_or_else(|| {
        Error::new(
            ErrorKind::UnknownLanguage,
            format!(
                "{code:?} is not a language this build supports ({})",
                rlt_lang::known()
            ),
        )
    })
}

impl LanguageChecker {
    /// Build the cascade for `code` from `bytes`.
    ///
    /// # Errors
    /// [`ErrorKind::UnknownLanguage`] for a code without a configuration;
    /// [`ErrorKind::ArtifactInvalid`] when a file does not deserialize (most often an artifact
    /// built for another engine version).
    /// `clock` gives the date rules today's date; `None` keeps the matcher's default (the system
    /// clock).
    pub(crate) fn build(
        code: &str,
        bytes: &LanguageBytes,
        clock: Option<&Arc<dyn Clock>>,
    ) -> Result<Self> {
        let cfg = config(code)?;
        let mut engine = NativeEngine::from_bytes(cfg, &bytes.segment_srx, &bytes.tagger)
            .map_err(|e| invalid(code, "the tagger or segment.srx", e))?;
        let spelling = if bytes.spell.is_empty() {
            None
        } else {
            let sp = rlt_native::load_spelling(&bytes.spell)
                .map_err(|e| invalid(code, "spell.rkyv", e))?;
            engine = engine.with_spelling(Arc::clone(&sp));
            Some(sp)
        };
        let (engine, matcher, confusion) = rlt_core::with_shared_regex_cache(|| -> Result<_> {
            if !bytes.disambig.is_empty() {
                let d = Disambiguator::from_rkyv_bytes(&bytes.disambig)
                    .map_err(|e| invalid(code, "disambig.rkyv", e))?;
                engine = engine.with_disambiguator(d);
            }
            let synthesizer: Option<Arc<dyn Synthesizer>> =
                match (bytes.synth.is_empty(), cfg.synth) {
                    (true, _) => None,
                    (false, None) => {
                        return Err(invalid(
                            code,
                            "synth.rkyv",
                            "the language has no synthesizer configured",
                        ));
                    }
                    (false, Some(s)) => Some(Arc::new(
                        DictSynthesizer::from_bytes(&bytes.synth, s.policy)
                            .map_err(|e| invalid(code, "synth.rkyv", e))?
                            .with_compounds(engine.compound_splitter()),
                    )),
                };
            let mut matcher = IrMatcher::from_rkyv_bytes_with(&bytes.grammar, synthesizer)
                .map_err(|e| invalid(code, "grammar.rkyv", e))?
                .with_lexicon(Arc::new(engine.lexicon(None, spelling)));
            if let Some(clock) = clock {
                matcher = matcher.with_clock(clock.clone());
            }
            if !bytes.compound_rule.is_empty() {
                let lists = std::str::from_utf8(&bytes.compound_rule)
                    .map_err(|e| invalid(code, "compound-rule.txt", e))?;
                if let Some(rule) = rlt_native::compound_rule(cfg, lists)
                    .map_err(|e| invalid(code, "compound-rule.txt", e))?
                {
                    matcher = matcher.with_compound_rule(Arc::new(rule));
                }
            }
            matcher = matcher.with_java_rules(Arc::new(rlt_native::java_rules(
                cfg,
                &rlt_core::JavaRulesData::default(),
            )));
            let confusion = if bytes.confusion.is_empty() {
                ConfusionChecker::empty()
            } else {
                ConfusionChecker::from_rkyv_bytes(&bytes.confusion)
                    .map_err(|e| invalid(code, "confusion.rkyv", e))?
            };
            Ok((engine, matcher, confusion))
        })?;
        Ok(Self {
            stack: Checker::with_spell(
                WithConfusion::new(Composite::new(engine, matcher), confusion),
                cfg.spell.alphabet,
                cfg.spell.message,
            )
            .with_spell_priority(cfg.spell_priority()),
        })
    }

    pub(crate) fn check(&self, text: &str) -> Vec<rlt_core::Diagnostic> {
        self.stack.check(text)
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<LanguageChecker>();
};
