//! Reusable scoring of the on-thesis IR matcher against LanguageTool's bundled `<example>` corpus.
//!
//! Shared by the differential-oracle integration test (which asserts version-specific regression
//! floors) and the `rlt score-oracle` subcommand (which the adaptability sweep calls to read the
//! numbers for *any* LT version). The functions here never assert — they just measure.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use rlt_convert::Example;
use rlt_core::{
    Checker, Composite, Date, Engine, FixedClock, GrammarChecker, IrMatcher, Lexicon, Source,
    Synthesizer,
};
use rlt_engine::VendoredEngine;
use serde::Serialize;

/// IR-matcher oracle numbers for one grammar/blob pairing. No asserts — works on any LT version.
#[derive(Debug, Clone, Serialize)]
pub struct ScoreReport {
    /// Positive examples whose expected correction the matcher reproduced.
    pub reproduced: usize,
    /// Total positive (`correction`-bearing) examples.
    pub positive_total: usize,
    /// `reproduced / positive_total` as a percentage.
    pub reproduced_pct: f64,
    /// Negative examples the owning rule wrongly fired on (self-flagged).
    pub false_positives: usize,
    /// Total negative (no-`correction`) examples.
    pub negative_total: usize,
    /// `false_positives / negative_total` as a percentage.
    pub false_positive_pct: f64,
}

/// LanguageTool's positive (`correction`-bearing) examples.
///
/// # Errors
/// Returns an error if the grammar XML cannot be parsed.
pub fn positive_examples(grammar: &Path) -> Result<Vec<Example>> {
    Ok(rlt_convert::extract_examples(grammar)?
        .into_iter()
        .filter(|e| !e.corrections.is_empty())
        .collect())
}

/// LanguageTool's negative examples (no `correction`) — the owning rule must not fire on these.
///
/// # Errors
/// Returns an error if the grammar XML cannot be parsed.
pub fn negative_examples(grammar: &Path) -> Result<Vec<Example>> {
    Ok(rlt_convert::extract_examples(grammar)?
        .into_iter()
        .filter(|e| e.corrections.is_empty())
        .collect())
}

/// How many positive examples' expected correction the checker reproduces (an L2-grammar fix).
pub fn count_reproduced<B: Engine + GrammarChecker>(
    checker: &Checker<B>,
    examples: &[Example],
) -> usize {
    examples
        .iter()
        .filter(|ex| {
            let produced: Vec<String> = checker
                .check(&ex.text)
                .into_iter()
                .filter(|d| d.source == Source::Grammar)
                .flat_map(|d| d.suggestions.into_iter().map(|s| s.replacement))
                .collect();
            ex.corrections
                .iter()
                .any(|c| produced.iter().any(|p| p == c))
        })
        .count()
}

/// How many negative examples the owning rule wrongly fires on (self-flag = false positive).
pub fn count_false_positives<B: Engine + GrammarChecker>(
    checker: &Checker<B>,
    examples: &[Example],
) -> usize {
    examples
        .iter()
        .filter(|ex| {
            checker
                .check(&ex.text)
                .into_iter()
                .any(|d| d.source == Source::Grammar && d.code == ex.rule_id)
        })
        .count()
}

#[allow(
    clippy::cast_precision_loss,
    reason = "corpus sizes are well within f64"
)]
fn pct(n: usize, total: usize) -> f64 {
    if total == 0 {
        0.0
    } else {
        n as f64 / total as f64 * 100.0
    }
}

/// Score the IR matcher over the `<example>` corpus using the **nlprule** baseline engine for token
/// analysis (the LT-v5.2 tagger) + the compiled rkyv blob.
///
/// # Errors
/// Returns an error if the engine/blob can't load or the grammar can't be parsed.
pub fn score_ir(tokenizer: &Path, blob: &Path, grammar: &Path) -> Result<ScoreReport> {
    let engine = VendoredEngine::from_path(tokenizer)
        .with_context(|| format!("loading engine from {}", tokenizer.display()))?;
    score_ir_with_engine(engine, blob, grammar, None)
}

/// Score the IR matcher using the **native** engine for token analysis (current-LT tags from
/// `tagger.rkyv` + srx segmentation) — the head-to-head against [`score_ir`]'s nlprule baseline that
/// gauges whether current-LT tags lift the oracle above the v5.2 ceiling.
///
/// # Errors
/// Returns an error if the artifacts can't load or the grammar can't be parsed.
pub fn score_ir_native(
    cfg: &'static rlt_lang::LangConfig,
    segment_srx: &Path,
    tagger: &Path,
    disambig: Option<&Path>,
    blob: &Path,
    grammar: &Path,
) -> Result<ScoreReport> {
    let chunker = rlt_native::NativeEngine::default_chunker_path(cfg);
    let engine = rlt_native::NativeEngine::from_paths(
        cfg,
        segment_srx,
        tagger,
        disambig,
        chunker.as_deref(),
        None,
    )
    .map_err(|e| anyhow!("loading native engine: {e}"))?;
    let synthesizer = load_synthesizer(cfg, engine.compound_splitter())?;
    let lexicon = load_lexicon(cfg, &engine)?;
    score_ir_with_engine_and_lexicon(engine, blob, grammar, synthesizer, Some(lexicon))
}

/// `cfg`'s word-form synthesizer: `None` when the language has no synthesis configured or its
/// artifact (`resources/<lang>/synth.rkyv`, `cargo xtask build-synth`) has not been built, in which
/// case the matcher renders suggestions that need inflected forms without them. `compounds`
/// (`NativeEngine::compound_splitter`) splits lemmas for the compound fallback.
///
/// # Errors
/// Returns an error if the artifact exists but cannot be read or is malformed.
pub fn load_synthesizer(
    cfg: &rlt_lang::LangConfig,
    compounds: Option<rlt_native::CompoundSplitter>,
) -> Result<Option<Arc<dyn Synthesizer>>> {
    let Some(synth) = cfg.synth else {
        return Ok(None);
    };
    let path = cfg.synth_path();
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(anyhow!("reading {path}: {e}")),
    };
    let synthesizer = rlt_native::DictSynthesizer::from_bytes(&bytes, synth.policy)
        .map_err(|e| anyhow!("loading {path}: {e}"))?
        .with_compounds(compounds);
    Ok(Some(Arc::new(synthesizer)))
}

/// The language's compound rule from its artifact, if it has one and the artifact was built.
///
/// # Errors
/// Returns an error if the artifact cannot be read or is malformed.
pub fn load_compound_rule(
    cfg: &rlt_lang::LangConfig,
) -> Result<Option<Arc<rlt_core::CompoundRule>>> {
    if cfg.compound_rule.is_none() {
        return Ok(None);
    }
    let path = cfg.compound_rule_path();
    let lists = match std::fs::read_to_string(&path) {
        Ok(lists) => lists,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            tracing::warn!(
                path,
                "no compound-rule artifact: run `cargo xtask build-compound-rule --lang {}`",
                cfg.code
            );
            return Ok(None);
        }
        Err(e) => return Err(anyhow!("reading {path}: {e}")),
    };
    Ok(rlt_native::compound_rule(cfg, &lists)
        .map_err(|e| anyhow!("loading {path}: {e}"))?
        .map(Arc::new))
}

/// Optional LanguageTool word lists backing data-driven Java rules (`replace.txt`, `det_a.txt`,
/// `det_an.txt`, German `case_rule_exceptions.txt` / `ambiguous_case.txt` / `verb_*.txt`), read
/// dynamically from the fetched LT checkout (`resources/lt/_repo/…`) when present.
#[must_use]
pub fn load_java_rules_data(cfg: &rlt_lang::LangConfig) -> rlt_core::JavaRulesData {
    let read = |path: String| std::fs::read_to_string(path).ok();
    let rules_dir = cfg.lt_rules_dir();
    let res_dir = cfg.lt_resource_dir();
    let mut replace_parts = Vec::new();
    if let Some(base) = read(format!("{rules_dir}/replace.txt")) {
        replace_parts.push(base);
    }
    if cfg.code == "en"
        && let Some(us) = read(format!("{rules_dir}/en-US/replace.txt"))
    {
        replace_parts.push(us);
    }
    let replace_rules = (!replace_parts.is_empty()).then(|| replace_parts.join("\n"));
    rlt_core::JavaRulesData {
        replace_rules,
        en_det_a: (cfg.code == "en")
            .then(|| read(format!("{rules_dir}/det_a.txt")))
            .flatten(),
        en_det_an: (cfg.code == "en")
            .then(|| read(format!("{rules_dir}/det_an.txt")))
            .flatten(),
        en_specific_case: (cfg.code == "en")
            .then(|| read(format!("{res_dir}/specific_case.txt")))
            .flatten(),
        de_case_exceptions: (cfg.code == "de")
            .then(|| read(format!("{res_dir}/case_rule_exceptions.txt")))
            .flatten(),
        de_ambiguous_case: (cfg.code == "de")
            .then(|| read(format!("{res_dir}/ambiguous_case.txt")))
            .flatten(),
        de_verb_prefixes: (cfg.code == "de")
            .then(|| read(format!("{res_dir}/verb_prefixes.txt")))
            .flatten(),
        de_verb_stems: (cfg.code == "de")
            .then(|| read(format!("{res_dir}/verb_stems.txt")))
            .flatten(),
        de_old_spelling: (cfg.code == "de")
            .then(|| read(format!("{res_dir}/alt_neu.csv")))
            .flatten(),
    }
}

/// Build the language's ported LanguageTool 6.8 Java rules using any fetched LT word lists.
#[must_use]
pub fn load_java_rules(cfg: &rlt_lang::LangConfig) -> Arc<rlt_core::JavaRules> {
    let data = load_java_rules_data(cfg);
    Arc::new(rlt_native::java_rules(cfg, &data))
}

/// The word lookups of `engine` for the filters that need them (`rlt_core::Lexicon`), with the
/// language's POS dictionary (`resources/<lang>/pos.dict` and `.info`) for the speller of
/// `FindSuggestionsFilter` and its spelling artifact (`resources/<lang>/spell.rkyv`) for the
/// filters that ask the spelling rule; each is left out if its file is absent.
///
/// # Errors
/// Returns an error if a file is there but cannot be read or is malformed.
pub fn load_lexicon(
    cfg: &rlt_lang::LangConfig,
    engine: &rlt_native::NativeEngine,
) -> Result<Arc<dyn rlt_core::Lexicon>> {
    let path = cfg.pos_dict_local();
    let pos_dict = match std::fs::read(&path) {
        Ok(dict) => {
            let info = cfg.pos_info_local();
            let info = std::fs::read_to_string(&info).with_context(|| format!("reading {info}"))?;
            Some(
                rlt_native::pos_dictionary(dict, &info)
                    .map_err(|e| anyhow!("loading {path}: {e}"))?,
            )
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(anyhow!("reading {path}: {e}")),
    };
    let spelling = if let Some(existing) = engine.spelling() {
        Some(Arc::clone(existing))
    } else {
        let spell = cfg.spell_path();
        match std::fs::read(&spell) {
            Ok(bytes) => Some(Arc::new(
                rlt_spell::LtSpelling::from_bytes(&bytes)
                    .map_err(|e| anyhow!("loading {spell}: {e}"))?,
            )),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(anyhow!("reading {spell}: {e}")),
        }
    };
    Ok(Arc::new(engine.lexicon(pos_dict, spelling)))
}

/// Score `Composite<E, IrMatcher>` over a grammar's `<example>` corpus, for any analysis engine `E`,
/// rendering inflected suggestions with `synthesizer` when given.
///
/// # Errors
/// Returns an error if the blob can't load or the grammar can't be parsed.
pub fn score_ir_with_engine<E: Engine>(
    engine: E,
    blob: &Path,
    grammar: &Path,
    synthesizer: Option<Arc<dyn Synthesizer>>,
) -> Result<ScoreReport> {
    score_ir_with_engine_and_lexicon(engine, blob, grammar, synthesizer, None)
}

/// Score `Composite<E, IrMatcher>` with both an optional `synthesizer` and optional [`Lexicon`].
///
/// # Errors
/// Returns an error if the blob can't load or the grammar can't be parsed.
pub fn score_ir_with_engine_and_lexicon<E: Engine>(
    engine: E,
    blob: &Path,
    grammar: &Path,
    synthesizer: Option<Arc<dyn Synthesizer>>,
    lexicon: Option<Arc<dyn Lexicon>>,
) -> Result<ScoreReport> {
    let bytes = std::fs::read(blob).with_context(|| format!("reading {}", blob.display()))?;
    // LT's own tests run with the date fixed to 1 January 2014 (`TestHackHelper`), because its
    // examples were written for that year; the score uses it too so it does not drift with the day
    // it is run on.
    let examples_date = Date::new(2014, 1, 1).context("the examples' date")?;
    let mut ir = IrMatcher::from_rkyv_bytes_with(&bytes, synthesizer)
        .map_err(|e| anyhow!("compiling IR rules from {}: {e}", blob.display()))?
        .with_clock(Arc::new(FixedClock(examples_date)));
    if let Some(lexicon) = lexicon {
        ir = ir.with_lexicon(lexicon);
    }
    let checker = Checker::new(Composite::new(engine, ir));

    let positives = positive_examples(grammar)?;
    let negatives = negative_examples(grammar)?;
    let reproduced = count_reproduced(&checker, &positives);
    let false_positives = count_false_positives(&checker, &negatives);

    Ok(ScoreReport {
        reproduced,
        positive_total: positives.len(),
        reproduced_pct: pct(reproduced, positives.len()),
        false_positives,
        negative_total: negatives.len(),
        false_positive_pct: pct(false_positives, negatives.len()),
    })
}
