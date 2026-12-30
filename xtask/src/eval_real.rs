//! `eval-real`: real-world and GEC differential evaluation against full LanguageTool.
//!
//! Runs `rusty-lang-tool`'s full native cascade (L1 spelling + L2 IR rules/compound rule +
//! optional L3 confusion) and compares its diagnostics, suggestions, latency, and (when parallel
//! references or `.m2` annotations are present) token-edit P/R/F0.5 against LanguageTool 6.8
//! (`tools/lt-probe/LtProbe.java`).
//!
//! Inputs are user-supplied local files (never committed); outputs live under `target/eval-real/`.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::{BufRead, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Args, ValueEnum};
use rlt_core::{
    Analysis, Checker, Composite, ConfusionChecker, Diagnostic, GrammarChecker, IrMatcher, Lexicon,
    Source, WithGrammar,
};
use rlt_lang::LangConfig;
use rlt_tagger::{EnsembleTagSource, RtenTagSource, TagSource, Tagger};
use serde::{Deserialize, Serialize};

use crate::coverage;

const TOP_DIFF_RULES: usize = 15;

/// Supported corpus formats for `--format`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum InputFormat {
    /// Detect from extension / leading lines (`.jsonl`, `.m2`, Leipzig vs parallel `.tsv`, else plain lines).
    Auto,
    /// One sentence or paragraph per non-empty line.
    Text,
    /// JSON Lines: `{"text": ...}` or `{"src": ..., "tgt": ...}` (optional `"id"`).
    Jsonl,
    /// Tab-separated `id\tsentence` (e.g., Leipzig corpora).
    TsvText,
    /// Tab-separated parallel GEC `src\ttgt`.
    TsvGec,
    /// ERRANT/M2 format (`S <tokens>` followed by `A start end|||type|||correction|||...`).
    M2,
}

/// CLI options for `cargo xtask eval-real`.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Args)]
pub struct Options {
    /// Language ISO code (`en`, `de`, `es`, …).
    #[arg(long, default_value = "en")]
    pub lang: String,
    /// Local input file (plain text, JSONL, Leipzig/parallel TSV, or M2).
    #[arg(long)]
    pub input: PathBuf,
    /// Input format override.
    #[arg(long, value_enum, default_value_t = InputFormat::Auto)]
    pub format: InputFormat,
    /// Maximum number of sentences/items to evaluate.
    #[arg(long)]
    pub limit: Option<usize>,
    /// LanguageTool version for the reference JVM probe (defaults to pinned `LT_VERSION`).
    #[arg(long)]
    pub lt_version: Option<String>,
    /// Output directory for `report.json` and `diff.jsonl` (defaults to `target/eval-real/<lang>`).
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// Skip running LanguageTool (measure RLT diagnostics/latency and optional GEC score only).
    #[arg(long)]
    pub no_lt: bool,
    /// Skip loading `resources/<lang>/spell.rkyv` (for baseline / license ablations).
    #[arg(long)]
    pub no_spell_artifact: bool,
    /// Skip loading `resources/<lang>/confusion.rkyv` (L3 statistical layer).
    #[arg(long)]
    pub no_confusion: bool,
    /// Skip running ported LT 6.8 Java rules (for BEFORE/AFTER ablations).
    #[arg(long)]
    pub no_java_rules: bool,
    /// Drop diagnostics from `tags="picky"` rules (`priority < i32::MIN / 2`) for an
    /// apples-to-apples comparison against LT 6.8's default level.
    #[arg(long)]
    pub exclude_picky: bool,
    /// Optional L4 ONNX GECToR model directory (`gotutiyan` or Proofbird layout) to evaluate
    /// via pure-Rust `rten`.
    #[arg(long)]
    pub l4_dir: Option<PathBuf>,
    /// Override L4 `keep_confidence` (bonus added to `$KEEP`).
    #[arg(long)]
    pub l4_keep_confidence: Option<f32>,
    /// Override L4 `min_error_probability` (sentence + token gate).
    #[arg(long)]
    pub l4_min_error_prob: Option<f32>,
    /// Override L4 sentence-level detect gate (`error_prob`).
    #[arg(long)]
    pub l4_min_detect_prob: Option<f32>,
    /// Override L4 per-token edit-probability gate (`edit_prob`).
    #[arg(long)]
    pub l4_min_edit_prob: Option<f32>,
    /// Optional per-token detect-head floor (`pred.error_prob`).
    #[arg(long)]
    pub l4_min_token_detect_prob: Option<f32>,
    /// Override L4 `max_iterations`.
    #[arg(long)]
    pub l4_max_iter: Option<usize>,
    /// Diagnostic priority for `Source::Neural` matches (default `0`; negative lets L1/L2 win).
    #[arg(long, default_value_t = 0)]
    pub l4_priority: i32,
    /// Run L4 sequentially on top of RLT's top-1 corrected text instead of stacking via
    /// `WithGrammar` (so L1 spelling fixes are already applied before L4 tags grammar).
    #[arg(long)]
    pub l4_sequential: bool,
    /// Run L4 alone (no L1/L2/L3) for standalone ablations.
    #[arg(long)]
    pub l4_only: bool,
    /// Optional compact bigram `spell-lm.rkyv` path for contextual L1 spelling reranking.
    #[arg(long)]
    pub spell_lm: Option<PathBuf>,
    /// Rank-decay weight for `--spell-lm` (default `1.0`).
    #[arg(long, default_value_t = rlt_core::spell_lm::DEFAULT_ALPHA)]
    pub spell_lm_alpha: f32,
    /// Optional path to write top-1 corrected sentences (one per line) for external scorers such
    /// as `errant_parallel` + `errant_compare`.
    #[arg(long)]
    pub dump_hyps: Option<PathBuf>,
    /// Repeatable L4 model directories for a weighted probability-averaging ensemble (must share
    /// the exact same `labels.json` and `keep_label_index`).
    #[arg(long)]
    pub l4_ensemble_dir: Vec<PathBuf>,
    /// Optional repeatable ensemble weights corresponding to `--l4-ensemble-dir` (default `1.0`).
    #[arg(long)]
    pub l4_ensemble_weight: Vec<f32>,
    /// Optional repeatable softmax temperatures corresponding to `--l4-ensemble-dir` (default `1.0`).
    #[arg(long)]
    pub l4_ensemble_temp: Vec<f32>,
    /// Average log-probabilities (product-of-experts) instead of probabilities in L4 ensembles.
    #[arg(long)]
    pub l4_ensemble_log_prob: bool,
    /// Enable fast→slow cascade routing in L4 ensembles: skip remaining members when member 0's
    /// `max(error_prob)` is strictly below this threshold.
    #[arg(long)]
    pub l4_cascade_tau: Option<f32>,
    /// Apply the opt-in MIT scientific/academic glossary via `Checker::with_ignored_words`
    /// (suppresses L1 FPs on units, abbreviations, and domain terms like `Eq`, `qubit`, `keV`).
    #[arg(long)]
    pub sci_glossary: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct TokenEdit {
    start: usize,
    end: usize,
    repl: String,
}

#[derive(Debug, Clone)]
pub(crate) struct CorpusItem {
    pub(crate) id: String,
    pub(crate) text: String,
    pub(crate) tgt: Option<String>,
    pub(crate) gold_edits: Option<Vec<TokenEdit>>,
}

#[derive(Debug, Deserialize)]
struct LtProbeRow {
    matches: Vec<LtProbeMatch>,
}

#[derive(Debug, Deserialize)]
struct LtProbeMatch {
    rule: String,
    full_id: String,
    java: bool,
    from: usize,
    to: usize,
    repl: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LtKind {
    Spelling,
    Xml,
    JavaOther,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RltKind {
    Spelling,
    Compound,
    Java,
    XmlGrammar,
    Statistical,
    Neural,
}

impl RltKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Spelling => "spelling",
            Self::Compound => "compound",
            Self::Java => "java",
            Self::XmlGrammar => "xml",
            Self::Statistical => "statistical",
            Self::Neural => "neural",
        }
    }
}

#[derive(Debug, Clone)]
struct LtSpanMatch<'a> {
    m: &'a LtProbeMatch,
    kind: LtKind,
    start: usize,
    end: usize,
}

#[derive(Debug, Serialize)]
struct SpanParity {
    tp: usize,
    rlt_only: usize,
    lt_only: usize,
    precision_pct: f64,
    recall_pct: f64,
    f1_pct: f64,
}

#[derive(Debug, Serialize)]
struct SuggestionParity {
    agreed_with_lt_repl: usize,
    rlt_has_any_suggestion: usize,
    top1_equals_lt_top1: usize,
    top1_in_lt_repl: usize,
    any_in_lt_repl: usize,
    top1_exact_pct: f64,
    top1_in_lt_pct: f64,
    any_in_lt_pct: f64,
}

#[derive(Debug, Serialize)]
struct LatencyStats {
    total_ms: f64,
    mean_ms: f64,
    p50_ms: f64,
    p95_ms: f64,
    sentences_per_sec: f64,
    words_per_sec: f64,
}

#[derive(Debug, Serialize)]
struct RltCounts {
    spelling: usize,
    xml: usize,
    java: usize,
    compound: usize,
    statistical: usize,
    neural: usize,
    total: usize,
}

#[derive(Debug, Serialize)]
struct LtCounts {
    spelling: usize,
    xml: usize,
    java_other: usize,
    total: usize,
}

#[derive(Debug, Serialize)]
struct RuleMiss {
    rule: String,
    java: bool,
    count: usize,
}

#[derive(Debug, Serialize)]
struct RltOnlyRule {
    code: String,
    layer: String,
    count: usize,
}

#[derive(Debug, Serialize)]
struct GecScores {
    tp: usize,
    fp: usize,
    fn_count: usize,
    precision_pct: f64,
    recall_pct: f64,
    f05_pct: f64,
}

#[derive(Debug, Serialize)]
struct EvalReport {
    lang: String,
    lt_version: String,
    input: String,
    sentences: usize,
    words: usize,
    chars: usize,
    spell_artifact_loaded: bool,
    confusion_loaded: bool,
    l4_loaded: bool,
    l4_mode: Option<String>,
    latency: LatencyStats,
    rlt: RltCounts,
    lt: Option<LtCounts>,
    l1_spelling_exact: Option<SpanParity>,
    l1_spelling_suggestions: Option<SuggestionParity>,
    l2_xml_exact: Option<SpanParity>,
    l2_xml_overlap: Option<SpanParity>,
    l2_java_exact: Option<SpanParity>,
    l2_java_overlap: Option<SpanParity>,
    l2_java_suggestions: Option<SuggestionParity>,
    all_span_overlap: Option<SpanParity>,
    all_suggestions: Option<SuggestionParity>,
    top_missed_lt_rules: Vec<RuleMiss>,
    top_rlt_only_rules: Vec<RltOnlyRule>,
    gec_rlt: Option<GecScores>,
    gec_lt: Option<GecScores>,
}

/// Entry point for `cargo xtask eval-real`.
pub fn run(cfg: &'static LangConfig, default_lt_version: &str, opts: &Options) -> Result<()> {
    let version = opts
        .lt_version
        .as_deref()
        .unwrap_or(default_lt_version)
        .trim_start_matches('v')
        .to_owned();
    let out_dir = opts
        .out
        .clone()
        .unwrap_or_else(|| PathBuf::from(format!("target/eval-real/{}", cfg.code)));
    std::fs::create_dir_all(&out_dir)?;

    let raw = std::fs::read_to_string(&opts.input)
        .with_context(|| format!("reading {}", opts.input.display()))?;
    let items = parse_corpus(&opts.input, &raw, opts.format, opts.limit)?;
    if items.is_empty() {
        bail!("{} produced 0 corpus items", opts.input.display());
    }

    let lt_rows = if opts.no_lt {
        None
    } else {
        let runtime = coverage::ensure_runtime(&version, cfg.lt_module)?;
        Some(run_or_load_lt(&runtime, cfg.code, &version, &items)?)
    };

    let (rlt_outputs, override_hyps, latency, spell_loaded, confusion_loaded, l4_loaded, l4_mode) =
        if opts.l4_ensemble_dir.is_empty() {
            if let Some(t) = load_l4(opts)? {
                let (d, ov, lat, sl, cl, mode) = run_with_tagger(cfg, opts, &items, t, "")?;
                (d, ov, lat, sl, cl, true, Some(mode))
            } else {
                let (checker, sl, cl) = build_checker(cfg, opts)?;
                let (diags, lat) = measure_generic(&checker, &items, opts.exclude_picky);
                (diags, None, lat, sl, cl, false, None)
            }
        } else {
            let ens = load_l4_ensemble(opts)?;
            let (d, ov, lat, sl, cl, mode) = run_with_tagger(cfg, opts, &items, ens, "ensemble-")?;
            (d, ov, lat, sl, cl, true, Some(mode))
        };

    let report = compute_report(
        cfg,
        &version,
        opts,
        &items,
        &rlt_outputs,
        override_hyps.as_deref(),
        lt_rows.as_deref(),
        spell_loaded,
        confusion_loaded,
        l4_loaded,
        l4_mode,
        latency,
    );

    std::fs::write(
        out_dir.join("report.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    write_diff_jsonl(
        &out_dir.join("diff.jsonl"),
        &items,
        &rlt_outputs,
        lt_rows.as_deref(),
    )?;
    if let Some(hyps_path) = &opts.dump_hyps {
        write_hyps(hyps_path, &items, &rlt_outputs, override_hyps.as_deref())?;
    }
    print!("{}", format_summary(&report));
    println!(
        "details: {}/report.json, {}/diff.jsonl",
        out_dir.display(),
        out_dir.display()
    );
    Ok(())
}

fn write_hyps(
    hyps_path: &std::path::Path,
    items: &[CorpusItem],
    rlt_outputs: &[Vec<Diagnostic>],
    override_hyps: Option<&[String]>,
) -> Result<()> {
    let mut buf = String::new();
    for (i, item) in items.iter().enumerate() {
        let hyp = if let Some(ov) = override_hyps {
            ov[i].clone()
        } else {
            let edits: Vec<(usize, usize, String)> = rlt_outputs[i]
                .iter()
                .filter_map(|d| {
                    let repl = d.suggestions.first()?.replacement.clone();
                    Some((d.span.start, d.span.end, repl))
                })
                .collect();
            apply_top1_edits(&item.text, edits)
        };
        buf.push_str(&hyp.replace(['\r', '\n'], " "));
        buf.push('\n');
    }
    if let Some(parent) = hyps_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(hyps_path, buf)?;
    Ok(())
}

fn apply_l4_config(mut cfg: rlt_tagger::TaggerConfig, opts: &Options) -> rlt_tagger::TaggerConfig {
    if let Some(kc) = opts.l4_keep_confidence {
        cfg.keep_confidence = kc;
    }
    if let Some(me) = opts.l4_min_error_prob {
        cfg.min_error_probability = me;
    }
    if opts.l4_min_detect_prob.is_some() {
        cfg.min_detect_prob = opts.l4_min_detect_prob;
    }
    if opts.l4_min_edit_prob.is_some() {
        cfg.min_edit_prob = opts.l4_min_edit_prob;
    }
    if opts.l4_min_token_detect_prob.is_some() {
        cfg.min_token_detect_prob = opts.l4_min_token_detect_prob;
    }
    if let Some(mi) = opts.l4_max_iter {
        cfg.max_iterations = mi;
    }
    cfg
}

fn load_l4(opts: &Options) -> Result<Option<Tagger<RtenTagSource>>> {
    let Some(dir) = &opts.l4_dir else {
        return Ok(None);
    };
    let tagger = Tagger::from_dir(dir)
        .map_err(|e| anyhow::anyhow!("loading L4 model from {}: {e}", dir.display()))?;
    let cfg = apply_l4_config(tagger.config(), opts);
    Ok(Some(
        tagger.with_config(cfg).with_priority(opts.l4_priority),
    ))
}

fn load_l4_ensemble(opts: &Options) -> Result<Tagger<EnsembleTagSource>> {
    let dirs: Vec<&Path> = opts.l4_ensemble_dir.iter().map(PathBuf::as_path).collect();
    let tagger = Tagger::from_ensemble_dirs_with_cascade(
        &dirs,
        &opts.l4_ensemble_weight,
        &opts.l4_ensemble_temp,
        opts.l4_ensemble_log_prob,
        opts.l4_cascade_tau,
    )
    .map_err(|e| anyhow::anyhow!("loading L4 ensemble: {e}"))?;
    let cfg = apply_l4_config(tagger.config(), opts);
    Ok(tagger.with_config(cfg).with_priority(opts.l4_priority))
}

#[allow(clippy::cast_precision_loss)]
fn print_cascade_stats(stats: Option<(u64, u64)>) {
    if let Some((calls, esc)) = stats
        && calls > 0
    {
        let pct = (esc as f64 / calls as f64) * 100.0;
        println!("L4 cascade: {esc}/{calls} passes escalated ({pct:.1}%)");
    }
}

#[allow(clippy::type_complexity)]
fn run_with_tagger<S: TagSource>(
    cfg: &'static LangConfig,
    opts: &Options,
    items: &[CorpusItem],
    tagger: Tagger<S>,
    prefix: &str,
) -> Result<(
    Vec<Vec<Diagnostic>>,
    Option<Vec<String>>,
    LatencyStats,
    bool,
    bool,
    String,
)> {
    if opts.l4_only {
        let (diags, lat) = measure_l4_only(&tagger, items);
        if opts.l4_cascade_tau.is_some() {
            print_cascade_stats(tagger.source().cascade_stats());
        }
        Ok((diags, None, lat, false, false, format!("{prefix}only")))
    } else if opts.l4_sequential {
        let (checker, sl, cl) = build_checker(cfg, opts)?;
        let (diags, hyps, lat) = measure_sequential(&checker, &tagger, items, opts.exclude_picky);
        if opts.l4_cascade_tau.is_some() {
            print_cascade_stats(tagger.source().cascade_stats());
        }
        Ok((
            diags,
            Some(hyps),
            lat,
            sl,
            cl,
            format!("{prefix}sequential"),
        ))
    } else {
        let (checker, sl, cl) = build_checker_with_l4(cfg, opts, tagger)?;
        let (diags, lat) = measure_generic(&checker, items, opts.exclude_picky);
        Ok((diags, None, lat, sl, cl, format!("{prefix}stacked")))
    }
}

fn build_composite(
    cfg: &'static LangConfig,
    opts: &Options,
) -> Result<(ConfusionComposite, bool, bool)> {
    let mut engine = rlt_native::NativeEngine::for_lang(cfg)
        .map_err(|e| anyhow::anyhow!("loading {} native engine: {e}", cfg.code))?;
    if opts.no_spell_artifact {
        engine = engine.without_spelling();
    }

    let pos_dict = {
        let path = cfg.pos_dict_local();
        match std::fs::read(&path) {
            Ok(dict) => {
                let info_path = cfg.pos_info_local();
                let info = std::fs::read_to_string(&info_path)
                    .with_context(|| format!("reading {info_path}"))?;
                Some(
                    rlt_native::pos_dictionary(dict, &info)
                        .map_err(|e| anyhow::anyhow!("loading {path}: {e}"))?,
                )
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(anyhow::anyhow!("reading {path}: {e}")),
        }
    };

    let spelling = if opts.no_spell_artifact {
        None
    } else {
        engine.spelling().cloned()
    };
    let spell_loaded = spelling.is_some();
    let lexicon: Arc<dyn Lexicon> = Arc::new(engine.lexicon(pos_dict, spelling));

    let blob_path = cfg.grammar_blob_path();
    let grammar_bytes = std::fs::read(&blob_path)
        .with_context(|| format!("reading {blob_path} (run `cargo xtask build-lang`)"))?;
    let synthesizer = rlt_cli::oracle_score::load_synthesizer(cfg, engine.compound_splitter())?;
    let mut ir = IrMatcher::from_rkyv_bytes_with(&grammar_bytes, synthesizer)
        .map_err(|e| anyhow::anyhow!("compiling {blob_path}: {e}"))?
        .with_lexicon(lexicon);
    if let Some(cr) = rlt_cli::oracle_score::load_compound_rule(cfg)? {
        ir = ir.with_compound_rule(cr);
    }
    if !opts.no_java_rules {
        ir = ir.with_java_rules(rlt_cli::oracle_score::load_java_rules(cfg));
    }

    let (confusion, confusion_loaded) = if !opts.no_confusion && cfg.sources.confusion {
        let cpath = cfg.confusion_path();
        match std::fs::read(&cpath) {
            Ok(bytes) => (
                ConfusionChecker::from_rkyv_bytes(&bytes)
                    .map_err(|e| anyhow::anyhow!("loading {cpath}: {e}"))?,
                true,
            ),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                (ConfusionChecker::empty(), false)
            }
            Err(e) => return Err(anyhow::anyhow!("reading {cpath}: {e}")),
        }
    } else {
        (ConfusionChecker::empty(), false)
    };

    Ok((
        rlt_core::WithConfusion::new(Composite::new(engine, ir), confusion),
        spell_loaded,
        confusion_loaded,
    ))
}

fn load_spell_lm(opts: &Options) -> Result<Option<(rlt_core::SpellLm, f32)>> {
    let Some(path) = &opts.spell_lm else {
        return Ok(None);
    };
    let bytes =
        std::fs::read(path).with_context(|| format!("reading spell LM {}", path.display()))?;
    let lm = rlt_core::SpellLm::from_rkyv_bytes(&bytes)
        .map_err(|e| anyhow::anyhow!("loading {}: {e}", path.display()))?;
    Ok(Some((lm, opts.spell_lm_alpha)))
}

fn build_checker(
    cfg: &'static LangConfig,
    opts: &Options,
) -> Result<(Checker<ConfusionComposite>, bool, bool)> {
    let (comp, spell_loaded, confusion_loaded) = build_composite(cfg, opts)?;
    let mut checker = Checker::with_spell(comp, cfg.spell.alphabet, cfg.spell.message)
        .with_spell_priority(cfg.spell_priority());
    if let Some((lm, alpha)) = load_spell_lm(opts)? {
        checker = checker.with_spell_lm(lm, alpha);
    }
    if opts.sci_glossary {
        checker = checker.with_ignored_words(rlt_core::scientific_glossary(cfg.code));
    }
    Ok((checker, spell_loaded, confusion_loaded))
}

fn build_checker_with_l4<S: TagSource>(
    cfg: &'static LangConfig,
    opts: &Options,
    tagger: Tagger<S>,
) -> Result<(Checker<L4Composite<S>>, bool, bool)> {
    let (comp, spell_loaded, confusion_loaded) = build_composite(cfg, opts)?;
    let mut checker = Checker::with_spell(
        WithGrammar::new(comp, tagger),
        cfg.spell.alphabet,
        cfg.spell.message,
    )
    .with_spell_priority(cfg.spell_priority());
    if let Some((lm, alpha)) = load_spell_lm(opts)? {
        checker = checker.with_spell_lm(lm, alpha);
    }
    if opts.sci_glossary {
        checker = checker.with_ignored_words(rlt_core::scientific_glossary(cfg.code));
    }
    Ok((checker, spell_loaded, confusion_loaded))
}

type ConfusionComposite = rlt_core::WithConfusion<Composite<rlt_native::NativeEngine, IrMatcher>>;
type L4Composite<S> = WithGrammar<ConfusionComposite, Tagger<S>>;

fn run_or_load_lt(
    runtime: &Path,
    code: &str,
    version: &str,
    items: &[CorpusItem],
) -> Result<Vec<LtProbeRow>> {
    let mut probe_in = String::new();
    for item in items {
        writeln!(
            probe_in,
            "{}",
            serde_json::json!({"id": item.id, "text": item.text})
        )?;
    }
    let mut key_bytes = format!("{version}\n{code}\n").into_bytes();
    key_bytes.extend(std::fs::read(coverage::PROBE_SRC)?);
    key_bytes.extend(probe_in.as_bytes());
    let key = crate::sha256_bytes(&key_bytes).0;

    let cache_dir = PathBuf::from("target/eval-real/lt-cache");
    std::fs::create_dir_all(&cache_dir)?;
    let cached = cache_dir.join(format!("{code}-{version}-{}.jsonl", &key[..16]));
    if cached.is_file() {
        println!(
            "LanguageTool {version} results: cached ({})",
            cached.display()
        );
    } else {
        println!(
            "running LanguageTool {version} on {} sentence(s)…",
            items.len()
        );
        coverage::run_probe(runtime, code, &probe_in, &cached)?;
    }
    let rows: Vec<LtProbeRow> = std::io::BufReader::new(std::fs::File::open(&cached)?)
        .lines()
        .map(|l| Ok(serde_json::from_str(&l?)?))
        .collect::<Result<_>>()?;
    if rows.len() != items.len() {
        bail!(
            "{} has {} rows for {} input items",
            cached.display(),
            rows.len(),
            items.len()
        );
    }
    Ok(rows)
}

#[allow(
    clippy::cast_precision_loss,
    reason = "word/sentence counts fit cleanly in f64"
)]
fn measure_generic<C: rlt_core::Engine + GrammarChecker>(
    checker: &Checker<C>,
    items: &[CorpusItem],
    exclude_picky: bool,
) -> (Vec<Vec<Diagnostic>>, LatencyStats) {
    let mut outputs = Vec::with_capacity(items.len());
    let mut lat_ms = Vec::with_capacity(items.len());
    let mut total_words = 0usize;
    let total_t0 = Instant::now();
    for item in items {
        total_words += item.text.split_whitespace().count();
        let t0 = Instant::now();
        let mut diags = checker.check(&item.text);
        if exclude_picky {
            diags.retain(|d| d.priority >= i32::MIN / 2);
        }
        lat_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        outputs.push(diags);
    }
    let stats = finalize_latency(total_t0, items.len(), total_words, &mut lat_ms);
    (outputs, stats)
}

fn measure_l4_only<S: TagSource>(
    tagger: &Tagger<S>,
    items: &[CorpusItem],
) -> (Vec<Vec<Diagnostic>>, LatencyStats) {
    let mut outputs = Vec::with_capacity(items.len());
    let mut lat_ms = Vec::with_capacity(items.len());
    let mut total_words = 0usize;
    let empty_analysis = Analysis::default();
    let total_t0 = Instant::now();
    for item in items {
        total_words += item.text.split_whitespace().count();
        let t0 = Instant::now();
        let diags = tagger.grammar_diagnostics(&item.text, &empty_analysis);
        lat_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        outputs.push(diags);
    }
    let stats = finalize_latency(total_t0, items.len(), total_words, &mut lat_ms);
    (outputs, stats)
}

fn measure_sequential<S: TagSource>(
    checker: &Checker<ConfusionComposite>,
    tagger: &Tagger<S>,
    items: &[CorpusItem],
    exclude_picky: bool,
) -> (Vec<Vec<Diagnostic>>, Vec<String>, LatencyStats) {
    let mut outputs = Vec::with_capacity(items.len());
    let mut hyps = Vec::with_capacity(items.len());
    let mut lat_ms = Vec::with_capacity(items.len());
    let mut total_words = 0usize;
    let empty_analysis = Analysis::default();
    let total_t0 = Instant::now();
    for item in items {
        total_words += item.text.split_whitespace().count();
        let t0 = Instant::now();
        let mut rlt_diags = checker.check(&item.text);
        if exclude_picky {
            rlt_diags.retain(|d| d.priority >= i32::MIN / 2);
        }
        let rlt_edits: Vec<(usize, usize, String)> = rlt_diags
            .iter()
            .filter_map(|d| {
                d.suggestions
                    .first()
                    .map(|s| (d.span.start, d.span.end, s.replacement.clone()))
            })
            .collect();
        let (mid_text, applied) = apply_top1_edits_with_map(&item.text, rlt_edits);
        let mut l4_diags = tagger.grammar_diagnostics(&mid_text, &empty_analysis);
        let l4_edits: Vec<(usize, usize, String)> = l4_diags
            .iter()
            .filter_map(|d| {
                d.suggestions
                    .first()
                    .map(|s| (d.span.start, d.span.end, s.replacement.clone()))
            })
            .collect();
        let final_text = apply_top1_edits(&mid_text, l4_edits);
        let mut reverted_spans = Vec::new();
        l4_diags.retain_mut(|d| {
            let (s, e) = remap_span_to_src(d.span.start, d.span.end, &applied);
            d.span.start = s;
            d.span.end = e;
            let is_noop = d
                .suggestions
                .first()
                .zip(item.text.get(s..e))
                .is_some_and(|(sug, orig)| sug.replacement == orig);
            if is_noop {
                reverted_spans.push((s, e));
                return false;
            }
            true
        });
        if !reverted_spans.is_empty() {
            rlt_diags.retain(|d| !reverted_spans.contains(&(d.span.start, d.span.end)));
        }
        lat_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        rlt_diags.extend(l4_diags);
        outputs.push(rlt_diags);
        hyps.push(final_text);
    }
    let stats = finalize_latency(total_t0, items.len(), total_words, &mut lat_ms);
    (outputs, hyps, stats)
}

#[allow(
    clippy::cast_precision_loss,
    reason = "word/sentence counts fit cleanly in f64"
)]
fn finalize_latency(
    total_t0: Instant,
    n_items: usize,
    total_words: usize,
    lat_ms: &mut [f64],
) -> LatencyStats {
    let total_secs = total_t0.elapsed().as_secs_f64().max(1e-9);
    let total_ms = total_secs * 1000.0;
    lat_ms.sort_by(f64::total_cmp);
    LatencyStats {
        total_ms,
        mean_ms: total_ms / n_items.max(1) as f64,
        p50_ms: percentile(lat_ms, 50),
        p95_ms: percentile(lat_ms, 95),
        sentences_per_sec: n_items as f64 / total_secs,
        words_per_sec: total_words as f64 / total_secs,
    }
}

fn percentile(sorted: &[f64], pct: usize) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (sorted.len().saturating_sub(1) * pct) / 100;
    sorted[idx]
}

/// Detect format and parse items from `raw`.
pub(crate) fn parse_corpus(
    path: &Path,
    raw: &str,
    format: InputFormat,
    limit: Option<usize>,
) -> Result<Vec<CorpusItem>> {
    let resolved = match format {
        InputFormat::Auto => detect_format(path, raw),
        other => other,
    };
    let mut items = match resolved {
        InputFormat::Text => parse_plain_text(raw),
        InputFormat::Jsonl => parse_jsonl(raw)?,
        InputFormat::TsvText => parse_tsv_text(raw)?,
        InputFormat::TsvGec => parse_tsv_gec(raw)?,
        InputFormat::M2 => parse_m2(raw)?,
        InputFormat::Auto => unreachable!(),
    };
    if let Some(max) = limit {
        items.truncate(max);
    }
    Ok(items)
}

fn detect_format(path: &Path, raw: &str) -> InputFormat {
    match path.extension().and_then(|e| e.to_str()) {
        Some("jsonl" | "ndjson") => return InputFormat::Jsonl,
        Some("m2") => return InputFormat::M2,
        Some("tsv") => {
            if let Some(first) = raw.lines().find(|l| !l.trim().is_empty())
                && let Some((col1, _)) = first.split_once('\t')
                && col1.trim().bytes().all(|b| b.is_ascii_digit())
            {
                return InputFormat::TsvText;
            }
            return InputFormat::TsvGec;
        }
        _ => {}
    }
    if let Some(first) = raw.lines().find(|l| !l.trim().is_empty()) {
        let t = first.trim_start();
        if t.starts_with('{') {
            return InputFormat::Jsonl;
        }
        if t.starts_with("S ") {
            return InputFormat::M2;
        }
    }
    InputFormat::Text
}

fn parse_plain_text(raw: &str) -> Vec<CorpusItem> {
    raw.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .enumerate()
        .map(|(i, l)| CorpusItem {
            id: i.to_string(),
            text: l.to_owned(),
            tgt: None,
            gold_edits: None,
        })
        .collect()
}

fn parse_jsonl(raw: &str) -> Result<Vec<CorpusItem>> {
    let mut items = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(line)
            .with_context(|| format!("parsing JSONL line {}", idx + 1))?;
        let obj = v
            .as_object()
            .with_context(|| format!("JSONL line {} is not an object", idx + 1))?;
        let id = match obj.get("id") {
            Some(serde_json::Value::String(s)) => s.clone(),
            Some(other) => other.to_string(),
            None => idx.to_string(),
        };
        let (text, tgt) = if let Some(t) = obj.get("text").and_then(|x| x.as_str()) {
            (
                t.to_owned(),
                obj.get("tgt").and_then(|x| x.as_str()).map(str::to_owned),
            )
        } else if let Some(s) = obj.get("src").and_then(|x| x.as_str()) {
            (
                s.to_owned(),
                obj.get("tgt").and_then(|x| x.as_str()).map(str::to_owned),
            )
        } else {
            bail!("JSONL line {} lacks `text` or `src`", idx + 1);
        };
        items.push(CorpusItem {
            id,
            text,
            tgt,
            gold_edits: None,
        });
    }
    Ok(items)
}

fn parse_tsv_text(raw: &str) -> Result<Vec<CorpusItem>> {
    let mut items = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let line = line.trim_end_matches('\r');
        if line.trim().is_empty() {
            continue;
        }
        let (id, text) = line
            .split_once('\t')
            .with_context(|| format!("TSV line {} has no tab separator", idx + 1))?;
        items.push(CorpusItem {
            id: id.trim().to_owned(),
            text: text.to_owned(),
            tgt: None,
            gold_edits: None,
        });
    }
    Ok(items)
}

fn parse_tsv_gec(raw: &str) -> Result<Vec<CorpusItem>> {
    let mut items = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let line = line.trim_end_matches('\r');
        if line.trim().is_empty() {
            continue;
        }
        let (src, tgt) = line
            .split_once('\t')
            .with_context(|| format!("parallel TSV line {} has no tab separator", idx + 1))?;
        items.push(CorpusItem {
            id: idx.to_string(),
            text: src.to_owned(),
            tgt: Some(tgt.to_owned()),
            gold_edits: None,
        });
    }
    Ok(items)
}

fn parse_m2(raw: &str) -> Result<Vec<CorpusItem>> {
    let mut items = Vec::new();
    let mut cur_src: Option<String> = None;
    let mut cur_edits: Vec<TokenEdit> = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let line = line.trim_end_matches('\r').trim();
        if line.is_empty() {
            if let Some(src) = cur_src.take() {
                items.push(CorpusItem {
                    id: items.len().to_string(),
                    text: src,
                    tgt: None,
                    gold_edits: Some(std::mem::take(&mut cur_edits)),
                });
            }
            continue;
        }
        if let Some(sent) = line.strip_prefix("S ") {
            if let Some(src) = cur_src.take() {
                items.push(CorpusItem {
                    id: items.len().to_string(),
                    text: src,
                    tgt: None,
                    gold_edits: Some(std::mem::take(&mut cur_edits)),
                });
            }
            cur_src = Some(sent.to_owned());
        } else if let Some(ann) = line.strip_prefix("A ") {
            let parts: Vec<&str> = ann.split("|||").collect();
            if parts.len() < 3 {
                bail!("malformed M2 annotation line {}: {line}", idx + 1);
            }
            // Annotator index (default 0): use annotator 0 (`parts.get(5)`) when multiple exist.
            if parts.get(5).is_some_and(|a| a.trim() != "0") {
                continue;
            }
            if parts[1].eq_ignore_ascii_case("noop") || parts[1] == "-NONE-" {
                continue;
            }
            let (s_str, e_str) = parts[0]
                .split_once(' ')
                .with_context(|| format!("malformed M2 span on line {}", idx + 1))?;
            let start: usize = s_str.parse()?;
            let end: usize = e_str.parse()?;
            cur_edits.push(TokenEdit {
                start,
                end,
                repl: parts[2].to_owned(),
            });
        }
    }
    if let Some(src) = cur_src {
        items.push(CorpusItem {
            id: items.len().to_string(),
            text: src,
            tgt: None,
            gold_edits: Some(cur_edits),
        });
    }
    Ok(items)
}

/// Convert Java UTF-16 code-unit offset to a UTF-8 byte offset inside `text`.
#[must_use]
pub(crate) fn utf16_to_byte_offset(text: &str, utf16_offset: usize) -> usize {
    let mut acc = 0usize;
    for (byte_idx, ch) in text.char_indices() {
        if acc >= utf16_offset {
            return byte_idx;
        }
        acc += ch.len_utf16();
    }
    text.len()
}

fn classify_lt(rule: &str, java: bool) -> LtKind {
    if matches!(
        rule,
        "GERMAN_SPELLER_RULE" | "AUSTRIAN_GERMAN_SPELLER_RULE" | "SWISS_GERMAN_SPELLER_RULE"
    ) || rule.starts_with("MORFOLOGIK_RULE_")
        || rule.starts_with("HUNSPELL_")
    {
        LtKind::Spelling
    } else if java {
        LtKind::JavaOther
    } else {
        LtKind::Xml
    }
}

fn is_ported_java_rule(code: &str) -> bool {
    matches!(
        code,
        "UPPERCASE_SENTENCE_START"
            | "ENGLISH_WORD_REPEAT_RULE"
            | "GERMAN_WORD_REPEAT_RULE"
            | "SPANISH_WORD_REPEAT_RULE"
            | "ENGLISH_WORD_REPEAT_BEGINNING_RULE"
            | "GERMAN_WORD_REPEAT_BEGINNING_RULE"
            | "SPANISH_WORD_REPEAT_BEGINNING_RULE"
            | "COMMA_PARENTHESIS_WHITESPACE"
            | "DOUBLE_PUNCTUATION"
            | "DE_DOUBLE_PUNCTUATION"
            | "EN_UNPAIRED_BRACKETS"
            | "EN_UNPAIRED_QUOTES"
            | "UNPAIRED_BRACKETS"
            | "DE_UNPAIRED_QUOTES"
            | "ES_UNPAIRED_BRACKETS"
            | "DE_SIMPLE_REPLACE"
            | "EN_SIMPLE_REPLACE"
            | "ES_SIMPLE_REPLACE_SIMPLE"
            | "EN_A_VS_AN"
            | "ES_QUESTION_MARK"
            | "DE_AGREEMENT"
            | "DE_VERBAGREEMENT"
            | "DE_CASE"
            | "COMMA_IN_FRONT_RELATIVE_CLAUSE"
    )
}

fn classify_rlt(d: &Diagnostic) -> RltKind {
    match d.source {
        Source::Spelling => RltKind::Spelling,
        Source::Grammar => {
            if d.code.starts_with("DE_COMPOUNDS")
                || d.code.starts_with("EN_COMPOUNDS")
                || d.code.starts_with("ES_COMPOUNDS")
            {
                RltKind::Compound
            } else if is_ported_java_rule(&d.code) {
                RltKind::Java
            } else {
                RltKind::XmlGrammar
            }
        }
        Source::Statistical => RltKind::Statistical,
        Source::Neural => RltKind::Neural,
    }
}

fn spans_overlap(a: (usize, usize), b: (usize, usize)) -> bool {
    if a.0 == a.1 && b.0 == b.1 {
        a.0 == b.0
    } else if a.0 == a.1 {
        a.0 >= b.0 && a.0 <= b.1
    } else if b.0 == b.1 {
        b.0 >= a.0 && b.0 <= a.1
    } else {
        a.0 < b.1 && b.0 < a.1
    }
}

/// Greedy 1-to-1 matching prioritizing exact spans first, then overlapping ones (when `!exact_only`).
fn match_pairs<F>(
    rlt_spans: &[(usize, usize)],
    lt_spans: &[(usize, usize)],
    extra_ok: F,
    exact_only: bool,
) -> Vec<(usize, usize)>
where
    F: Fn(usize, usize) -> bool,
{
    let mut rlt_used = vec![false; rlt_spans.len()];
    let mut lt_used = vec![false; lt_spans.len()];
    let mut pairs = Vec::new();
    for (ri, &rs) in rlt_spans.iter().enumerate() {
        for (li, &ls) in lt_spans.iter().enumerate() {
            if !lt_used[li] && rs == ls && extra_ok(ri, li) {
                rlt_used[ri] = true;
                lt_used[li] = true;
                pairs.push((ri, li));
                break;
            }
        }
    }
    if exact_only {
        return pairs;
    }
    for (ri, &rs) in rlt_spans.iter().enumerate() {
        if rlt_used[ri] {
            continue;
        }
        for (li, &ls) in lt_spans.iter().enumerate() {
            if !lt_used[li] && spans_overlap(rs, ls) && extra_ok(ri, li) {
                rlt_used[ri] = true;
                lt_used[li] = true;
                pairs.push((ri, li));
                break;
            }
        }
    }
    pairs
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn compute_report(
    cfg: &LangConfig,
    version: &str,
    opts: &Options,
    items: &[CorpusItem],
    rlt_outputs: &[Vec<Diagnostic>],
    override_hyps: Option<&[String]>,
    lt_rows: Option<&[LtProbeRow]>,
    spell_loaded: bool,
    confusion_loaded: bool,
    l4_loaded: bool,
    l4_mode: Option<String>,
    latency: LatencyStats,
) -> EvalReport {
    let words: usize = items
        .iter()
        .map(|i| i.text.split_whitespace().count())
        .sum();
    let chars: usize = items.iter().map(|i| i.text.chars().count()).sum();

    let mut rlt_counts = RltCounts {
        spelling: 0,
        xml: 0,
        java: 0,
        compound: 0,
        statistical: 0,
        neural: 0,
        total: 0,
    };
    for diags in rlt_outputs {
        for d in diags {
            rlt_counts.total += 1;
            match classify_rlt(d) {
                RltKind::Spelling => rlt_counts.spelling += 1,
                RltKind::XmlGrammar => rlt_counts.xml += 1,
                RltKind::Java => rlt_counts.java += 1,
                RltKind::Compound => rlt_counts.compound += 1,
                RltKind::Statistical => rlt_counts.statistical += 1,
                RltKind::Neural => rlt_counts.neural += 1,
            }
        }
    }

    let mut lt_counts = lt_rows.map(|_| LtCounts {
        spelling: 0,
        xml: 0,
        java_other: 0,
        total: 0,
    });
    let mut l1_tally = (0usize, 0usize, 0usize);
    let mut l1_sugs = SugTally::default();
    let mut l2_exact_tally = (0usize, 0usize, 0usize);
    let mut l2_over_tally = (0usize, 0usize, 0usize);
    let mut l2_java_exact_tally = (0usize, 0usize, 0usize);
    let mut l2_java_over_tally = (0usize, 0usize, 0usize);
    let mut l2_java_sugs = SugTally::default();
    let mut all_tally = (0usize, 0usize, 0usize);
    let mut all_sugs = SugTally::default();
    let mut missed_lt: HashMap<(String, bool), usize> = HashMap::new();
    let mut rlt_only_map: HashMap<(String, &'static str), usize> = HashMap::new();

    if let (Some(rows), Some(lt_c)) = (lt_rows, lt_counts.as_mut()) {
        for ((item, rlt_diags), lt_row) in items.iter().zip(rlt_outputs).zip(rows) {
            let lt_items: Vec<LtSpanMatch<'_>> = lt_row
                .matches
                .iter()
                .map(|m| {
                    let s = utf16_to_byte_offset(&item.text, m.from);
                    let e = utf16_to_byte_offset(&item.text, m.to).max(s);
                    LtSpanMatch {
                        m,
                        kind: classify_lt(&m.rule, m.java),
                        start: s,
                        end: e,
                    }
                })
                .collect();
            for lm in &lt_items {
                lt_c.total += 1;
                match lm.kind {
                    LtKind::Spelling => lt_c.spelling += 1,
                    LtKind::Xml => lt_c.xml += 1,
                    LtKind::JavaOther => lt_c.java_other += 1,
                }
            }

            // L1 spelling exact-span
            let r_sp: Vec<&Diagnostic> = rlt_diags
                .iter()
                .filter(|d| classify_rlt(d) == RltKind::Spelling)
                .collect();
            let l_sp: Vec<&LtSpanMatch<'_>> = lt_items
                .iter()
                .filter(|m| m.kind == LtKind::Spelling)
                .collect();
            let r_sp_spans: Vec<(usize, usize)> =
                r_sp.iter().map(|d| (d.span.start, d.span.end)).collect();
            let l_sp_spans: Vec<(usize, usize)> = l_sp.iter().map(|m| (m.start, m.end)).collect();
            let sp_pairs = match_pairs(&r_sp_spans, &l_sp_spans, |_, _| true, true);
            l1_tally.0 += sp_pairs.len();
            l1_tally.1 += r_sp.len() - sp_pairs.len();
            l1_tally.2 += l_sp.len() - sp_pairs.len();
            for (ri, li) in sp_pairs {
                l1_sugs.record(r_sp[ri], l_sp[li].m);
            }

            // L2 XML exact (span + rule) and overlap (span only)
            let r_xml: Vec<&Diagnostic> = rlt_diags
                .iter()
                .filter(|d| classify_rlt(d) == RltKind::XmlGrammar)
                .collect();
            let l_xml: Vec<&LtSpanMatch<'_>> =
                lt_items.iter().filter(|m| m.kind == LtKind::Xml).collect();
            let r_xml_spans: Vec<(usize, usize)> =
                r_xml.iter().map(|d| (d.span.start, d.span.end)).collect();
            let l_xml_spans: Vec<(usize, usize)> = l_xml.iter().map(|m| (m.start, m.end)).collect();
            let xml_ex = match_pairs(
                &r_xml_spans,
                &l_xml_spans,
                |ri, li| r_xml[ri].code == l_xml[li].m.rule,
                true,
            );
            l2_exact_tally.0 += xml_ex.len();
            l2_exact_tally.1 += r_xml.len() - xml_ex.len();
            l2_exact_tally.2 += l_xml.len() - xml_ex.len();

            let xml_ov = match_pairs(&r_xml_spans, &l_xml_spans, |_, _| true, false);
            l2_over_tally.0 += xml_ov.len();
            l2_over_tally.1 += r_xml.len() - xml_ov.len();
            l2_over_tally.2 += l_xml.len() - xml_ov.len();

            // L2 Java exact (span + rule) and overlap (span only) vs LT java_other
            let r_java: Vec<&Diagnostic> = rlt_diags
                .iter()
                .filter(|d| matches!(classify_rlt(d), RltKind::Java | RltKind::Compound))
                .collect();
            let l_java: Vec<&LtSpanMatch<'_>> = lt_items
                .iter()
                .filter(|m| m.kind == LtKind::JavaOther)
                .collect();
            let r_java_spans: Vec<(usize, usize)> =
                r_java.iter().map(|d| (d.span.start, d.span.end)).collect();
            let l_java_spans: Vec<(usize, usize)> =
                l_java.iter().map(|m| (m.start, m.end)).collect();
            let java_ex = match_pairs(
                &r_java_spans,
                &l_java_spans,
                |ri, li| r_java[ri].code == l_java[li].m.rule,
                true,
            );
            l2_java_exact_tally.0 += java_ex.len();
            l2_java_exact_tally.1 += r_java.len() - java_ex.len();
            l2_java_exact_tally.2 += l_java.len() - java_ex.len();

            let java_ov = match_pairs(&r_java_spans, &l_java_spans, |_, _| true, false);
            l2_java_over_tally.0 += java_ov.len();
            l2_java_over_tally.1 += r_java.len() - java_ov.len();
            l2_java_over_tally.2 += l_java.len() - java_ov.len();
            for (ri, li) in java_ov {
                l2_java_sugs.record(r_java[ri], l_java[li].m);
            }

            // All layers span overlap
            let r_all_spans: Vec<(usize, usize)> = rlt_diags
                .iter()
                .map(|d| (d.span.start, d.span.end))
                .collect();
            let l_all_spans: Vec<(usize, usize)> =
                lt_items.iter().map(|m| (m.start, m.end)).collect();
            let all_pairs = match_pairs(&r_all_spans, &l_all_spans, |_, _| true, false);
            all_tally.0 += all_pairs.len();
            all_tally.1 += rlt_diags.len() - all_pairs.len();
            all_tally.2 += lt_items.len() - all_pairs.len();

            let mut lt_matched = vec![false; lt_items.len()];
            let mut rlt_matched = vec![false; rlt_diags.len()];
            for (ri, li) in all_pairs {
                rlt_matched[ri] = true;
                lt_matched[li] = true;
                all_sugs.record(&rlt_diags[ri], lt_items[li].m);
            }
            for (li, lm) in lt_items.iter().enumerate() {
                if !lt_matched[li] {
                    *missed_lt.entry((lm.m.rule.clone(), lm.m.java)).or_insert(0) += 1;
                }
            }
            for (ri, d) in rlt_diags.iter().enumerate() {
                if !rlt_matched[ri] {
                    *rlt_only_map
                        .entry((d.code.clone(), classify_rlt(d).as_str()))
                        .or_insert(0) += 1;
                }
            }
        }
    }

    let mut top_missed_lt_rules: Vec<RuleMiss> = missed_lt
        .into_iter()
        .map(|((rule, java), count)| RuleMiss { rule, java, count })
        .collect();
    top_missed_lt_rules.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.rule.cmp(&b.rule)));
    top_missed_lt_rules.truncate(TOP_DIFF_RULES);

    let mut top_rlt_only_rules: Vec<RltOnlyRule> = rlt_only_map
        .into_iter()
        .map(|((code, layer), count)| RltOnlyRule {
            code,
            layer: layer.to_owned(),
            count,
        })
        .collect();
    top_rlt_only_rules.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.code.cmp(&b.code)));
    top_rlt_only_rules.truncate(TOP_DIFF_RULES);

    let has_gec = items
        .iter()
        .any(|i| i.tgt.is_some() || i.gold_edits.is_some());
    let gec_ours = has_gec.then(|| match override_hyps {
        Some(hyps) => score_gec_items(items, hyps),
        None => score_gec_rlt(items, rlt_outputs),
    });
    let gec_ref = if has_gec {
        lt_rows.map(|rows| score_gec_lt(items, rows))
    } else {
        None
    };

    EvalReport {
        lang: cfg.code.to_owned(),
        lt_version: version.to_owned(),
        input: opts.input.display().to_string(),
        sentences: items.len(),
        words,
        chars,
        spell_artifact_loaded: spell_loaded,
        confusion_loaded,
        l4_loaded,
        l4_mode,
        latency,
        rlt: rlt_counts,
        lt: lt_counts,
        l1_spelling_exact: lt_rows.map(|_| parity_from_tally(l1_tally)),
        l1_spelling_suggestions: lt_rows.map(|_| l1_sugs.finish()),
        l2_xml_exact: lt_rows.map(|_| parity_from_tally(l2_exact_tally)),
        l2_xml_overlap: lt_rows.map(|_| parity_from_tally(l2_over_tally)),
        l2_java_exact: lt_rows.map(|_| parity_from_tally(l2_java_exact_tally)),
        l2_java_overlap: lt_rows.map(|_| parity_from_tally(l2_java_over_tally)),
        l2_java_suggestions: lt_rows.map(|_| l2_java_sugs.finish()),
        all_span_overlap: lt_rows.map(|_| parity_from_tally(all_tally)),
        all_suggestions: lt_rows.map(|_| all_sugs.finish()),
        top_missed_lt_rules,
        top_rlt_only_rules,
        gec_rlt: gec_ours,
        gec_lt: gec_ref,
    }
}

#[derive(Default)]
struct SugTally {
    agreed_with_lt_repl: usize,
    rlt_has_any_suggestion: usize,
    top1_equals_lt_top1: usize,
    top1_in_lt_repl: usize,
    any_in_lt_repl: usize,
}

impl SugTally {
    fn record(&mut self, d: &Diagnostic, lt: &LtProbeMatch) {
        if lt.repl.is_empty() {
            return;
        }
        self.agreed_with_lt_repl += 1;
        if let Some(first) = d.suggestions.first() {
            self.rlt_has_any_suggestion += 1;
            if lt.repl.first().is_some_and(|r| r == &first.replacement) {
                self.top1_equals_lt_top1 += 1;
            }
            if lt.repl.iter().any(|r| r == &first.replacement) {
                self.top1_in_lt_repl += 1;
            }
        }
        if d.suggestions
            .iter()
            .any(|s| lt.repl.iter().any(|r| r == &s.replacement))
        {
            self.any_in_lt_repl += 1;
        }
    }

    fn finish(self) -> SuggestionParity {
        SuggestionParity {
            agreed_with_lt_repl: self.agreed_with_lt_repl,
            rlt_has_any_suggestion: self.rlt_has_any_suggestion,
            top1_equals_lt_top1: self.top1_equals_lt_top1,
            top1_in_lt_repl: self.top1_in_lt_repl,
            any_in_lt_repl: self.any_in_lt_repl,
            top1_exact_pct: pct(self.top1_equals_lt_top1, self.agreed_with_lt_repl),
            top1_in_lt_pct: pct(self.top1_in_lt_repl, self.agreed_with_lt_repl),
            any_in_lt_pct: pct(self.any_in_lt_repl, self.agreed_with_lt_repl),
        }
    }
}

#[allow(clippy::cast_precision_loss, reason = "counts fit cleanly in f64")]
fn pct(n: usize, d: usize) -> f64 {
    if d == 0 {
        0.0
    } else {
        n as f64 * 100.0 / d as f64
    }
}

#[allow(clippy::cast_precision_loss, reason = "counts fit cleanly in f64")]
fn parity_from_tally((tp, rlt_only, lt_only): (usize, usize, usize)) -> SpanParity {
    let p = if tp + rlt_only == 0 {
        0.0
    } else {
        tp as f64 * 100.0 / (tp + rlt_only) as f64
    };
    let r = if tp + lt_only == 0 {
        0.0
    } else {
        tp as f64 * 100.0 / (tp + lt_only) as f64
    };
    let f1 = if p + r == 0.0 {
        0.0
    } else {
        2.0 * p * r / (p + r)
    };
    SpanParity {
        tp,
        rlt_only,
        lt_only,
        precision_pct: p,
        recall_pct: r,
        f1_pct: f1,
    }
}

struct AppliedEdit {
    src_start: usize,
    src_end: usize,
    mid_start: usize,
    mid_end: usize,
}

/// Apply greedy non-overlapping top-1 edits `[start..end -> repl]` in document order, returning
/// the rewritten string and the applied edit offset map.
fn apply_top1_edits_with_map(
    text: &str,
    mut edits: Vec<(usize, usize, String)>,
) -> (String, Vec<AppliedEdit>) {
    edits.sort_by_key(|e| (e.0, e.1));
    let mut out = String::with_capacity(text.len());
    let mut applied = Vec::new();
    let mut at = 0usize;
    for (s, e, repl) in edits {
        if s >= at && rlt_core::is_valid_span(text, s, e) {
            out.push_str(&text[at..s]);
            let mid_start = out.len();
            out.push_str(&repl);
            let mid_end = out.len();
            applied.push(AppliedEdit {
                src_start: s,
                src_end: e,
                mid_start,
                mid_end,
            });
            at = e;
        }
    }
    out.push_str(&text[at..]);
    (out, applied)
}

fn remap_pos_to_src(pos: usize, applied: &[AppliedEdit], is_end: bool) -> usize {
    let mut shift: isize = 0;
    for ed in applied {
        if pos < ed.mid_start {
            break;
        }
        if pos < ed.mid_end {
            return if is_end { ed.src_end } else { ed.src_start };
        }
        let src_len = isize::try_from(ed.src_end - ed.src_start).unwrap_or(0);
        let mid_len = isize::try_from(ed.mid_end - ed.mid_start).unwrap_or(0);
        shift += src_len - mid_len;
    }
    let mapped = isize::try_from(pos).unwrap_or(0) + shift;
    usize::try_from(mapped.max(0)).unwrap_or(0)
}

fn remap_span_to_src(start: usize, end: usize, applied: &[AppliedEdit]) -> (usize, usize) {
    let s = remap_pos_to_src(start, applied, false);
    let e = remap_pos_to_src(end, applied, true);
    (s, e.max(s))
}

fn apply_top1_edits(text: &str, edits: Vec<(usize, usize, String)>) -> String {
    apply_top1_edits_with_map(text, edits).0
}

/// Extract minimal token-level edit spans from `src` to `tgt` via DP LCS.
pub(crate) fn extract_token_edits(src: &str, tgt: &str) -> Vec<TokenEdit> {
    let s_toks: Vec<&str> = src.split_whitespace().collect();
    let t_toks: Vec<&str> = tgt.split_whitespace().collect();
    let n = s_toks.len();
    let m = t_toks.len();
    let mut dp = vec![vec![0usize; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            dp[i][j] = if s_toks[i] == t_toks[j] {
                dp[i + 1][j + 1] + 1
            } else {
                dp[i + 1][j].max(dp[i][j + 1])
            };
        }
    }
    let mut ops = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < n || j < m {
        if i < n && j < m && s_toks[i] == t_toks[j] {
            i += 1;
            j += 1;
        } else {
            let si = i;
            let sj = j;
            while i < n || j < m {
                if i < n && j < m && s_toks[i] == t_toks[j] {
                    break;
                }
                if i < n && (j == m || dp[i + 1][j] >= dp[i][j + 1]) {
                    i += 1;
                } else {
                    j += 1;
                }
            }
            ops.push(TokenEdit {
                start: si,
                end: i,
                repl: t_toks[sj..j].join(" "),
            });
        }
    }
    ops
}

fn score_gec_items(items: &[CorpusItem], hypotheses: &[String]) -> GecScores {
    let (mut tp, mut fp, mut fn_count) = (0usize, 0usize, 0usize);
    for (item, hyp) in items.iter().zip(hypotheses) {
        let gold = if let Some(edits) = &item.gold_edits {
            edits.clone()
        } else if let Some(tgt) = &item.tgt {
            extract_token_edits(&item.text, tgt)
        } else {
            continue;
        };
        let pred = extract_token_edits(&item.text, hyp);
        let mut matched_gold = vec![false; gold.len()];
        for pe in &pred {
            if let Some((gi, _)) = gold
                .iter()
                .enumerate()
                .find(|(gi, ge)| !matched_gold[*gi] && *ge == pe)
            {
                matched_gold[gi] = true;
                tp += 1;
            } else {
                fp += 1;
            }
        }
        fn_count += matched_gold.iter().filter(|m| !**m).count();
    }
    compute_gec_scores(tp, fp, fn_count)
}

#[allow(clippy::cast_precision_loss, reason = "counts fit cleanly in f64")]
fn compute_gec_scores(tp: usize, fp: usize, fn_count: usize) -> GecScores {
    let p = if tp + fp == 0 {
        0.0
    } else {
        tp as f64 * 100.0 / (tp + fp) as f64
    };
    let r = if tp + fn_count == 0 {
        0.0
    } else {
        tp as f64 * 100.0 / (tp + fn_count) as f64
    };
    let denom = 0.25 * p + r;
    let f05 = if denom == 0.0 {
        0.0
    } else {
        1.25 * p * r / denom
    };
    GecScores {
        tp,
        fp,
        fn_count,
        precision_pct: p,
        recall_pct: r,
        f05_pct: f05,
    }
}

fn score_gec_rlt(items: &[CorpusItem], outputs: &[Vec<Diagnostic>]) -> GecScores {
    let hyps: Vec<String> = items
        .iter()
        .zip(outputs)
        .map(|(item, diags)| {
            let edits = diags
                .iter()
                .filter_map(|d| {
                    d.suggestions
                        .first()
                        .map(|s| (d.span.start, d.span.end, s.replacement.clone()))
                })
                .collect();
            apply_top1_edits(&item.text, edits)
        })
        .collect();
    score_gec_items(items, &hyps)
}

fn score_gec_lt(items: &[CorpusItem], rows: &[LtProbeRow]) -> GecScores {
    let hyps: Vec<String> = items
        .iter()
        .zip(rows)
        .map(|(item, row)| {
            let edits = row
                .matches
                .iter()
                .filter_map(|m| {
                    m.repl.first().map(|r| {
                        let s = utf16_to_byte_offset(&item.text, m.from);
                        let e = utf16_to_byte_offset(&item.text, m.to).max(s);
                        (s, e, r.clone())
                    })
                })
                .collect();
            apply_top1_edits(&item.text, edits)
        })
        .collect();
    score_gec_items(items, &hyps)
}

fn write_diff_jsonl(
    path: &Path,
    items: &[CorpusItem],
    rlt_outputs: &[Vec<Diagnostic>],
    lt_rows: Option<&[LtProbeRow]>,
) -> Result<()> {
    let mut f = BufWriter::new(std::fs::File::create(path)?);
    for (idx, (item, diags)) in items.iter().zip(rlt_outputs).enumerate() {
        let rlt_json: Vec<serde_json::Value> = diags
            .iter()
            .map(|d| {
                serde_json::json!({
                    "code": d.code,
                    "layer": classify_rlt(d).as_str(),
                    "start": d.span.start,
                    "end": d.span.end,
                    "span_text": rlt_core::safe_slice(&item.text, d.span.start, d.span.end),
                    "repl": d.suggestions.iter().map(|s| &s.replacement).collect::<Vec<_>>(),
                })
            })
            .collect();
        let lt_json: Vec<serde_json::Value> = lt_rows
            .map(|rows| {
                rows[idx]
                    .matches
                    .iter()
                    .map(|m| {
                        let s = utf16_to_byte_offset(&item.text, m.from);
                        let e = utf16_to_byte_offset(&item.text, m.to).max(s);
                        serde_json::json!({
                            "rule": m.rule,
                            "full_id": m.full_id,
                            "java": m.java,
                            "start": s,
                            "end": e,
                            "span_text": rlt_core::safe_slice(&item.text, s, e),
                            "repl": m.repl,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        let row = serde_json::json!({
            "id": item.id,
            "text": item.text,
            "rlt": rlt_json,
            "lt": lt_json,
        });
        serde_json::to_writer(&mut f, &row)?;
        f.write_all(b"\n")?;
    }
    f.flush()?;
    Ok(())
}

#[allow(clippy::too_many_lines, reason = "single sequential report formatter")]
fn format_summary(r: &EvalReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "== {}: real-world eval vs LanguageTool {} ({} sentences, {} words) ==",
        r.lang, r.lt_version, r.sentences, r.words
    );
    let _ = writeln!(
        out,
        "runtime config: spell.rkyv={}, confusion.rkyv={}, l4={}",
        r.spell_artifact_loaded,
        r.confusion_loaded,
        r.l4_mode.as_deref().unwrap_or("off")
    );
    let _ = writeln!(
        out,
        "RLT latency: mean {:.3} ms/sent, p50 {:.3} ms, p95 {:.3} ms ({:.1} sent/s, {:.0} words/s)",
        r.latency.mean_ms,
        r.latency.p50_ms,
        r.latency.p95_ms,
        r.latency.sentences_per_sec,
        r.latency.words_per_sec
    );
    let _ = writeln!(
        out,
        "RLT matches: {} total (L1 spell {}, L2 XML {}, L2 Java {}, L2 compound {}, L3 stat {}, L4 {})",
        r.rlt.total,
        r.rlt.spelling,
        r.rlt.xml,
        r.rlt.java,
        r.rlt.compound,
        r.rlt.statistical,
        r.rlt.neural
    );
    if let Some(lt) = &r.lt {
        let _ = writeln!(
            out,
            "LT  matches: {} total (spell {}, XML {}, Java other {})",
            lt.total, lt.spelling, lt.xml, lt.java_other
        );
    }
    if let Some(p) = &r.l1_spelling_exact {
        let _ = writeln!(
            out,
            "L1 spelling exact-span:   TP {:4} | RLT-only {:4} | LT-only {:4} | P {:5.1}% R {:5.1}% F1 {:5.1}%",
            p.tp, p.rlt_only, p.lt_only, p.precision_pct, p.recall_pct, p.f1_pct
        );
    }
    if let Some(s) = &r.l1_spelling_suggestions {
        let _ = writeln!(
            out,
            "L1 spell suggestions ({}): top1-exact {:5.1}%, top1-in-LT {:5.1}%, any-in-LT {:5.1}%",
            s.agreed_with_lt_repl, s.top1_exact_pct, s.top1_in_lt_pct, s.any_in_lt_pct
        );
    }
    if let Some(p) = &r.l2_xml_exact {
        let _ = writeln!(
            out,
            "L2 XML exact (span+id):   TP {:4} | RLT-only {:4} | LT-only {:4} | P {:5.1}% R {:5.1}% F1 {:5.1}%",
            p.tp, p.rlt_only, p.lt_only, p.precision_pct, p.recall_pct, p.f1_pct
        );
    }
    if let Some(p) = &r.l2_xml_overlap {
        let _ = writeln!(
            out,
            "L2 XML overlap (span):    TP {:4} | RLT-only {:4} | LT-only {:4} | P {:5.1}% R {:5.1}% F1 {:5.1}%",
            p.tp, p.rlt_only, p.lt_only, p.precision_pct, p.recall_pct, p.f1_pct
        );
    }
    if let Some(p) = &r.l2_java_exact {
        let _ = writeln!(
            out,
            "L2 Java exact (span+id):  TP {:4} | RLT-only {:4} | LT-only {:4} | P {:5.1}% R {:5.1}% F1 {:5.1}%",
            p.tp, p.rlt_only, p.lt_only, p.precision_pct, p.recall_pct, p.f1_pct
        );
    }
    if let Some(p) = &r.l2_java_overlap {
        let _ = writeln!(
            out,
            "L2 Java overlap (span):   TP {:4} | RLT-only {:4} | LT-only {:4} | P {:5.1}% R {:5.1}% F1 {:5.1}%",
            p.tp, p.rlt_only, p.lt_only, p.precision_pct, p.recall_pct, p.f1_pct
        );
    }
    if let Some(s) = &r.l2_java_suggestions {
        let _ = writeln!(
            out,
            "L2 Java suggestions ({}): top1-exact {:5.1}%, top1-in-LT {:5.1}%, any-in-LT {:5.1}%",
            s.agreed_with_lt_repl, s.top1_exact_pct, s.top1_in_lt_pct, s.any_in_lt_pct
        );
    }
    if let Some(p) = &r.all_span_overlap {
        let _ = writeln!(
            out,
            "All layers overlap:       TP {:4} | RLT-only {:4} | LT-only {:4} | P {:5.1}% R {:5.1}% F1 {:5.1}%",
            p.tp, p.rlt_only, p.lt_only, p.precision_pct, p.recall_pct, p.f1_pct
        );
    }
    if let Some(s) = &r.all_suggestions {
        let _ = writeln!(
            out,
            "All agreed suggestions ({}): top1-exact {:5.1}%, top1-in-LT {:5.1}%, any-in-LT {:5.1}%",
            s.agreed_with_lt_repl, s.top1_exact_pct, s.top1_in_lt_pct, s.any_in_lt_pct
        );
    }
    if let Some(g) = &r.gec_rlt {
        let _ = writeln!(
            out,
            "GEC RLT top-1: TP {:4} FP {:4} FN {:4} | P {:5.1}% R {:5.1}% F0.5 {:5.1}%",
            g.tp, g.fp, g.fn_count, g.precision_pct, g.recall_pct, g.f05_pct
        );
    }
    if let Some(g) = &r.gec_lt {
        let _ = writeln!(
            out,
            "GEC LT  top-1: TP {:4} FP {:4} FN {:4} | P {:5.1}% R {:5.1}% F0.5 {:5.1}%",
            g.tp, g.fp, g.fn_count, g.precision_pct, g.recall_pct, g.f05_pct
        );
    }
    if !r.top_missed_lt_rules.is_empty() {
        let _ = writeln!(out, "\nTop LT rules missed by RLT:");
        for m in &r.top_missed_lt_rules {
            let kind = if m.java { "java" } else { "xml" };
            let _ = writeln!(out, "  {:5}  [{}] {}", m.count, kind, m.rule);
        }
    }
    if !r.top_rlt_only_rules.is_empty() {
        let _ = writeln!(out, "\nTop RLT-only alerts:");
        for a in &r.top_rlt_only_rules {
            let _ = writeln!(out, "  {:5}  [{}] {}", a.count, a.layer, a.code);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_utf16_offsets_across_multibyte_and_astral_chars() {
        let s = "Über 🚀 café";
        // 'Ü'(2 bytes,1 utf16), 'b'(1,1), 'e'(1,1), 'r'(1,1), ' '(1,1), '🚀'(4,2), ' '(1,1), 'c'..
        assert_eq!(utf16_to_byte_offset(s, 0), 0);
        assert_eq!(utf16_to_byte_offset(s, 5), "Über ".len());
        assert_eq!(utf16_to_byte_offset(s, 7), "Über 🚀".len());
        assert_eq!(utf16_to_byte_offset(s, 8), "Über 🚀 ".len());
        assert_eq!(utf16_to_byte_offset(s, 999), s.len());
    }

    #[test]
    fn parses_jsonl_tsv_text_and_m2() {
        let jsonl =
            "{\"id\":1,\"text\":\"Hola mundo.\"}\n{\"src\":\"I goes.\",\"tgt\":\"I go.\"}\n";
        let j = parse_corpus(Path::new("a.jsonl"), jsonl, InputFormat::Auto, None).unwrap();
        assert_eq!(j.len(), 2);
        assert_eq!(j[0].id, "1");
        assert_eq!(j[1].tgt.as_deref(), Some("I go."));

        let leipzig = "42\tDas ist ein Satz.\n43\tNoch ein Satz.\n";
        let l = parse_corpus(Path::new("c.tsv"), leipzig, InputFormat::Auto, None).unwrap();
        assert_eq!(l[0].id, "42");
        assert_eq!(l[0].text, "Das ist ein Satz.");
        assert_eq!(l[0].tgt, None);

        let gec_tsv = "I goes home.\tI go home.\n";
        let g = parse_corpus(Path::new("g.tsv"), gec_tsv, InputFormat::Auto, None).unwrap();
        assert_eq!(g[0].text, "I goes home.");
        assert_eq!(g[0].tgt.as_deref(), Some("I go home."));

        let m2 = "S I goes to school .\nA 1 2|||SVA|||go|||REQUIRED|||-NONE-|||0\nA 1 2|||SVA|||went|||REQUIRED|||-NONE-|||1\n\nS Fine .\nA -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0\n";
        let m = parse_corpus(Path::new("dev.m2"), m2, InputFormat::Auto, None).unwrap();
        assert_eq!(m.len(), 2);
        assert_eq!(
            m[0].gold_edits.as_deref(),
            Some(
                &[TokenEdit {
                    start: 1,
                    end: 2,
                    repl: "go".to_owned(),
                }][..]
            )
        );
        assert_eq!(m[1].gold_edits.as_deref(), Some(&[][..]));
    }

    #[test]
    fn extracts_token_edits_and_scores_f05() {
        let edits = extract_token_edits("I goes to the school.", "I go to school.");
        assert_eq!(
            edits,
            vec![
                TokenEdit {
                    start: 1,
                    end: 2,
                    repl: "go".to_owned()
                },
                TokenEdit {
                    start: 3,
                    end: 4,
                    repl: String::new()
                }
            ]
        );
        let item = CorpusItem {
            id: "0".into(),
            text: "I goes to the school.".into(),
            tgt: Some("I go to school.".into()),
            gold_edits: None,
        };
        let perfect = score_gec_items(&[item], &["I go to school.".into()]);
        assert_eq!((perfect.tp, perfect.fp, perfect.fn_count), (2, 0, 0));
        assert!((perfect.f05_pct - 100.0).abs() < 1e-6);

        let partial = compute_gec_scores(2, 0, 2); // P=100%, R=50% => F0.5 = 125*50/75 = 83.333%
        assert!((partial.f05_pct - (100.0 * 1.25 * 50.0 / 75.0)).abs() < 1e-6);
    }

    #[test]
    fn classifies_lt_rules_correctly() {
        assert_eq!(classify_lt("GERMAN_SPELLER_RULE", true), LtKind::Spelling);
        assert_eq!(classify_lt("MORFOLOGIK_RULE_EN_US", true), LtKind::Spelling);
        assert_eq!(classify_lt("MORFOLOGIK_RULE_ES", true), LtKind::Spelling);
        assert_eq!(classify_lt("DE_AGREEMENT", true), LtKind::JavaOther);
        assert_eq!(classify_lt("CONFUSION_RULE", false), LtKind::Xml);
    }

    #[test]
    fn remaps_sequential_l4_spans_to_original_text() {
        let src = "Teh cat are happy.";
        let (mid, applied) = apply_top1_edits_with_map(src, vec![(0, 3, "There".into())]);
        assert_eq!(mid, "There cat are happy.");
        let are_mid = mid.find("are").expect("are in mid");
        let (s, e) = remap_span_to_src(are_mid, are_mid + 3, &applied);
        assert_eq!(&src[s..e], "are");
        // Span inside a rewritten edit clamps cleanly to the original edit span.
        let (cs, ce) = remap_span_to_src(0, 5, &applied);
        assert_eq!(&src[cs..ce], "Teh");
    }
}
