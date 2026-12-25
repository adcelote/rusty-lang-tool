//! Workspace task runner (the `cargo xtask` pattern).
//!
//! Keeps build orchestration in Rust rather than ad-hoc shell scripts:
//! - `fetch-lt` — resumable sparse checkout of just the English resources + XSD schemas at the
//!   pinned LanguageTool tag (NOT the 274 MB full tree).
//! - `gen-schema` — regenerate the committed `xsd-parser` bindings from LT's `rules.xsd`.
//! - `fetch-engine` — download nlprule's prebuilt English tokenizer/rules binaries (resumable).
//! - `build-blob` — run the offline converter to produce the runtime rkyv artifact.
//! - `build-tagger` — build the native engine's POS dictionary from AGID + LT's `remap.awk` (resumable).
//! - `build-chunker` — build the English chunker artifact from LT's OpenNLP model jars.
//! - `bench` — criterion benchmark of the native engine vs the nlprule baseline.
//! - `build-wasm` — package the WASM surface via `wasm-pack` (Node target) + run the Node smoke test.
//! - `run-oracle` — run the `<example>` differential-oracle test suite.
//! - `build-l4` — build the L4 neural model artifact via the offline `pipeline/` (uv + Python).
//! - `run-l4-oracle` — run the L4 end-to-end / oracle tests (need `resources/l4/`).
//! - `eval-l4` — ERRANT F0.5 eval of the int8 L4 model vs BEA-2019 dev → `resources/l4/metrics.json`.
//! - `adapt-sweep` — run the codegen + converter + oracle across past LT releases (adaptability gauge).
//! - `fuzz` — run a libFuzzer target via `cargo-fuzz` (thin passthrough; lists targets with no arg).

// clap's derived `Task::from_arg_matches` keeps every subcommand's fields in one unoptimised frame,
// which trips this lint; it runs once per invocation of a dev tool, so the frame size does not
// matter. The lint ignores an `allow` on the enum (the derived impl is a separate item).
#![allow(clippy::large_unopt_stack_frames)]

mod bench;
mod chunker;
mod coverage;
mod eval_real;
mod fuzz_seeds;
mod metrics;
mod priorities;
mod spell;

use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use xsd_parser::config::{
    GeneratorFlags, InterpreterFlags, OptimizerFlags, ParserFlags, Resolver, Schema,
};
use xsd_parser::{Config, generate};

/// The LanguageTool release we track. Bump this and re-run `fetch-lt` + `gen-schema` to retarget;
/// the example oracle then reports exactly which rules drifted. Overridable per-invocation via the
/// `$RLT_LT_VERSION` env var (used by `adapt-sweep` to run the harness across past releases).
const LT_VERSION: &str = "v6.8";
const LT_REPO: &str = "https://github.com/languagetool-org/languagetool.git";
/// Where `fetch-lt` clones it.
const LT_CHECKOUT: &str = "resources/lt/_repo";
const LT_DEST: &str = "resources/lt";

/// Sparse paths to pull from the LT monorepo: the core rule schemas + each supported language's
/// resources (one entry per `rlt_lang` config; add a language → add its module here).
const SPARSE_PATHS: &[&str] = &[
    "languagetool-core/src/main/resources/org/languagetool/rules",
    "languagetool-language-modules/en/src/main/resources/org/languagetool",
    "languagetool-language-modules/de/src/main/resources/org/languagetool",
    "languagetool-language-modules/ru/src/main/resources/org/languagetool",
    "languagetool-language-modules/ar/src/main/resources/org/languagetool",
    "languagetool-language-modules/fr/src/main/resources/org/languagetool",
    "languagetool-language-modules/es/src/main/resources/org/languagetool",
    "languagetool-language-modules/it/src/main/resources/org/languagetool",
];

/// LT's top-level rules schema (it `xs:include`s `pattern.xsd`); the entry point for codegen.
const RULES_XSD: &str =
    "resources/lt/_repo/languagetool-core/src/main/resources/org/languagetool/rules/rules.xsd";
/// Where the generated bindings are committed (consumed by `rlt-convert`).
const SCHEMA_OUT: &str = "crates/rlt-convert/src/lt_schema.rs";

/// nlprule release whose prebuilt English binaries the baseline engine loads (LT v5.2-derived).
const NLPRULE_VERSION: &str = "0.6.4";
/// Binaries to fetch (gzipped on the release) into `resources/`.
const ENGINE_BINARIES: &[&str] = &["en_tokenizer.bin", "en_rules.bin"];
/// Directory the engine binaries land in (gitignored; the converter artifact lives here too).
const RESOURCES_DIR: &str = "resources";

/// AGID (Automatically Generated Inflection Database) — the inflection source LanguageTool's English
/// POS dictionary is built from. The maintained mirror of Kevin Atkinson's `infl.txt`.
const AGID_INFL: &str = "resources/agid-infl.txt";
const AGID_URL: &str = "https://raw.githubusercontent.com/en-wl/wordlist/master/agid/infl.txt";
/// Kevin Atkinson's Moby/WordNet part-of-speech database — the closed-class half (determiners,
/// prepositions, pronouns, conjunctions) that AGID's inflection list (open-class V/N/A only) lacks.
/// `remap.awk` has rules for both formats; it must see `infl.txt` first (the pos rules reference the
/// JJR/NNS arrays the infl rules populate).
const AGID_POS: &str = "resources/agid-pos.txt";
const AGID_POS_URL: &str =
    "https://raw.githubusercontent.com/en-wl/wordlist/master/pos/part-of-speech.txt";
/// LT's English resource directory (the `remap.awk` build script + `added`/`removed` supplements live
/// here after `fetch-lt`).
const LT_EN_RESOURCE: &str = rlt_lang::lt_resource_path!("en");
/// Hand-authored closed-class supplement (committed; license-clean). Overrides the awk output for the
/// high-frequency function words AGID lacks and `remap.awk` mistags (the, a, is, and, to, pronouns…).
const CLOSED_CLASS: &str = "data/en-closed-class.tsv";

/// Norvig's Google-corpus n-gram subsets (small, fetchable) backing the L3 confusion model.
const NGRAM_DIR: &str = "resources/ngrams";
const NGRAM_FILES: &[(&str, &str)] = &[
    ("count_1w.txt", "https://norvig.com/ngrams/count_1w.txt"),
    ("count_2w.txt", "https://norvig.com/ngrams/count_2w.txt"),
];

#[derive(Debug, Parser)]
#[command(name = "xtask", about = "rusty-lang-tool build tasks")]
struct Cli {
    #[command(subcommand)]
    task: Task,
}

#[derive(Debug, Subcommand)]
enum Task {
    /// Sparse-checkout the pinned LT release's English resources + schemas (resumable).
    FetchLt,
    /// Regenerate the committed schema bindings from LT's rules.xsd (run after an LT bump).
    GenSchema,
    /// Download nlprule's prebuilt English tokenizer/rules binaries into resources/ (resumable).
    FetchEngine,
    /// Run the offline converter to (re)build the grammar rkyv artifact for `--lang`.
    BuildBlob {
        /// Language ISO code (e.g. `en`, `de`).
        #[arg(long, default_value = "en")]
        lang: String,
    },
    /// Write the compound lists of `--lang`'s compound rule (`DE_COMPOUNDS`, `EN_COMPOUNDS`,
    /// `ES_COMPOUNDS`) to its artifact.
    BuildCompoundRule {
        /// Language ISO code.
        #[arg(long)]
        lang: String,
    },
    /// Build the native engine's POS tagger dictionary (`resources/<lang>/tagger.rkyv`) for `--lang`
    /// from LanguageTool's morfologik `.dict` (auto-fetched from the `*-pos-dict` Maven jar), falling
    /// back to AGID + `remap.awk` (English only). Needs `fetch-lt` for the supplements.
    BuildTagger {
        /// Language ISO code (e.g. `en`, `de`).
        #[arg(long, default_value = "en")]
        lang: String,
    },
    /// Lower LanguageTool's `disambiguation.xml` for `--lang` into `resources/<lang>/disambig.rkyv`.
    BuildDisambig {
        /// Language ISO code (e.g. `en`, `de`).
        #[arg(long, default_value = "en")]
        lang: String,
    },
    /// Build the word-form synthesis artifact (`resources/<lang>/synth.rkyv`) for `--lang` from the
    /// synthesis dictionary and tag list in LanguageTool's `*-pos-dict` Maven jar (fetched when
    /// absent) plus the LT checkout's `added.txt`, `removed.txt` and `do-not-synthesize.txt`. Only
    /// for languages configured with a synthesizer; without the artifact, suggestions that need
    /// inflected forms are rendered as before.
    BuildSynth {
        /// Language ISO code (e.g. `de`).
        #[arg(long, default_value = "de")]
        lang: String,
    },
    /// Build the English chunker artifact (`resources/en/chunker.rkyv`) from the OpenNLP 1.5 model
    /// jars of LanguageTool's runtime (resolved with Gradle like `coverage`, unless `--runtime` names
    /// a directory holding them).
    BuildChunker {
        /// Language ISO code; only `en` has a chunker.
        #[arg(long, default_value = "en")]
        lang: String,
        /// Directory with `opennlp-{tokenize,postag,chunk}-models-1.5.jar`.
        #[arg(long)]
        runtime: Option<std::path::PathBuf>,
    },
    /// Build the spelling artifact (`resources/<lang>/spell.rkyv`) for `rlt-spell`: LT's speller
    /// resources for `--lang` (`en` for en-US, `de` for de-DE), copied out of the LT jars of the
    /// Maven runtime the coverage probe uses, plus the German verb forms the word lists expand.
    BuildSpell {
        /// Language ISO code: `en` or `de`.
        #[arg(long)]
        lang: String,
        /// A directory holding the LT runtime jars (default: the one `coverage` resolves).
        #[arg(long)]
        runtime: Option<std::path::PathBuf>,
    },
    /// Build all per-language artifacts for `--lang` (tagger + disambig + grammar blob, and the
    /// synthesizer where the language has one).
    BuildLang {
        /// Language ISO code (e.g. `en`, `de`).
        #[arg(long, default_value = "en")]
        lang: String,
    },
    /// Run the criterion benchmark comparing the native engine to the nlprule baseline (analyze,
    /// is_known, load time). Needs `build-tagger` + `fetch-engine` for the head-to-head.
    Bench,
    /// Time rusty-lang-tool and LanguageTool (full, and restricted to the rules we compile) on the
    /// same texts; writes raw results and the machine setup to `bench/results/<date>-<commit>/`.
    /// Needs java (21+), gradle, `fetch-lt` and the languages' built artifacts; run it idle.
    BenchLt(bench::Options),
    /// The measuring step of `bench-lt`, run by it on the measuring machine (`--remote`).
    #[command(hide = true)]
    BenchLtRun(bench::RunOptions),
    /// Rewrite `summary.json` and `summary.md` of a `bench-lt` results directory.
    #[command(hide = true)]
    BenchLtSummary {
        #[arg(long)]
        dir: std::path::PathBuf,
        #[arg(long = "lang", value_delimiter = ',', default_value = "en,de")]
        langs: Vec<String>,
    },
    /// Download Norvig's n-gram subsets for the L3 confusion model (resumable).
    FetchNgrams,
    /// Build the L3 confusion model from LT's confusion sets + the n-gram subsets.
    BuildConfusion {
        /// Language ISO code (`en` uses Norvig via `rlt convert`; others use an n-gram `--source`).
        #[arg(long, default_value = "en")]
        lang: String,
        /// Non-English n-gram source: `lt-ngrams` (LanguageTool's tuned Lucene data via the JVM
        /// extractor — best recall) or `leipzig` (pure-Rust corpus count — no JVM).
        #[arg(long, default_value = "lt-ngrams")]
        source: String,
    },
    /// Build a compact quantized bigram `spell-lm.rkyv` for contextual L1 spelling reranking.
    BuildSpellLm {
        /// Language ISO code (`en`, `de`, `es`, …).
        #[arg(long, default_value = "en")]
        lang: String,
        /// Maximum number of top unigrams to keep in the vocabulary.
        #[arg(long, default_value_t = 120_000)]
        max_unigrams: usize,
        /// Maximum number of top alphabetic bigrams to keep.
        #[arg(long, default_value_t = 1_000_000)]
        max_bigrams: usize,
        /// Optional output path (defaults to `resources/<lang>/spell-lm.rkyv`).
        #[arg(long)]
        out: Option<std::path::PathBuf>,
    },
    /// Package the WASM surface with wasm-pack (Node target).
    BuildWasm,
    /// Run the differential `<example>` oracle test suite.
    RunOracle,
    /// Build the L4 neural model artifact (`resources/l4/`) via the offline `pipeline/` (uv +
    /// Python 3.12): export the GECToR checkpoint to ONNX, int8-quantize, fetch the verb dict.
    BuildL4,
    /// Run the L4 end-to-end / oracle tests (need the `resources/l4/` artifact).
    RunL4Oracle,
    /// Evaluate the int8 L4 model with ERRANT F0.5 against the BEA-2019 dev set, writing
    /// `resources/l4/metrics.json` (the promotion gate). Needs `build-l4` first.
    EvalL4,
    /// Codegen-adaptability gauge: run fetch-lt -> gen-schema -> build-blob -> score-oracle across
    /// past LT releases and write the docs site's adaptability page. Resumable; restores the pinned version.
    AdaptSweep {
        /// First LT tag to sweep (inclusive), e.g. `v5.4`. Defaults to the earliest known.
        #[arg(long)]
        from: Option<String>,
        /// Last LT tag to sweep (inclusive), e.g. `v6.8`. Defaults to the pinned version.
        #[arg(long)]
        to: Option<String>,
        /// Re-run versions already recorded in `resources/adaptability/results.json`.
        #[arg(long)]
        force: bool,
        /// Skip sweeping; just regenerate the adaptability page from the saved results.
        #[arg(long)]
        report_only: bool,
    },
    /// Run a libFuzzer target via cargo-fuzz (`cargo install cargo-fuzz` first). With no target,
    /// lists the available targets. Args after `--` are forwarded to libFuzzer, e.g.
    /// `cargo xtask fuzz ir_match -- -max_total_time=60`.
    Fuzz {
        /// The fuzz target to run (omit to list available targets).
        target: Option<String>,
        /// Extra arguments forwarded to libFuzzer (after `--`).
        #[arg(last = true)]
        args: Vec<String>,
    },
    /// Write seed corpora for the artifact fuzz targets into `fuzz/corpus/`, cut from the built
    /// artifacts of every language (small real rule, tagger and confusion slices plus matching text).
    FuzzSeeds {
        /// Corpus directory (one subdirectory per fuzz target).
        #[arg(long, default_value = "fuzz/corpus")]
        out: std::path::PathBuf,
    },
    /// Read-only: dump everything needed to author a `LangConfig` + structural tagset for a language
    /// from the fetched LT checkout (FSA version, .info, dict tag stats, vocalized verdict, candidate
    /// tags, confusion-pair count). Works before the language has a config — pass `--code`/`--lt-module`.
    LangInspect {
        /// ISO code (labels + the `resources/<code>/` artifact dir; usually == lt-module).
        #[arg(long)]
        code: String,
        /// LT module dir under `languagetool-language-modules/` (defaults to `--code`).
        #[arg(long)]
        lt_module: Option<String>,
        /// Override the `.dict` path (default: the repo `resource/<m>/<m_name>.dict`).
        #[arg(long)]
        dict: Option<String>,
        /// Override the `.info` path.
        #[arg(long)]
        info: Option<String>,
    },
    /// Compare the currently-fetched upstream inputs against the committed `lang-manifests/<code>.json`
    /// and report per-file drift (unchanged / changed / missing) + pinned-vs-manifest LT version.
    /// Exits non-zero on drift, so it can gate CI. Detects *linguistic* upstream changes, not just
    /// version bumps (bump `LT_VERSION` → `fetch-lt` → `lang-status` to see what changed).
    LangStatus {
        /// Limit to one language (default: all configured languages).
        #[arg(long)]
        lang: Option<String>,
    },
    /// (Re)write `lang-manifests/<code>.json` from the currently-fetched upstream inputs — run once
    /// after a build validates (oracle green) to pin the content we built from.
    LangManifest {
        /// Language ISO code.
        #[arg(long)]
        lang: String,
    },
    /// Verify every configured language (the canonical `rlt_lang::LANGUAGES`) is wired into all the
    /// sites that *can't* share that Rust const — the per-language manifest, the sparse-checkout paths,
    /// and the convert/oracle test names — so adding a language can't leave one system out of sync.
    /// Exits non-zero on any required gap.
    LangCoherence,
    /// Write LanguageTool's per-language `id2prio` rule-priority maps (read from the language classes
    /// in the LT checkout at `LT_VERSION`) to `crates/rlt-lang/src/priority_tables.rs`.
    GenPriorities,
    /// Print the canonical language codes (from `rlt_lang::LANGUAGES`) so shell/CI can derive the
    /// language set + count dynamically instead of hardcoding a list that can drift.
    LangCodes {
        /// Emit a JSON array (`["en","de",…]`) for a GitHub Actions matrix via `fromJSON`, instead of
        /// the default space-separated list.
        #[arg(long)]
        json: bool,
        /// Only the languages with an L3 confusion build (`build-confusion` accepts them).
        #[arg(long)]
        confusion: bool,
    },
    /// Package the per-language `with_native` artifacts (tagger/disambig/grammar + shared segment.srx)
    /// for the web demo: gzip each into a flat output dir and emit `web-artifacts.json` recording the
    /// SHA-256 + sizes of the *compressed* assets. That manifest is the browser's root of trust — it
    /// verifies each download against these hashes (and the hash is the cache key). Run after
    /// `build-lang` for the languages to publish; the dir is then uploaded to a GitHub Release.
    WebManifest {
        /// Output directory for the `.gz` assets + `web-artifacts.json` (created if absent).
        #[arg(long, default_value = "dist/web-artifacts")]
        out: std::path::PathBuf,
        /// Restrict to a comma-separated subset of language codes (e.g. `en,de`); default = all
        /// built languages. The dev pipeline uses `--langs en` so a `pnpm run dev` stages only the
        /// default language (gzipping all 7 at best compression takes minutes).
        #[arg(long, value_delimiter = ',')]
        langs: Vec<String>,
    },
    /// Grammar-rule health audit for `--lang`, surfacing the bug classes that hide as weird
    /// recommendations: (1) **token-literal fidelity** — `<token>` literals dropped by the converter
    /// (the wildcard bug, e.g. HELL matching "there"); exits non-zero on any. (2) **firing-rate
    /// anomalies** — the L2 IR matcher run over LT's example corpus, ranking rules by how large a
    /// fraction of sentences they fire on; an over-broad/wildcard rule fires pathologically often.
    /// Needs `fetch-lt` + built `--lang` artifacts (tagger/disambig/grammar).
    AuditRules {
        /// Language ISO code.
        #[arg(long, default_value = "en")]
        lang: String,
    },
    /// Compare our pipeline with LanguageTool itself on LT's example sentences, and attribute every
    /// example LT reproduces and we miss to a cause (rule not run, matcher, tokenization, tags).
    /// Needs `java` 21+ and `gradle`, `fetch-lt` and the language's built artifacts; writes
    /// `target/coverage/<lang>/`. Validated for `en` and `de`.
    Coverage {
        /// Language ISO code.
        #[arg(long, default_value = "en")]
        lang: String,
        /// Also write the totals to `metrics/coverage/<date>-<commit>/<lang>.json`, a snapshot the
        /// docs can quote (`docs-metrics --coverage`).
        #[arg(long)]
        record: bool,
    },
    /// Compare our full native cascade (L1+L2+optional L3) against full LanguageTool 6.8 on
    /// real-world text corpora or GEC benchmarks (plain text, JSONL, TSV, M2), writing
    /// `target/eval-real/<lang>/`.
    EvalReal(eval_real::Options),
    /// Point the docs at the benchmark run and coverage snapshot they report (`metrics/docs.json`)
    /// and print the pin. Each takes a run id (`<date>-<commit>`) or `latest`; omitted ones keep
    /// their current value.
    DocsMetrics {
        /// A run in `bench/results/`.
        #[arg(long)]
        bench: Option<String>,
        /// A snapshot in `metrics/coverage/`.
        #[arg(long)]
        coverage: Option<String>,
    },
}

#[allow(clippy::too_many_lines)]
fn main() -> Result<()> {
    match Cli::parse().task {
        Task::FetchLt => fetch_lt(&lt_version()),
        Task::GenSchema => gen_schema(),
        Task::FetchEngine => fetch_engine(),
        Task::BuildBlob { lang } => build_blob(lang_cfg(&lang)?),
        Task::BuildCompoundRule { lang } => build_compound_rule(lang_cfg(&lang)?),
        Task::BuildTagger { lang } => build_tagger(lang_cfg(&lang)?),
        Task::BuildDisambig { lang } => build_disambig(lang_cfg(&lang)?),
        Task::BuildSynth { lang } => build_synth(lang_cfg(&lang)?),
        Task::BuildChunker { lang, runtime } => {
            chunker::build(lang_cfg(&lang)?, &lt_version(), runtime)
        }
        Task::BuildSpell { lang, runtime } => {
            spell::build(&lang, runtime.as_deref(), &lt_version()).map(drop)
        }
        Task::BuildLang { lang } => build_lang(lang_cfg(&lang)?),
        Task::Bench => run("cargo", &["bench", "-p", "rlt-native", "--bench", "engine"]),
        Task::BenchLt(opts) => bench::run(&opts, &lt_version()),
        Task::BenchLtRun(opts) => bench::measure(&opts),
        Task::BenchLtSummary { dir, langs } => {
            bench::summarise_all(&dir, &langs).map(|t| print!("{t}"))
        }
        Task::FetchNgrams => fetch_ngrams(),
        Task::BuildConfusion { lang, .. } if lang == "en" => build_confusion_en(),
        Task::BuildConfusion { lang, source } => build_confusion(lang_cfg(&lang)?, &source),
        Task::BuildSpellLm {
            lang,
            max_unigrams,
            max_bigrams,
            out,
        } => build_spell_lm(lang_cfg(&lang)?, max_unigrams, max_bigrams, out.as_deref()),
        Task::BuildWasm => build_wasm(),
        Task::RunOracle => run(
            "cargo",
            &[
                "test",
                "-p",
                "rlt-cli",
                "--test",
                "oracle",
                "--",
                "--ignored",
                "--nocapture",
            ],
        ),
        Task::LangInspect {
            code,
            lt_module,
            dict,
            info,
        } => lang_inspect(
            &code,
            lt_module.as_deref(),
            dict.as_deref(),
            info.as_deref(),
        ),
        Task::LangStatus { lang } => lang_status(lang.as_deref()),
        Task::LangManifest { lang } => lang_manifest(lang_cfg(&lang)?),
        Task::LangCoherence => lang_coherence(),
        Task::GenPriorities => priorities::write(Path::new(LT_CHECKOUT), LT_VERSION),
        Task::LangCodes { json, confusion } => lang_codes(json, confusion),
        Task::WebManifest { out, langs } => web_manifest(&out, &langs),
        Task::AuditRules { lang } => audit_rules(lang_cfg(&lang)?),
        Task::Coverage { lang, record } => coverage::run(lang_cfg(&lang)?, &lt_version(), record),
        Task::EvalReal(opts) => eval_real::run(lang_cfg(&opts.lang)?, &lt_version(), &opts),
        Task::DocsMetrics { bench, coverage } => {
            metrics::pin(bench.as_deref(), coverage.as_deref())
        }
        Task::BuildL4 => build_l4(),
        Task::RunL4Oracle => run(
            "cargo",
            &[
                "test",
                "-p",
                "rlt-cli",
                "--release",
                "--test",
                "oracle",
                "--",
                "--ignored",
                "l4",
                "--nocapture",
            ],
        ),
        Task::EvalL4 => run(
            "uv",
            &[
                "run",
                "--project",
                "pipeline",
                "python",
                "-m",
                "rlt_pipeline.evaluate",
            ],
        ),
        Task::AdaptSweep {
            from,
            to,
            force,
            report_only,
        } => adapt_sweep(from.as_deref(), to.as_deref(), force, report_only),
        Task::Fuzz { target, args } => run_fuzz(target.as_deref(), &args),
        Task::FuzzSeeds { out } => fuzz_seeds::run(&out),
    }
}

/// Build `cfg`'s per-language artifacts: tagger, disambiguation, synthesizer (where the language has
/// one) and grammar blob.
fn build_lang(cfg: &'static rlt_lang::LangConfig) -> Result<()> {
    build_tagger(cfg)?;
    build_disambig(cfg)?;
    if cfg.synth.is_some() {
        build_synth(cfg)?;
    }
    if cfg.compound_rule.is_some() {
        build_compound_rule(cfg)?;
    }
    build_blob(cfg)
}

/// Join the compound lists of the language's compound rule into its artifact, in the order LT
/// loads them; the rule parses them at load time as LT's `CompoundRuleData` does.
fn build_compound_rule(cfg: &rlt_lang::LangConfig) -> Result<()> {
    let Some(rule) = cfg.compound_rule else {
        bail!("{} has no compound rule", cfg.code);
    };
    let mut joined = String::new();
    for file in rule.files {
        let path = format!("{}/{file}", cfg.lt_resource_dir());
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {path} (run `cargo xtask fetch-lt`)"))?;
        joined.push_str(&text);
        if !joined.ends_with('\n') {
            joined.push('\n');
        }
    }
    let out = cfg.compound_rule_path();
    std::fs::write(&out, &joined).with_context(|| format!("writing {out}"))?;
    println!("wrote {out} ({} lines)", joined.lines().count());
    Ok(())
}

/// Build the L4 artifact via the offline `pipeline/` (uv + Python 3.12). Each step is resumable: the
/// Python scripts skip work whose output already exists.
fn build_l4() -> Result<()> {
    run("uv", &["sync", "--project", "pipeline"])?;
    for module in [
        "rlt_pipeline.export",
        "rlt_pipeline.quantize",
        "rlt_pipeline.fetch",
    ] {
        run(
            "uv",
            &["run", "--project", "pipeline", "python", "-m", module],
        )?;
    }
    Ok(())
}

/// Thin wrapper over `cargo fuzz`: `run <target> [-- <libfuzzer args>]`, or `list` when no target
/// is given. Requires `cargo install cargo-fuzz` and a nightly toolchain.
fn run_fuzz(target: Option<&str>, extra: &[String]) -> Result<()> {
    let Some(target) = target else {
        return run("cargo", &["fuzz", "list"]);
    };
    let mut args = vec!["fuzz", "run", target];
    if !extra.is_empty() {
        args.push("--");
        args.extend(extra.iter().map(String::as_str));
    }
    run("cargo", &args)
}

// ---- Adaptability sweep -------------------------------------------------------------------------

/// LT release tags in chronological order (v6.3 is a *branch*, not a tag — excluded).
const LT_VERSIONS: &[&str] = &[
    "v5.4", "v5.5", "v5.6", "v5.7", "v5.8", "v5.9", "v6.0", "v6.1", "v6.2", "v6.4", "v6.5", "v6.6",
    "v6.7", "v6.8",
];
const ADAPT_DIR: &str = "resources/adaptability";
const ADAPT_RESULTS: &str = "resources/adaptability/results.json";
const ADAPT_REPORT: &str = "web/src/routes/docs/fidelity/adaptability/+page.md";

/// One LT version's row in the adaptability matrix.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct AdaptResult {
    version: String,
    fetch_ok: bool,
    gen_schema_ok: bool,
    /// Did `rlt-convert` compile + run against this version's regenerated bindings? (The key signal:
    /// a renamed/removed element the lowering matches on becomes a compile error here.)
    convert_compiles: bool,
    rules_total: Option<usize>,
    rules_opaque: Option<usize>,
    reproduced: Option<usize>,
    positive_total: Option<usize>,
    reproduced_pct: Option<f64>,
    false_positives: Option<usize>,
    negative_total: Option<usize>,
    note: String,
}

/// Mirrors `rlt_cli::oracle_score::ScoreReport`'s JSON (avoids an xtask → rlt-cli dependency).
#[derive(serde::Deserialize)]
struct ScoreJson {
    reproduced: usize,
    positive_total: usize,
    reproduced_pct: f64,
    false_positives: usize,
    negative_total: usize,
}

/// Output of a captured child process (never bails — the sweep records failures).
struct Captured {
    ok: bool,
    stdout: String,
    stderr: String,
}

fn capture(program: &str, args: &[&str]) -> Captured {
    println!("$ {program} {}", args.join(" "));
    match Command::new(program).args(args).output() {
        Ok(o) => Captured {
            ok: o.status.success(),
            stdout: String::from_utf8_lossy(&o.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&o.stderr).into_owned(),
        },
        Err(e) => Captured {
            ok: false,
            stdout: String::new(),
            stderr: e.to_string(),
        },
    }
}

/// Parse the integer immediately following `marker` (e.g. `"rules="` → `5343`).
fn num_after(haystack: &str, marker: &str) -> Option<usize> {
    haystack
        .split(marker)
        .nth(1)?
        .chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>()
        .parse()
        .ok()
}

/// Strip ANSI CSI escapes (tracing colours the captured `key=value` fields, splitting the `=`).
fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            // Skip the CSI sequence up to and including its final letter byte.
            for c2 in chars.by_ref() {
                if c2.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Last `n` bytes of `s` (trimmed, on a char boundary) for compact error notes.
fn tail(s: &str, n: usize) -> String {
    let s = s.trim();
    if s.len() <= n {
        return s.to_owned();
    }
    let start = rlt_core::ceil_char_boundary(s, s.len() - n);
    format!("…{}", &s[start..])
}

/// The `[from, to]` inclusive slice of [`LT_VERSIONS`] (defaults: earliest .. pinned).
fn version_range(from: Option<&str>, to: Option<&str>) -> Result<Vec<String>> {
    let idx = |v: &str| LT_VERSIONS.iter().position(|x| *x == v);
    let lo = from.map_or(Ok(0), |v| {
        idx(v).with_context(|| format!("unknown LT tag {v}"))
    })?;
    let hi = match to {
        Some(v) => idx(v).with_context(|| format!("unknown LT tag {v}"))?,
        None => idx(LT_VERSION).unwrap_or(LT_VERSIONS.len() - 1),
    };
    if lo > hi {
        bail!("--from is after --to");
    }
    Ok(LT_VERSIONS[lo..=hi]
        .iter()
        .map(|s| (*s).to_owned())
        .collect())
}

fn load_results() -> Vec<AdaptResult> {
    std::fs::read_to_string(ADAPT_RESULTS)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn save_results(results: &[AdaptResult]) -> Result<()> {
    std::fs::create_dir_all(ADAPT_DIR).context("creating adaptability dir")?;
    std::fs::write(ADAPT_RESULTS, serde_json::to_string_pretty(results)?)
        .context("writing results.json")
}

/// Run the whole pipeline for one LT version and record the outcome (never panics/bails).
fn sweep_one(version: &str) -> AdaptResult {
    let mut r = AdaptResult {
        version: version.to_owned(),
        fetch_ok: false,
        gen_schema_ok: false,
        convert_compiles: false,
        rules_total: None,
        rules_opaque: None,
        reproduced: None,
        positive_total: None,
        reproduced_pct: None,
        false_positives: None,
        negative_total: None,
        note: String::new(),
    };
    if let Err(e) = fetch_lt(version) {
        r.note = format!("fetch-lt failed: {e}");
        return r;
    }
    r.fetch_ok = true;
    if let Err(e) = gen_schema() {
        r.note = format!("gen-schema failed: {e}");
        return r;
    }
    r.gen_schema_ok = true;

    // build-blob recompiles rlt-convert against the regenerated bindings — a compile failure here is
    // the sharpest adaptability signal.
    let blob = capture("cargo", &["run", "-q", "-p", "rlt-convert"]);
    if !blob.ok {
        r.note = format!("converter compile/run failed: {}", tail(&blob.stderr, 600));
        return r;
    }
    r.convert_compiles = true;
    // The converter logs its report via tracing (to stdout), with the `key=value` fields coloured.
    let blob_log = strip_ansi(&format!("{}\n{}", blob.stdout, blob.stderr));
    r.rules_total = num_after(&blob_log, "rules=");
    r.rules_opaque = num_after(&blob_log, "opaque=");

    let score = capture(
        "cargo",
        &["run", "-q", "-p", "rlt-cli", "--", "score-oracle", "--json"],
    );
    if !score.ok {
        r.note = format!("score-oracle failed: {}", tail(&score.stderr, 600));
        return r;
    }
    match score
        .stdout
        .lines()
        .rev()
        .find_map(|l| serde_json::from_str::<ScoreJson>(l).ok())
    {
        Some(s) => {
            r.reproduced = Some(s.reproduced);
            r.positive_total = Some(s.positive_total);
            r.reproduced_pct = Some(s.reproduced_pct);
            r.false_positives = Some(s.false_positives);
            r.negative_total = Some(s.negative_total);
        }
        None => r.note = "score-oracle produced no parseable JSON".into(),
    }
    r
}

/// Restore the pinned [`LT_VERSION`] working tree after the sweep (committed bindings + v6.7 blob).
fn restore_pinned() -> Result<()> {
    println!("== restoring pinned {LT_VERSION} ==");
    run("git", &["checkout", "--", SCHEMA_OUT])?;
    fetch_lt(LT_VERSION)?;
    run("cargo", &["run", "-q", "-p", "rlt-convert"])
}

fn adapt_sweep(from: Option<&str>, to: Option<&str>, force: bool, report_only: bool) -> Result<()> {
    if report_only {
        return write_report(&mut load_results());
    }
    let versions = version_range(from, to)?;
    println!(
        "adaptability sweep over {} version(s): {}",
        versions.len(),
        versions.join(" ")
    );
    let mut results = load_results();
    for v in &versions {
        if !force && results.iter().any(|r| &r.version == v) {
            println!("== {v}: already recorded — skipping (use --force) ==");
            continue;
        }
        println!("== sweeping {v} ==");
        let result = sweep_one(v);
        if result.convert_compiles {
            println!(
                "== {v}: compiles; reproduced {:?}/{:?} ==",
                result.reproduced, result.positive_total
            );
        } else {
            println!("== {v}: DID NOT COMPILE/RUN — {} ==", result.note);
        }
        results.retain(|r| &r.version != v);
        results.push(result);
        save_results(&results)?; // incremental → the sweep is resumable
    }
    restore_pinned()?;
    write_report(&mut results)
}

/// Write the docs site's adaptability page — the committed live gauge.
fn write_report(results: &mut [AdaptResult]) -> Result<()> {
    use std::fmt::Write as _;
    results.sort_by_key(|r| {
        LT_VERSIONS
            .iter()
            .position(|v| *v == r.version)
            .unwrap_or(usize::MAX)
    });
    let yn = |b: bool| if b { "✅" } else { "❌" };
    let mut md = String::new();
    // A docs-site page: the title comes from the site's nav, so the body starts without a heading.
    md.push_str(
        "<!-- Generated by `cargo xtask adapt-sweep`; edit the generator in `xtask/src/main.rs`, \
         not this file. -->\n\n",
    );
    md.push_str(
        "Generated by `cargo xtask adapt-sweep`. For each LT release we regenerate the XSD bindings, \
         recompile the converter, build the rkyv blob, and score the IR matcher against that \
         version's own `<example>` corpus — a proxy for how cleanly the self-maintaining converter \
         will absorb _future_ releases. *Converter compiles* is the load-bearing column: a \
         renamed/removed XML element the lowering matches on shows up as a compile error. The \
         table shows the last sweep's saved results, not the current engine: run the sweep again \
         after converter changes to refresh it.\n\n",
    );

    // Computed headline: the range that compiles + scores, and where it breaks.
    let compiling: Vec<&AdaptResult> = results.iter().filter(|r| r.convert_compiles).collect();
    let failing: Vec<&str> = results
        .iter()
        .filter(|r| r.fetch_ok && !r.convert_compiles)
        .map(|r| r.version.as_str())
        .collect();
    let pcts: Vec<f64> = compiling.iter().filter_map(|r| r.reproduced_pct).collect();
    if let (Some(first), Some(last)) = (compiling.first(), compiling.last()) {
        let lo = pcts.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = pcts.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let _ = write!(
            md,
            "*Summary.* The converter compiles and scores cleanly \
             from *{}* through *{}* — {lo:.1}–{hi:.1}% of each release's own examples reproduced. ",
            first.version, last.version,
        );
        if failing.is_empty() {
            md.push_str("It compiles on every release swept.\n\n");
        } else {
            let _ = writeln!(
                md,
                "It does *not* compile on *{}*, where the older schema lacks an element/attribute \
                 the lowering matches on (exact incompatibilities below) — so the break point is a \
                 _compile error_, never silent drift.\n",
                failing.join(", "),
            );
        }
    }

    md.push_str(
        "| LT | fetch | gen-schema | converter compiles | rules / opaque | reproduced | repro % | FP |\n\
         |---|:-:|:-:|:-:|---|---|--:|---|\n",
    );
    for r in results.iter() {
        let pair = |a: Option<usize>, b: Option<usize>| match (a, b) {
            (Some(x), Some(y)) => format!("{x} / {y}"),
            _ => "—".to_owned(),
        };
        let _ = writeln!(
            md,
            "| {} | {} | {} | {} | {} | {} | {} | {} |",
            r.version,
            yn(r.fetch_ok),
            yn(r.gen_schema_ok),
            yn(r.convert_compiles),
            pair(r.rules_total, r.rules_opaque),
            pair(r.reproduced, r.positive_total),
            r.reproduced_pct
                .map_or("—".to_owned(), |p| format!("{p:.1}%")),
            pair(r.false_positives, r.negative_total),
        );
    }
    if results.iter().any(|r| !r.note.is_empty()) {
        md.push_str("\n## Why the failures fail\n\n");
        for r in results.iter().filter(|r| !r.note.is_empty()) {
            let _ = writeln!(md, "- *{}*: {}", r.version, salient(&r.note));
        }
    }
    if let Some(dir) = Path::new(ADAPT_REPORT).parent() {
        std::fs::create_dir_all(dir).context("creating the adaptability page's directory")?;
    }
    std::fs::write(ADAPT_REPORT, md).context("writing the adaptability page")?;
    println!("wrote {ADAPT_REPORT}");
    Ok(())
}

/// Pull the crux line out of a captured failure note (the rustc `not found` / `error[` line),
/// stripping the `| ^^^^ ` caret decoration rustc prefixes it with.
fn salient(note: &str) -> &str {
    let pick = note
        .lines()
        .find(|l| l.contains("not found"))
        .or_else(|| note.lines().find(|l| l.trim_start().starts_with("error[")))
        .or_else(|| note.lines().find(|l| !l.trim().is_empty()))
        .unwrap_or(note);
    pick.trim_start_matches(|c: char| c == '|' || c == '^' || c.is_whitespace())
}

/// Print every configured language code, space-separated or as a JSON array; with `confusion`,
/// only the languages `build-confusion` can build an L3 model for.
fn lang_codes(json: bool, confusion: bool) -> Result<()> {
    let codes: Vec<&str> = rlt_lang::LANGUAGES
        .iter()
        .map(|c| c.code)
        .filter(|&code| !confusion || has_confusion_build(code))
        .collect();
    if json {
        println!("{}", serde_json::to_string(&codes)?);
    } else {
        println!("{}", codes.join(" "));
    }
    Ok(())
}

/// The LT release to operate on: `$RLT_LT_VERSION` if set, else the pinned [`LT_VERSION`].
fn lt_version() -> String {
    std::env::var("RLT_LT_VERSION").unwrap_or_else(|_| LT_VERSION.to_owned())
}

fn fetch_lt(version: &str) -> Result<()> {
    let repo_dir = Path::new(LT_DEST).join("_repo");
    if repo_dir.join(".git").exists() {
        println!(
            "LT checkout exists at {} — fetching {version} (resume)",
            repo_dir.display()
        );
    } else {
        std::fs::create_dir_all(LT_DEST).context("creating LT destination dir")?;
        run(
            "git",
            &[
                "clone",
                "--filter=blob:none",
                "--no-checkout",
                "--depth",
                "1",
                "--branch",
                version,
                LT_REPO,
                repo_dir.to_str().context("non-utf8 path")?,
            ],
        )?;
    }

    let repo = repo_dir.to_str().context("non-utf8 path")?;
    // Bring in the requested tag's objects — needed to switch versions in the shallow clone (the
    // adaptability sweep checks out a different tag each iteration).
    run(
        "git",
        &[
            "-C", repo, "fetch", "--depth", "1", "origin", "tag", version,
        ],
    )?;
    let mut sparse = vec!["-C", repo, "sparse-checkout", "set"];
    sparse.extend_from_slice(SPARSE_PATHS);
    run("git", &sparse)?;
    run("git", &["-C", repo, "checkout", version])?;

    // Provision the shared multilingual segmenter. `segment.srx` lives in `languagetool-core`'s
    // *resource* dir, which the sparse checkout (rules-only) excludes — so extract the blob straight
    // from git into resources/segment.srx. (Previously this had to be copied by hand on a fresh clone.)
    let srx_dest = "resources/segment.srx";
    if !Path::new(srx_dest).exists() {
        let blob = format!(
            "{version}:languagetool-core/src/main/resources/org/languagetool/resource/segment.srx"
        );
        let out = Command::new("git")
            .args(["-C", repo, "show", &blob])
            .output()
            .context("extracting segment.srx from the LT checkout")?;
        if !out.status.success() {
            bail!(
                "git show {blob} failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        std::fs::write(srx_dest, &out.stdout).with_context(|| format!("writing {srx_dest}"))?;
        println!("provisioned {srx_dest} ({} bytes)", out.stdout.len());
    }

    println!("fetched LT {version} resources into {}", repo_dir.display());
    println!("next: `cargo xtask build-blob` to compile the rkyv artifact");
    Ok(())
}

/// Regenerate `rlt-convert`'s typed XML bindings from LT's `rules.xsd`.
///
/// Flags were derived empirically against LT v6.7 (see the M1 design notes):
/// - `WITH_NUM_BIG_INT` off — LT uses only small ints; avoids a `num-bigint` dependency.
/// - `SIMPLIFY_MIXED_TYPES` off — required so `<message>`/`<suggestion>` mixed content (text
///   interleaved with optional `<match>`) round-trips instead of forcing a mandatory `<match>`.
/// - `REMOVE_DUPLICATES` off — recommended by upstream; avoids miscompiles on some schemas.
fn gen_schema() -> Result<()> {
    let input = Path::new(RULES_XSD)
        .canonicalize()
        .with_context(|| format!("{RULES_XSD} not found — run `cargo xtask fetch-lt` first"))?;

    let mut config = Config::default().with_quick_xml_deserialize_config(true, false);
    config.parser.resolver = vec![Resolver::File];
    config.parser.flags = ParserFlags::all();
    config.parser.schemas = vec![Schema::File(input)];
    config.interpreter.flags = InterpreterFlags::all() - InterpreterFlags::WITH_NUM_BIG_INT;
    config.optimizer.flags = OptimizerFlags::all()
        - OptimizerFlags::REMOVE_DUPLICATES
        - OptimizerFlags::SIMPLIFY_MIXED_TYPES;
    config.generator.flags = GeneratorFlags::all();

    let code = generate(config)?.to_string();
    let header = "// @generated by `cargo xtask gen-schema` from LanguageTool's rules.xsd.\n\
                  // Do not edit by hand. Regenerate after bumping LT_VERSION.\n\
                  #![allow(warnings, clippy::all, clippy::pedantic)]\n\n";
    std::fs::write(SCHEMA_OUT, format!("{header}{code}"))
        .with_context(|| format!("writing {SCHEMA_OUT}"))?;

    // Format in place so the committed bindings are reviewable and diff cleanly on the next bump.
    run("rustfmt", &["--edition", "2024", SCHEMA_OUT])?;
    println!("wrote {} ({} bytes pre-format)", SCHEMA_OUT, code.len());
    Ok(())
}

/// Download nlprule's prebuilt English binaries (gzipped) into `resources/` and decompress them.
///
/// Resumable: each binary that already exists is skipped. The binaries are LT v5.2-derived and
/// LGPL-2.1; they back the baseline engine until a custom engine consuming current-LT data lands.
fn fetch_engine() -> Result<()> {
    std::fs::create_dir_all(RESOURCES_DIR).context("creating resources dir")?;
    for name in ENGINE_BINARIES {
        let dest = format!("{RESOURCES_DIR}/{name}");
        if Path::new(&dest).exists() {
            println!("{dest} exists — skipping (resume)");
            continue;
        }
        let url = format!(
            "https://github.com/bminixhofer/nlprule/releases/download/{NLPRULE_VERSION}/{name}.gz"
        );
        let gz = format!("{dest}.gz");
        run(
            "curl",
            &[
                "--fail",
                "--retry",
                "5",
                "--retry-connrefused",
                "-sSL",
                "-o",
                &gz,
                &url,
            ],
        )?;
        run("gunzip", &["-f", &gz])?;
        println!("fetched {dest}");
    }
    println!("engine binaries ready in {RESOURCES_DIR}/");
    Ok(())
}

/// Package the WASM surface (nodejs target) and run the Node smoke test against it.
fn build_wasm() -> Result<()> {
    run(
        "wasm-pack",
        &[
            "build",
            "crates/rlt-wasm",
            "--target",
            "nodejs",
            "--out-dir",
            "pkg",
        ],
    )?;
    run("node", &["scripts/smoke_node.mjs"])
}

/// Download Norvig's unigram/bigram count files into `resources/ngrams/` (resumable, ~10 MB).
fn fetch_ngrams() -> Result<()> {
    std::fs::create_dir_all(NGRAM_DIR).context("creating ngram dir")?;
    for (name, url) in NGRAM_FILES {
        let dest = format!("{NGRAM_DIR}/{name}");
        if Path::new(&dest).exists() && validate_ngram_file(&dest).is_ok() {
            println!("{dest} exists — skipping (resume)");
            continue;
        }
        fetch_ngram_file(&dest, url)?;
        println!("fetched {dest}");
    }
    println!("next: `cargo xtask build-confusion` to compile the L3 model");
    Ok(())
}

/// Download one Norvig n-gram file to `dest`, retrying when the body is not n-gram data.
///
/// `--fail` aborts on an HTTP error instead of saving the error body as the data file, and
/// `--retry` covers transient HTTP failures, but a server can also answer 200 with an HTML page
/// (the 2026-12-08 nightly). Such a body fails [`validate_ngram_file`]; it is deleted and the
/// download is tried again, so one bad answer does not fail the run.
fn fetch_ngram_file(dest: &str, url: &str) -> Result<()> {
    const ATTEMPTS: u32 = 3;
    for attempt in 1..=ATTEMPTS {
        run(
            "curl",
            &[
                "--fail",
                "--retry",
                "5",
                "--retry-connrefused",
                "-sSL",
                "-o",
                dest,
                url,
            ],
        )?;
        match validate_ngram_file(dest) {
            Ok(()) => return Ok(()),
            Err(e) if attempt < ATTEMPTS => {
                eprintln!("attempt {attempt}/{ATTEMPTS}: {e:#}; retrying in 30 s");
                std::fs::remove_file(dest).with_context(|| format!("removing {dest}"))?;
                std::thread::sleep(std::time::Duration::from_secs(30));
            }
            Err(e) => {
                std::fs::remove_file(dest).with_context(|| format!("removing {dest}"))?;
                return Err(e);
            }
        }
    }
    unreachable!("the last attempt returns")
}

/// Sanity-check a freshly downloaded Norvig n-gram file: it must be non-empty and its first line
/// must look like `<gram>\t<count>` (TAB-separated, numeric count). This catches a server returning
/// an HTML error page with a 200 status — which parses to zero counts and silently produces a
/// useless confusion model.
fn validate_ngram_file(path: &str) -> Result<()> {
    let head = std::fs::read_to_string(path)
        .with_context(|| format!("reading {path}"))?
        .lines()
        .next()
        .map(str::to_owned)
        .with_context(|| format!("{path} is empty — download likely failed"))?;
    let Some((_gram, count)) = head.rsplit_once('\t') else {
        bail!(
            "{path} is not TAB-separated (first line: {head:?}) — download likely returned an error page"
        );
    };
    if count.trim().parse::<u64>().is_err() {
        bail!(
            "{path} has a non-numeric count column (first line: {head:?}) — download likely returned an error page"
        );
    }
    Ok(())
}

/// Build the native engine's POS tagger dictionary, applying the `added.txt`/`removed.txt`
/// supplements, then serializing the fst artifact. The dictionary comes from **LanguageTool's own
/// morfologik `.dict`** (read directly — its tagset/coverage is exactly LT's) when available, falling
/// back to reconstructing it from AGID via LT's `remap.awk` otherwise.
fn build_tagger(cfg: &'static rlt_lang::LangConfig) -> Result<()> {
    std::fs::create_dir_all(cfg.resource_dir())?;
    let (mut triples, source) = match morfologik_triples(cfg)? {
        Some(t) => (t, "LT morfologik .dict".to_owned()),
        None if cfg.sources.uses_agid => (
            agid_triples()?,
            "AGID/POS + remap.awk + closed-class".to_owned(),
        ),
        None => bail!(
            "no morfologik POS dict for {} and no AGID fallback",
            cfg.code
        ),
    };
    let from_dict = triples.len();

    // Supplements: + added.txt, − removed.txt (both `fullform⇥baseform⇥postag`, `#` comments) — LT's
    // additions-to / removals-from the binary dict. Apply when present (every language ships them).
    let res = cfg.lt_resource_dir();
    let added = read_triple_file_opt(&format!("{res}/added.txt"))?;
    let removed: std::collections::HashSet<(String, String, String)> =
        read_triple_file_opt(&format!("{res}/removed.txt"))?
            .into_iter()
            .collect();
    let n_added = added.len();
    triples.extend(added);
    let before = triples.len();
    triples.retain(|t| !removed.contains(t));
    let n_removed = before - triples.len();

    let out = cfg.tagger_path();
    let bytes = rlt_native::build_from_triples(triples)
        .map_err(|e| anyhow::anyhow!("building tagger artifact: {e}"))?;
    std::fs::write(&out, &bytes).with_context(|| format!("writing {out}"))?;
    println!(
        "wrote {out}: {from_dict} triples from {source} + {n_added} added − {n_removed} removed, \
         {} bytes",
        bytes.len(),
    );
    Ok(())
}

/// Build the grammar IR blob for `cfg` (`grammar.xml` + `style.xml`/variant XMLs →
/// `resources/<lang>/grammar.rkyv`) via `rlt convert`.
fn build_blob(cfg: &'static rlt_lang::LangConfig) -> Result<()> {
    std::fs::create_dir_all(cfg.resource_dir())?;
    let grammar = cfg.grammar_xml_path();
    let blob = cfg.grammar_blob_path();
    let extras: Vec<String> = cfg
        .extra_grammar_xml_paths()
        .into_iter()
        .filter(|p| Path::new(p).exists())
        .collect();
    let mut args = vec![
        "run",
        "-p",
        "rlt-cli",
        "--",
        "convert",
        "--grammar",
        &grammar,
    ];
    for extra in &extras {
        args.push("--extra");
        args.push(extra);
    }
    args.push("--out");
    args.push(&blob);
    run("cargo", &args)
}

/// Read triples straight from LanguageTool's morfologik POS dictionary for `cfg`, fetching the
/// `*-pos-dict` jar if needed. Returns `None` (→ AGID fallback) only if the dict can't be obtained.
fn morfologik_triples(
    cfg: &'static rlt_lang::LangConfig,
) -> Result<Option<Vec<(String, String, String)>>> {
    let dict = cfg.pos_dict_local();
    if !Path::new(&dict).exists() {
        if let Err(e) = fetch_pos_dict(cfg) {
            println!("morfologik POS dict unavailable ({e}) — falling back to AGID");
            return Ok(None);
        }
    }
    let meta = rlt_convert::parse_info(&std::fs::read_to_string(cfg.pos_info_local())?)?;
    let triples = rlt_convert::read_triples(&std::fs::read(&dict)?, &meta)
        .with_context(|| format!("reading {dict}"))?;
    println!("read {} triples from {dict}", triples.len());
    Ok(Some(triples))
}

/// Download `cfg`'s `*-pos-dict` jar and extract its `.dict` + `.info` into `resources/<lang>/`.
/// Only valid for [`PosDict::Maven`] languages; repo-shipped dicts are already present after
/// `fetch-lt` (their `pos_dict_local()` points straight into the checkout).
fn fetch_pos_dict(cfg: &'static rlt_lang::LangConfig) -> Result<()> {
    let rlt_lang::PosDict::Maven {
        jar_dict_path,
        jar_info_path,
        ..
    } = cfg.pos_dict
    else {
        bail!(
            "{} ships its POS dict in the LT repo — run `cargo xtask fetch-lt`",
            cfg.code
        );
    };
    std::fs::create_dir_all(cfg.resource_dir())?;
    let jar = cfg.pos_jar_local();
    let url = cfg.pos_dict.jar_url().expect("Maven dict has a jar URL");
    fetch_if_absent(&jar, &url)?;
    // jars are zip archives; extract the two files flat into resources/<lang>/, renaming to pos.*.
    run(
        "unzip",
        &[
            "-o",
            "-j",
            &jar,
            jar_dict_path,
            jar_info_path,
            "-d",
            &cfg.resource_dir(),
        ],
    )?;
    // unzip -j strips the dir but keeps the basename (english.dict / german.dict); rename to pos.*.
    let dir = cfg.resource_dir();
    let dict_name = jar_dict_path.rsplit('/').next().unwrap_or("pos.dict");
    let info_name = jar_info_path.rsplit('/').next().unwrap_or("pos.info");
    std::fs::rename(format!("{dir}/{dict_name}"), cfg.pos_dict_local())?;
    std::fs::rename(format!("{dir}/{info_name}"), cfg.pos_info_local())?;
    Ok(())
}

/// Ensure `cfg`'s `pos.dict` + `pos.info` are on disk. A no-op for [`PosDict::Repo`] (already in the
/// checkout after `fetch-lt`) and for an already-downloaded [`PosDict::Maven`] dict; otherwise pulls
/// the jar. Idempotent — the "absent" state for a Maven dict means *not fetched yet*, never drift.
fn ensure_pos_dict(cfg: &'static rlt_lang::LangConfig) -> Result<()> {
    if matches!(cfg.pos_dict, rlt_lang::PosDict::Maven { .. })
        && !Path::new(&cfg.pos_dict_local()).exists()
    {
        println!("  fetching Maven POS dict for {}…", cfg.code);
        fetch_pos_dict(cfg)?;
    }
    Ok(())
}

/// Reconstruct the POS dictionary from AGID + the Moby/WordNet part-of-speech list via LT's own
/// `remap.awk`, plus the hand-authored closed-class supplement. The English-only fallback when LT's
/// binary dict isn't available.
fn agid_triples() -> Result<Vec<(String, String, String)>> {
    fetch_if_absent(AGID_INFL, AGID_URL)?;
    fetch_if_absent(AGID_POS, AGID_POS_URL)?;

    let remap = format!("{LT_EN_RESOURCE}/remap.awk");
    if !Path::new(&remap).exists() {
        bail!("missing {remap} — run `cargo xtask fetch-lt` first");
    }
    // remap.awk over infl.txt THEN part-of-speech.txt (order matters: the pos rules cross-reference
    // arrays the infl rules build).
    println!("$ gawk -f {remap} {AGID_INFL} {AGID_POS}");
    let out = Command::new("gawk")
        .args(["-f", &remap, AGID_INFL, AGID_POS])
        .output()
        .context("running remap.awk (is `gawk` installed?)")?;
    if !out.status.success() {
        bail!("remap.awk failed: {}", String::from_utf8_lossy(&out.stderr));
    }
    let mut triples = parse_triples(&String::from_utf8_lossy(&out.stdout));

    // Closed-class override: replace the awk output for the curated function words (awk mistags/omits
    // them). Drop every awk triple whose surface is overridden, then add ours.
    let overrides = read_triple_file(CLOSED_CLASS)?;
    let overridden: std::collections::HashSet<String> = overrides
        .iter()
        .map(|(surface, ..)| surface.clone())
        .collect();
    triples.retain(|(surface, ..)| !overridden.contains(surface));
    triples.extend(overrides);
    Ok(triples)
}

/// Supplements LanguageTool's `BaseSynthesizer` reads from the language's resource directory
/// (v6.8, constructor lines 89-112): `added.txt` adds forms, the other two remove them.
const SYNTH_ADDED: &str = "added.txt";
const SYNTH_REMOVED: [&str; 2] = ["removed.txt", "do-not-synthesize.txt"];

/// Build `cfg`'s synthesis artifact (`resources/<lang>/synth.rkyv`): the synthesis dictionary and
/// tag list extracted from the POS-dict jar (kept next to it as `synth.dict`, `synth.info`,
/// `synth-tags.txt`), the supplements from the LT checkout, packed by `rlt_native`.
fn build_synth(cfg: &'static rlt_lang::LangConfig) -> Result<()> {
    let Some(synth) = cfg.synth else {
        bail!("{} has no synthesis dictionary configured", cfg.code);
    };
    let Some(url) = cfg.pos_dict.jar_url() else {
        bail!(
            "{}: the synthesis dictionary ships in the POS-dict jar, which this language does not use",
            cfg.code
        );
    };
    std::fs::create_dir_all(cfg.resource_dir())?;
    let jar = cfg.pos_jar_local();
    fetch_if_absent(&jar, &url)?;
    let extract = |member: &str, dest: String| -> Result<Vec<u8>> {
        let out = Command::new("unzip")
            .args(["-p", &jar, member])
            .output()
            .context("running `unzip` (is it installed?)")?;
        if !out.status.success() || out.stdout.is_empty() {
            bail!(
                "could not extract {member} from {jar}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        std::fs::write(&dest, &out.stdout).with_context(|| format!("writing {dest}"))?;
        Ok(out.stdout)
    };
    let dict = extract(synth.jar_dict_path, cfg.synth_dict_local())?;
    let info = String::from_utf8(extract(synth.jar_info_path, cfg.synth_info_local())?)?;
    let tags = String::from_utf8(extract(synth.jar_tags_path, cfg.synth_tags_local())?)?;

    let res = cfg.lt_resource_dir();
    let read = |name: &str| -> Result<Vec<rlt_native::ManualEntry>> {
        let path = format!("{res}/{name}");
        if !Path::new(&path).exists() {
            return Ok(Vec::new());
        }
        let text = std::fs::read_to_string(&path).with_context(|| format!("reading {path}"))?;
        Ok(rlt_native::parse_manual_entries(&text, &path)?)
    };
    let added = read(SYNTH_ADDED)?;
    let mut removed = Vec::new();
    for name in SYNTH_REMOVED {
        removed.extend(read(name)?);
    }
    let out = cfg.synth_path();
    let bytes = rlt_native::build_synth_artifact(&rlt_native::SynthSources {
        dict,
        info: &info,
        tags: &tags,
        added: &added,
        removed: &removed,
    })
    .map_err(|e| anyhow::anyhow!("building synthesis artifact: {e}"))?;
    std::fs::write(&out, &bytes).with_context(|| format!("writing {out}"))?;
    println!(
        "wrote {out}: {} added, {} removed supplement forms, {} bytes",
        added.len(),
        removed.len(),
        bytes.len(),
    );
    Ok(())
}

/// Lower `cfg`'s `disambiguation.xml` (and optional `multiwords.txt`) into `resources/<lang>/disambig.rkyv`.
fn build_disambig(cfg: &'static rlt_lang::LangConfig) -> Result<()> {
    std::fs::create_dir_all(cfg.resource_dir())?;
    let src = cfg.disambiguation_xml_path();
    if !Path::new(&src).exists() {
        bail!("missing {src} — run `cargo xtask fetch-lt` first");
    }
    let mw = cfg.multiwords_txt_path();
    let mw_opt = Path::new(&mw).exists().then_some(Path::new(&mw));
    let out = cfg.disambig_path();
    let report = rlt_convert::convert_disambiguation_with_multiwords(
        Path::new(&src),
        mw_opt,
        Path::new(&out),
    )?;
    println!(
        "wrote {out}: {} rules ({} applicable, {} unsupported, {} multiwords)",
        report.rules.len(),
        report.applicable,
        report.rules.len() - report.applicable,
        report.multiwords,
    );
    Ok(())
}

/// Resolve an ISO language code to its static config.
fn lang_cfg(code: &str) -> Result<&'static rlt_lang::LangConfig> {
    rlt_lang::config(code)
        .ok_or_else(|| anyhow::anyhow!("unknown language {code:?} (known: {})", rlt_lang::known()))
}

/// Read-only accelerator: dump everything a human needs to author a `LangConfig` + derive the
/// structural tagset for `code`, from the fetched LT checkout. Reuses the morfologik reader and the
/// repo path layout; works before the language has a config (so it can guide that config). The grep
/// of `grammar.xml`/`disambiguation.xml` surfaces the most-referenced postags so the author picks the
/// `punctuation_tag`/`digit_tag` that match the most rules.
#[allow(
    clippy::too_many_lines,
    reason = "a single linear diagnostic dump; splitting hurts readability"
)]
fn lang_inspect(
    code: &str,
    lt_module: Option<&str>,
    dict: Option<&str>,
    info: Option<&str>,
) -> Result<()> {
    use std::collections::BTreeMap;
    use unicode_properties::{GeneralCategory, UnicodeGeneralCategory};

    let m = lt_module.unwrap_or(code);
    // `lang_inspect` runs before the language has a `LangConfig` — that is what it exists to
    // derive — so it takes the free functions rather than the `LangConfig` methods. Same strings.
    let resource = rlt_lang::lt_resource_dir(m);
    let rules = rlt_lang::lt_rules_dir(m);
    if !Path::new(&resource).exists() {
        bail!("{resource} not found — add {m:?} to SPARSE_PATHS and run `cargo xtask fetch-lt`");
    }

    // Locate the POS dict: an explicit override; else the repo `.dict` (preferring the analyzer over
    // a `*_synth.dict` generator); else — if a `LangConfig` already names a Maven dict for this code —
    // auto-fetch it (so authoring the Maven coords is enough, no manual `build-tagger` round-trip).
    let (dict_path, info_path) = match (dict, info) {
        (Some(d), Some(i)) => (d.to_owned(), i.to_owned()),
        _ => match find_repo_dict(&resource) {
            Ok(pair) => pair,
            Err(repo_err) => {
                let Ok(cfg) = lang_cfg(code) else {
                    return Err(repo_err.context(format!(
                        "no repo .dict under {resource} and no LangConfig for {code:?} — pass --dict/--info"
                    )));
                };
                if !matches!(cfg.pos_dict, rlt_lang::PosDict::Maven { .. }) {
                    return Err(repo_err.context(format!("no repo .dict under {resource}")));
                }
                ensure_pos_dict(cfg)?;
                (cfg.pos_dict_local(), cfg.pos_info_local())
            }
        },
    };
    println!("lang-inspect {code} (module={m})");
    println!("  dict: {dict_path}");

    let bytes = std::fs::read(&dict_path).with_context(|| format!("reading {dict_path}"))?;
    let version = bytes.get(4).copied().unwrap_or(0);
    let fsa = match version {
        0xc6 => "CFSA2(0xc6)",
        0x05 => "FSA5(0x05)",
        _ => "unknown FSA version — UNSUPPORTED",
    };
    let meta = rlt_convert::parse_info(
        &std::fs::read_to_string(&info_path).with_context(|| format!("reading {info_path}"))?,
    )?;
    println!(
        "  fsa: {fsa}  sep={:?} encoder={:?} encoding={}",
        meta.separator as char,
        meta.encoder,
        meta.encoding.map_or("utf-8", |e| e.name()),
    );

    let triples =
        rlt_convert::read_triples(&bytes, &meta).with_context(|| format!("reading {dict_path}"))?;
    // Top-level tag = the part before the first ':' or ';' (the word-class group across tagsets).
    let top_level = |tag: &str| tag.split([':', ';']).next().unwrap_or(tag).to_owned();
    let mut tag_freq: BTreeMap<String, u64> = BTreeMap::new();
    let mut marks = 0u64;
    let mut letters: std::collections::BTreeSet<char> = std::collections::BTreeSet::new();
    for (inflected, _, tag) in &triples {
        *tag_freq.entry(top_level(tag)).or_default() += 1;
        if inflected
            .chars()
            .any(|c| c.general_category() == GeneralCategory::NonspacingMark)
        {
            marks += 1;
        }
        // The spell alphabet: distinct lower-case base letters (skip marks/digits/punct).
        for c in inflected.chars().filter(|c| c.is_alphabetic()) {
            letters.extend(c.to_lowercase());
        }
    }
    let mut top: Vec<_> = tag_freq.iter().collect();
    top.sort_by(|a, b| b.1.cmp(a.1));
    println!(
        "  triples: {}   distinct top-level tags: {}",
        triples.len(),
        tag_freq.len()
    );
    print!("    top tags:");
    for (tag, n) in top.iter().take(10) {
        print!(" {tag}({n})");
    }
    println!();
    for (inflected, lemma, tag) in triples.iter().take(3) {
        println!("    sample: {inflected} | {lemma} | {tag}");
    }
    let alphabet: String = letters.iter().collect();
    println!("  spell.alphabet ({} letters): {alphabet}", letters.len());
    println!(
        "  dict keys: {marks}/{} carry combining marks → {}",
        triples.len(),
        if marks > 0 {
            "VOCALIZED dict → Normalization::None (preserve input marks to match keys)"
        } else {
            "UNVOCALIZED dict → Normalization::StripCombiningMarks if the script's input can carry \
             combining marks (Arabic tashkeel, Hebrew niqqud); else None"
        },
    );

    // Most-referenced postags in the grammar/disambiguation rules — the structural-tag candidates.
    for (label, path) in [
        ("grammar.xml", format!("{rules}/grammar.xml")),
        (
            "disambiguation.xml",
            format!("{resource}/disambiguation.xml"),
        ),
    ] {
        if let Ok(text) = std::fs::read_to_string(&path) {
            let examples = text.matches("<example").count();
            let mut refs: BTreeMap<String, u64> = BTreeMap::new();
            for after in text.split("postag=\"").skip(1) {
                if let Some(tag) = after.split('"').next() {
                    *refs.entry(tag.to_owned()).or_default() += 1;
                }
            }
            let mut r: Vec<_> = refs.iter().collect();
            r.sort_by(|a, b| b.1.cmp(a.1));
            print!("  {label}: {examples} examples; top postags:");
            for (tag, n) in r.iter().take(8) {
                print!(" {tag}({n})");
            }
            println!();
        }
    }

    let confusion = format!("{resource}/confusion_sets.txt");
    let pairs = confusion_words(&confusion).map_or(0, |w| w.len());
    println!(
        "  confusion_sets.txt: {pairs} words → {}",
        if pairs == 0 {
            "L3 skip (confusion:false)"
        } else {
            "L3 available (confusion:true)"
        },
    );
    Ok(())
}

/// Find a morfologik `(.dict, .info)` pair under `dir`, preferring the analyzer dict over a
/// `*_synth.dict` generator and skipping the hunspell subdir.
fn find_repo_dict(dir: &str) -> Result<(String, String)> {
    let mut best: Option<String> = None;
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if let Some(stem) = name.strip_suffix(".dict") {
            let info = path.with_file_name(format!("{stem}.info"));
            if info.exists() {
                let p = path.to_string_lossy().into_owned();
                // Prefer the non-synth dict; take the first otherwise.
                if !name.contains("synth") {
                    return Ok((p.clone(), info.to_string_lossy().into_owned()));
                }
                best.get_or_insert(p);
            }
        }
    }
    let dict = best.context("no .dict with a sibling .info")?;
    Ok((dict.clone(), dict.replace(".dict", ".info")))
}

/// The configured ISO codes — the default set for `lang-status`, derived from the canonical
/// [`rlt_lang::LANGUAGES`] so it can never list a different set than the engine actually knows.
fn configured_langs() -> Vec<&'static str> {
    rlt_lang::LANGUAGES.iter().map(|c| c.code).collect()
}

/// One hashed upstream input in a language manifest.
#[derive(serde::Serialize, serde::Deserialize)]
struct ManifestInput {
    /// Hex SHA-256 of the file's bytes; `None` if the (optional) input is absent.
    sha256: Option<String>,
    /// Byte length (0 if absent).
    bytes: u64,
    /// Which built artifact this input feeds.
    feeds: String,
    /// Whether the input is optional (absence is not drift).
    optional: bool,
}

/// A committed record of the *content* (not just the LT version) of every upstream input that feeds
/// a language's artifacts, so linguistic drift is detectable. Lives at `lang-manifests/<code>.json`.
#[derive(serde::Serialize, serde::Deserialize)]
struct LangManifest {
    code: String,
    lt_version: String,
    inputs: std::collections::BTreeMap<String, ManifestInput>,
    /// The structural-tag strings chosen in the `LangConfig`, pinned for review.
    tagset_values: std::collections::BTreeMap<String, String>,
}

/// The upstream inputs that feed a language's artifacts: `(key, path, feeds, optional)`. One place so
/// `lang-manifest` and `lang-status` agree on the set. Paths come from the `LangConfig` getters.
fn manifest_inputs(
    cfg: &'static rlt_lang::LangConfig,
) -> Vec<(&'static str, String, &'static str, bool)> {
    let res = cfg.lt_resource_dir();
    let mut inputs = vec![
        ("grammar.xml", cfg.grammar_xml_path(), "grammar.rkyv", false),
        (
            "disambiguation.xml",
            cfg.disambiguation_xml_path(),
            "disambig.rkyv",
            false,
        ),
        // Optional: en reconstructs its tagger from AGID (no morfologik dict); de/ru/ar ship one.
        ("pos.dict", cfg.pos_dict_local(), "tagger.rkyv", true),
        ("pos.info", cfg.pos_info_local(), "tagger.rkyv", true),
        ("added.txt", format!("{res}/added.txt"), "tagger.rkyv", true),
        (
            "removed.txt",
            format!("{res}/removed.txt"),
            "tagger.rkyv",
            true,
        ),
        (
            "confusion_sets.txt",
            format!("{res}/confusion_sets.txt"),
            "confusion.rkyv",
            true,
        ),
    ];
    // The compound rule's lists, where the language has the rule ported.
    if let Some(rule) = &cfg.compound_rule {
        for &f in rule.files {
            inputs.push((f, format!("{res}/{f}"), "compound-rule.txt", false));
        }
    }
    inputs
}

/// Hex SHA-256 + byte length of a file, or `None` if it doesn't exist.
/// The first 12 characters of a hex hash, for status lines; a shorter (hand-edited) value whole.
fn short_hash(h: &str) -> &str {
    h.get(..12).unwrap_or(h)
}

fn sha256_file(path: &str) -> Option<(String, u64)> {
    use std::fmt::Write as _;

    use sha2::{Digest, Sha256};
    let bytes = std::fs::read(path).ok()?;
    let hash = Sha256::digest(&bytes);
    let hex = hash.iter().fold(String::with_capacity(64), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    });
    Some((hex, bytes.len() as u64))
}

/// Write `lang-manifests/<code>.json` from the currently-fetched upstream inputs (run after a build
/// validates). Required inputs must be present; optional ones are recorded as absent.
fn lang_manifest(cfg: &'static rlt_lang::LangConfig) -> Result<()> {
    let mut inputs = std::collections::BTreeMap::new();
    for (key, path, feeds, optional) in manifest_inputs(cfg) {
        let (sha256, bytes) = match sha256_file(&path) {
            Some((s, b)) => (Some(s), b),
            None if optional => (None, 0),
            None => bail!(
                "required input {key} missing at {path} — run `build-lang --lang {}` first",
                cfg.code
            ),
        };
        inputs.insert(
            key.to_owned(),
            ManifestInput {
                sha256,
                bytes,
                feeds: feeds.to_owned(),
                optional,
            },
        );
    }
    let tagset_values = [
        ("digit_tag", cfg.tagset.digit_tag),
        ("punctuation_tag", cfg.tagset.punctuation_tag),
        ("oov_tag", cfg.tagset.oov_tag),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v.to_owned()))
    .collect();
    let manifest = LangManifest {
        code: cfg.code.to_owned(),
        lt_version: lt_version(),
        inputs,
        tagset_values,
    };
    std::fs::create_dir_all("lang-manifests")?;
    let path = format!("lang-manifests/{}.json", cfg.code);
    std::fs::write(&path, serde_json::to_string_pretty(&manifest)? + "\n")?;
    println!(
        "wrote {path}: {} inputs, lt_version {}",
        manifest.inputs.len(),
        manifest.lt_version
    );
    Ok(())
}

// The manifest's types live in the library crate, which reads what this writes.
use rusty_lang_tool::{
    Artifact as WebAsset, LanguageEntry as WebLang, Manifest as WebManifestJson,
    Variant as WebVariant,
};

/// Compress `src` into both `out_dir/<base>.gz` and `out_dir/<base>.br`, returning the manifest entry
/// (per-variant hash + size, plus the raw size). `None` if `src` is absent (an optional artifact like a
/// language with no disambig).
///
/// **Incremental, per variant:** a previously-emitted `<base>.{gz,br}` newer than `src` is reused (just
/// re-hashed) instead of recompressed. Best-compression gzip *and* brotli over the full artifact set
/// take minutes, so this keeps a re-run after `pnpm run dev` to seconds when nothing changed. The raw
/// source is read only when at least one variant is stale.
fn encode_asset(src: &str, out_dir: &Path, base: &str) -> Result<Option<WebAsset>> {
    let Ok(src_meta) = std::fs::metadata(src) else {
        return Ok(None);
    };
    let gz_asset = format!("{base}.gz");
    let br_asset = format!("{base}.br");
    let gz_dst = out_dir.join(&gz_asset);
    let br_dst = out_dir.join(&br_asset);
    let need_gz = !is_up_to_date(&gz_dst, &src_meta);
    let need_br = !is_up_to_date(&br_dst, &src_meta);
    let raw = if need_gz || need_br {
        Some(std::fs::read(src)?)
    } else {
        None
    };
    Ok(Some(WebAsset {
        gzip: emit_variant(gz_asset, &gz_dst, need_gz, raw.as_deref(), gzip_bytes)?,
        brotli: Some(emit_variant(
            br_asset,
            &br_dst,
            need_br,
            raw.as_deref(),
            brotli_bytes,
        )?),
        raw_bytes: src_meta.len(),
    }))
}

/// Write (or reuse) one compressed variant and return its manifest entry. When `stale`, `raw` is
/// recompressed and written; otherwise the cached file on disk is re-read and re-hashed.
fn emit_variant(
    asset: String,
    dst: &Path,
    stale: bool,
    raw: Option<&[u8]>,
    compress: impl Fn(&[u8]) -> Result<Vec<u8>>,
) -> Result<WebVariant> {
    let bytes = if stale {
        let comp = compress(raw.context("source not read though variant is stale")?)?;
        std::fs::write(dst, &comp)?;
        comp
    } else {
        std::fs::read(dst)?
    };
    let (sha256, len) = sha256_bytes(&bytes);
    Ok(WebVariant {
        asset,
        sha256,
        bytes: len,
    })
}

/// Best-compression gzip of `raw` (the Reliable track's encoding).
fn gzip_bytes(raw: &[u8]) -> Result<Vec<u8>> {
    use std::io::Write as _;

    use flate2::{Compression, write::GzEncoder};
    let mut encoder = GzEncoder::new(Vec::new(), Compression::best());
    encoder.write_all(raw)?;
    Ok(encoder.finish()?)
}

/// Brotli quality for the Fast track. **10, not 11, deliberately:** q11's exhaustive match search is
/// pathologically slow on the large high-entropy taggers (the ~100 MB `ru` tagger alone took minutes
/// at q11 and blew the release job's CI timeout), while costing only ~1 MB over q10 on that file. q10
/// keeps essentially all the win — ~41% smaller than gzip vs q11's ~45% — at a fraction of the time.
const BROTLI_QUALITY: u32 = 10;
/// Brotli window (lgwin); 22 is the format max and what browser decoders assume.
const BROTLI_WINDOW: u32 = 22;

/// Quality-[`BROTLI_QUALITY`] Brotli of `raw` (the Fast track's encoding) at the [`BROTLI_WINDOW`]-bit window.
fn brotli_bytes(raw: &[u8]) -> Result<Vec<u8>> {
    use std::io::Write as _;
    let mut out = Vec::new();
    {
        let mut writer =
            brotli::CompressorWriter::new(&mut out, 4096, BROTLI_QUALITY, BROTLI_WINDOW);
        writer.write_all(raw)?;
    } // CompressorWriter flushes the brotli stream on drop
    Ok(out)
}

/// True iff `dst` exists and was modified no earlier than `src` (so its cached gzip is still current).
fn is_up_to_date(dst: &Path, src_meta: &std::fs::Metadata) -> bool {
    let (Ok(dst_meta), Ok(src_mtime)) = (std::fs::metadata(dst), src_meta.modified()) else {
        return false;
    };
    dst_meta
        .modified()
        .is_ok_and(|dst_mtime| dst_mtime >= src_mtime)
}

/// Hex SHA-256 + length of an in-memory buffer (the compressed-asset analogue of [`sha256_file`]).
fn sha256_bytes(bytes: &[u8]) -> (String, u64) {
    use std::fmt::Write as _;

    use sha2::{Digest, Sha256};
    let hash = Sha256::digest(bytes);
    let hex = hash.iter().fold(String::with_capacity(64), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    });
    (hex, bytes.len() as u64)
}

/// Package the web demo's per-language `with_native` artifacts: gzip each into `out` and emit
/// `web-artifacts.json` (the browser's integrity manifest). Skips any language whose required
/// artifacts aren't built, so it works on a partial `resources/` (e.g. CI building one matrix leg).
/// One artifact to compress in [`web_manifest`]'s parallel pass. `code == None` marks the shared
/// `segment.srx`; otherwise it's the owning language. A required artifact's absence drops its whole
/// language (the checker can't run without it); an optional one's absence just omits it.
struct EncodeTask {
    code: Option<&'static str>,
    /// Logical artifact key in the manifest (`tagger.rkyv`), and the per-language `files` map key.
    name: &'static str,
    required: bool,
    /// Flat asset base name (`segment.srx`, `en-tagger.rkyv`) → `<base>.gz` / `<base>.br`.
    base: String,
    src: String,
}

#[allow(clippy::too_many_lines)] // one cohesive job: enumerate tasks → compress in parallel → assemble
fn web_manifest(out: &Path, langs: &[String]) -> Result<()> {
    use std::collections::{BTreeMap, BTreeSet};

    use rayon::prelude::*;

    std::fs::create_dir_all(out)?;

    // An empty `--langs` means "every built language"; otherwise validate the requested subset.
    if let Some(unknown) = langs.iter().find(|c| rlt_lang::config(c).is_none()) {
        bail!(
            "unknown language code `{unknown}` (known: {})",
            rlt_lang::known()
        );
    }
    let wanted = |code: &str| langs.is_empty() || langs.iter().any(|c| c == code);

    // 1. Enumerate every (source, flat-base) compression task: the one shared segment.srx, then each
    //    wanted language's tagger + grammar (required by `with_native`) and disambig + confusion +
    //    synth + compound rule (optional).
    let mut tasks = vec![EncodeTask {
        code: None,
        name: "segment.srx",
        required: true,
        base: "segment.srx".to_owned(),
        src: rlt_lang::LANGUAGES[0].segment_srx_path().to_owned(),
    }];
    for cfg in rlt_lang::LANGUAGES.iter().filter(|c| wanted(c.code)) {
        let code = cfg.code;
        for (name, required, src) in [
            ("tagger.rkyv", true, cfg.tagger_path()),
            ("grammar.rkyv", true, cfg.grammar_blob_path()),
            ("disambig.rkyv", false, cfg.disambig_path()),
            // L3 confusion model (en/de/ru/fr/es); absent for ar/it.
            ("confusion.rkyv", false, cfg.confusion_path()),
            // Word-form synthesis for `<match postag>` suggestions (de). Only for languages that
            // configure it, so a stale file left in `resources/<code>/` is never shipped.
            ("synth.rkyv", false, cfg.synth_path()),
            // The compound rule's lists (DE_COMPOUNDS, EN_COMPOUNDS, ES_COMPOUNDS), likewise only where ported.
            ("compound-rule.txt", false, cfg.compound_rule_path()),
        ] {
            if (name == "synth.rkyv" && cfg.synth.is_none())
                || (name == "compound-rule.txt" && cfg.compound_rule.is_none())
            {
                continue;
            }
            tasks.push(EncodeTask {
                code: Some(code),
                name,
                required,
                base: format!("{code}-{name}"),
                src,
            });
        }
    }

    // 2. Compress every artifact (gzip + brotli) concurrently. Brotli on the ~100 MB taggers dominates
    //    wall time, so fanning the whole set across cores is what keeps the release job inside its CI
    //    budget. Incremental per-variant caching (see `encode_asset`) still skips unchanged files.
    let assets: Vec<Option<WebAsset>> = tasks
        .par_iter()
        .map(|t| encode_asset(&t.src, out, &t.base))
        .collect::<Result<Vec<_>>>()?;

    // 3. Assemble the manifest. A language missing a *required* artifact is dropped entirely; the shared
    //    srx missing is fatal (nothing can run without it).
    let mut skip: BTreeSet<&str> = BTreeSet::new();
    for (t, asset) in tasks.iter().zip(&assets) {
        if t.required && asset.is_none() {
            match t.code {
                Some(code) => {
                    skip.insert(code);
                }
                None => bail!("{} missing — run `fetch-lt` first", t.src),
            }
        }
    }
    for code in &skip {
        println!("skip {code}: required artifacts not built (run `build-lang --lang {code}`)");
    }

    let mut shared = BTreeMap::new();
    let mut languages: BTreeMap<String, WebLang> = BTreeMap::new();
    for (t, asset) in tasks.into_iter().zip(assets) {
        let Some(asset) = asset else { continue };
        match t.code {
            None => {
                shared.insert(t.name.to_owned(), asset);
            }
            Some(code) if !skip.contains(code) => {
                languages
                    .entry(code.to_owned())
                    .or_insert_with(|| WebLang {
                        label: title_case(
                            rlt_lang::config(code)
                                .expect("code enumerated from LANGUAGES")
                                .name,
                        ),
                        total_bytes: 0,
                        files: BTreeMap::new(),
                    })
                    .files
                    .insert(t.name.to_owned(), asset);
            }
            Some(_) => {} // skipped language — drop its (optional) artifacts too
        }
    }
    // The Reliable (gzip) track's download budget — what the picker shows.
    for lang in languages.values_mut() {
        lang.total_bytes = lang.files.values().map(|a| a.gzip.bytes).sum();
    }

    if languages.is_empty() {
        bail!("no language artifacts built — run `build-lang --lang <code>` first");
    }

    let manifest = WebManifestJson {
        schema_version: 2,
        lt_version: lt_version(),
        shared,
        languages,
    };
    let manifest_path = out.join("web-artifacts.json");
    std::fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest)? + "\n",
    )?;
    // Each artifact emits two files (.gz + .br), so the on-disk asset count is 2× the logical count.
    let logical_assets = manifest
        .languages
        .values()
        .map(|l| l.files.len())
        .sum::<usize>()
        + manifest.shared.len();
    println!(
        "wrote {} + {} assets ({} gz + br pairs, {} languages) to {}",
        manifest_path.display(),
        logical_assets * 2,
        logical_assets,
        manifest.languages.len(),
        out.display(),
    );
    Ok(())
}

/// Capitalise the first ASCII letter of a lower-case language name (`english` → `English`).
fn title_case(s: &str) -> String {
    let mut chars = s.chars();
    chars.next().map_or_else(String::new, |c| {
        c.to_ascii_uppercase().to_string() + chars.as_str()
    })
}

/// Rules firing on more than this fraction of the example corpus are flagged. A wildcarded/over-broad
/// rule fires on a huge slice (the fr `MOTS_MAUX` bug hit 100%, ru `AllCaps` 43%); legit common rules
/// (its/it's, comma rules) sit in the low single digits, so 15% flags only the pathological ones while
/// the ranking still surfaces everything below it for eyeballing.
const FIRING_ANOMALY_FRACTION: f64 = 0.15;

/// Grammar-rule health audit: token-literal fidelity (hard bugs — exits non-zero) + L2 firing-rate
/// anomalies (over-broad rules, informational). See [`Task::AuditRules`].
#[allow(
    clippy::too_many_lines,
    reason = "a flat sequence of audit + reporting steps; rustfmt wrapping pushed it just past 100"
)]
fn audit_rules(cfg: &'static rlt_lang::LangConfig) -> Result<()> {
    use rlt_core::{Engine, GrammarChecker};

    let grammar_xml = cfg.grammar_xml_path();

    // (1) Token-literal fidelity — the converter dropping a `<token>`'s literal (the HELL bug class).
    println!("== token-literal fidelity ==");
    let missing = rlt_convert::token_literal_fidelity(Path::new(&grammar_xml))
        .with_context(|| format!("fidelity audit needs {grammar_xml} (run `fetch-lt`)"))?;
    if missing.is_empty() {
        println!("  OK — every source <token> literal is present in the lowered IR\n");
    } else {
        println!(
            "  {} dropped token literal(s) (each became a wildcard):",
            missing.len()
        );
        for lit in &missing {
            println!("    {lit:?}");
        }
        println!();
    }

    // (2) Firing-rate anomalies — run the L2 IR matcher over the example corpus, count per rule.
    println!("== rule firing rates (L2 IR matcher over the example corpus) ==");
    let engine = rlt_native::NativeEngine::for_lang(cfg).map_err(|e| {
        anyhow::anyhow!("loading {} native engine (build-lang first): {e}", cfg.code)
    })?;
    let ir = rlt_core::IrMatcher::from_rkyv_bytes(&std::fs::read(cfg.grammar_blob_path())?)
        .map_err(|e| anyhow::anyhow!("loading {}: {e}", cfg.grammar_blob_path()))?;

    // Deduped example sentences as the corpus — grammatical-ish text where a sound rule rarely fires.
    let mut sentences: Vec<String> = rlt_convert::extract_examples(Path::new(&grammar_xml))?
        .into_iter()
        .map(|e| e.text)
        .collect();
    sentences.sort();
    sentences.dedup();
    let total = sentences.len();

    // Per rule: how many sentences it fired on (≤ once per sentence) + one sample (sentence, matched text).
    let mut fired: std::collections::HashMap<String, (usize, String)> =
        std::collections::HashMap::new();
    // Rules that produced a no-op suggestion (replacement == the matched text) — the cyclic-correction
    // signature the runtime guard strips. Reported below so the buggy rules can be root-caused.
    let mut noop: std::collections::HashMap<String, (usize, String)> =
        std::collections::HashMap::new();
    for text in &sentences {
        let analysis = engine.analyze(text);
        let mut seen_here = std::collections::HashSet::new();
        for d in ir.grammar_diagnostics(text, &analysis) {
            let matched = text.get(d.span.start..d.span.end).unwrap_or_default();
            if d.suggestions.iter().any(|s| s.replacement == matched) {
                noop.entry(d.code.clone())
                    .or_insert_with(|| (0, format!("{matched:?} in {:?}", truncate(text, 60))))
                    .0 += 1;
            }
            if !seen_here.insert(d.code.clone()) {
                continue; // count a rule at most once per sentence
            }
            let entry = fired
                .entry(d.code.clone())
                .or_insert_with(|| (0, format!("{matched:?} in {:?}", truncate(text, 60))));
            entry.0 += 1;
        }
    }

    let mut ranked: Vec<(&String, usize, &str)> = fired
        .iter()
        .map(|(code, (n, sample))| (code, *n, sample.as_str()))
        .collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));

    println!(
        "  {total} sentences; {} rules fired. Top firing rules:",
        ranked.len()
    );
    let mut anomalies = 0usize;
    for (code, n, sample) in ranked.iter().take(30) {
        #[allow(clippy::cast_precision_loss)]
        let frac = *n as f64 / total.max(1) as f64;
        let flag = if frac >= FIRING_ANOMALY_FRACTION {
            anomalies += 1;
            "  ← ANOMALY"
        } else {
            ""
        };
        println!(
            "    {:<28} {n:>5}  {:>5.1}%  e.g. {sample}{flag}",
            code,
            frac * 100.0
        );
    }
    println!(
        "\n  {anomalies} rule(s) fired on ≥{:.0}% of sentences — eyeball these for over-broad matches.",
        FIRING_ANOMALY_FRACTION * 100.0,
    );

    // (3) Convergence — rules whose suggestion equals the text it replaces. Applying such a "fix"
    // changes nothing, so the diagnostic re-fires: the cyclic-correction class. The runtime guard
    // (`strip_noop_suggestions`) drops these so they can't cycle in the UI, but a rule that emits them
    // is buggy (typically an ignored spacebefore/whitespace constraint firing on already-correct text).
    // This pass formally surfaces *which* rules rather than relying on manual edge-case discovery.
    println!("\n== convergence (no-op suggestions → would-be cyclic corrections) ==");
    if noop.is_empty() {
        println!("  OK — no rule suggested a replacement identical to the text it replaces\n");
    } else {
        let mut ranked_noop: Vec<(&String, usize, &str)> =
            noop.iter().map(|(c, (n, s))| (c, *n, s.as_str())).collect();
        ranked_noop.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        println!(
            "  {} rule(s) produced no-op suggestions on the corpus (the runtime guard drops them, so",
            noop.len(),
        );
        println!("  they cannot cycle in the UI — listed for root-causing):");
        for (code, n, sample) in ranked_noop.iter().take(30) {
            println!("    {code:<28} {n:>5}  e.g. {sample}");
        }
        println!();
    }

    if !missing.is_empty() {
        bail!(
            "{} token literal(s) dropped — see the fidelity report above",
            missing.len()
        );
    }
    Ok(())
}

/// `s` truncated to `max` chars with an ellipsis (for sample output).
fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_owned()
    } else {
        format!("{}…", s.chars().take(max).collect::<String>())
    }
}

/// Compare current upstream inputs to each committed manifest and report per-file drift. Exits
/// non-zero if anything changed since the manifest was written (so CI can gate on it).
fn lang_status(opt_lang: Option<&str>) -> Result<()> {
    let codes: Vec<&str> = match opt_lang {
        Some(l) => vec![l],
        None => configured_langs(),
    };
    let mut drifted = false;
    for code in codes {
        let cfg = lang_cfg(code)?;
        let manifest_path = format!("lang-manifests/{code}.json");
        let Ok(text) = std::fs::read_to_string(&manifest_path) else {
            println!("{code}: no manifest — run `cargo xtask lang-manifest --lang {code}`");
            drifted = true;
            continue;
        };
        let manifest: LangManifest =
            serde_json::from_str(&text).with_context(|| format!("parsing {manifest_path}"))?;
        let pinned = lt_version();
        if pinned == manifest.lt_version {
            println!("{code}: LT {pinned}");
        } else {
            println!(
                "{code}: LT pinned {pinned} ≠ manifest {} — re-validate + re-pin",
                manifest.lt_version
            );
        }
        // Maven-dict languages (en/de/fr/es) keep pos.dict/.info *outside* the LT checkout, so a tree
        // that has only had `fetch-lt` run against it has them absent — which the hash comparison below
        // would otherwise report as MISSING, i.e. phantom upstream drift. Provision first so the report
        // always compares real bytes. (The weekly sync's drift check runs exactly that: `fetch-lt` alone.)
        ensure_pos_dict(cfg)
            .with_context(|| format!("provisioning {code} POS dict before the drift check"))?;

        for (key, path, _feeds, optional) in manifest_inputs(cfg) {
            let current = sha256_file(&path).map(|(s, _)| s);
            let recorded = manifest.inputs.get(key).and_then(|i| i.sha256.clone());
            match (current.as_deref(), recorded.as_deref()) {
                (Some(c), Some(r)) if c == r => {}
                (Some(c), Some(r)) => {
                    println!("  CHANGED  {key}: {}… → {}…", short_hash(r), short_hash(c));
                    drifted = true;
                }
                (Some(c), None) => {
                    println!("  NEW      {key}: {}… (not in manifest)", short_hash(c));
                    drifted = true;
                }
                (None, Some(r)) => {
                    println!("  MISSING  {key}: was {}…", short_hash(r));
                    drifted = true;
                }
                (None, None) => {
                    if !optional {
                        println!("  ABSENT   {key} (required, not fetched — run `fetch-lt`)");
                    }
                }
            }
        }
    }
    if drifted {
        bail!("upstream drift (or missing manifest) detected — review above");
    }
    println!("all upstream inputs unchanged");
    Ok(())
}

/// Whether a coherence requirement gates CI or is only surfaced for review.
enum Severity {
    /// A genuine wiring gap — the language is not fully incorporated; fails the build.
    Required,
    /// A soft expectation a language may legitimately not meet (e.g. ru has L3 enabled but no
    /// precision/recall floor — its corpus is too small); surfaced as a warning, never fatal.
    Recommended,
}

/// One coherence requirement evaluated for one language: `result` is `Ok` if the site includes the
/// language, or `Err(fix-hint)` describing exactly what to add.
struct Check {
    /// Short label of the validated site.
    label: &'static str,
    /// Whether a failure gates CI.
    severity: Severity,
    /// `Ok(())` if the language is wired into this site, else `Err(hint)`.
    result: Result<(), String>,
}

impl Check {
    fn new(label: &'static str, severity: Severity, ok: bool, hint: String) -> Self {
        Self {
            label,
            severity,
            result: if ok { Ok(()) } else { Err(hint) },
        }
    }
    fn required(label: &'static str, ok: bool, hint: String) -> Self {
        Self::new(label, Severity::Required, ok, hint)
    }
    fn recommended(label: &'static str, ok: bool, hint: String) -> Self {
        Self::new(label, Severity::Recommended, ok, hint)
    }
}

/// Report `LangConfig` statics declared in rlt-lang but never appended to `LANGUAGES`;
/// returns how many were found (each counts as a required coherence failure).
///
/// This is the one partial-language failure nothing else can see. [`lang_coherence`]'s per-language
/// loop iterates `LANGUAGES`, so a config missing from it is invisible there; `config()`/`known()`
/// derive from the same list, so the language simply does not exist at runtime; and the compiler
/// says nothing, because a `pub static` in a library crate is reachable API and so is never
/// `dead_code`. The result would be a fully-written language config, a green build, and a checker
/// that has never heard of the language.
///
/// Checked by source text rather than by a test inside rlt-lang: Rust has no reflection, so no test
/// in that crate can enumerate statics that nothing references.
fn report_orphan_lang_configs() -> Result<usize> {
    let src = std::fs::read_to_string("crates/rlt-lang/src/lib.rs")
        .context("reading crates/rlt-lang/src/lib.rs")?;
    let listed = src
        .split_once("pub static LANGUAGES:")
        .and_then(|(_, rest)| rest.split_once(';'))
        .map(|(list, _)| list.to_owned())
        .unwrap_or_default();
    let orphans: Vec<&str> = src
        .lines()
        .filter_map(|l| {
            let name = l.strip_prefix("pub static ")?.split_once(": LangConfig")?.0;
            (!listed.contains(&format!("&{name}"))).then_some(name)
        })
        .collect();
    if let Some(first) = orphans.first() {
        println!(
            "\u{2717} LangConfig static(s) not in LANGUAGES: {} — append `&{first}` to `pub static LANGUAGES` in crates/rlt-lang/src/lib.rs\n",
            orphans.join(", "),
        );
    } else {
        println!("\u{2713} no orphan LangConfig statics\n");
    }
    Ok(orphans.len())
}

/// Whether `crates/rlt-lang/src/priority_tables.rs` is what `gen-priorities` writes for the pinned
/// LT version; skipped (with a note) when the LT checkout is not there.
fn report_priority_table() -> Result<usize> {
    if !Path::new(LT_CHECKOUT).exists() {
        println!(
            "- rule-priority table not checked: no LT checkout (run `cargo xtask fetch-lt`)\n"
        );
        return Ok(0);
    }
    let want = priorities::generate(Path::new(LT_CHECKOUT), LT_VERSION)?;
    let have = std::fs::read_to_string(priorities::OUT).unwrap_or_default();
    if want == have {
        println!("\u{2713} rule-priority table matches LT {LT_VERSION}\n");
        Ok(0)
    } else {
        println!(
            "\u{2717} {} differs from LT {LT_VERSION}: run `cargo xtask gen-priorities`\n",
            priorities::OUT
        );
        Ok(1)
    }
}

/// Verify every configured language is wired into the non-Rust / cross-file sites that can't derive
/// from [`rlt_lang::LANGUAGES`]. Required failures gate CI; recommended ones only warn. (Sites that
/// *can* derive — the CLI/xtask error strings, the fuzz rotation, the nightly oracle matrix — aren't
/// checked here because they're generated from the canonical list and so can't drift in the first place.)
fn lang_coherence() -> Result<()> {
    let oracle = std::fs::read_to_string("crates/rlt-cli/tests/oracle.rs")
        .context("reading crates/rlt-cli/tests/oracle.rs")?;
    let morfologik = std::fs::read_to_string("crates/rlt-morfologik/src/lib.rs")
        .context("reading crates/rlt-morfologik/src/lib.rs")?;

    let count = rlt_lang::LANGUAGES.len();
    println!(
        "language coherence — {count} configured: {}\n",
        rlt_lang::known()
    );

    let mut failures = 0usize;

    failures += report_orphan_lang_configs()?;
    failures += report_priority_table()?;

    for cfg in rlt_lang::LANGUAGES {
        let code = cfg.code;
        let mut checks = vec![
            Check::required(
                "manifest",
                Path::new(&format!("lang-manifests/{code}.json")).exists(),
                format!(
                    "run `cargo xtask lang-manifest --lang {code}` to write lang-manifests/{code}.json"
                ),
            ),
            Check::required(
                "sparse-checkout path",
                SPARSE_PATHS.contains(&cfg.lt_sparse_path().as_str()),
                format!(
                    "add {:?} to SPARSE_PATHS in xtask/src/main.rs",
                    cfg.lt_sparse_path()
                ),
            ),
            Check::required(
                "morfologik dict test",
                morfologik.contains(&format!("fn reads_real_languagetool_{}_dict", cfg.name)),
                format!(
                    "add `reads_real_languagetool_{}_dict` to crates/rlt-morfologik/src/lib.rs",
                    cfg.name
                ),
            ),
        ];

        // Native L2 oracle. English's grammar path is exercised by the nlprule + IR-matcher pair rather
        // than a `<code>_native_reproduces_examples` test, so it has its own expectation.
        if code == "en" {
            checks.push(Check::required(
                "native oracle test",
                oracle.contains("fn nlprule_baseline_reproduces_examples")
                    && oracle.contains("fn ir_matcher_reproduces_examples"),
                "restore en's nlprule_baseline_reproduces_examples + ir_matcher_reproduces_examples in crates/rlt-cli/tests/oracle.rs".to_owned(),
            ));
        } else {
            checks.push(Check::required(
                "native oracle test",
                oracle.contains(&format!("fn {code}_native_reproduces_examples")),
                format!(
                    "add `{code}_native_reproduces_examples` to crates/rlt-cli/tests/oracle.rs"
                ),
            ));
        }

        // L3 confusion — only languages that enable it must be buildable; the scored floor is a soft
        // expectation (ru enables L3 but its corpus is too small for a meaningful precision/recall floor).
        if cfg.sources.confusion {
            checks.push(Check::required(
                "L3 confusion build",
                code == "en" || confusion_corpus(code).is_some(),
                format!("add a `{code}` arm to confusion_corpus() in xtask/src/main.rs"),
            ));
            let l3_test = if code == "en" {
                "l3_confusion_precision_recall".to_owned()
            } else {
                format!("{code}_l3_confusion_precision_recall")
            };
            checks.push(Check::recommended(
                "L3 oracle floor",
                oracle.contains(&format!("fn {l3_test}")),
                format!("add `{l3_test}` to crates/rlt-cli/tests/oracle.rs, or accept no floor (tiny corpus)"),
            ));
        }

        let lang_failed = checks
            .iter()
            .any(|c| matches!(c.severity, Severity::Required) && c.result.is_err());
        println!(
            "{} {code} ({})",
            if lang_failed { '✗' } else { '✓' },
            cfg.name
        );
        for c in &checks {
            match (&c.result, &c.severity) {
                (Ok(()), _) => println!("    PASS  {}", c.label),
                (Err(hint), Severity::Required) => {
                    println!("    FAIL  {} — {hint}", c.label);
                    failures += 1;
                }
                (Err(hint), Severity::Recommended) => println!("    WARN  {} — {hint}", c.label),
            }
        }
        println!();
    }

    if failures > 0 {
        bail!("{failures} required coherence check(s) failed — a language is not fully wired in");
    }
    println!("all required coherence checks passed");
    Ok(())
}

/// Leipzig Corpora Collection — a clean, fetchable German news corpus (tagged sentences) used as the
/// L3 n-gram source. LanguageTool's own German n-grams are a Java Lucene index (no Rust reader), and
/// our English L3 already uses a non-LT corpus (Norvig), so a non-LT German corpus is consistent.
const LEIPZIG_DE_URL: &str =
    "https://downloads.wortschatz-leipzig.de/corpora/deu_news_2021_1M.tar.gz";

/// Leipzig Russian news corpus — the L3 n-gram source for Russian (no prebuilt LT n-grams exist for
/// ru; LT ships tuned Lucene n-grams only for en/de/fr/es).
const LEIPZIG_RU_URL: &str =
    "https://downloads.wortschatz-leipzig.de/corpora/rus_news_2022_1M.tar.gz";

/// Leipzig fallback corpora for French / Spanish (used only if the JVM/lt-ngrams path is unavailable).
const LEIPZIG_FR_URL: &str =
    "https://downloads.wortschatz-leipzig.de/corpora/fra_news_2022_1M.tar.gz";
const LEIPZIG_ES_URL: &str =
    "https://downloads.wortschatz-leipzig.de/corpora/spa_news_2022_1M.tar.gz";

/// LanguageTool's own tuned n-gram datasets (Java Lucene indexes). The preferred L3 source — extracted
/// to TSV via `tools/NgramDump.java`; far better recall than Leipzig (more coverage + the confusion
/// `factor` thresholds were calibrated against them). LT publishes these for en/de/fr/es only. ~1.6–1.8
/// GB each; build-time only.
const LT_NGRAM_DE_URL: &str = "https://languagetool.org/download/ngram-data/ngrams-de-20150819.zip";
const LT_NGRAM_FR_URL: &str = "https://languagetool.org/download/ngram-data/ngrams-fr-20150913.zip";
const LT_NGRAM_ES_URL: &str = "https://languagetool.org/download/ngram-data/ngrams-es-20150915.zip";

/// The n-gram corpora for a non-English L3 confusion build: `(LanguageTool tuned n-grams or `None`,
/// Leipzig fallback)`. de/fr/es have LT's own tuned Lucene n-grams (best recall); ru has Leipzig only.
/// `None` for a language with no L3 build configured (English builds via the dedicated Norvig path).
/// The single source of truth for "which non-en languages can build L3" — the coherence checker reads it.
fn confusion_corpus(code: &str) -> Option<(Option<&'static str>, &'static str)> {
    match code {
        "de" => Some((Some(LT_NGRAM_DE_URL), LEIPZIG_DE_URL)),
        "fr" => Some((Some(LT_NGRAM_FR_URL), LEIPZIG_FR_URL)),
        "es" => Some((Some(LT_NGRAM_ES_URL), LEIPZIG_ES_URL)),
        "ru" => Some((None, LEIPZIG_RU_URL)),
        _ => None,
    }
}

/// Whether `build-confusion` can build an L3 model for `code`: English from Norvig's counts, the
/// others from [`confusion_corpus`].
fn has_confusion_build(code: &str) -> bool {
    code == "en" || confusion_corpus(code).is_some()
}

/// Build English's L3 confusion model from Norvig's counts using the native tagger when available,
/// falling back to the legacy nlprule-backed `rlt-cli build-confusion` command otherwise.
fn build_confusion_en() -> Result<()> {
    let cfg = lang_cfg("en")?;
    if Path::new(&cfg.tagger_path()).exists() {
        build_confusion_from_counts(
            cfg,
            &format!("{NGRAM_DIR}/count_1w.txt"),
            &format!("{NGRAM_DIR}/count_2w.txt"),
        )
    } else {
        run("cargo", &["run", "-p", "rlt-cli", "--", "build-confusion"])
    }
}

/// Build a compact quantized bigram `spell-lm.rkyv` for contextual L1 spelling reranking.
#[allow(clippy::too_many_lines)]
fn build_spell_lm(
    cfg: &'static rlt_lang::LangConfig,
    max_unigrams: usize,
    max_bigrams: usize,
    out_override: Option<&Path>,
) -> Result<()> {
    use std::cmp::Reverse;
    use std::collections::{BinaryHeap, HashMap};
    use std::io::{BufRead, BufReader};

    let (uni_path, bi_path) = if cfg.code == "en" {
        (
            format!("{NGRAM_DIR}/count_1w.txt"),
            format!("{NGRAM_DIR}/count_2w.txt"),
        )
    } else {
        (
            format!("resources/{}/ngrams/count_1w.txt", cfg.code),
            format!("resources/{}/ngrams/count_2w.txt", cfg.code),
        )
    };
    let out_path = out_override.map_or_else(
        || std::path::PathBuf::from(format!("resources/{}/spell-lm.rkyv", cfg.code)),
        Path::to_path_buf,
    );

    let mut uni_counts: HashMap<String, u64> = HashMap::new();
    let uf = BufReader::new(
        std::fs::File::open(&uni_path).with_context(|| format!("opening {uni_path}"))?,
    );
    for line in uf.lines() {
        let line = line?;
        let Some((word, cnt_str)) = line.split_once('\t') else {
            continue;
        };
        if word.is_empty() || !word.chars().all(char::is_alphabetic) {
            continue;
        }
        let Ok(cnt) = cnt_str.trim().parse::<u64>() else {
            continue;
        };
        *uni_counts.entry(word.to_lowercase()).or_insert(0) += cnt;
    }
    let mut uni_vec: Vec<(String, u64)> = uni_counts.into_iter().collect();
    uni_vec.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    uni_vec.truncate(max_unigrams);

    let mut vocab: Vec<String> = Vec::with_capacity(uni_vec.len());
    let mut unigrams: Vec<u8> = Vec::with_capacity(uni_vec.len());
    let mut word_to_id: HashMap<String, u32> = HashMap::with_capacity(uni_vec.len());
    for (i, (w, c)) in uni_vec.into_iter().enumerate() {
        let id = u32::try_from(i).context("vocab exceeds u32")?;
        word_to_id.insert(w.clone(), id);
        vocab.push(w);
        unigrams.push(rlt_ir::quantize_ngram_count(c));
    }

    // Aggregate lowercase bigrams restricted to `word_to_id`, then keep top `max_bigrams`.
    let mut bi_counts: HashMap<(u32, u32), u64> = HashMap::new();
    let bf = BufReader::new(
        std::fs::File::open(&bi_path).with_context(|| format!("opening {bi_path}"))?,
    );
    for line in bf.lines() {
        let line = line?;
        let Some((pair, cnt_str)) = line.split_once('\t') else {
            continue;
        };
        let Some((w1, w2)) = pair.split_once(' ') else {
            continue;
        };
        if w2.contains(' ') {
            continue;
        }
        let Some(&id1) = word_to_id.get(&w1.to_lowercase()) else {
            continue;
        };
        let Some(&id2) = word_to_id.get(&w2.to_lowercase()) else {
            continue;
        };
        let Ok(cnt) = cnt_str.trim().parse::<u64>() else {
            continue;
        };
        *bi_counts.entry((id1, id2)).or_insert(0) += cnt;
    }

    let mut heap: BinaryHeap<Reverse<(u64, u32, u32)>> =
        BinaryHeap::with_capacity(max_bigrams.min(bi_counts.len()) + 1);
    for ((a, b), c) in bi_counts {
        if max_bigrams == 0 {
            break;
        }
        if heap.len() < max_bigrams {
            heap.push(Reverse((c, a, b)));
        } else if heap.peek().is_some_and(|top| c > top.0.0) {
            heap.pop();
            heap.push(Reverse((c, a, b)));
        }
    }
    let mut bigrams: Vec<(u32, u32, u8)> = heap
        .into_iter()
        .map(|Reverse((c, a, b))| (a, b, rlt_ir::quantize_ngram_count(c)))
        .collect();
    bigrams.sort_unstable_by_key(|&(a, b, _)| (a, b));

    let model = rlt_ir::SpellLmModel {
        vocab,
        unigrams,
        bigrams,
    };
    let bytes = rlt_ir::serialize_spell_lm(&model)?;
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&out_path, &bytes)?;
    println!(
        "wrote {} ({} KiB raw, {} vocab, {} bigrams)",
        out_path.display(),
        bytes.len() / 1024,
        model.vocab.len(),
        model.bigrams.len()
    );
    Ok(())
}

/// Build a language's L3 confusion model, dispatching by language. de/fr/es have LanguageTool's own
/// tuned Lucene n-grams (best recall, via the JVM extractor) with a Leipzig fallback; ru uses Leipzig
/// only (no LT n-grams exist for it). `source == "leipzig"` forces the corpus path (no JVM).
fn build_confusion(cfg: &'static rlt_lang::LangConfig, source: &str) -> Result<()> {
    let (lt_ngram_url, leipzig_url) = confusion_corpus(cfg.code)
        .with_context(|| format!("no L3 confusion build configured for {:?}", cfg.code))?;
    if source != "leipzig" {
        if let Some(url) = lt_ngram_url {
            match build_confusion_lt_ngrams(cfg, url) {
                Ok(()) => return Ok(()),
                Err(e) => println!("lt-ngrams source unavailable ({e}) — falling back to Leipzig"),
            }
        }
    }
    build_confusion_leipzig(cfg, leipzig_url)
}

/// Build the model from already-counted Norvig-format TSVs, using the native engine's POS tags.
fn build_confusion_from_counts(
    cfg: &'static rlt_lang::LangConfig,
    count_1w: &str,
    count_2w: &str,
) -> Result<()> {
    let confusion_sets = format!("{}/confusion_sets.txt", cfg.lt_resource_dir());
    let engine = rlt_native::NativeEngine::from_paths(
        cfg,
        Path::new(cfg.segment_srx_path()),
        &std::path::PathBuf::from(cfg.tagger_path()),
        None,
        None,
        None,
    )
    .map_err(|e| anyhow::anyhow!("loading {} native engine: {e}", cfg.code))?;
    let out = cfg.confusion_path();
    let report = rlt_convert::build_confusion_model(
        Path::new(&confusion_sets),
        Path::new(count_1w),
        Path::new(count_2w),
        Path::new(&out),
        |w| engine.pos_tags(w),
    )?;
    println!(
        "wrote {out}: {} pairs, {} bigrams",
        report.pairs, report.bigrams
    );
    Ok(())
}

/// L3 source: LanguageTool's own (Lucene) n-grams for `cfg`, downloaded from `url` and dumped to TSV
/// by the JVM extractor. Generic over the language (the Lucene index is laid out under `cfg.lt_module`).
fn build_confusion_lt_ngrams(cfg: &'static rlt_lang::LangConfig, url: &str) -> Result<()> {
    if Command::new("java").arg("-version").output().is_err() {
        bail!("no JDK on PATH (needed to read LT's Lucene n-grams)");
    }
    let dir = format!("{}/ngrams", cfg.resource_dir());
    std::fs::create_dir_all(&dir)?;
    // The dumped counts are all the model needs from the index: when both are present (resumed, or
    // restored from a CI cache), skip the 1.6-1.8 GB download, the extraction and the dump.
    let count_1w = format!("{dir}/count_1w.txt");
    let count_2w = format!("{dir}/count_2w.txt");
    let cached = |p: &str| Path::new(p).metadata().is_ok_and(|m| m.len() > 0);
    if cached(&count_1w) && cached(&count_2w) {
        return build_confusion_from_counts(cfg, &count_1w, &count_2w);
    }

    // 1. Fetch + extract LT's 1-gram and 2-gram Lucene indexes (resumable; ~1.6–1.8 GB).
    let index_dir = format!("{dir}/lt-index");
    if !Path::new(&format!("{index_dir}/{lt}/2grams", lt = cfg.lt_module)).exists() {
        let zip = format!("{dir}/lt-ngrams.zip");
        fetch_if_absent(&zip, url)?;
        let one = format!("{}/1grams/*", cfg.lt_module);
        let two = format!("{}/2grams/*", cfg.lt_module);
        run("unzip", &["-o", "-q", &zip, &one, &two, "-d", &index_dir])?;
    }

    // 2. Compile the extractor (if needed), fetching the Lucene 6.x jars (read the 2015 5.0 index).
    if !Path::new("tools/out/NgramDump.class").exists() {
        std::fs::create_dir_all("tools/lib")?;
        for jar in ["lucene-core", "lucene-backward-codecs"] {
            fetch_if_absent(
                &format!("tools/lib/{jar}-6.6.6.jar"),
                &format!(
                    "https://repo1.maven.org/maven2/org/apache/lucene/{jar}/6.6.6/{jar}-6.6.6.jar"
                ),
            )?;
        }
        std::fs::create_dir_all("tools/out")?;
        run(
            "javac",
            &[
                "-cp",
                "tools/lib/*",
                "-d",
                "tools/out",
                "tools/NgramDump.java",
            ],
        )?;
    }
    // 3. Dump each index to a Norvig-format TSV.
    {
        let cp = "tools/lib/*:tools/out";
        run(
            "java",
            &[
                "-cp",
                cp,
                "NgramDump",
                &format!("{index_dir}/{}/1grams", cfg.lt_module),
                &count_1w,
            ],
        )?;
        run(
            "java",
            &[
                "-cp",
                cp,
                "NgramDump",
                &format!("{index_dir}/{}/2grams", cfg.lt_module),
                &count_2w,
            ],
        )?;
    }

    build_confusion_from_counts(cfg, &count_1w, &count_2w)
}

/// L3 source: a Leipzig corpus counted in pure Rust (no JVM). Lower recall than LT's tuned n-grams.
fn build_confusion_leipzig(cfg: &'static rlt_lang::LangConfig, url: &str) -> Result<()> {
    let dir = format!("{}/ngrams", cfg.resource_dir());
    std::fs::create_dir_all(&dir)?;
    let sentences = format!("{dir}/sentences.txt");
    if !Path::new(&sentences).exists() {
        let tar = format!("{dir}/leipzig.tar.gz");
        fetch_if_absent(&tar, url)?;
        // The plain `*-sentences.txt` (`id<TAB>sentence`) is present in every Leipzig corpus; the
        // counter strips any `|TAG` itself, so tagged sentences aren't needed.
        run(
            "tar",
            &[
                "xzf",
                &tar,
                "-C",
                &dir,
                "--strip-components=1",
                "--wildcards",
                "*-sentences.txt",
            ],
        )?;
        let extracted = std::fs::read_dir(&dir)?
            .filter_map(std::result::Result::ok)
            .map(|e| e.path())
            .find(|p| p.to_string_lossy().ends_with("-sentences.txt"))
            .context("Leipzig tar had no *-sentences.txt")?;
        std::fs::rename(extracted, &sentences)?;
    }
    let words = confusion_words(&format!("{}/confusion_sets.txt", cfg.lt_resource_dir()))?;
    let count_1w = format!("{dir}/count_1w.txt");
    let count_2w = format!("{dir}/count_2w.txt");
    count_corpus(&sentences, &words, &count_1w, &count_2w)?;
    build_confusion_from_counts(cfg, &count_1w, &count_2w)
}

/// The lower-cased word set of a `confusion_sets.txt` (the prune set for n-gram counting).
fn confusion_words(confusion_sets: &str) -> Result<std::collections::HashSet<String>> {
    let text = std::fs::read_to_string(confusion_sets)
        .with_context(|| format!("reading {confusion_sets}"))?;
    let mut words = std::collections::HashSet::new();
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        // Format: `a -> b; factor` or `a; b; factor` — collect the word tokens before the `;`.
        let head = line.split(';').next().unwrap_or("");
        for w in head.split("->").flat_map(|s| s.split_whitespace()) {
            words.insert(w.trim().to_lowercase());
        }
    }
    Ok(words)
}

/// Stream Leipzig tagged sentences (`id⇥word|POS word|POS …`), counting unigrams (all) + bigrams that
/// touch a confusion word, writing Norvig-format TSVs (`word⇥count`, `w1 w2⇥count`).
fn count_corpus(
    sentences: &str,
    confusion_words: &std::collections::HashSet<String>,
    out_1w: &str,
    out_2w: &str,
) -> Result<()> {
    use std::collections::HashMap;
    use std::io::{BufRead, BufReader, BufWriter, Write};

    let reader = BufReader::new(std::fs::File::open(sentences)?);
    let mut uni: HashMap<String, u32> = HashMap::new();
    let mut bi: HashMap<String, u32> = HashMap::new();
    for line in reader.lines() {
        let line = line?;
        let Some((_, rest)) = line.split_once('\t') else {
            continue;
        };
        let mut prev: Option<String> = None;
        for tok in rest.split(' ') {
            let word = tok.split('|').next().unwrap_or(tok);
            if word.is_empty() {
                continue;
            }
            let w = word.to_lowercase();
            *uni.entry(w.clone()).or_default() += 1;
            if let Some(p) = prev.take() {
                if confusion_words.contains(&p) || confusion_words.contains(&w) {
                    *bi.entry(format!("{p} {w}")).or_default() += 1;
                }
            }
            prev = Some(w);
        }
    }
    // count_1w: prune to count ≥ 2 to bound the file (singletons add only noise).
    let mut w1 = BufWriter::new(std::fs::File::create(out_1w)?);
    for (w, c) in &uni {
        if *c >= 2 {
            writeln!(w1, "{w}\t{c}")?;
        }
    }
    let mut w2 = BufWriter::new(std::fs::File::create(out_2w)?);
    for (g, c) in &bi {
        writeln!(w2, "{g}\t{c}")?;
    }
    println!(
        "counted {} unigrams, {} confusion-touching bigrams",
        uni.len(),
        bi.len()
    );
    Ok(())
}

/// Download `url` to `dest` unless a non-empty file is already there (resumable).
fn fetch_if_absent(dest: &str, url: &str) -> Result<()> {
    if Path::new(dest).exists() && std::fs::metadata(dest)?.len() > 0 {
        println!("{dest} exists — skipping download (resume)");
    } else {
        run(
            "curl",
            &[
                "--fail",
                "--retry",
                "5",
                "--retry-connrefused",
                "-sSL",
                "-o",
                dest,
                url,
            ],
        )?;
        println!("fetched {dest}");
    }
    Ok(())
}

/// Parse `remap.awk`'s stdout into `(inflected, lemma, tag)` triples — tab-separated, exactly three
/// non-empty fields (awk occasionally emits a stray blank line).
fn parse_triples(text: &str) -> Vec<(String, String, String)> {
    text.lines().filter_map(split_triple).collect()
}

/// Read an LT supplement file (`added.txt`/`removed.txt`) into triples, skipping `#` comments + blanks.
fn read_triple_file(path: &str) -> Result<Vec<(String, String, String)>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    Ok(text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .filter_map(split_triple)
        .collect())
}

/// Like [`read_triple_file`] but returns an empty vec if the file is absent (not every language ships
/// every supplement).
fn read_triple_file_opt(path: &str) -> Result<Vec<(String, String, String)>> {
    if Path::new(path).exists() {
        read_triple_file(path)
    } else {
        Ok(Vec::new())
    }
}

/// Split one tab-separated line into a non-empty `(inflected, lemma, tag)` triple, or `None`.
fn split_triple(line: &str) -> Option<(String, String, String)> {
    let mut f = line.split('\t');
    match (f.next(), f.next(), f.next()) {
        (Some(i), Some(l), Some(t)) if !i.is_empty() && !t.is_empty() => {
            Some((i.to_owned(), l.to_owned(), t.to_owned()))
        }
        _ => None,
    }
}

/// Run an external command, inheriting stdio, failing loudly on non-zero exit.
pub(crate) fn run(program: &str, args: &[&str]) -> Result<()> {
    println!("$ {program} {}", args.join(" "));
    let status = Command::new(program)
        .args(args)
        .status()
        .with_context(|| format!("spawning `{program}` (is it installed?)"))?;
    if !status.success() {
        bail!("`{program}` exited with {status}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lang_codes_json_is_a_parseable_array_of_the_canonical_codes() {
        // The `lang-codes --json` output the nightly matrix consumes via `fromJSON` must round-trip
        // to exactly the canonical codes.
        let codes = rlt_lang::LANGUAGES
            .iter()
            .map(|c| c.code)
            .collect::<Vec<_>>();
        let json = serde_json::to_string(&codes).unwrap();
        let parsed: Vec<String> = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, codes);
    }

    #[test]
    fn sparse_paths_cover_every_configured_language() {
        // The one in-binary const the checker can't make underivable: prove it stays in lockstep.
        for cfg in rlt_lang::LANGUAGES {
            assert!(
                SPARSE_PATHS.contains(&cfg.lt_sparse_path().as_str()),
                "SPARSE_PATHS missing the {} sparse-checkout path",
                cfg.code,
            );
        }
    }

    #[test]
    fn known_lists_exactly_the_canonical_codes() {
        let expected = rlt_lang::LANGUAGES
            .iter()
            .map(|c| c.code)
            .collect::<Vec<_>>()
            .join(", ");
        assert_eq!(rlt_lang::known(), expected);
    }
}
