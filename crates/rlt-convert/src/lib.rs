//! Offline LanguageTool → `rlt-ir` converter.
//!
//! The piece the plan identifies as the heart of the project (and what rotted in nlprule). The
//! pipeline:
//! 1. **Preprocess** — expand LT's internal-DTD general entities and strip the DOCTYPE so the XML
//!    is standalone (quick_xml does not expand DTD entities).
//! 2. **Deserialize** — parse `grammar.xml` into the typed tree generated from LT's own schemas
//!    (`src/lt_schema.rs`, produced by `cargo xtask gen-schema`).
//! 3. **Lower** — walk categories → rule(group)s into [`rlt_ir::Rule`]s, mapping `<filter>` (and
//!    not-yet-supported constructs) to [`rlt_ir::Construct::Opaque`] so coverage is countable.
//! 4. **Serialize** — write the IR as a zero-copy `rkyv` blob the runtime views without parsing.
//!
//! The full token *matching semantics* are built out in M4; M1 establishes the structural spine
//! and the headline coverage metric.

#![forbid(unsafe_code)]

mod disambig;
mod lt_schema;

pub use disambig::{
    DEFAULT_DISAMBIGUATION, DisambigReport, convert_disambiguation,
    convert_disambiguation_with_multiwords, lower_disambiguation, parse_multiwords,
};
pub use rlt_morfologik::{DictMeta, Encoder, parse_info, read_triples};

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use regex::Regex;
use rlt_ir::{
    BackRef, BackRefSynth, Case, ChunkPat, Construct, ExceptionPat, ExceptionScope, RefToken, Rule,
    RuleDetails, SugPart, Suggestion, TokenPat, UnifyFeatureDef,
};
use xsd_parser_types::quick_xml::{DeserializeSync, SliceReader, XmlReader};

use lt_schema::{pattern, rules};

/// Default location of LT's English `grammar.xml` after `cargo xtask fetch-lt`.
pub const DEFAULT_GRAMMAR: &str = rlt_lang::lt_rules_path!("en", "grammar.xml");
/// Default output path for the compiled runtime artifact (English; see `rlt_lang` for per-language).
pub const DEFAULT_OUT: &str = rlt_lang::artifact_path!("en", "grammar.rkyv");
/// Default location of LanguageTool's English confusion sets after `cargo xtask fetch-lt`.
pub const DEFAULT_CONFUSION_SETS: &str = rlt_lang::lt_resource_path!("en", "confusion_sets.txt");
/// Default location of Norvig's unigram counts after `cargo xtask fetch-ngrams`.
pub const DEFAULT_UNIGRAMS: &str = "resources/ngrams/count_1w.txt";
/// Default location of Norvig's bigram counts after `cargo xtask fetch-ngrams`.
pub const DEFAULT_BIGRAMS: &str = "resources/ngrams/count_2w.txt";
/// Default output path for the compiled L3 confusion model (English).
pub const DEFAULT_CONFUSION_OUT: &str = rlt_lang::artifact_path!("en", "confusion.rkyv");

/// Counts from building the L3 confusion model.
#[derive(Debug, Clone, Copy, Default)]
pub struct ConfusionReport {
    /// Easily-confused pairs parsed from `confusion_sets.txt`.
    pub pairs: usize,
    /// Bigrams retained after pruning to confusion words.
    pub bigrams: usize,
}

/// Build the L3 confusion model: parse LanguageTool's confusion sets, prune Norvig's unigram and
/// bigram counts to those touching a confusion word, and serialize to an rkyv artifact at `out`.
///
/// # Errors
/// Returns an error if any input file is missing/unreadable or the artifact cannot be written.
pub fn build_confusion_model(
    confusion_sets: &Path,
    unigrams: &Path,
    bigrams: &Path,
    out: &Path,
    pos_tags: impl Fn(&str) -> Vec<String>,
) -> Result<ConfusionReport> {
    let bigrams_path = bigrams.display().to_string();
    let pairs = parse_confusion_sets(confusion_sets)?;

    // The set of confusion words to prune the n-grams against.
    let words: std::collections::HashSet<String> = pairs
        .iter()
        .flat_map(|p| [p.a.clone(), p.b.clone()])
        .collect();

    let unigrams = prune_unigrams(unigrams, &words)
        .with_context(|| format!("reading {}", unigrams.display()))?;
    let Bigrams {
        counts: bigrams,
        left_pos,
        right_pos,
    } = prune_bigrams(bigrams, &words, &pos_tags)
        .with_context(|| format!("reading {}", bigrams.display()))?;

    // A model with confusion pairs but no bigrams contributes zero L3 recall — it's always the
    // symptom of a broken n-gram input (e.g. a download that saved an HTML error page). Fail loudly
    // here rather than writing a useless artifact that fails cryptically far downstream in the oracle.
    if !pairs.is_empty() && bigrams.is_empty() {
        bail!(
            "confusion model has {} pairs but 0 bigrams — the n-gram counts at {bigrams_path} are empty or malformed",
            pairs.len(),
        );
    }

    let report = ConfusionReport {
        pairs: pairs.len(),
        bigrams: bigrams.len(),
    };
    let model = intern_confusion(pairs, &unigrams, &bigrams, &left_pos, &right_pos);
    // Compact columnar/varint encoding (not rkyv): ~22% smaller brotli'd, and the runtime fully
    // deserializes anyway, so there is no zero-copy benefit to preserve. See `rlt_ir::serialize_confusion`.
    let bytes = rlt_ir::serialize_confusion(&model);
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    std::fs::write(out, &bytes).with_context(|| format!("writing {}", out.display()))?;
    tracing::info!(pairs = report.pairs, bigrams = report.bigrams, out = %out.display(), "wrote confusion model");
    Ok(report)
}

/// Intern every word/POS string from the count tables into a single frequency-ranked `vocab`, then
/// re-express each count entry as `u32` indices into it (the tagger's side-table trick). Hot tokens
/// get the lowest indices and each table is sorted, so the artifact gzips well and the runtime can
/// binary-search bigrams without a string-keyed hash map.
fn intern_confusion(
    pairs: Vec<rlt_ir::ConfusionPair>,
    unigrams: &[(String, u32)],
    bigrams: &[(String, String, u32)],
    left_pos: &[(String, String, u32)],
    right_pos: &[(String, String, u32)],
) -> rlt_ir::ConfusionModel {
    use std::collections::HashMap;
    let mut freq: HashMap<&str, u64> = HashMap::new();
    for (w, _) in unigrams {
        *freq.entry(w.as_str()).or_default() += 1;
    }
    for (a, b, _) in bigrams.iter().chain(left_pos).chain(right_pos) {
        *freq.entry(a.as_str()).or_default() += 1;
        *freq.entry(b.as_str()).or_default() += 1;
    }

    let mut vocab: Vec<String> = freq.keys().map(|s| (*s).to_owned()).collect();
    vocab.sort_unstable_by(|a, b| {
        freq[b.as_str()]
            .cmp(&freq[a.as_str()])
            .then_with(|| a.cmp(b))
    });
    let idx: HashMap<&str, u32> = vocab
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), u32::try_from(i).unwrap_or(u32::MAX)))
        .collect();

    let mut unigrams: Vec<(u32, u32)> = unigrams
        .iter()
        .map(|(w, c)| (idx[w.as_str()], *c))
        .collect();
    unigrams.sort_unstable();
    let intern3 = |t: &[(String, String, u32)]| -> Vec<(u32, u32, u32)> {
        let mut v: Vec<(u32, u32, u32)> = t
            .iter()
            .map(|(a, b, c)| (idx[a.as_str()], idx[b.as_str()], *c))
            .collect();
        v.sort_unstable();
        v
    };
    rlt_ir::ConfusionModel {
        pairs,
        unigrams,
        bigrams: intern3(bigrams),
        left_pos: intern3(left_pos),
        right_pos: intern3(right_pos),
        vocab,
    }
}

/// Parse `confusion_sets.txt` into [`rlt_ir::ConfusionPair`]s. Lines are `a; b; factor` (symmetric)
/// or `a -> b; factor` (directional), with `#` comments; multi-word entries are skipped.
fn parse_confusion_sets(path: &Path) -> Result<Vec<rlt_ir::ConfusionPair>> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut pairs = Vec::new();
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let symmetric = !line.contains("->");
        let fields: Vec<String> = line
            .replace("->", ";")
            .split(';')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();
        let [a, b, factor] = &fields[..] else {
            continue;
        };
        if a.contains(' ') || b.contains(' ') {
            continue; // single-word confusion pairs only
        }
        let Ok(factor) = factor.parse::<f32>() else {
            continue;
        };
        pairs.push(rlt_ir::ConfusionPair {
            a: a.to_lowercase(),
            b: b.to_lowercase(),
            factor,
            symmetric,
        });
    }
    Ok(pairs)
}

/// Keep `word\tcount` unigram lines whose word is a confusion word (lower-cased).
fn prune_unigrams(
    path: &Path,
    words: &std::collections::HashSet<String>,
) -> Result<Vec<(String, u32)>> {
    let text = std::fs::read_to_string(path)?;
    let mut out = Vec::new();
    for line in text.lines() {
        let Some((w, c)) = line.split_once('\t') else {
            continue;
        };
        let w = w.to_lowercase();
        if words.contains(&w) {
            if let Ok(count) = c.trim().parse::<u32>() {
                out.push((w, count));
            }
        }
    }
    Ok(out)
}

/// The pruned bigrams plus the POS-context aggregations derived from them, as un-interned string
/// components (`build_confusion_model` interns them into the artifact's shared vocab).
struct Bigrams {
    /// `(w1, w2, count)`.
    counts: Vec<(String, String, u32)>,
    /// `(left_pos, member, count)`.
    left_pos: Vec<(String, String, u32)>,
    /// `(member, right_pos, count)`.
    right_pos: Vec<(String, String, u32)>,
}

/// Keep `"w1 w2"\tcount` bigram lines touching a confusion word, and aggregate POS-context counts:
/// when the member is on the right, accumulate the left word's primary POS; when on the left,
/// the right word's primary POS. `pos_tags` is cached so each neighbour is tagged once.
fn prune_bigrams(
    path: &Path,
    words: &std::collections::HashSet<String>,
    pos_tags: &impl Fn(&str) -> Vec<String>,
) -> Result<Bigrams> {
    use std::collections::HashMap;
    let text = std::fs::read_to_string(path)?;
    let mut out = Vec::new();
    let mut left_pos: HashMap<(String, String), u32> = HashMap::new();
    let mut right_pos: HashMap<(String, String), u32> = HashMap::new();
    let mut pos_cache: HashMap<String, Option<String>> = HashMap::new();
    let mut primary_pos = |w: &str| -> Option<String> {
        pos_cache
            .entry(w.to_owned())
            .or_insert_with(|| pos_tags(w).into_iter().next())
            .clone()
    };

    for line in text.lines() {
        let Some((gram, c)) = line.split_once('\t') else {
            continue;
        };
        let gram = gram.to_lowercase();
        let Some((w1, w2)) = gram.split_once(' ') else {
            continue;
        };
        let (w1, w2) = (w1.to_owned(), w2.to_owned());
        if !(words.contains(&w1) || words.contains(&w2)) {
            continue;
        }
        let Ok(count) = c.trim().parse::<u32>() else {
            continue;
        };
        if words.contains(&w2) {
            if let Some(p1) = primary_pos(&w1) {
                let e = left_pos.entry((p1, w2.clone())).or_default();
                *e = e.saturating_add(count);
            }
        }
        if words.contains(&w1) {
            if let Some(p2) = primary_pos(&w2) {
                let e = right_pos.entry((w1.clone(), p2)).or_default();
                *e = e.saturating_add(count);
            }
        }
        out.push((w1, w2, count));
    }
    Ok(Bigrams {
        counts: out,
        left_pos: left_pos.into_iter().map(|((p, m), c)| (p, m, c)).collect(),
        right_pos: right_pos.into_iter().map(|((m, p), c)| (m, p, c)).collect(),
    })
}

/// Outcome of a conversion run: the counts the converter prints and the oracle later tracks.
#[derive(Debug, Clone, Copy, Default)]
pub struct ConversionReport {
    /// Total rules parsed from the LT source.
    pub rules_total: usize,
    /// Rules whose pattern contains at least one [`rlt_ir::Construct::Opaque`] node.
    pub rules_opaque: usize,
}

impl ConversionReport {
    /// Fraction of rules fully represented by typed (non-`Opaque`) constructs, in `[0.0, 1.0]`.
    #[must_use]
    #[allow(
        clippy::cast_precision_loss,
        reason = "rule counts are in the thousands; far below f64's 2^52 exact-integer range"
    )]
    pub fn covered_fraction(&self) -> f64 {
        if self.rules_total == 0 {
            return 1.0;
        }
        let covered = self.rules_total - self.rules_opaque;
        covered as f64 / self.rules_total as f64
    }
}

/// Convert a LanguageTool `grammar.xml` at `grammar_path` into an rkyv artifact at `out`.
///
/// # Errors
/// Returns an error if the grammar file is missing, fails to parse, or the artifact cannot be
/// serialized or written.
pub fn convert(grammar_path: &Path, out: &Path) -> Result<ConversionReport> {
    let doc = parse_grammar(grammar_path)?;
    let rules = lower_document(&doc);
    let rules_opaque = rules.iter().filter(|r| r.is_opaque()).count();
    let report = ConversionReport {
        rules_total: rules.len(),
        rules_opaque,
    };

    let bytes = rlt_ir::serialize_rules(&rules).map_err(|e| anyhow!("rkyv serialize: {e}"))?;
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    std::fs::write(out, &bytes).with_context(|| format!("writing {}", out.display()))?;

    tracing::info!(
        rules = report.rules_total,
        opaque = report.rules_opaque,
        bytes = bytes.len(),
        out = %out.display(),
        "wrote rkyv artifact",
    );
    Ok(report)
}

/// Read, entity-expand and deserialize a `grammar.xml` into the typed tree.
fn parse_grammar(grammar_path: &Path) -> Result<rules::RulesElementType> {
    let raw = std::fs::read_to_string(grammar_path)
        .with_context(|| format!("reading {}", grammar_path.display()))?;
    let xml = expand_entities(&raw, grammar_path.parent())
        .with_context(|| format!("preprocessing {}", grammar_path.display()))?;
    let mut reader = SliceReader::new(&xml).with_error_info();
    DeserializeSync::deserialize(&mut reader)
        .map_err(|e| anyhow!("deserializing {}: {e:?}", grammar_path.display()))
}

/// A bundled `<example>` sentence: the differential-oracle unit. Positive examples carry the
/// expected `corrections` and a `marker` span; negative examples have neither.
#[derive(Debug, Clone)]
pub struct Example {
    /// The rule (or enclosing group) the example belongs to.
    pub rule_id: String,
    /// The plain sentence, with `<marker>` tags removed.
    pub text: String,
    /// Byte span of the marked (erroneous) region within [`text`](Self::text), if any.
    pub marker: Option<(usize, usize)>,
    /// Expected correction alternatives (from `correction="a|b"`); empty for negative examples.
    pub corrections: Vec<String>,
    /// Index of the owning rule in the rule list [`convert`] writes (same traversal and filters).
    pub rule_index: usize,
    /// LanguageTool's full rule id, `ID[n]` with `n` the rule's 1-based position in its
    /// `<rulegroup>` (`ID[1]` for a standalone rule): what LT's `getFullId()` reports.
    pub full_id: String,
}

/// Extract every `<example>` sentence from a LanguageTool `grammar.xml` — the oracle corpus.
///
/// # Errors
/// Returns an error if the grammar file is missing or fails to parse.
pub fn extract_examples(grammar_path: &Path) -> Result<Vec<Example>> {
    let doc = parse_grammar(grammar_path)?;
    let unifications = collect_unifications(&doc);
    let phrases = collect_phrases(&doc, &unifications);
    let mut out = Vec::new();
    // Walks rules exactly like `lower_document`, so `rule_index` lines up with the artifact.
    let mut rule_index = 0;
    for item in &doc.content {
        let rules::RulesElementTypeContent::Category(cat) = item else {
            continue;
        };
        if !category_enabled(cat) {
            continue;
        }
        for c in &cat.content {
            match c {
                rules::CategoryElementTypeContent::Rule(r) if rule_enabled(r.default.as_ref()) => {
                    let owner = RuleRef {
                        index: rule_index,
                        full_id: format!("{}[1]", r.id.as_deref().unwrap_or("<anon>")),
                    };
                    collect_examples(r, None, &owner, &mut out);
                    rule_index += lower_rule(r, None, &[], None, &phrases, &unifications).len();
                }
                rules::CategoryElementTypeContent::Rulegroup(g)
                    if group_enabled(g.default.as_ref()) =>
                {
                    // Group-level antipatterns aren't needed to count emitted rule variants,
                    // because only `<pattern>` `<phraseref>` expansion duplicates rules.
                    // LT numbers group members by position, disabled ones included.
                    for (n, r) in g.rule.iter().enumerate() {
                        if !rule_enabled(r.default.as_ref()) {
                            continue;
                        }
                        let owner = RuleRef {
                            index: rule_index,
                            full_id: format!("{}[{}]", g.id, n + 1),
                        };
                        collect_examples(r, Some(&g.id), &owner, &mut out);
                        rule_index += lower_rule(
                            r,
                            Some(&g.id),
                            &[],
                            g.url.as_deref(),
                            &phrases,
                            &unifications,
                        )
                        .len();
                    }
                }
                // Disabled rules/groups don't fire by default — exclude their examples too.
                _ => {}
            }
        }
    }
    Ok(out)
}

/// Where an example's owning rule sits: its artifact index and LT full id.
struct RuleRef {
    index: usize,
    full_id: String,
}

/// Gather the `<example>`s of a single `<rule>` into `out`.
fn collect_examples(
    r: &rules::RuleElementType,
    group_id: Option<&str>,
    owner: &RuleRef,
    out: &mut Vec<Example>,
) {
    let rule_id =
        r.id.clone()
            .or_else(|| group_id.map(str::to_owned))
            .unwrap_or_else(|| "<anon>".to_owned());
    for c in &r.content {
        if let rules::RuleElementTypeContent::Example(ex) = c {
            out.push(lower_example(&rule_id, owner, ex));
        }
    }
}

/// Reconstruct an example's plain text and marker span from its mixed content.
fn lower_example(rule_id: &str, owner: &RuleRef, ex: &rules::ExampleElementType) -> Example {
    let corrections = ex
        .correction
        .as_deref()
        .map(|c| c.split('|').map(str::to_owned).collect())
        .unwrap_or_default();

    let mut text = ex
        .text_before
        .as_ref()
        .map_or_else(String::new, |t| t.0.clone());
    let mut marker = None;
    for item in &ex.content {
        // `ExampleElementTypeContent` has a single `Marker` variant, so this is irrefutable.
        let rules::ExampleElementTypeContent::Marker(m) = item;
        let start = text.len();
        text.push_str(&m.value.content);
        marker = Some((start, text.len()));
        if let Some(after) = &m.text_after {
            text.push_str(&after.0);
        }
    }

    Example {
        rule_id: rule_id.to_owned(),
        text,
        marker,
        corrections,
        rule_index: owner.index,
        full_id: owner.full_id.clone(),
    }
}

/// Top-level `<unification feature="…">` definitions: `feature -> [(type_name, TokenPat)]`.
pub(crate) type Unifications = HashMap<String, Vec<(String, TokenPat)>>;

/// Named `<phrase>` definitions (`id` → alternative lowered construct sequences), for resolving
/// `<phraseref>` (including multi-alternative `<includephrases>` phrases).
type Phrases = HashMap<String, Vec<Vec<Construct>>>;

/// Walk the parsed document into a flat list of lowered rules.
fn lower_document(doc: &rules::RulesElementType) -> Vec<Rule> {
    let unifications = collect_unifications(doc);
    let phrases = collect_phrases(doc, &unifications);
    let picky = |t: Option<&rules::Tags>| matches!(t, Some(rules::Tags::Picky));
    // `Language.getRulePriority` by the rule's (or its group's) id and its category; tags add up
    // over category, group and rule (`PatternRuleHandler.java:773-776`).
    let prioritized = |mut rule: Rule, cat: &rules::CategoryElementType, picky: bool| {
        rule.priority = rlt_lang::rule_priority(&doc.lang, &rule.id, &cat.id);
        if picky {
            rule.priority = rule.priority.saturating_add(rlt_lang::PICKY_OFFSET);
        }
        rule
    };
    let mut out = Vec::new();
    for item in &doc.content {
        let rules::RulesElementTypeContent::Category(cat) = item else {
            continue; // <unification> / <phrases> at the top level carry no rules.
        };
        if !category_enabled(cat) {
            continue;
        }
        for c in &cat.content {
            match c {
                rules::CategoryElementTypeContent::Rule(r) if rule_enabled(r.default.as_ref()) => {
                    let is_picky = picky(cat.tags.as_ref()) || picky(r.tags.as_ref());
                    out.extend(
                        lower_rule(r, None, &[], None, &phrases, &unifications)
                            .into_iter()
                            .map(|rule| prioritized(rule, cat, is_picky)),
                    );
                }
                rules::CategoryElementTypeContent::Rulegroup(g)
                    if group_enabled(g.default.as_ref()) =>
                {
                    // Group-level antipatterns apply to every member rule.
                    let group_aps: Vec<Vec<Construct>> = g
                        .antipattern
                        .iter()
                        .flat_map(|a| lower_antipattern(a, &phrases, &unifications))
                        .collect();
                    out.extend(
                        g.rule
                            .iter()
                            .filter(|r| rule_enabled(r.default.as_ref()))
                            .flat_map(|r| {
                                let is_picky = picky(cat.tags.as_ref())
                                    || picky(g.tags.as_ref())
                                    || picky(r.tags.as_ref());
                                lower_rule(
                                    r,
                                    Some(&g.id),
                                    &group_aps,
                                    g.url.as_deref(),
                                    &phrases,
                                    &unifications,
                                )
                                .into_iter()
                                .map(move |rule| prioritized(rule, cat, is_picky))
                            }),
                    );
                }
                // `default="off"`/`"temp_off"` rules and groups are disabled in LT — skip them.
                _ => {}
            }
        }
    }
    out
}

/// Collect all top-level `<unification feature="…">` definitions.
fn collect_unifications(doc: &rules::RulesElementType) -> Unifications {
    let mut unifications = Unifications::new();
    for item in &doc.content {
        if let rules::RulesElementTypeContent::Unification(u) = item {
            let equivs = u
                .equivalence
                .iter()
                .map(|eq| (eq.type_.clone(), lower_token(&eq.token, false)))
                .collect();
            unifications.insert(u.feature.clone(), equivs);
        }
    }
    unifications
}

/// Collect all top-level `<phrases>`/`<phrase>` definitions, resolving `<includephrases>` refs.
fn collect_phrases(doc: &rules::RulesElementType, unifications: &Unifications) -> Phrases {
    let mut raw: HashMap<String, &pattern::PhraseElementType> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    for item in &doc.content {
        if let rules::RulesElementTypeContent::Phrases(ps) = item {
            for p in &ps.phrase {
                raw.insert(p.id.clone(), p);
                order.push(p.id.clone());
            }
        }
    }
    let mut resolved = Phrases::new();
    let mut visiting = HashSet::new();
    for id in &order {
        resolve_phrase(id, &raw, unifications, &mut visiting, &mut resolved);
    }
    resolved
}

fn resolve_phrase<'a>(
    id: &'a str,
    raw: &HashMap<String, &'a pattern::PhraseElementType>,
    unifications: &Unifications,
    visiting: &mut HashSet<&'a str>,
    resolved: &mut Phrases,
) -> Vec<Vec<Construct>> {
    if let Some(cached) = resolved.get(id) {
        return cached.clone();
    }
    let Some(&p) = raw.get(id) else {
        return vec![vec![Construct::Unsupported {
            kind: "phraseref".to_owned(),
        }]];
    };
    if !visiting.insert(id) {
        return vec![vec![Construct::Unsupported {
            kind: "phraseref".to_owned(),
        }]];
    }
    let mut seqs: Vec<Vec<Construct>> = vec![Vec::new()];
    for c in &p.content {
        match c {
            pattern::PhraseElementTypeContent::Token(t) => {
                let mut one = Vec::new();
                push_token(t, &mut one, false);
                append_seq(&mut seqs, &one);
            }
            pattern::PhraseElementTypeContent::And(a) => {
                let mut one = Vec::new();
                push_and(a, &mut one, false);
                append_seq(&mut seqs, &one);
            }
            pattern::PhraseElementTypeContent::Unify(u) => {
                lower_unify(u, &mut seqs, &Phrases::new(), unifications, false);
            }
            pattern::PhraseElementTypeContent::Includephrases(inc) => {
                let mut alts = Vec::new();
                for pref in &inc.phraseref {
                    alts.extend(resolve_phrase(
                        &pref.idref,
                        raw,
                        unifications,
                        visiting,
                        resolved,
                    ));
                }
                if alts.is_empty() {
                    append_one(
                        &mut seqs,
                        Construct::Unsupported {
                            kind: "includephrases".to_owned(),
                        },
                    );
                } else {
                    append_alts(&mut seqs, &alts);
                }
            }
        }
    }
    visiting.remove(id);
    resolved.insert(id.to_owned(), seqs.clone());
    seqs
}

/// Append a single construct to every active alternative sequence.
fn append_one(seqs: &mut [Vec<Construct>], c: Construct) {
    if let Some((last, rest)) = seqs.split_last_mut() {
        for seq in rest {
            seq.push(c.clone());
        }
        last.push(c);
    }
}

/// Append a fixed construct slice to every active alternative sequence.
fn append_seq(seqs: &mut Vec<Vec<Construct>>, items: &[Construct]) {
    for seq in seqs {
        seq.extend(items.iter().cloned());
    }
}

/// Expand `seqs` by Cartesian product with `alts` (preserving LT's expansion order).
fn append_alts(seqs: &mut Vec<Vec<Construct>>, alts: &[Vec<Construct>]) {
    if alts.is_empty() {
        return;
    }
    if alts.len() == 1 {
        append_seq(seqs, &alts[0]);
        return;
    }
    let mut expanded = Vec::with_capacity(seqs.len().saturating_mul(alts.len()));
    for alt in alts {
        for base in seqs.iter() {
            let mut combined = base.clone();
            combined.extend(alt.iter().cloned());
            expanded.push(combined);
        }
    }
    *seqs = expanded;
}

/// LT's "smart" `<regexp>` mode (the default): a space outside `[...]` matches any run of
/// whitespace, no-break spaces included (`PatternRuleHandler.replaceSpacesInRegex`, v6.8).
fn smart_regexp_spaces(regex: &str) -> String {
    let mut out = String::with_capacity(regex.len());
    let mut in_bracket = false;
    for c in regex.chars() {
        match c {
            '[' => in_bracket = true,
            ']' => in_bracket = false,
            _ => {}
        }
        if c == ' ' && !in_bracket {
            out.push_str("(?:[\\s\u{00A0}\u{202F}]+)");
        } else {
            out.push(c);
        }
    }
    out
}

/// Whether a `<category>` is enabled: LT disables every rule of a `default="off"` category
/// (`JLanguageTool`'s `isCategoryDisabled`, v6.8).
fn category_enabled(cat: &rules::CategoryElementType) -> bool {
    !matches!(cat.default, Some(rules::CategoryDefaultType::Off))
}

/// Whether a `<rule>` is enabled (not `default="off"`/`"temp_off"`).
fn rule_enabled(default: Option<&rules::RuleDefaultType>) -> bool {
    !matches!(
        default,
        Some(rules::RuleDefaultType::Off | rules::RuleDefaultType::TempOff)
    )
}

/// Whether a `<rulegroup>` is enabled (not `default="off"`/`"temp_off"`).
fn group_enabled(default: Option<&rules::RulegroupDefaultType>) -> bool {
    !matches!(
        default,
        Some(rules::RulegroupDefaultType::Off | rules::RulegroupDefaultType::TempOff)
    )
}

/// The first corrected `<example>` as (wrong sentence, corrected sentence), marker tags removed.
///
/// The XML reader trims whitespace at the edges of the `<marker>` text, so `Spiel<marker> weil</marker>`
/// arrives as `Spiel` + `weil`; a space is put back where two word characters would otherwise touch.
fn example_pair(ex: &rules::ExampleElementType) -> Option<(String, String)> {
    let fix = ex
        .correction
        .as_deref()?
        .split('|')
        .next()?
        .trim()
        .to_owned();
    if fix.is_empty() {
        return None;
    }
    let glue = |a: &str, b: &str| {
        a.chars().last().is_some_and(char::is_alphanumeric)
            && b.chars().next().is_some_and(char::is_alphanumeric)
    };
    let before = ex.text_before.as_ref().map_or("", |t| t.0.as_str());
    let [rules::ExampleElementTypeContent::Marker(m)] = ex.content.as_slice() else {
        return None;
    };
    let marked = m.value.content.trim();
    let after = m.text_after.as_ref().map_or("", |t| t.0.as_str());
    let sp1 = if glue(before, marked) { " " } else { "" };
    let sp2 = if glue(marked, after) { " " } else { "" };
    let sp1f = if glue(before, &fix) { " " } else { "" };
    let sp2f = if glue(&fix, after) { " " } else { "" };
    Some((
        format!("{before}{sp1}{marked}{sp2}{after}"),
        format!("{before}{sp1f}{fix}{sp2f}{after}"),
    ))
}

/// Lower one `<rule>`; anonymous rules inside a `<rulegroup>` inherit the group id and its
/// `group_antipatterns`. Emits one `Rule` per expanded `<includephrases>` alternative.
fn lower_rule(
    r: &rules::RuleElementType,
    group_id: Option<&str>,
    group_antipatterns: &[Vec<Construct>],
    group_url: Option<&str>,
    phrases: &Phrases,
    unifications: &Unifications,
) -> Vec<Rule> {
    let id =
        r.id.clone()
            .or_else(|| group_id.map(str::to_owned))
            .unwrap_or_else(|| "<anon>".to_owned());

    let mut patterns: Vec<Vec<Construct>> = vec![Vec::new()];
    let mut message = String::new();
    let mut suggestions = Vec::new();
    let mut antipatterns: Vec<Vec<Construct>> = group_antipatterns.to_vec();
    let mut details = RuleDetails {
        url: group_url.map(str::to_owned),
        ..RuleDetails::default()
    };
    // `<message suppress_misspelled>` also covers the `<suggestion>`s that follow it in the rule.
    let mut rule_suppress = false;
    for c in &r.content {
        match c {
            rules::RuleElementTypeContent::Url(u) => {
                let u = u.trim();
                if !u.is_empty() {
                    details.url = Some(u.to_owned());
                }
            }
            rules::RuleElementTypeContent::Example(ex) if details.example_wrong.is_none() => {
                if let Some((wrong, right)) = example_pair(ex) {
                    details.example_wrong = Some(wrong);
                    details.example_right = Some(right);
                }
            }
            rules::RuleElementTypeContent::Pattern(p) => {
                let case_sensitive = p.case_sensitive.as_ref().is_some_and(is_yes);
                lower_pattern(
                    &p.content,
                    &mut patterns,
                    phrases,
                    unifications,
                    case_sensitive,
                );
            }
            rules::RuleElementTypeContent::Antipattern(a) => {
                antipatterns.extend(lower_antipattern(a, phrases, unifications));
            }
            rules::RuleElementTypeContent::Filter(f) => append_one(
                &mut patterns,
                Construct::Opaque {
                    class: f.class.clone(),
                    args: f.args.clone(),
                },
            ),
            rules::RuleElementTypeContent::Regexp(re) => append_one(
                &mut patterns,
                Construct::Regexp {
                    pattern: match re.type_ {
                        rules::RegexpType::Smart => smart_regexp_spaces(&re.content),
                        rules::RegexpType::Exact => re.content.clone(),
                    },
                    mark: re.mark.and_then(|m| usize::try_from(m).ok()),
                    case_sensitive: re.case_sensitive.as_ref().is_some_and(is_yes),
                },
            ),
            rules::RuleElementTypeContent::Message(m) => {
                let (text, sugs) = lower_message(m, suggestions.len());
                if message.is_empty() {
                    message = text;
                }
                suggestions.extend(sugs);
                rule_suppress |= m.suppress_misspelled.as_ref().is_some_and(is_yes);
            }
            rules::RuleElementTypeContent::Suggestion(s) => {
                suggestions.push(lower_suggestion(s, rule_suppress));
            }
            // Url/Short/Example are not part of the match-and-suggest path here.
            _ => {}
        }
    }
    patterns
        .into_iter()
        .map(|pattern| Rule {
            id: id.clone(),
            pattern,
            antipatterns: antipatterns.clone(),
            message: message.clone(),
            suggestions: suggestions.clone(),
            priority: 0,
            details: details.clone(),
        })
        .collect()
}

/// Lower an `<antipattern>` into construct lists (the same token vocabulary as a `<pattern>`;
/// `<example>` children are ignored).
fn lower_antipattern(
    a: &rules::AntipatternElementType,
    phrases: &Phrases,
    unifications: &Unifications,
) -> Vec<Vec<Construct>> {
    let cs = a.case_sensitive.as_ref().is_some_and(is_yes);
    let mut seqs = vec![Vec::new()];
    for item in &a.content {
        match item {
            rules::AntipatternElementTypeContent::Token(t) => {
                let mut one = Vec::new();
                push_token(t, &mut one, cs);
                append_seq(&mut seqs, &one);
            }
            rules::AntipatternElementTypeContent::Marker(m) => {
                append_one(&mut seqs, Construct::MarkerStart);
                lower_marker(&m.content, &mut seqs, phrases, unifications, cs);
                append_one(&mut seqs, Construct::MarkerEnd);
            }
            rules::AntipatternElementTypeContent::And(a) => {
                let mut one = Vec::new();
                push_and(a, &mut one, cs);
                append_seq(&mut seqs, &one);
            }
            rules::AntipatternElementTypeContent::Unify(u) => {
                lower_unify(u, &mut seqs, phrases, unifications, cs);
            }
            rules::AntipatternElementTypeContent::Example(_) => {}
        }
    }
    seqs
}

/// Lower a `<message>` into its display text plus the corrections (`<suggestion>`s) it embeds. Inline
/// `<suggestion>`/`<match>` are rendered into the text as `\N` token backreferences (the runtime
/// substitutes them with the matched surface) — otherwise the words are dropped and the message reads
/// "Use  or, in informal register, ." (the mangled-message bug).
/// `first_index` is where the message's suggestions will start in the rule's suggestion list: each
/// inline `<suggestion>` is written as a marker naming its index (see
/// [`rlt_ir::MESSAGE_SUGGESTION_START`]), so the message can show what the suggestion renders.
fn lower_message(m: &rules::MessageElementType, first_index: usize) -> (String, Vec<Suggestion>) {
    let mut text = m
        .text_before
        .as_ref()
        .map_or_else(String::new, |t| t.0.clone());
    let mut suggestions = Vec::new();
    let message_suppress = m.suppress_misspelled.as_ref().is_some_and(is_yes);
    for item in &m.content {
        match item {
            rules::MessageElementTypeContent::Suggestion(s) => {
                text.push(rlt_ir::MESSAGE_SUGGESTION_START);
                text.push_str(&(first_index + suggestions.len()).to_string());
                text.push(rlt_ir::MESSAGE_SUGGESTION_FALLBACK);
                text.push_str(&inline_suggestion(&s.value));
                text.push(rlt_ir::MESSAGE_SUGGESTION_END);
                suggestions.push(lower_suggestion(&s.value, message_suppress));
                if let Some(after) = &s.text_after {
                    text.push_str(&after.0);
                }
            }
            rules::MessageElementTypeContent::Match(mt) => {
                use std::fmt::Write as _;
                let _ = write!(text, "\\{}", mt.value.no);
                if let Some(after) = &mt.text_after {
                    text.push_str(&after.0);
                }
            }
        }
    }
    (text.trim().to_owned(), suggestions)
}

/// Render a message-embedded `<suggestion>` as literal text + `\N` token backreferences (its display
/// form). The precise correction — with case/regex transforms — is carried separately by
/// [`lower_suggestion`]; this is only what the human-readable message shows inline.
fn inline_suggestion(s: &rules::SuggestionElementType) -> String {
    use std::fmt::Write as _;
    let mut out = s
        .text_before
        .as_ref()
        .map_or_else(String::new, |t| t.0.clone());
    for item in &s.content {
        let _ = write!(out, "\\{}", item.match_.value.no);
        if let Some(after) = &item.match_.text_after {
            out.push_str(&after.0);
        }
    }
    out
}

/// Lower a `<suggestion>` into a correction template (literal text + `<match no>` token refs, with
/// optional `regexp_replace`). A `<match>` with a `postag` becomes a [`SugPart::Synth`], which the
/// matcher fills with inflected forms when it has a synthesizer for the language.
///
/// `rule_suppress` is the enclosing `<message suppress_misspelled="yes">`. LT's `PatternRuleHandler`
/// (v6.8) sets it at `<message>` (line 374) and hands `<match>` elements in a suggestion the OR of it
/// and the suggestion's own attribute (lines 381 and 445).
fn lower_suggestion(s: &rules::SuggestionElementType, rule_suppress: bool) -> Suggestion {
    let suppress = rule_suppress || s.suppress_misspelled.as_ref().is_some_and(is_yes);
    let mut parts = Vec::new();
    if let Some(t) = &s.text_before {
        push_text(&mut parts, &t.0);
    }
    for item in &s.content {
        let m = &item.match_.value;
        let transform = match (m.regexp_match.as_ref(), m.regexp_replace.as_ref()) {
            (Some(rm), Some(rr)) => Some((rm.clone(), rr.clone())),
            _ => None,
        };
        let case = map_case(m.case_conversion.as_ref());
        let following = matches!(m.include_skipped, pattern::IncludeSelectorType::Following);
        if following {
            parts.push(SugPart::Skipped {
                no: m.no,
                following,
            });
        } else {
            parts.push(match &m.postag {
                Some(postag) => SugPart::Synth {
                    no: m.no,
                    case,
                    transform,
                    postag: postag.clone(),
                    postag_regexp: is_yes(&m.postag_regexp),
                    postag_replace: m.postag_replace.clone(),
                    lemma: m
                        .text
                        .as_ref()
                        .map(|t| t.0.trim().to_owned())
                        .filter(|l| !l.is_empty()),
                    suppress_misspelled: suppress,
                },
                None => SugPart::Token {
                    no: m.no,
                    case,
                    transform,
                    text: m
                        .text
                        .as_ref()
                        .map(|t| t.0.trim().to_owned())
                        .filter(|t| !t.is_empty()),
                    suppress_misspelled: suppress,
                },
            });
            if matches!(m.include_skipped, pattern::IncludeSelectorType::All) {
                parts.push(SugPart::Skipped {
                    no: m.no,
                    following,
                });
            }
        }
        if let Some(after) = &item.match_.text_after {
            push_text(&mut parts, &after.0);
        }
    }
    Suggestion { parts }
}

/// Append suggestion text, splitting LT's `\N` backreference shorthand (e.g. `\2` or `\12`,
/// equivalent to `<match no="2"/>`) into [`SugPart::Token`] parts and preserving the literal text
/// around them.
fn push_text(parts: &mut Vec<SugPart>, text: &str) {
    let mut literal = String::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.peek() {
                Some(d) if d.is_ascii_digit() => {
                    if !literal.is_empty() {
                        parts.push(SugPart::Text(std::mem::take(&mut literal)));
                    }
                    let mut no = 0usize;
                    while let Some(&d) = chars.peek() {
                        if !d.is_ascii_digit() {
                            break;
                        }
                        no = no
                            .saturating_mul(10)
                            .saturating_add(usize::from(d as u8 - b'0'));
                        chars.next();
                    }
                    parts.push(SugPart::Token {
                        no,
                        case: Case::Keep,
                        transform: None,
                        text: None,
                        suppress_misspelled: false,
                    });
                }
                // `\\` → literal backslash; any other escape → keep the next char literally.
                Some(_) => literal.push(chars.next().unwrap_or('\\')),
                None => literal.push('\\'),
            }
        } else {
            literal.push(c);
        }
    }
    if !literal.is_empty() {
        parts.push(SugPart::Text(literal));
    }
}

/// Map LT's `case_conversion` to the IR [`Case`] (LT's `CaseConversionHelper.convertCase`).
fn map_case(c: Option<&pattern::MatchCaseConversionType>) -> Case {
    use pattern::MatchCaseConversionType as M;
    match c {
        Some(M::Allupper) => Case::Upper,
        Some(M::Alllower) => Case::Lower,
        Some(M::Startupper) => Case::StartUpper,
        Some(M::Startlower) => Case::StartLower,
        Some(M::Firstupper) => Case::FirstUpper,
        Some(M::Preserve) => Case::Preserve,
        _ => Case::Keep,
    }
}

/// Lower the contents of a `<pattern>` into alternative IR construct sequences.
fn lower_pattern(
    content: &[rules::PatternElementTypeContent],
    seqs: &mut Vec<Vec<Construct>>,
    phrases: &Phrases,
    unifications: &Unifications,
    case_sensitive: bool,
) {
    for item in content {
        match item {
            rules::PatternElementTypeContent::Token(t) => {
                let mut one = Vec::new();
                push_token(t, &mut one, case_sensitive);
                append_seq(seqs, &one);
            }
            rules::PatternElementTypeContent::Marker(m) => {
                append_one(seqs, Construct::MarkerStart);
                lower_marker(&m.content, seqs, phrases, unifications, case_sensitive);
                append_one(seqs, Construct::MarkerEnd);
            }
            rules::PatternElementTypeContent::Phraseref(p) => {
                push_phraseref(&p.idref, seqs, phrases);
            }
            rules::PatternElementTypeContent::And(a) => {
                let mut one = Vec::new();
                push_and(a, &mut one, case_sensitive);
                append_seq(seqs, &one);
            }
            rules::PatternElementTypeContent::Or(o) => {
                let mut one = Vec::new();
                push_or(o, &mut one, case_sensitive);
                append_seq(seqs, &one);
            }
            rules::PatternElementTypeContent::Unify(u) => {
                lower_unify(u, seqs, phrases, unifications, case_sensitive);
            }
        }
    }
}

/// Lower the contents of a `<marker>` (the same construct vocabulary as `<pattern>`) into `seqs`.
fn lower_marker(
    content: &[pattern::MarkerElementTypeContent],
    seqs: &mut Vec<Vec<Construct>>,
    phrases: &Phrases,
    unifications: &Unifications,
    case_sensitive: bool,
) {
    for item in content {
        match item {
            pattern::MarkerElementTypeContent::Token(t) => {
                let mut one = Vec::new();
                push_token(t, &mut one, case_sensitive);
                append_seq(seqs, &one);
            }
            pattern::MarkerElementTypeContent::Or(o) => {
                let mut one = Vec::new();
                push_or(o, &mut one, case_sensitive);
                append_seq(seqs, &one);
            }
            pattern::MarkerElementTypeContent::And(a) => {
                let mut one = Vec::new();
                push_and(a, &mut one, case_sensitive);
                append_seq(seqs, &one);
            }
            pattern::MarkerElementTypeContent::Phraseref(p) => {
                push_phraseref(&p.idref, seqs, phrases);
            }
            pattern::MarkerElementTypeContent::Unify(u) => {
                lower_unify(u, seqs, phrases, unifications, case_sensitive);
            }
            pattern::MarkerElementTypeContent::UnifyIgnore(ign) => {
                lower_unify_ignore(ign, seqs, phrases, unifications, case_sensitive);
            }
        }
    }
}

/// Lower a `<unify>` block into `UnifyStart` .. inner constructs .. `UnifyEnd`.
fn lower_unify(
    u: &pattern::UnifyElementType,
    seqs: &mut Vec<Vec<Construct>>,
    phrases: &Phrases,
    unifications: &Unifications,
    case_sensitive: bool,
) {
    let mut features = Vec::new();
    for item in &u.content {
        let pattern::UnifyElementTypeContent::Feature(f) = item else {
            continue;
        };
        let Some(all_equivs) = unifications.get(&f.id) else {
            append_one(
                seqs,
                Construct::Unsupported {
                    kind: "unify".to_owned(),
                },
            );
            return;
        };
        let requested: Vec<&str> = f
            .content
            .iter()
            .filter_map(|tc| match tc {
                pattern::FeatureElementTypeContent::Type(t) => t.id.as_deref(),
            })
            .collect();
        let equivalences = if requested.is_empty() {
            all_equivs.clone()
        } else {
            let mut filtered = Vec::with_capacity(requested.len());
            for req in requested {
                let Some(found) = all_equivs.iter().find(|(name, _)| name == req) else {
                    append_one(
                        seqs,
                        Construct::Unsupported {
                            kind: "unify".to_owned(),
                        },
                    );
                    return;
                };
                filtered.push(found.clone());
            }
            filtered
        };
        features.push(UnifyFeatureDef {
            feature: f.id.clone(),
            equivalences,
        });
    }
    if features.is_empty() {
        append_one(
            seqs,
            Construct::Unsupported {
                kind: "unify".to_owned(),
            },
        );
        return;
    }
    append_one(
        seqs,
        Construct::UnifyStart {
            negate: is_yes(&u.negate),
            features,
        },
    );
    for item in &u.content {
        match item {
            pattern::UnifyElementTypeContent::Feature(_) => {}
            pattern::UnifyElementTypeContent::Token(t) => {
                let mut one = Vec::new();
                push_token(t, &mut one, case_sensitive);
                append_seq(seqs, &one);
            }
            pattern::UnifyElementTypeContent::And(a) => {
                let mut one = Vec::new();
                push_and(a, &mut one, case_sensitive);
                append_seq(seqs, &one);
            }
            pattern::UnifyElementTypeContent::Marker(m) => {
                append_one(seqs, Construct::MarkerStart);
                lower_marker(&m.content, seqs, phrases, unifications, case_sensitive);
                append_one(seqs, Construct::MarkerEnd);
            }
            pattern::UnifyElementTypeContent::UnifyIgnore(ign) => {
                lower_unify_ignore(ign, seqs, phrases, unifications, case_sensitive);
            }
        }
    }
    append_one(seqs, Construct::UnifyEnd);
}

/// Lower `<unify-ignore>` into `UnifyIgnoreStart` .. inner constructs .. `UnifyIgnoreEnd`.
fn lower_unify_ignore(
    ign: &pattern::UnifyIgnoreElementType,
    seqs: &mut Vec<Vec<Construct>>,
    phrases: &Phrases,
    unifications: &Unifications,
    case_sensitive: bool,
) {
    append_one(seqs, Construct::UnifyIgnoreStart);
    for item in &ign.content {
        match item {
            pattern::UnifyIgnoreElementTypeContent::Token(t) => {
                let mut one = Vec::new();
                push_token(t, &mut one, case_sensitive);
                append_seq(seqs, &one);
            }
            pattern::UnifyIgnoreElementTypeContent::And(a) => {
                let mut one = Vec::new();
                push_and(a, &mut one, case_sensitive);
                append_seq(seqs, &one);
            }
            pattern::UnifyIgnoreElementTypeContent::Marker(m) => {
                append_one(seqs, Construct::MarkerStart);
                lower_marker(&m.content, seqs, phrases, unifications, case_sensitive);
                append_one(seqs, Construct::MarkerEnd);
            }
        }
    }
    append_one(seqs, Construct::UnifyIgnoreEnd);
}

/// Resolve a `<phraseref idref="…">` by inlining the named phrase's alternatives (or `Unsupported`
/// if the phrase is undefined).
fn push_phraseref(idref: &str, seqs: &mut Vec<Vec<Construct>>, phrases: &Phrases) {
    match phrases.get(idref) {
        Some(alts) if !alts.is_empty() => append_alts(seqs, alts),
        _ => append_one(
            seqs,
            Construct::Unsupported {
                kind: "phraseref".to_owned(),
            },
        ),
    }
}

/// Push a `<token>` as a construct. A token containing a `<match>` child is a back-reference
/// matcher (its text depends on another matched token, see [`BackRef`]); one this lowering cannot
/// express (several `<match>`es, `setpos`) becomes `Unsupported`, which makes the enclosing rule
/// skip rather than match too loosely.
fn push_token(t: &pattern::TokenElementType, out: &mut Vec<Construct>, case_sensitive: bool) {
    let token = lower_token(t, case_sensitive);
    out.push(match (token_has_match(t), token_back_ref(t)) {
        (false, _) => Construct::Token(token),
        (true, Some(back_ref)) => Construct::RefToken(Box::new(RefToken { token, back_ref })),
        (true, None) => Construct::Unsupported {
            kind: "token-match".to_owned(),
        },
    });
}

/// Whether a `<token>` carries a `<match>` back-reference child.
fn token_has_match(t: &pattern::TokenElementType) -> bool {
    t.content
        .iter()
        .any(|c| matches!(c, pattern::TokenElementTypeContent::Match(_)))
}

/// The back-reference of a `<token>`'s single `<match no="N"/>` child, or `None` if it has none or
/// one we cannot lower: more than one (LT keeps only the last, `XMLRuleHandler.tokenReference`) or
/// `setpos="yes"` (it replaces the token's POS test, `PatternToken.doCompile`).
fn token_back_ref(t: &pattern::TokenElementType) -> Option<BackRef> {
    let mut matches = t.content.iter().filter_map(|c| match c {
        pattern::TokenElementTypeContent::Match(m) => Some(&m.value),
        pattern::TokenElementTypeContent::Exception(_) => None,
    });
    let m = matches.next().filter(|_| matches.next().is_none())?;
    if is_yes(&m.setpos) {
        return None;
    }
    Some(BackRef {
        no: m.no,
        case: map_case(m.case_conversion.as_ref()),
        transform: match (m.regexp_match.as_ref(), m.regexp_replace.as_ref()) {
            (Some(rm), Some(rr)) => Some((rm.clone(), rr.clone())),
            _ => None,
        },
        synth: m.postag.as_ref().map(|postag| BackRefSynth {
            postag: postag.clone(),
            postag_regexp: is_yes(&m.postag_regexp),
            postag_replace: m.postag_replace.clone(),
        }),
    })
}

/// Push an `<or>` as `Construct::Or` (alternatives), or `Unsupported` if any alternative is not a
/// plain token.
fn push_or(o: &pattern::OrElementType, out: &mut Vec<Construct>, case_sensitive: bool) {
    let mut alts = Vec::new();
    for c in &o.content {
        // `OrElementTypeContent` has a single `Token` variant, so this is irrefutable.
        let pattern::OrElementTypeContent::Token(t) = c;
        if token_has_match(t) {
            out.push(Construct::Unsupported {
                kind: "or".to_owned(),
            });
            return;
        }
        alts.push(lower_token(t, case_sensitive));
    }
    out.push(if alts.is_empty() {
        Construct::Unsupported {
            kind: "or".to_owned(),
        }
    } else {
        Construct::Or(alts)
    });
}

/// Push an `<and>` as `Construct::And` (constraints that must all hold), or `Unsupported` if it
/// contains a non-token child (e.g. a nested `<marker>`).
fn push_and(a: &pattern::AndElementType, out: &mut Vec<Construct>, case_sensitive: bool) {
    let mut alts = Vec::new();
    for c in &a.content {
        match c {
            pattern::AndElementTypeContent::Token(t) if !token_has_match(t) => {
                alts.push(lower_token(t, case_sensitive));
            }
            _ => {
                out.push(Construct::Unsupported {
                    kind: "and".to_owned(),
                });
                return;
            }
        }
    }
    out.push(if alts.is_empty() {
        Construct::Unsupported {
            kind: "and".to_owned(),
        }
    } else {
        Construct::And(alts)
    });
}

/// Lower a `<token>`'s declarative attributes, literal/regex text and `<exception>`s;
/// `pattern_case_sensitive` is the enclosing `<pattern>`/`<antipattern>`'s `case_sensitive`.
fn lower_token(t: &pattern::TokenElementType, pattern_case_sensitive: bool) -> TokenPat {
    let excs: Vec<&pattern::ExceptionElementType> = t
        .content
        .iter()
        .filter_map(|c| match c {
            pattern::TokenElementTypeContent::Exception(e) => Some(&e.value),
            pattern::TokenElementTypeContent::Match(_) => None,
        })
        .collect();
    let exceptions_explicit: Vec<Option<bool>> = excs
        .iter()
        .map(|e| e.case_sensitive.as_ref().map(is_yes))
        .collect();
    let mut token = TokenPat {
        text: token_literal(t),
        postag: t.postag.clone(),
        regexp: is_yes(&t.regexp),
        postag_regexp: is_yes(&t.postag_regexp),
        negate_pos: is_yes(&t.negate_pos),
        negate: is_yes(&t.negate),
        inflected: is_yes(&t.inflected),
        min: t.min,
        max: t.max,
        skip: t.skip,
        case_sensitive: false, // resolved below
        space_before: space_before(&t.spacebefore),
        exceptions: excs.into_iter().map(lower_exception).collect(),
        chunk: t
            .chunk
            .as_ref()
            .map(|c| (chunk_tag(c).to_owned(), false))
            .or_else(|| t.chunk_re.clone().map(|tag| (tag, true)))
            .map(|(tag, regexp)| Box::new(ChunkPat { tag, regexp })),
    };
    resolve_case(
        &mut token,
        pattern_case_sensitive,
        t.case_sensitive.as_ref().map(is_yes),
        &exceptions_explicit,
    );
    if t.chunk.is_some() || t.chunk_re.is_some() {
        // The matcher checks `chunk` only on an analysis that has chunk tags; on one without, the
        // constraint is not checked, with one exception kept here: the sentence-start token never
        // carries a chunk tag. LT's chunker skips tokens whose text is empty when it hands its tags
        // back (`EnglishChunker.getAnalyzedTokenReadingsFor`, v6.8 line 170), and SENT_START's text
        // is empty, so a chunk-constrained token never matches it.
        token.exceptions.push(ExceptionPat {
            text: None,
            postag: Some(SENTENCE_START_TAG.to_owned()),
            regexp: false,
            postag_regexp: false,
            negate_pos: false,
            inflected: false,
            negate: false,
            case_sensitive: false,
            scope: ExceptionScope::Current,
            space_before: None,
        });
    }
    token
}

/// The spelling of a `chunk` attribute value, as the schema's deserializer reads it.
fn chunk_tag(c: &pattern::TokenChunkType) -> &'static str {
    use pattern::TokenChunkType as T;
    match c {
        T::BNpSingular => "B-NP-singular",
        T::BNpPlural => "B-NP-plural",
        T::INpSingular => "I-NP-singular",
        T::INpPlural => "I-NP-plural",
        T::ENpSingular => "E-NP-singular",
        T::ENpPlural => "E-NP-plural",
        T::BVp => "B-VP",
        T::IVp => "I-VP",
        T::BPp => "B-PP",
        T::IPp => "I-PP",
        T::BPrt => "B-PRT",
        T::BAdjp => "B-ADJP",
        T::IAdjp => "I-ADJP",
        T::BAdvp => "B-ADVP",
        T::IAdvp => "I-ADVP",
        T::BDpt => "B-DPT",
        T::IDpt => "I-DPT",
        T::BLst => "B-LST",
        T::BSbar => "B-SBAR",
        T::O => "O",
        T::ContainsTypewriterApostrophe => "containsTypewriterApostrophe",
        T::ContainsTypographicApostrophe => "containsTypographicApostrophe",
        T::Gv => "GV",
        T::PTime => "PTime",
        T::IncorrectVerb => "_incorrect_verb_",
        T::MayMissingYo => "MayMissingYO",
    }
}

/// LT's `JLanguageTool.SENTENCE_START_TAGNAME`, the tag of the zero-width token opening a sentence.
const SENTENCE_START_TAG: &str = "SENT_START";

/// Lower LT's `spacebefore` (`yes`/`no`/`ignore`) to the IR's optional whitespace constraint.
fn space_before(s: &pattern::TokenSpacebeforeType) -> Option<bool> {
    match s {
        pattern::TokenSpacebeforeType::Yes => Some(true),
        pattern::TokenSpacebeforeType::No => Some(false),
        pattern::TokenSpacebeforeType::Ignore => None,
    }
}

/// A `<token>`'s literal (or regex, when `regexp="yes"`) surface text. LT writes it either as the
/// token's leading text (`<token>hell</token>`) **or** as the *tail* text after a child
/// `<exception>`/`<match>` (`<token><exception …>…</exception>hell</token>`) — the latter lands in the
/// child's `Mixed::text_after`, not `text_before`. Missing it silently turns the token into a wildcard
/// (it then matches any word), so gather every text fragment of the element, ignoring child contents.
///
/// A `<match no="N"/>` child stands for the text `\N`, in document order, as LT builds the token's
/// string (`XMLRuleHandler.setMatchElement` appends `\` and the number to `elements`).
fn token_literal(t: &pattern::TokenElementType) -> Option<String> {
    let mut text = t
        .text_before
        .as_ref()
        .map(|x| x.0.clone())
        .unwrap_or_default();
    for c in &t.content {
        let tail = match c {
            pattern::TokenElementTypeContent::Exception(e) => e.text_after.as_ref(),
            pattern::TokenElementTypeContent::Match(m) => {
                let _ = write!(text, "\\{}", m.value.no);
                m.text_after.as_ref()
            }
        };
        if let Some(tail) = tail {
            text.push_str(&tail.0);
        }
    }
    let text = text.trim();
    (!text.is_empty()).then(|| text.to_owned())
}

/// Lower a `<token>`'s `<exception>` into an [`ExceptionPat`].
fn lower_exception(e: &pattern::ExceptionElementType) -> ExceptionPat {
    ExceptionPat {
        text: trimmed(e.text.as_ref()),
        postag: e.postag.clone(),
        regexp: is_yes(&e.regexp),
        postag_regexp: is_yes(&e.postag_regexp),
        negate_pos: is_yes(&e.negate_pos),
        inflected: is_yes(&e.inflected),
        negate: is_yes(&e.negate),
        case_sensitive: e.case_sensitive.as_ref().is_some_and(is_yes),
        scope: match e.scope {
            lt_schema::pattern::ExceptionScopeType::Current => ExceptionScope::Current,
            lt_schema::pattern::ExceptionScopeType::Next => ExceptionScope::Next,
            lt_schema::pattern::ExceptionScopeType::Previous => ExceptionScope::Previous,
        },
        space_before: match e.spacebefore {
            pattern::ExceptionSpacebeforeType::Yes => Some(true),
            pattern::ExceptionSpacebeforeType::No => Some(false),
            pattern::ExceptionSpacebeforeType::Ignore => None,
        },
    }
}

/// A trimmed, non-empty literal from an optional mixed-content text node.
fn trimmed(text: Option<&xsd_parser_types::xml::Text>) -> Option<String> {
    text.map(|x| x.0.trim().to_owned())
        .filter(|s| !s.is_empty())
}

/// Whether a regex uses `\p{Lu}`/`\p{Ll}`, which LT treats as case-sensitive (for Java 15
/// compatibility, `XMLRuleHandler.hasPosixCharacterClass`, v6.8).
fn has_case_class(text: Option<&str>) -> bool {
    text.is_some_and(|s| s.contains(r"\p{Lu}") || s.contains(r"\p{Ll}"))
}

/// Set the case sensitivity of `token` and its exceptions as LT resolves it
/// (`XMLRuleHandler.finalizeTokens` and `finalizeExceptions`, v6.8). `pattern` is the enclosing
/// `<pattern>`/`<antipattern>`'s `case_sensitive`; `explicit` and `exceptions_explicit` are the
/// `case_sensitive` attributes written on the token and on each exception, if any:
///
/// - the token takes its own attribute, else the pattern's, and a `\p{Lu}`/`\p{Ll}` class in its
///   text makes it case-sensitive (overriding an explicit `no` only when it has exceptions);
/// - an exception takes its own attribute, else the token's (before the class check), and a class in
///   its own text makes it case-sensitive.
///
/// Shared by the grammar and disambiguation lowerings.
pub(crate) fn resolve_case(
    token: &mut TokenPat,
    pattern: bool,
    explicit: Option<bool>,
    exceptions_explicit: &[Option<bool>],
) {
    let base = explicit.unwrap_or(pattern);
    let class = has_case_class(token.text.as_deref());
    token.case_sensitive = if token.exceptions.is_empty() {
        explicit.unwrap_or(pattern || class)
    } else {
        base || class
    };
    for (e, own) in token.exceptions.iter_mut().zip(exceptions_explicit) {
        e.case_sensitive = has_case_class(e.text.as_deref()) || own.unwrap_or(base);
    }
}

/// LT's `yes`/`no` enum → bool.
fn is_yes(v: &pattern::BinaryYesNoType) -> bool {
    matches!(v, pattern::BinaryYesNoType::Yes)
}

/// Whether opening `name` begins a region whose `<token>`s the converter does *not* lower 1:1, so the
/// raw scan must skip them too: `<phrases>` definitions (expanded only at `<phraseref>`), `<unify>`
/// (unsupported), and `default="off"`/`"temp_off"` `<rule>`/`<rulegroup>`s (disabled — see
/// [`rule_enabled`]/[`group_enabled`]). Mirroring this is what keeps the fidelity audit free of
/// spurious "missing" literals.
fn opens_skip_region(name: &str, e: &quick_xml::events::BytesStart) -> Result<bool> {
    if matches!(name, "phrases" | "unify") {
        return Ok(true);
    }
    if matches!(name, "rule" | "rulegroup") {
        if let Some(attr) = e
            .try_get_attribute("default")
            .map_err(|err| anyhow!("reading default attr: {err}"))?
        {
            return Ok(matches!(attr.value.as_ref(), "off" | "temp_off"));
        }
    }
    Ok(false)
}

/// Independently extract every *enabled* `<token>`'s literal surface text from the (entity-expanded)
/// grammar via a raw event scan — only text that is a *direct* child of `<token>` (not inside an
/// `<exception>`/`<match>` child, which carry their own text). The genuinely-independent cross-check for
/// [`token_literal`]: it doesn't touch the xsd-parser path. Skips regions the converter doesn't lower
/// (see [`opens_skip_region`]).
fn raw_token_literals(xml: &str) -> Result<std::collections::HashSet<String>> {
    use quick_xml::events::Event;
    use quick_xml::reader::Reader;

    let mut reader = Reader::from_str(xml);
    let mut stack: Vec<(Box<str>, bool)> = Vec::new(); // (element name, opened a skip region)
    let mut skip_depth = 0u32;
    let mut literal: Option<String> = None; // text being accumulated for the open <token>
    let mut out = std::collections::HashSet::new();
    loop {
        match reader
            .read_event()
            .map_err(|e| anyhow!("scanning token literals: {e}"))?
        {
            Event::Start(e) => {
                let name: Box<str> = e.name().as_ref().into();
                let skip = opens_skip_region(&name, &e)?;
                if skip {
                    skip_depth += 1;
                }
                if &*name == "token" && skip_depth == 0 {
                    literal = Some(String::new());
                }
                stack.push((name, skip));
            }
            Event::End(_) => {
                if let Some((name, skip)) = stack.pop() {
                    if &*name == "token" {
                        if let Some(s) = literal.take() {
                            let s = s.trim();
                            if !s.is_empty() {
                                out.insert(s.to_owned());
                            }
                        }
                    }
                    if skip {
                        skip_depth = skip_depth.saturating_sub(1);
                    }
                }
            }
            Event::Text(t) => {
                // Only text whose immediate parent is the <token> itself is the token's literal.
                if let Some(acc) = literal.as_mut() {
                    if stack.last().is_some_and(|(n, _)| n.as_ref() == "token") {
                        acc.push_str(
                            &quick_xml::escape::unescape(&t)
                                .map_err(|e| anyhow!("unescape: {e}"))?,
                        );
                    }
                }
            }
            // quick-xml emits `&amp;` etc. as a separate ref event mid-text; resolve it into the literal
            // (else `,|and|or|&amp;` would read as `,|and|or|`, a spurious mismatch with the IR).
            Event::GeneralRef(r) => {
                if let Some(acc) = literal.as_mut() {
                    if stack.last().is_some_and(|(n, _)| n.as_ref() == "token") {
                        if let Some(c) =
                            r.resolve_char_ref().map_err(|e| anyhow!("char ref: {e}"))?
                        {
                            acc.push(c);
                        } else {
                            acc.push_str(match &*r {
                                "amp" => "&",
                                "lt" => "<",
                                "gt" => ">",
                                "quot" => "\"",
                                "apos" => "'",
                                other => return Err(anyhow!("unresolved entity &{other};")),
                            });
                        }
                    }
                }
            }
            Event::Eof => break,
            _ => {}
        }
    }
    Ok(out)
}

/// Gather the literal text of every `<token>` matcher in a construct list (incl. `<or>`/`<and>` groups).
fn collect_token_texts(constructs: &[Construct], out: &mut std::collections::HashSet<String>) {
    for c in constructs {
        match c {
            Construct::Token(t) => out.extend(t.text.clone()),
            Construct::Or(ts) | Construct::And(ts) => {
                out.extend(ts.iter().filter_map(|t| t.text.clone()));
            }
            _ => {}
        }
    }
}

/// Cross-check the converter's token-literal extraction against an independent raw scan: the source
/// token literals the lowered IR is **missing**. Each is a `<token>` whose surface text was dropped —
/// turning it into a wildcard that matches any word (the HELL bug). Empty ⇒ full fidelity.
///
/// # Errors
/// Propagates read / parse / scan errors.
pub fn token_literal_fidelity(grammar_path: &Path) -> Result<Vec<String>> {
    let raw = std::fs::read_to_string(grammar_path)
        .with_context(|| format!("reading {}", grammar_path.display()))?;
    let xml = expand_entities(&raw, grammar_path.parent())?;
    let source = raw_token_literals(&xml)?;

    let mut ir = std::collections::HashSet::new();
    for rule in lower_document(&parse_grammar(grammar_path)?) {
        collect_token_texts(&rule.pattern, &mut ir);
        for ap in &rule.antipatterns {
            collect_token_texts(ap, &mut ir);
        }
    }

    let mut missing: Vec<String> = source.into_iter().filter(|s| !ir.contains(s)).collect();
    missing.sort();
    Ok(missing)
}

/// Expand LT's internal-DTD general entities and strip the DOCTYPE, yielding standalone XML.
///
/// LT's `grammar.xml` declares ~40 `<!ENTITY name "value">` in an internal subset and references
/// them thousands of times. quick_xml does not expand DTD entities, so we do a textual pass:
/// remove the DOCTYPE, then iteratively substitute `&name;` until stable (entities may reference
/// other entities). Quote-bearing entity values appear only in element content in LT's grammar,
/// so textual substitution is safe here.
///
/// The Romance languages (es/fr/it) hoist their shared general entities into an **external** DTD
/// file pulled in by a parameter entity — `<!ENTITY % entities SYSTEM "…/entities.ent">` then
/// `%entities;`. quick_xml resolves no external subsets either, so when `base_dir` is given we read
/// each `SYSTEM "rel/path"` file (relative to the XML's own directory) and fold its `<!ENTITY …>`
/// declarations into the same substitution set as the inline ones. en/de/ru/ar have no parameter
/// entities, so this is a no-op for them (byte-identical output).
pub(crate) fn expand_entities(xml: &str, base_dir: Option<&Path>) -> Result<String> {
    let Some(doctype_start) = xml.find("<!DOCTYPE") else {
        return Ok(xml.to_owned()); // No internal subset — nothing to expand.
    };
    let subset_end = xml[doctype_start..]
        .find("]>")
        .map(|i| i + doctype_start)
        .ok_or_else(|| anyhow!("unterminated DOCTYPE internal subset"))?;
    let doctype = xml[doctype_start..subset_end].to_owned();

    // <!ENTITY name "value"> and <!ENTITY name 'value'> — the delimiter is respected so values
    // may contain the other quote (e.g. <!ENTITY quote '["…"]'>).
    let double_q = Regex::new(r#"<!ENTITY\s+(\w+)\s+"([^"]*)""#)?;
    let single_q = Regex::new(r"<!ENTITY\s+(\w+)\s+'([^']*)'")?;
    let parse_decls = |text: &str| -> Vec<(String, String)> {
        double_q
            .captures_iter(text)
            .chain(single_q.captures_iter(text))
            .map(|cap| (cap[1].to_owned(), cap[2].to_owned()))
            .collect()
    };

    // External parameter entities: `<!ENTITY % name SYSTEM "rel/path">`. Inline each referenced
    // file's declarations (es/fr/it `entities.ent`); silently skip if unreadable or no base dir.
    let mut decl_text = doctype.clone();
    if let Some(dir) = base_dir {
        let sys = Regex::new(r#"<!ENTITY\s+%\s+\w+\s+SYSTEM\s+"([^"]*)""#)?;
        for cap in sys.captures_iter(&doctype) {
            if let Ok(ext) = std::fs::read_to_string(dir.join(&cap[1])) {
                decl_text.push('\n');
                decl_text.push_str(&ext);
            }
        }
    }

    let entities: Vec<(String, String)> = parse_decls(&decl_text);

    let mut body = String::with_capacity(xml.len());
    body.push_str(&xml[..doctype_start]);
    body.push_str(&xml[subset_end + 2..]);

    // Iterate to resolve nested entity references; ~3 passes suffice for LT, 10 is a safe cap.
    for _ in 0..10 {
        let mut changed = false;
        for (name, value) in &entities {
            let needle = format!("&{name};");
            if body.contains(&needle) {
                body = body.replace(&needle, value);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    Ok(body)
}

#[cfg(test)]
mod tests {
    use super::expand_entities;

    #[test]
    fn expands_nested_entities_and_strips_doctype() {
        let xml = "<?xml version=\"1.0\"?>\n\
                   <!DOCTYPE rules [\n\
                   <!ENTITY base \"foo\">\n\
                   <!ENTITY combo \"&base;-bar\">\n\
                   <!ENTITY q '[\"x\"]'>\n\
                   ]>\n\
                   <rules><a>&combo;</a><b>&q;</b></rules>";
        let out = expand_entities(xml, None).expect("expand");

        assert!(!out.contains("<!DOCTYPE"), "DOCTYPE not stripped: {out}");
        assert!(
            out.contains("<a>foo-bar</a>"),
            "nested entity not expanded: {out}"
        );
        assert!(
            out.contains("<b>[\"x\"]</b>"),
            "single-quoted entity not expanded: {out}"
        );
        assert!(
            !out.contains("&combo;") && !out.contains("&base;"),
            "leftover entity: {out}"
        );
    }

    #[test]
    fn passthrough_without_doctype() {
        let xml = "<rules><a/></rules>";
        assert_eq!(expand_entities(xml, None).unwrap(), xml);
    }

    /// Regression: a `<token>`'s literal text often follows its child `<exception>` (as XML tail text),
    /// e.g. the LT `HELL` rule's `<token><exception …>…</exception>hell</token>`. Dropping that tail
    /// turned the token into a wildcard that matched any word (HELL flagged "there" → "he'll"). The
    /// converted token must carry the literal "hell".
    #[test]
    fn token_literal_after_exception_is_not_a_wildcard() {
        let dir = std::env::temp_dir().join(format!("rlt-tok-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("grammar.xml");
        std::fs::write(
            &path,
            "<?xml version=\"1.0\"?>\n\
             <rules lang=\"en\">\n\
               <category id=\"C\" name=\"C\">\n\
                 <rule id=\"HELLISH\" name=\"hellish\">\n\
                   <pattern>\n\
                     <token><exception scope=\"previous\" regexp=\"yes\">the|their</exception>hell</token>\n\
                     <token postag=\"VB\"/>\n\
                   </pattern>\n\
                   <message>Did you mean <suggestion>he'll</suggestion>?</message>\n\
                   <example correction=\"he'll\"><marker>hell</marker> be there.</example>\n\
                 </rule>\n\
               </category>\n\
             </rules>\n",
        )
        .unwrap();

        let doc = super::parse_grammar(&path).expect("parse minimal grammar");
        let token = super::lower_document(&doc)
            .iter()
            .flat_map(|r| r.pattern.clone())
            .find_map(|c| match c {
                super::Construct::Token(t) => Some(t),
                _ => None,
            })
            .expect("the rule has a token");
        assert_eq!(
            token.text.as_deref(),
            Some("hell"),
            "token literal after <exception> was dropped (wildcard regression)",
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Lower a grammar that holds `rules_xml` (the `<rule>` elements) and return its IR rules.
    fn lower_rules(name: &str, rules_xml: &str) -> Vec<super::Rule> {
        let dir = std::env::temp_dir().join(format!("rlt-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("grammar.xml");
        std::fs::write(
            &path,
            format!(
                "<?xml version=\"1.0\"?>\n<rules lang=\"de\"><category id=\"C\" name=\"C\">{rules_xml}\
                 </category></rules>\n"
            ),
        )
        .unwrap();
        let doc = super::parse_grammar(&path).expect("parse grammar");
        let rules = super::lower_document(&doc);
        std::fs::remove_dir_all(&dir).ok();
        rules
    }

    /// Rule `<url>` and the first corrected `<example>` land on `Rule::details` for the finding's "why".
    #[test]
    fn rule_url_and_first_example_become_details() {
        let rules = lower_rules(
            "details",
            r#"<rule id="URL_EX" name="url">
                 <pattern><token>foo</token></pattern>
                 <message>bar</message>
                 <url>https://example.test/rule</url>
                 <example correction="bar">a <marker>foo</marker> b</example>
               </rule>
               <rulegroup id="G" name="g">
                 <url>https://example.test/group</url>
                 <rule>
                   <pattern><token>baz</token></pattern>
                   <message>qux</message>
                   <example correction="qux">c <marker>baz</marker></example>
                 </rule>
               </rulegroup>"#,
        );
        assert_eq!(
            rules[0].details.url.as_deref(),
            Some("https://example.test/rule")
        );
        assert_eq!(rules[0].details.example_wrong.as_deref(), Some("a foo b"));
        assert_eq!(rules[0].details.example_right.as_deref(), Some("a bar b"));
        assert_eq!(
            rules[1].details.url.as_deref(),
            Some("https://example.test/group")
        );
        assert_eq!(rules[1].details.example_wrong.as_deref(), Some("c baz"));
        assert_eq!(rules[1].details.example_right.as_deref(), Some("c qux"));
    }

    /// A `<match no>` inside a token lowers to a back-reference whose text holds the `\N` placeholder
    /// at the place the element stood, in the pattern and in an antipattern; two of them, or
    /// `setpos`, still make the construct unsupported.
    #[test]
    fn token_match_lowers_to_a_back_reference() {
        let rules = lower_rules(
            "tokmatch",
            r#"<rule id="R"><antipattern><token/><token><match no="0"/>s</token></antipattern>
               <pattern><token postag="VER"/><token><match no="1" case_conversion="alllower"
               postag="VER:.+" postag_regexp="yes"/></token>
               <token>x<match no="0" setpos="yes"/></token>
               <token><match no="0"/><match no="1"/></token></pattern>
               <message>m <suggestion>s</suggestion></message></rule>"#,
        );
        let rule = &rules[0];
        let tok = |c: &super::Construct| match c {
            super::Construct::RefToken(t) => (**t).clone(),
            other => panic!("expected a back-reference token, got {other:?}"),
        };
        let anti = tok(&rule.antipatterns[0][1]);
        assert_eq!(anti.token.text.as_deref(), Some("\\0s"));
        assert_eq!(anti.back_ref.no, 0);
        let reference = tok(&rule.pattern[1]);
        assert_eq!(reference.token.text.as_deref(), Some("\\1"));
        let b = reference.back_ref;
        assert!(matches!(b.case, super::Case::Lower));
        let synth = b.synth.expect("postag lowers to synthesis");
        assert_eq!(
            (synth.postag.as_str(), synth.postag_regexp),
            ("VER:.+", true)
        );
        // `setpos` and two `<match>`es in one token are not lowered.
        for c in &rule.pattern[2..] {
            assert!(matches!(c, super::Construct::Unsupported { kind } if kind == "token-match"));
        }
    }

    /// A token with a chunk constraint, which we cannot check, still never matches the
    /// sentence-start token (LT's chunker gives it no chunk tag); a token without one may.
    #[test]
    fn a_chunk_constrained_token_excludes_sentence_start() {
        let rules = lower_rules(
            "chunk",
            r#"<rule id="R"><pattern><token chunk_re="E-NP.*"/><token chunk="B-NP-plural"/>
               <token/></pattern><message>m</message></rule>"#,
        );
        let tok = |c: &super::Construct| match c {
            super::Construct::Token(t) => t.clone(),
            other => panic!("expected a token, got {other:?}"),
        };
        let sent_start = |t: &super::TokenPat| {
            t.exceptions
                .iter()
                .any(|e| e.postag.as_deref() == Some("SENT_START") && e.text.is_none())
        };
        let pattern = &rules[0].pattern;
        assert!(sent_start(&tok(&pattern[0])));
        assert!(sent_start(&tok(&pattern[1])));
        assert!(!sent_start(&tok(&pattern[2])));
    }

    /// `<match postag=…>` lowers to a synthesis part carrying every attribute the matcher needs;
    /// a `<match>` without `postag` stays a plain token copy.
    #[test]
    fn match_with_postag_lowers_to_a_synthesis_part() {
        use super::{Case, SugPart};
        let rules = lower_rules(
            "synth",
            r#"<rule id="R1" name="r1">
                 <pattern><token postag="ADJ:.*" postag_regexp="yes"/><token/></pattern>
                 <message>Use <suggestion><match no="1" postag="ADJ:(.*)" postag_regexp="yes"
                   postag_replace="ADJ:PRD:GRU" case_conversion="startupper"/></suggestion>.</message>
                 <suggestion suppress_misspelled="yes"><match no="2" postag="V.*[123].*"
                   postag_regexp="yes">sein</match> x</suggestion>
                 <suggestion><match no="1" regexp_match="a" regexp_replace="b"/></suggestion>
                 <example correction="x">a <marker>b</marker></example>
               </rule>
               <rule id="R2" name="r2">
                 <pattern><token/></pattern>
                 <message suppress_misspelled="yes"><suggestion><match no="1" postag="VER:INF:NON"/></suggestion></message>
                 <suggestion><match no="1" postag="VER:INF:NON"/></suggestion>
                 <example correction="x"><marker>b</marker></example>
               </rule>"#,
        );
        let [r1, r2] = rules.as_slice() else {
            panic!("expected two rules, got {}", rules.len());
        };
        assert_eq!(r1.suggestions.len(), 3, "no suggestion is dropped any more");
        assert!(
            matches!(
                r1.suggestions[0].parts.as_slice(),
                [SugPart::Synth {
                    no: 1,
                    case: Case::StartUpper,
                    postag,
                    postag_regexp: true,
                    postag_replace: Some(replace),
                    lemma: None,
                    suppress_misspelled: false,
                    ..
                }] if postag == "ADJ:(.*)" && replace == "ADJ:PRD:GRU"
            ),
            "{:?}",
            r1.suggestions[0].parts
        );
        assert!(
            matches!(
                r1.suggestions[1].parts.as_slice(),
                [
                    SugPart::Synth {
                        no: 2,
                        postag_replace: None,
                        lemma: Some(lemma),
                        suppress_misspelled: true,
                        ..
                    },
                    SugPart::Text(x)
                ] if lemma == "sein" && x == " x"
            ),
            "{:?}",
            r1.suggestions[1].parts
        );
        assert!(
            matches!(
                r1.suggestions[2].parts.as_slice(),
                [SugPart::Token {
                    no: 1,
                    transform: Some(_),
                    ..
                }]
            ),
            "{:?}",
            r1.suggestions[2].parts
        );
        // `<message suppress_misspelled>` reaches the suggestions inside it.
        assert!(
            matches!(
                r2.suggestions[0].parts.as_slice(),
                [SugPart::Synth {
                    postag_regexp: false,
                    suppress_misspelled: true,
                    ..
                }]
            ),
            "{:?}",
            r2.suggestions[0].parts
        );
        // ... and the ones after it in the rule.
        assert!(
            matches!(
                r2.suggestions[1].parts.as_slice(),
                [SugPart::Synth {
                    suppress_misspelled: true,
                    ..
                }]
            ),
            "{:?}",
            r2.suggestions[1].parts
        );
    }

    #[test]
    fn match_with_fixed_text_lowers_to_token_text() {
        use super::{Case, SugPart};
        let fixed = lower_rules(
            "fixed",
            r#"<rule id="FIXED" name="fixed">
                 <pattern><marker><token>zumindestens</token></marker></pattern>
                 <message>Meinten Sie <suggestion><match no="1">zumindest</match></suggestion>?</message>
                 <example correction="zumindest"><marker>zumindestens</marker></example>
               </rule>"#,
        );
        assert!(
            matches!(
                fixed[0].suggestions[0].parts.as_slice(),
                [SugPart::Token {
                    no: 1,
                    case: Case::Keep,
                    transform: None,
                    text: Some(t),
                    suppress_misspelled: false,
                }] if t == "zumindest"
            ),
            "{:?}",
            fixed[0].suggestions[0].parts
        );

        let multi_and_suppress = lower_rules(
            "multi_suppress",
            r#"<rule id="MULTI_SUPP" name="multi_suppress">
                 <pattern><token/><token/><token/><token/><token/><token/><token/><token/><token/><token/><token/><marker><token>x</token></marker></pattern>
                 <message suppress_misspelled="yes">Msg</message>
                 <suggestion>\12</suggestion>
                 <suggestion><match no="12" regexp_match="(.+)" regexp_replace="pre$1"/></suggestion>
                 <example correction="x"><marker>x</marker></example>
               </rule>"#,
        );
        assert!(
            matches!(
                multi_and_suppress[0].suggestions[0].parts.as_slice(),
                [SugPart::Token {
                    no: 12,
                    case: Case::Keep,
                    transform: None,
                    text: None,
                    suppress_misspelled: false,
                }]
            ),
            "{:?}",
            multi_and_suppress[0].suggestions[0].parts
        );
        assert!(
            matches!(
                multi_and_suppress[0].suggestions[1].parts.as_slice(),
                [SugPart::Token {
                    no: 12,
                    transform: Some(_),
                    suppress_misspelled: true,
                    ..
                }]
            ),
            "{:?}",
            multi_and_suppress[0].suggestions[1].parts
        );
    }

    /// Regression: `<pattern case_sensitive="yes">` must stamp case-sensitivity onto its tokens. Without
    /// it, an uppercase regex (ru `AllCaps`'s `[А-ЯЁ]{4,4}…`) matches lowercase and fires on every word.
    #[test]
    fn pattern_case_sensitive_propagates_to_tokens() {
        let dir = std::env::temp_dir().join(format!("rlt-cs-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("grammar.xml");
        std::fs::write(
            &path,
            "<?xml version=\"1.0\"?>\n\
             <rules lang=\"en\">\n\
               <category id=\"C\" name=\"C\">\n\
                 <rule id=\"CS\" name=\"cs\">\n\
                   <pattern case_sensitive=\"yes\">\n\
                     <token regexp=\"yes\">[A-Z]+</token>\n\
                   </pattern>\n\
                   <message>caps</message>\n\
                   <example correction=\"x\"><marker>ABC</marker></example>\n\
                 </rule>\n\
               </category>\n\
             </rules>\n",
        )
        .unwrap();
        let token = super::lower_document(&super::parse_grammar(&path).expect("parse"))
            .iter()
            .flat_map(|r| r.pattern.clone())
            .find_map(|c| match c {
                super::Construct::Token(t) => Some(t),
                _ => None,
            })
            .expect("the rule has a token");
        assert!(
            token.case_sensitive,
            "pattern-level case_sensitive was not propagated to the token"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Full-grammar fidelity gate (needs `fetch-lt`): every enabled `<token>` literal in the real LT
    /// English grammar must survive lowering — no token silently becomes a wildcard. `#[ignore]` since
    /// it needs the fetched resources (run in the engine CI job).
    #[test]
    #[ignore = "needs fetch-lt resources"]
    fn real_grammar_has_full_token_fidelity() {
        let path = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../"))
            .join(super::DEFAULT_GRAMMAR);
        if !path.exists() {
            eprintln!(
                "SKIP: {} missing — run `cargo xtask fetch-lt`",
                path.display()
            );
            return;
        }
        let missing = super::token_literal_fidelity(&path).expect("fidelity scan");
        assert!(
            missing.is_empty(),
            "dropped token literals (wildcard bugs): {missing:?}"
        );
    }

    /// Every example's `rule_index` must point at the converted rule it belongs to (needs `fetch-lt`).
    /// `extract_examples` and `lower_document` walk the rules separately, so a filter added to one
    /// and not the other would shift every index after it.
    #[test]
    #[ignore = "needs fetch-lt resources"]
    fn example_rule_index_matches_converted_rules() {
        let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../"));
        for code in ["en", "de", "es"] {
            let cfg = rlt_lang::config(code).expect("configured language");
            let path = root.join(cfg.grammar_xml_path());
            if !path.exists() {
                eprintln!(
                    "SKIP: {} missing — run `cargo xtask fetch-lt`",
                    path.display()
                );
                continue;
            }
            let rules = super::lower_document(&super::parse_grammar(&path).expect("parse"));
            let examples = super::extract_examples(&path).expect("examples");
            let misplaced: Vec<_> = examples
                .iter()
                .filter(|e| rules.get(e.rule_index).is_none_or(|r| r.id != e.rule_id))
                .map(|e| (&e.full_id, e.rule_index))
                .collect();
            assert_eq!(
                misplaced,
                [] as [(&String, usize); 0],
                "{code}: examples off their rule"
            );
            assert!(
                examples.iter().all(|e| e.full_id.ends_with(']')),
                "{code}: full ids carry the [n] suffix"
            );
        }
    }

    #[test]
    fn smart_regexp_spaces_match_any_whitespace_outside_brackets() {
        assert_eq!(
            super::smart_regexp_spaces("a b[ ]c"),
            "a(?:[\\s\u{00A0}\u{202F}]+)b[ ]c"
        );
    }

    /// Confusion words are folded the way the runtime folds tokens (Unicode `to_lowercase`), so a
    /// word with a capital umlaut is stored under the key it is looked up with.
    #[test]
    fn confusion_sets_fold_non_ascii_capitals() {
        let dir = std::env::temp_dir().join(format!("rlt-confusion-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("confusion_sets.txt");
        std::fs::write(&path, "Über -> Ober; 10;\n").expect("write");
        let pairs = super::parse_confusion_sets(&path).expect("parse");
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!((pairs[0].a.as_str(), pairs[0].b.as_str()), ("über", "ober"));
    }

    /// LT's case-sensitivity precedence (`XMLRuleHandler.finalizeTokens`/`finalizeExceptions`).
    #[test]
    fn case_sensitivity_resolves_like_lt() {
        use rlt_ir::{ExceptionPat, TokenPat};
        let tok = |text: &str, excs: &[&str]| TokenPat {
            text: Some(text.to_owned()),
            exceptions: excs
                .iter()
                .map(|e| ExceptionPat {
                    text: Some((*e).to_owned()),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        };
        let resolved = |mut t: TokenPat, pattern, explicit, excs: &[Option<bool>]| {
            super::resolve_case(&mut t, pattern, explicit, excs);
            (
                t.case_sensitive,
                t.exceptions
                    .iter()
                    .map(|e| e.case_sensitive)
                    .collect::<Vec<_>>(),
            )
        };
        // A token's own `case_sensitive="no"` wins over the pattern's `yes`.
        assert_eq!(
            resolved(tok("a", &[]), true, Some(false), &[]),
            (false, vec![])
        );
        // \p{Lu} implies case-sensitive.
        assert_eq!(
            resolved(tok(r"\p{Lu}.*", &[]), false, None, &[]),
            (true, vec![])
        );
        // Exceptions inherit the token's setting unless they set their own or use \p{Ll}.
        assert_eq!(
            resolved(
                tok("a", &["b", "c", r"\p{Ll}+"]),
                false,
                Some(true),
                &[None, Some(false), Some(false)]
            ),
            (true, vec![true, false, true])
        );
    }

    /// en/de/ru/ar have only an *inline* internal subset — a `base_dir` must not change their
    /// output one byte (the byte-identical gate for the external-entity generalization).
    #[test]
    fn inline_subset_is_base_dir_invariant() {
        let xml = "<!DOCTYPE rules [\n\
                   <!ENTITY base \"foo\">\n\
                   ]>\n\
                   <rules><a>&base;</a></rules>";
        let without = expand_entities(xml, None).unwrap();
        let with = expand_entities(xml, Some(std::path::Path::new("/nonexistent"))).unwrap();
        assert_eq!(without, with, "base_dir altered inline-subset expansion");
        assert!(without.contains("<a>foo</a>"));
    }

    /// es/fr/it pull their general entities from an external `entities.ent` via a parameter entity
    /// (`<!ENTITY % … SYSTEM "rel.ent">` + `%entities;`). Declarations in that file must expand too.
    #[test]
    fn resolves_external_parameter_entity_file() {
        let dir = std::env::temp_dir().join(format!("rlt-ent-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ent = dir.join("entities.ent");
        std::fs::write(&ent, "<!ENTITY shared \"hola\">\n").unwrap();

        let xml = "<!DOCTYPE rules [\n\
                   <!ENTITY % entities SYSTEM \"entities.ent\">\n\
                   %entities;\n\
                   <!ENTITY local \"adios\">\n\
                   ]>\n\
                   <rules><a>&shared;</a><b>&local;</b></rules>";
        let out = expand_entities(xml, Some(&dir)).unwrap();
        assert!(
            out.contains("<a>hola</a>"),
            "external entity not expanded: {out}"
        );
        assert!(out.contains("<b>adios</b>"), "inline entity lost: {out}");
        assert!(
            !out.contains("&shared;") && !out.contains("%entities;"),
            "leftover: {out}"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn lowers_unify_and_unify_ignore_and_type_selection() {
        let dir = std::env::temp_dir().join(format!("rlt-unify-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("grammar.xml");
        std::fs::write(
            &path,
            r#"<?xml version="1.0"?>
<rules lang="es">
  <unification feature="numero">
    <equivalence type="S"><token postag="..S"/></equivalence>
    <equivalence type="P"><token postag="..P"/></equivalence>
  </unification>
  <unification feature="genero">
    <equivalence type="M"><token postag=".M."/></equivalence>
    <equivalence type="F"><token postag=".F."/></equivalence>
  </unification>
  <category id="C" name="C">
    <rule id="U1" name="u1">
      <pattern>
        <unify negate="yes">
          <feature id="numero"><type id="S"/></feature>
          <feature id="genero"/>
          <token postag="D.."/>
          <unify-ignore><token>muy</token></unify-ignore>
          <marker><token postag="A.."/></marker>
        </unify>
      </pattern>
      <message>m</message>
      <suggestion>s</suggestion>
    </rule>
  </category>
</rules>"#,
        )
        .unwrap();
        let rules = super::lower_document(&super::parse_grammar(&path).expect("parse"));
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(rules.len(), 1);
        assert!(!rules[0].is_opaque());
        assert!(matches!(
            &rules[0].pattern[0],
            super::Construct::UnifyStart { negate: true, features }
                if features.len() == 2
                    && features[0].equivalences.len() == 1
                    && features[0].equivalences[0].0 == "S"
                    && features[1].equivalences.len() == 2
        ));
        assert!(
            rules[0]
                .pattern
                .iter()
                .any(|c| matches!(c, super::Construct::UnifyIgnoreStart))
        );
        assert!(
            rules[0]
                .pattern
                .iter()
                .any(|c| matches!(c, super::Construct::UnifyIgnoreEnd))
        );
        assert!(matches!(
            rules[0].pattern.last(),
            Some(super::Construct::UnifyEnd)
        ));
    }

    #[test]
    fn lowers_includephrases_by_expanding_alternatives() {
        let dir = std::env::temp_dir().join(format!("rlt-inc-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("grammar.xml");
        std::fs::write(
            &path,
            r#"<?xml version="1.0"?>
<rules lang="es">
  <phrases>
    <phrase id="P1"><token>el</token><token>perro</token></phrase>
    <phrase id="P2"><token>todos</token></phrase>
    <phrase id="ALL"><includephrases><phraseref idref="P1"/><phraseref idref="P2"/></includephrases></phrase>
  </phrases>
  <category id="C" name="C">
    <rule id="R_INC" name="r_inc">
      <pattern>
        <phraseref idref="ALL"/>
        <marker><token>corre</token></marker>
      </pattern>
      <message>m</message>
      <suggestion>corren</suggestion>
      <example correction="corren">todos <marker>corre</marker></example>
    </rule>
  </category>
</rules>"#,
        )
        .unwrap();
        let doc = super::parse_grammar(&path).expect("parse");
        let rules = super::lower_document(&doc);
        let examples = super::extract_examples(&path).expect("examples");
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(rules.len(), 2);
        assert_eq!(rules[0].id, "R_INC");
        assert_eq!(rules[1].id, "R_INC");
        assert_eq!(examples[0].rule_index, 0);
        // P1 branch has 2 phrase tokens + MarkerStart + token + MarkerEnd
        assert_eq!(
            rules[0]
                .pattern
                .iter()
                .filter(|c| matches!(c, super::Construct::Token(_)))
                .count(),
            3
        );
        // P2 branch has 1 phrase token + MarkerStart + token + MarkerEnd
        assert_eq!(
            rules[1]
                .pattern
                .iter()
                .filter(|c| matches!(c, super::Construct::Token(_)))
                .count(),
            2
        );
    }
}
