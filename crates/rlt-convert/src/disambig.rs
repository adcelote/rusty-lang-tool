//! Lower LanguageTool's `disambiguation.xml` (and optional `multiwords.txt`) into a
//! [`rlt_ir::DisambigBundle`].
//!
//! Preserves exact document order across top-level `<rule>` and `<rulegroup>` elements, inherits
//! `<rulegroup>` `<antipattern>`s onto child rules, skips disabled rules (`default="off"` /
//! `"temp_off"`), lowers `<unification>`/`<unify>`/`<unify-ignore>`, preserves `chunk`/`chunk_re`
//! and `<filter>` constructs, supports per-token `<wd>` lists as well as
//! `filterall`/`unify`/`immunize`/`ignore_spelling`/`addchunk`, and packs `multiwords.txt`
//! alongside the rules in the rkyv bundle.

use std::collections::HashMap;

use anyhow::{Context, Result, anyhow};
use rlt_ir::{
    ChunkPat, Construct, DisambigRule, ExceptionPat, ExceptionScope, MultiwordEntry, TagAction,
    TokenPat, UnifyFeatureDef, WdReading,
};
use serde::Deserialize;

use crate::{Unifications, expand_entities};

/// Default location of LT's English `disambiguation.xml` after `cargo xtask fetch-lt`.
pub const DEFAULT_DISAMBIGUATION: &str = rlt_lang::lt_resource_path!("en", "disambiguation.xml");

/// Summary of a disambiguation lowering run.
#[derive(Debug, Clone)]
pub struct DisambigReport {
    /// Every lowered rule (including the inert [`TagAction::Unsupported`] tail).
    pub rules: Vec<DisambigRule>,
    /// How many rules carry an applicable (non-`Unsupported`) action.
    pub applicable: usize,
    /// Multiword entries packed into the artifact.
    pub multiwords: usize,
}

/// Parse `multiwords.txt` into [`MultiwordEntry`] records, honoring `#separatorRegExp=…`
/// directives (`\t` and/or `;`) and stripping comments.
#[must_use]
pub fn parse_multiwords(text: &str) -> Vec<MultiwordEntry> {
    let mut sep_tab = true;
    let mut sep_semi = false;
    let mut out = Vec::new();
    for raw in text.lines() {
        let trimmed_line = raw.trim();
        if trimmed_line.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed_line.strip_prefix("#separatorRegExp=") {
            sep_tab = rest.contains("\\t") || rest.contains('\t');
            sep_semi = rest.contains(';');
            if !sep_tab && !sep_semi {
                sep_tab = true;
            }
            continue;
        }
        if trimmed_line.starts_with('#') {
            continue;
        }
        let no_comment = trimmed_line.split('#').next().unwrap_or("").trim();
        if no_comment.is_empty() {
            continue;
        }
        let Some((phrase, postag)) =
            no_comment.split_once(|c| (sep_tab && c == '\t') || (sep_semi && c == ';'))
        else {
            continue;
        };
        let phrase = phrase.trim();
        let postag = postag.trim();
        if !phrase.is_empty() && !postag.is_empty() {
            out.push(MultiwordEntry {
                phrase: phrase.to_owned(),
                postag: postag.to_owned(),
            });
        }
    }
    out
}

/// Parse and lower `disambiguation.xml` at `path` into IR rules.
///
/// # Errors
/// Returns an error if the file cannot be read or the XML cannot be parsed.
pub fn lower_disambiguation(path: &std::path::Path) -> Result<DisambigReport> {
    let raw =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    lower_disambiguation_str(&raw, path.parent())
        .with_context(|| format!("lowering {}", path.display()))
}

fn lower_disambiguation_str(
    raw: &str,
    entity_base_dir: Option<&std::path::Path>,
) -> Result<DisambigReport> {
    let xml = expand_entities(raw, entity_base_dir).context("expanding entities")?;
    let parsed: XRules = quick_xml::de::from_str(&xml).context("deserializing XML")?;

    let unifications = collect_unifications(&parsed);
    let mut rules = Vec::new();
    for item in &parsed.items {
        match item {
            XTopItem::Rulegroup(group) if is_enabled(group.default.as_deref()) => {
                let group_aps: Vec<Vec<Construct>> = group
                    .antipattern
                    .iter()
                    .filter_map(|a| {
                        let mut ap = Vec::new();
                        let cs = is_yes(a.case_sensitive.as_deref());
                        (lower_items(&a.items, &mut ap, cs, &unifications) && !ap.is_empty())
                            .then_some(ap)
                    })
                    .collect();
                for rule in &group.rule {
                    if is_enabled(rule.default.as_deref()) {
                        rules.push(lower_rule(
                            rule,
                            group.id.as_deref(),
                            &group_aps,
                            &unifications,
                        ));
                    }
                }
            }
            XTopItem::Rule(rule) if is_enabled(rule.default.as_deref()) => {
                rules.push(lower_rule(rule, None, &[], &unifications));
            }
            _ => {}
        }
    }
    let applicable = rules.iter().filter(|r| !r.action.is_unsupported()).count();
    Ok(DisambigReport {
        rules,
        applicable,
        multiwords: 0,
    })
}

/// Lower `disambiguation.xml` and serialize the rules (without multiwords) to an rkyv artifact at
/// `out`.
///
/// # Errors
/// Returns an error if the XML can't be parsed or the artifact can't be written.
pub fn convert_disambiguation(
    disambig_path: &std::path::Path,
    out: &std::path::Path,
) -> Result<DisambigReport> {
    convert_disambiguation_with_multiwords(disambig_path, None, out)
}

/// Lower `disambiguation.xml` and optional `multiwords.txt` and serialize the combined
/// [`rlt_ir::DisambigBundle`] to `out`.
///
/// # Errors
/// Returns an error if either input can't be read/parsed or the artifact can't be written.
pub fn convert_disambiguation_with_multiwords(
    disambig_path: &std::path::Path,
    multiwords_path: Option<&std::path::Path>,
    out: &std::path::Path,
) -> Result<DisambigReport> {
    let mut report = lower_disambiguation(disambig_path)?;
    let multiwords = match multiwords_path {
        Some(p) => {
            let text =
                std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?;
            parse_multiwords(&text)
        }
        None => Vec::new(),
    };
    report.multiwords = multiwords.len();
    let bytes = rlt_ir::serialize_disambig_bundle(&report.rules, &multiwords)
        .map_err(|e| anyhow!("serializing disambiguation artifact: {e}"))?;
    std::fs::write(out, &bytes).with_context(|| format!("writing {}", out.display()))?;
    Ok(report)
}

fn collect_unifications(doc: &XRules) -> Unifications {
    let mut map = HashMap::new();
    for item in &doc.items {
        let XTopItem::Unification(u) = item else {
            continue;
        };
        let mut equivs = Vec::with_capacity(u.equivalence.len());
        for eq in &u.equivalence {
            if let Some(pat) = lower_token(&eq.token, false) {
                equivs.push((eq.type_.clone(), pat));
            }
        }
        map.insert(u.feature.clone(), equivs);
    }
    map
}

fn is_enabled(default: Option<&str>) -> bool {
    !default.is_some_and(|d| d.eq_ignore_ascii_case("off") || d.eq_ignore_ascii_case("temp_off"))
}

/// Lower one `<rule>` into a [`DisambigRule`].
fn lower_rule(
    rule: &XRule,
    group_id: Option<&str>,
    group_antipatterns: &[Vec<Construct>],
    unifications: &Unifications,
) -> DisambigRule {
    let id = rule
        .id
        .as_deref()
        .or(group_id)
        .unwrap_or("DISAMBIG")
        .to_owned();
    let mut pattern = Vec::new();
    let supported_pattern = match &rule.pattern {
        // `<pattern case_sensitive="yes">` applies to the pattern's tokens unless a token says
        // otherwise (98 such patterns in en, 284 in de).
        Some(p) => lower_items(
            &p.items,
            &mut pattern,
            is_yes(p.case_sensitive.as_deref()),
            unifications,
        ),
        None => false,
    };
    // The filter goes last, as in a grammar rule; the matcher applies the ones it ports and leaves a
    // rule with any other inert.
    if let Some(f) = &rule.filter {
        pattern.push(Construct::Opaque {
            class: f.class.clone(),
            args: f.args.clone(),
        });
    }
    let action = if supported_pattern && !pattern.is_empty() {
        rule.disambig
            .as_ref()
            .map_or(TagAction::Unsupported, lower_action)
    } else {
        TagAction::Unsupported
    };
    // Enclosing group antipatterns + rule antipatterns.
    let mut antipatterns: Vec<Vec<Construct>> = group_antipatterns.to_vec();
    for a in &rule.antipattern {
        let mut ap = Vec::new();
        let case_sensitive = is_yes(a.case_sensitive.as_deref());
        if lower_items(&a.items, &mut ap, case_sensitive, unifications) && !ap.is_empty() {
            antipatterns.push(ap);
        }
    }
    DisambigRule {
        id,
        pattern,
        antipatterns,
        action,
    }
}

/// Lower an ordered list of pattern items into constructs, returning `false` if any is unsupported.
fn lower_items(
    items: &[XPatItem],
    out: &mut Vec<Construct>,
    case_sensitive: bool,
    unifications: &Unifications,
) -> bool {
    for item in items {
        match item {
            XPatItem::Token(t) => match lower_token(t, case_sensitive) {
                Some(p) => out.push(Construct::Token(p)),
                None => return false,
            },
            XPatItem::Marker(m) => {
                out.push(Construct::MarkerStart);
                if !lower_items(&m.items, out, case_sensitive, unifications) {
                    return false;
                }
                out.push(Construct::MarkerEnd);
            }
            XPatItem::And(g) => match lower_group(g, case_sensitive) {
                Some(alts) => out.push(Construct::And(alts)),
                None => return false,
            },
            XPatItem::Or(g) => match lower_group(g, case_sensitive) {
                Some(alts) => out.push(Construct::Or(alts)),
                None => return false,
            },
            XPatItem::Unify(u) => {
                if !lower_unify(u, out, case_sensitive, unifications) {
                    return false;
                }
            }
            XPatItem::UnifyIgnore(ign) => {
                out.push(Construct::UnifyIgnoreStart);
                if !lower_items(&ign.items, out, case_sensitive, unifications) {
                    return false;
                }
                out.push(Construct::UnifyIgnoreEnd);
            }
            XPatItem::Feature(_) => return false,
        }
    }
    true
}

fn lower_unify(
    u: &XUnify,
    out: &mut Vec<Construct>,
    case_sensitive: bool,
    unifications: &Unifications,
) -> bool {
    let mut features = Vec::new();
    for item in &u.items {
        let XUnifyItem::Feature(f) = item else {
            continue;
        };
        let Some(all_equivs) = unifications.get(&f.id) else {
            return false;
        };
        let requested: Vec<&str> = f.types.iter().filter_map(|t| t.id.as_deref()).collect();
        let equivalences = if requested.is_empty() {
            all_equivs.clone()
        } else {
            let mut filtered = Vec::with_capacity(requested.len());
            for req in requested {
                let Some(found) = all_equivs.iter().find(|(name, _)| name == req) else {
                    return false;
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
        return false;
    }
    out.push(Construct::UnifyStart {
        negate: is_yes(u.negate.as_deref()),
        features,
    });
    for item in &u.items {
        match item {
            XUnifyItem::Feature(_) => {}
            XUnifyItem::Token(t) => match lower_token(t, case_sensitive) {
                Some(p) => out.push(Construct::Token(p)),
                None => return false,
            },
            XUnifyItem::And(g) => match lower_group(g, case_sensitive) {
                Some(alts) => out.push(Construct::And(alts)),
                None => return false,
            },
            XUnifyItem::Or(g) => match lower_group(g, case_sensitive) {
                Some(alts) => out.push(Construct::Or(alts)),
                None => return false,
            },
            XUnifyItem::Marker(m) => {
                out.push(Construct::MarkerStart);
                if !lower_items(&m.items, out, case_sensitive, unifications) {
                    return false;
                }
                out.push(Construct::MarkerEnd);
            }
            XUnifyItem::UnifyIgnore(ign) => {
                out.push(Construct::UnifyIgnoreStart);
                if !lower_items(&ign.items, out, case_sensitive, unifications) {
                    return false;
                }
                out.push(Construct::UnifyIgnoreEnd);
            }
        }
    }
    out.push(Construct::UnifyEnd);
    true
}

/// Lower an `<and>`/`<or>` group's tokens, or `None` if any token is unsupported.
fn lower_group(g: &XGroup, case_sensitive: bool) -> Option<Vec<TokenPat>> {
    let alts: Option<Vec<TokenPat>> = g
        .token
        .iter()
        .map(|t| lower_token(t, case_sensitive))
        .collect();
    alts.filter(|a| !a.is_empty())
}

/// Lower a `<token>` to a [`TokenPat`], or `None` if it carries a `<match>` back-reference.
/// `pattern_case_sensitive` is the enclosing pattern's `case_sensitive`.
fn lower_token(t: &XToken, pattern_case_sensitive: bool) -> Option<TokenPat> {
    if !t.r#match.is_empty() {
        return None;
    }
    let mut token = TokenPat {
        text: trimmed(t.text.as_deref()),
        postag: t.postag.clone(),
        regexp: is_yes(t.regexp.as_deref()),
        postag_regexp: is_yes(t.postag_regexp.as_deref()),
        negate_pos: is_yes(t.negate_pos.as_deref()),
        negate: is_yes(t.negate.as_deref()),
        inflected: is_yes(t.inflected.as_deref()),
        min: t.min,
        max: t.max,
        skip: t.skip,
        case_sensitive: false, // resolved below
        space_before: space_before(t.spacebefore.as_deref()),
        exceptions: t.exception.iter().map(lower_exception).collect(),
        chunk: t
            .chunk
            .clone()
            .map(|tag| (tag, false))
            .or_else(|| t.chunk_re.clone().map(|tag| (tag, true)))
            .map(|(tag, regexp)| Box::new(ChunkPat { tag, regexp })),
    };
    let explicit = |v: Option<&str>| v.map(|v| is_yes(Some(v)));
    let exceptions_explicit: Vec<Option<bool>> = t
        .exception
        .iter()
        .map(|e| explicit(e.case_sensitive.as_deref()))
        .collect();
    crate::resolve_case(
        &mut token,
        pattern_case_sensitive,
        explicit(t.case_sensitive.as_deref()),
        &exceptions_explicit,
    );
    Some(token)
}

/// LT's `spacebefore` (`yes`/`no`/`ignore`) as an optional whitespace constraint.
fn space_before(s: Option<&str>) -> Option<bool> {
    match s {
        Some("yes") => Some(true),
        Some("no") => Some(false),
        _ => None,
    }
}

fn lower_exception(e: &XException) -> ExceptionPat {
    ExceptionPat {
        text: trimmed(e.text.as_deref()),
        postag: e.postag.clone(),
        regexp: is_yes(e.regexp.as_deref()),
        postag_regexp: is_yes(e.postag_regexp.as_deref()),
        negate_pos: is_yes(e.negate_pos.as_deref()),
        inflected: is_yes(e.inflected.as_deref()),
        negate: is_yes(e.negate.as_deref()),
        case_sensitive: is_yes(e.case_sensitive.as_deref()),
        scope: match e.scope.as_deref() {
            Some("next") => ExceptionScope::Next,
            Some("previous") => ExceptionScope::Previous,
            _ => ExceptionScope::Current,
        },
        space_before: space_before(e.spacebefore.as_deref()),
    }
}

/// Lower a `<disambig>` element into a [`TagAction`].
fn lower_action(d: &XDisambig) -> TagAction {
    if !d.r#match.is_empty() {
        return TagAction::Unsupported;
    }
    let wds: Vec<WdReading> =
        d.wd.iter()
            .map(|w| WdReading {
                pos: w.pos.clone(),
                lemma: w.lemma.clone(),
            })
            .collect();
    match d.action.as_deref().unwrap_or("replace") {
        "replace" => {
            if wds.is_empty() {
                TagAction::Replace {
                    postags: d.postag.iter().cloned().collect(),
                    lemmas: Vec::new(),
                }
            } else {
                TagAction::ReplacePerToken { readings: wds }
            }
        }
        "add" => {
            if wds.is_empty() {
                TagAction::Add {
                    postags: d.postag.iter().cloned().collect(),
                    lemmas: Vec::new(),
                }
            } else {
                TagAction::AddPerToken { readings: wds }
            }
        }
        "remove" => {
            if wds.is_empty() {
                // LT `DisambiguationPatternRuleReplacer` compiles `action="remove" postag="…"` as a
                // full-string Java regex whether or not `postag_regexp="yes"` is set.
                TagAction::Remove {
                    postags: d.postag.iter().cloned().collect(),
                    lemmas: Vec::new(),
                    postag_regexp: true,
                }
            } else {
                TagAction::RemovePerToken { readings: wds }
            }
        }
        // LT matches a filter's postag as a regex whether or not `postag_regexp` is set
        // (`DisambiguationPatternRuleReplacer`, FILTER, v6.8): `postag="NN.*"` keeps the NN readings.
        "filter" => TagAction::Filter {
            postags: d.postag.iter().cloned().collect(),
            postag_regexp: true,
        },
        "filterall" => TagAction::FilterAll,
        "unify" => TagAction::Unify,
        "immunize" => TagAction::Immunize,
        "ignore_spelling" => TagAction::IgnoreSpelling,
        "addchunk" => {
            let chunks: Vec<String> = wds.into_iter().filter_map(|w| w.pos).collect();
            if chunks.is_empty() {
                TagAction::Unsupported
            } else {
                TagAction::AddChunk { chunks }
            }
        }
        _ => TagAction::Unsupported,
    }
}

/// A trimmed, non-empty string.
fn trimmed(text: Option<&str>) -> Option<String> {
    text.map(|s| s.trim().to_owned()).filter(|s| !s.is_empty())
}

/// LT's `yes`/`no` attribute → bool (absent = false).
fn is_yes(v: Option<&str>) -> bool {
    v.is_some_and(|s| s.eq_ignore_ascii_case("yes"))
}

// ---- The serde model mirroring disambiguation.xml ---------------------------------------------

#[derive(Debug, Deserialize)]
struct XRules {
    #[serde(rename = "$value", default)]
    items: Vec<XTopItem>,
}

#[derive(Debug, Deserialize)]
#[allow(
    clippy::large_enum_variant,
    reason = "transient parse type; boxing complicates serde for zero runtime gain"
)]
enum XTopItem {
    #[serde(rename = "unification")]
    Unification(XUnification),
    #[serde(rename = "rulegroup")]
    Rulegroup(XRulegroup),
    #[serde(rename = "rule")]
    Rule(XRule),
    #[serde(other)]
    Other,
}

#[derive(Debug, Deserialize)]
struct XUnification {
    #[serde(rename = "@feature")]
    feature: String,
    #[serde(default)]
    equivalence: Vec<XEquivalence>,
}

#[derive(Debug, Deserialize)]
struct XEquivalence {
    #[serde(rename = "@type")]
    type_: String,
    token: XToken,
}

#[derive(Debug, Deserialize)]
struct XRulegroup {
    #[serde(rename = "@id")]
    id: Option<String>,
    #[serde(rename = "@default")]
    default: Option<String>,
    #[serde(default)]
    antipattern: Vec<XPattern>,
    #[serde(default)]
    rule: Vec<XRule>,
}

#[derive(Debug, Deserialize)]
struct XRule {
    #[serde(rename = "@id")]
    id: Option<String>,
    #[serde(rename = "@default")]
    default: Option<String>,
    pattern: Option<XPattern>,
    #[serde(default)]
    antipattern: Vec<XPattern>,
    filter: Option<XFilter>,
    disambig: Option<XDisambig>,
}

/// A rule's `<filter class="…" args="…"/>`.
#[derive(Debug, Deserialize)]
struct XFilter {
    #[serde(rename = "@class")]
    class: String,
    #[serde(rename = "@args", default)]
    args: String,
}

#[derive(Debug, Deserialize)]
struct XPattern {
    #[serde(rename = "@case_sensitive")]
    case_sensitive: Option<String>,
    #[serde(rename = "$value", default)]
    items: Vec<XPatItem>,
}

#[derive(Debug, Deserialize)]
#[allow(
    clippy::large_enum_variant,
    reason = "transient parse type; boxing would complicate the serde derive for no runtime benefit"
)]
enum XPatItem {
    #[serde(rename = "token")]
    Token(XToken),
    #[serde(rename = "marker")]
    Marker(XMarker),
    #[serde(rename = "and")]
    And(XGroup),
    #[serde(rename = "or")]
    Or(XGroup),
    #[serde(rename = "unify")]
    Unify(XUnify),
    #[serde(rename = "unify-ignore")]
    UnifyIgnore(XUnifyIgnore),
    #[serde(rename = "feature")]
    Feature(serde::de::IgnoredAny),
}

#[derive(Debug, Deserialize)]
struct XUnify {
    #[serde(rename = "@negate")]
    negate: Option<String>,
    #[serde(rename = "$value", default)]
    items: Vec<XUnifyItem>,
}

#[derive(Debug, Deserialize)]
#[allow(
    clippy::large_enum_variant,
    reason = "transient parse type; boxing would complicate the serde derive for no runtime benefit"
)]
enum XUnifyItem {
    #[serde(rename = "feature")]
    Feature(XFeature),
    #[serde(rename = "token")]
    Token(XToken),
    #[serde(rename = "and")]
    And(XGroup),
    #[serde(rename = "or")]
    Or(XGroup),
    #[serde(rename = "marker")]
    Marker(XMarker),
    #[serde(rename = "unify-ignore")]
    UnifyIgnore(XUnifyIgnore),
}

#[derive(Debug, Deserialize)]
struct XUnifyIgnore {
    #[serde(rename = "$value", default)]
    items: Vec<XPatItem>,
}

#[derive(Debug, Deserialize)]
struct XFeature {
    #[serde(rename = "@id")]
    id: String,
    #[serde(rename = "type", default)]
    types: Vec<XFeatureType>,
}

#[derive(Debug, Deserialize)]
struct XFeatureType {
    #[serde(rename = "@id")]
    id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct XMarker {
    #[serde(rename = "$value", default)]
    items: Vec<XPatItem>,
}

#[derive(Debug, Deserialize)]
struct XGroup {
    #[serde(default)]
    token: Vec<XToken>,
}

#[derive(Debug, Default, Deserialize)]
struct XToken {
    #[serde(rename = "@postag")]
    postag: Option<String>,
    #[serde(rename = "@postag_regexp")]
    postag_regexp: Option<String>,
    #[serde(rename = "@spacebefore")]
    spacebefore: Option<String>,
    #[serde(rename = "@negate_pos")]
    negate_pos: Option<String>,
    #[serde(rename = "@regexp")]
    regexp: Option<String>,
    #[serde(rename = "@negate")]
    negate: Option<String>,
    #[serde(rename = "@inflected")]
    inflected: Option<String>,
    #[serde(rename = "@min")]
    min: Option<i32>,
    #[serde(rename = "@max")]
    max: Option<i32>,
    #[serde(rename = "@skip")]
    skip: Option<i32>,
    #[serde(rename = "@case_sensitive")]
    case_sensitive: Option<String>,
    #[serde(rename = "@chunk")]
    chunk: Option<String>,
    #[serde(rename = "@chunk_re")]
    chunk_re: Option<String>,
    #[serde(rename = "$text")]
    text: Option<String>,
    #[serde(default)]
    exception: Vec<XException>,
    #[serde(default, rename = "match")]
    r#match: Vec<serde::de::IgnoredAny>,
}

#[derive(Debug, Default, Deserialize)]
struct XException {
    #[serde(rename = "@postag")]
    postag: Option<String>,
    #[serde(rename = "@postag_regexp")]
    postag_regexp: Option<String>,
    #[serde(rename = "@negate_pos")]
    negate_pos: Option<String>,
    #[serde(rename = "@regexp")]
    regexp: Option<String>,
    #[serde(rename = "@negate")]
    negate: Option<String>,
    #[serde(rename = "@inflected")]
    inflected: Option<String>,
    #[serde(rename = "@case_sensitive")]
    case_sensitive: Option<String>,
    #[serde(rename = "@spacebefore")]
    spacebefore: Option<String>,
    #[serde(rename = "@scope")]
    scope: Option<String>,
    #[serde(rename = "$text")]
    text: Option<String>,
}

#[derive(Debug, Deserialize)]
struct XDisambig {
    #[serde(rename = "@action")]
    action: Option<String>,
    #[serde(rename = "@postag")]
    postag: Option<String>,
    #[serde(default)]
    wd: Vec<XWd>,
    #[serde(default, rename = "match")]
    r#match: Vec<serde::de::IgnoredAny>,
}

#[derive(Debug, Deserialize)]
struct XWd {
    #[serde(rename = "@pos")]
    pos: Option<String>,
    #[serde(rename = "@lemma")]
    lemma: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `chunk` and `chunk_re` are lowered on plain tokens and inside `<and>` (E_NP_VBP, en).
    #[test]
    fn chunk_constraints_are_lowered() {
        let xml = "<rules><rule id=\"X\"><pattern>\
                   <and><token chunk=\"E-NP-plural\"/><token postag=\"NNS\"/></and>\
                   <marker><token chunk_re=\"B-VP|I-VP\"/></marker></pattern>\
                   <disambig postag=\"VBP\"/></rule></rules>";
        let rep = lower_disambiguation_str(xml, None).expect("lower");
        let rule = &rep.rules[0];
        let chunks: Vec<Option<(String, bool)>> = rule
            .pattern
            .iter()
            .flat_map(|c| match c {
                Construct::Token(t) => vec![t],
                Construct::And(ts) => ts.iter().collect(),
                _ => vec![],
            })
            .map(|t| t.chunk.as_ref().map(|c| (c.tag.clone(), c.regexp)))
            .collect();
        assert_eq!(
            chunks,
            [
                Some(("E-NP-plural".to_owned(), false)),
                None,
                Some(("B-VP|I-VP".to_owned(), true)),
            ]
        );
        assert!(!matches!(rule.action, TagAction::Unsupported));
    }

    /// A rule's `<filter>` is kept as the pattern's last construct (IGNORE_ENGLISH_WORDS2, de).
    #[test]
    fn filters_are_kept() {
        let xml = "<rules><rule id=\"X\"><pattern><token postag=\"_english_ignore_\"/>\
                   <marker><token regexp=\"yes\">[a-z]+</token></marker></pattern>\
                   <filter class=\"org.languagetool.rules.IsEnglishWordFilter\" \
                   args=\"formPositions:2\"/>\
                   <disambig action=\"add\"><wd pos=\"_english_ignore_\"/></disambig></rule></rules>";
        let rep = lower_disambiguation_str(xml, None).expect("lower");
        let rule = &rep.rules[0];
        assert!(matches!(
            rule.pattern.last(),
            Some(Construct::Opaque { class, args })
                if class == "org.languagetool.rules.IsEnglishWordFilter" && args == "formPositions:2"
        ));
        assert!(!matches!(rule.action, TagAction::Unsupported));
    }

    /// Regression: `<pattern case_sensitive="yes">` in disambiguation.xml must make its tokens
    /// case-sensitive (98 such patterns in en, 284 in de) — else uppercase regexes mis-tag.
    #[test]
    fn pattern_case_sensitive_propagates_in_disambig() {
        let xml = "<rules><rule id=\"X\"><pattern case_sensitive=\"yes\">\
                   <token regexp=\"yes\">[A-Z]+</token></pattern>\
                   <disambig postag=\"NNP\"/></rule></rules>";
        let rep = lower_disambiguation_str(xml, None).expect("lower");
        assert!(
            rep.rules[0]
                .pattern
                .iter()
                .any(|c| matches!(c, Construct::Token(t) if t.case_sensitive)),
            "disambig pattern-level case_sensitive was not propagated to the token",
        );
    }

    /// `negate_pos`, `scope` and `spacebefore` on tokens and exceptions must survive lowering.
    #[test]
    fn negate_pos_scope_and_spacebefore_are_lowered() {
        let xml = "<rules><rule id=\"X\"><pattern>\
                   <token postag=\"V.*\" postag_regexp=\"yes\" negate_pos=\"yes\" spacebefore=\"no\">\
                   <exception postag=\"N\" negate_pos=\"yes\" scope=\"next\" spacebefore=\"yes\"/>\
                   </token></pattern>\
                   <disambig postag=\"NNP\"/></rule></rules>";
        let rep = lower_disambiguation_str(xml, None).expect("lower");
        let Some(Construct::Token(t)) = rep.rules[0].pattern.first() else {
            panic!("expected a token, got {:?}", rep.rules[0].pattern);
        };
        assert!(t.negate_pos, "token negate_pos dropped");
        let [e] = t.exceptions.as_slice() else {
            panic!("expected one exception, got {:?}", t.exceptions);
        };
        assert!(e.negate_pos, "exception negate_pos dropped");
        assert_eq!(e.scope, ExceptionScope::Next);
        assert_eq!(t.space_before, Some(false), "token spacebefore dropped");
        assert_eq!(e.space_before, Some(true), "exception spacebefore dropped");
    }

    #[test]
    fn preserves_document_order_inherits_group_antipatterns_and_skips_off() {
        let xml = r#"<rules>
            <rule id="FIRST"><pattern><token>a</token></pattern><disambig action="immunize"/></rule>
            <rulegroup id="G" default="on">
                <antipattern><token>skip</token></antipattern>
                <rule id="IN_GROUP"><pattern><token>b</token></pattern><disambig action="filterall"/></rule>
                <rule id="OFF_IN_GROUP" default="off"><pattern><token>c</token></pattern><disambig action="immunize"/></rule>
            </rulegroup>
            <rulegroup id="OFF_GROUP" default="temp_off">
                <rule id="NOPE"><pattern><token>d</token></pattern><disambig action="immunize"/></rule>
            </rulegroup>
            <rule id="LAST"><pattern><token>e</token></pattern><disambig action="ignore_spelling"/></rule>
        </rules>"#;
        let rep = lower_disambiguation_str(xml, None).expect("lower");
        let ids: Vec<&str> = rep.rules.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(ids, vec!["FIRST", "IN_GROUP", "LAST"]);
        assert!(matches!(rep.rules[0].action, TagAction::Immunize));
        assert_eq!(rep.rules[1].antipatterns.len(), 1);
        assert!(matches!(rep.rules[1].action, TagAction::FilterAll));
        assert!(matches!(rep.rules[2].action, TagAction::IgnoreSpelling));
    }

    #[test]
    fn lowers_unify_and_per_token_and_addchunk_actions() {
        let xml = r#"<rules>
            <unification feature="num">
                <equivalence type="sg"><token postag="N.*S" postag_regexp="yes"/></equivalence>
                <equivalence type="pl"><token postag="N.*P" postag_regexp="yes"/></equivalence>
            </unification>
            <rule id="U">
                <pattern>
                    <unify>
                        <feature id="num"/>
                        <token>la</token>
                        <unify-ignore><token>muy</token></unify-ignore>
                        <token>casa</token>
                    </unify>
                </pattern>
                <disambig action="unify"/>
            </rule>
            <rule id="MULTI_WD">
                <pattern><token>a</token><token>b</token></pattern>
                <disambig action="replace"><wd pos="DT" lemma="a"/><wd pos="NN" lemma="b"/></disambig>
            </rule>
            <rule id="CHK">
                <pattern><token>tener</token><token>que</token></pattern>
                <disambig action="addchunk"><wd pos="GV"/><wd pos="GV"/></disambig>
            </rule>
        </rules>"#;
        let rep = lower_disambiguation_str(xml, None).expect("lower");
        assert_eq!(rep.rules.len(), 3);
        assert!(matches!(rep.rules[0].action, TagAction::Unify));
        assert!(matches!(
            rep.rules[0].pattern.first(),
            Some(Construct::UnifyStart { .. })
        ));
        assert!(
            rep.rules[0]
                .pattern
                .iter()
                .any(|c| matches!(c, Construct::UnifyIgnoreStart))
        );
        assert!(matches!(
            rep.rules[1].action,
            TagAction::ReplacePerToken { ref readings } if readings.len() == 2
        ));
        assert!(matches!(
            rep.rules[2].action,
            TagAction::AddChunk { ref chunks } if chunks == &["GV".to_owned(), "GV".to_owned()]
        ));
    }

    #[test]
    fn parses_en_and_es_multiwords() {
        let en = "# comment\nstatus quo\tNN:UN # trailing comment\nMoulin Rouge\tNNP\n";
        assert_eq!(
            parse_multiwords(en),
            vec![
                MultiwordEntry {
                    phrase: "status quo".to_owned(),
                    postag: "NN:UN".to_owned(),
                },
                MultiwordEntry {
                    phrase: "Moulin Rouge".to_owned(),
                    postag: "NNP".to_owned(),
                },
            ]
        );
        let es = "#separatorRegExp=[\\t;]\ntime-lapse;NCMS000\nAhmed al-Sharaa;NPMSSP0\n";
        assert_eq!(
            parse_multiwords(es),
            vec![
                MultiwordEntry {
                    phrase: "time-lapse".to_owned(),
                    postag: "NCMS000".to_owned(),
                },
                MultiwordEntry {
                    phrase: "Ahmed al-Sharaa".to_owned(),
                    postag: "NPMSSP0".to_owned(),
                },
            ]
        );
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "lowers LT's full disambiguation.xml; far too slow under miri"
    )]
    fn lowers_real_disambiguation_xml() {
        let path = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../"))
            .join(DEFAULT_DISAMBIGUATION);
        if !path.exists() {
            eprintln!("skip: {} not fetched", path.display());
            return;
        }
        let report = lower_disambiguation(&path).expect("lower disambiguation.xml");
        let n = report.rules.len();
        let applied = report.applicable;
        assert!(n > 800, "expected ~1000 rules, got {n}");
        assert!(
            applied > 700,
            "expected most rules applicable with filterall/ignore_spelling/unify, got {applied}"
        );
    }
}
