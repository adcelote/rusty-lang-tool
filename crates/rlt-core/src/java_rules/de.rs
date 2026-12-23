//! German LanguageTool 6.8 core Java rules:
//! - `DE_AGREEMENT` (`org.languagetool.rules.de.AgreementRule`)
//! - `DE_VERBAGREEMENT` (`org.languagetool.rules.de.VerbAgreementRule`)
//! - `DE_CASE` (`org.languagetool.rules.de.CaseRule`)

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use regex::Regex;

use super::{JavaRulesData, RuleCtx, has_tag_prefix, is_sent_start};
use crate::string_tools::{is_all_uppercase, is_mixed_case, uppercase_first_char};
use crate::{Diagnostic, Lexicon, Span, Synthesizer, Token, fold_case, lowercase_first};

type OldSpellingPhrase = (Vec<String>, Vec<String>);

/// Parsed runtime data for German Java rules (from LT's `resource/de/*.txt` when present).
#[derive(Debug, Default)]
pub(crate) struct DeRuleData {
    /// Exact single-word case-sensitive exceptions from `case_rule_exceptions.txt`.
    case_exception_words: HashSet<String>,
    /// Multi-word exception patterns keyed by first exact token.
    case_exception_phrases: HashMap<String, Vec<Vec<String>>>,
    /// Ambiguous capitalized words (`ambiguous_case.txt`).
    ambiguous_case: HashSet<String>,
    /// Single-word old→new German spelling entries (`alt_neu.csv`).
    old_spelling_words: HashMap<String, Vec<String>>,
    /// Multi-word old→new German spelling entries keyed by exact first token (`alt_neu.csv`).
    old_spelling_phrases: HashMap<String, Vec<OldSpellingPhrase>>,
}

fn is_plain_word(s: &str) -> bool {
    !s.is_empty()
        && s.chars().all(|c| {
            c.is_alphanumeric() || c == '-' || c == 'ä' || c == 'ö' || c == 'ü' || c == 'ß'
        })
}

impl DeRuleData {
    pub(crate) fn parse(data: &JavaRulesData) -> Self {
        let mut case_exception_words = HashSet::new();
        let mut case_exception_phrases: HashMap<String, Vec<Vec<String>>> = HashMap::new();
        if let Some(raw) = &data.de_case_exceptions {
            for line in raw.lines() {
                let line = line.trim();
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                if !line.contains(' ') && is_plain_word(line) {
                    case_exception_words.insert(line.to_owned());
                } else if line.split_whitespace().all(is_plain_word) {
                    let words: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
                    if let Some(first) = words.first() {
                        case_exception_phrases
                            .entry(first.clone())
                            .or_default()
                            .push(words);
                    }
                }
            }
        }
        let mut ambiguous_case = HashSet::new();
        if let Some(raw) = &data.de_ambiguous_case {
            for line in raw.lines() {
                let line = line.trim();
                if !line.is_empty() && !line.starts_with('#') {
                    ambiguous_case.insert(line.to_owned());
                }
            }
        }
        let mut old_spelling_words: HashMap<String, Vec<String>> = HashMap::new();
        let mut old_spelling_phrases: HashMap<String, Vec<OldSpellingPhrase>> = HashMap::new();
        if let Some(raw) = &data.de_old_spelling {
            for line in raw.lines() {
                let line = line.trim();
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                let Some((lhs, rhs)) = line.split_once(';') else {
                    continue;
                };
                let repls: Vec<String> = rhs
                    .split('|')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .collect();
                if repls.is_empty() {
                    continue;
                }
                for old in lhs.split('|').map(str::trim).filter(|s| !s.is_empty()) {
                    let words: Vec<String> = old.split_whitespace().map(str::to_owned).collect();
                    if words.len() == 1 {
                        old_spelling_words.insert(words[0].clone(), repls.clone());
                    } else if words.len() >= 2 {
                        old_spelling_phrases
                            .entry(words[0].clone())
                            .or_default()
                            .push((words, repls.clone()));
                    }
                }
            }
            for entries in old_spelling_phrases.values_mut() {
                entries.sort_unstable_by_key(|(words, _)| std::cmp::Reverse(words.len()));
            }
        }
        Self {
            case_exception_words,
            case_exception_phrases,
            ambiguous_case,
            old_spelling_words,
            old_spelling_phrases,
        }
    }
}

// ---------------------------------------------------------------------------
// Morphy Tag Helpers (`GermanHelper` / `AgreementTools`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct AgreeCat {
    kasus: &'static str,       // NOM | AKK | DAT | GEN
    numerus: &'static str,     // SIN | PLU
    genus: &'static str,       // MAS | FEM | NEU
    det: Option<&'static str>, // DEF | IND (for adjectives)
}

fn norm_kasus(s: &str) -> Option<&'static str> {
    match s {
        "NOM" => Some("NOM"),
        "AKK" => Some("AKK"),
        "DAT" => Some("DAT"),
        "GEN" => Some("GEN"),
        _ => None,
    }
}

fn norm_numerus(s: &str) -> Option<&'static str> {
    match s {
        "SIN" => Some("SIN"),
        "PLU" => Some("PLU"),
        _ => None,
    }
}

fn norm_genus(s: &str) -> Option<&'static str> {
    match s {
        "MAS" => Some("MAS"),
        "FEM" => Some("FEM"),
        "NEU" => Some("NEU"),
        "ALG" | "NOG" => Some("ALG"),
        _ => None,
    }
}

fn norm_det(s: &str) -> Option<&'static str> {
    match s {
        "DEF" => Some("DEF"),
        "IND" => Some("IND"),
        _ => None,
    }
}

/// Extract agreement categories `(KAS, NUM, GEN, DET)` from a German token's Morphy POS tags.
/// Mirrors LT's `AgreementTools.getAgreementCategories` (expanding `ALG` to MAS/FEM/NEU and
/// optionally ignoring `:SOL` adjective readings when a determiner precedes).
fn agreement_categories(tok: &Token, ignore_sol: bool, role: TokenRole) -> HashSet<AgreeCat> {
    let mut out = HashSet::new();
    let skip_stv = role == TokenRole::Det
        && tok.tags.iter().any(|t| {
            !t.ends_with(":STV")
                && (t.starts_with("ART:")
                    || t.starts_with("PRO:POS:")
                    || t.starts_with("PRO:DEM:")
                    || t.starts_with("PRO:IND:")
                    || t.starts_with("PRO:REL:"))
        });
    for tag in &tok.tags {
        if ignore_sol && tag.ends_with(":SOL") {
            continue;
        }
        if skip_stv && tag.ends_with(":STV") {
            continue;
        }
        let parts: Vec<&str> = tag.split(':').collect();
        let (kas_str, num_str, gen_str, det_str) = match (role, parts.first().copied()) {
            (TokenRole::Noun, Some("SUB")) => (
                parts.get(1).copied(),
                parts.get(2).copied(),
                parts.get(3).copied(),
                None,
            ),
            (TokenRole::Det, Some("ART")) => (
                parts.get(2).copied(),
                parts.get(3).copied(),
                parts.get(4).copied(),
                parts.get(1).copied(),
            ),
            (TokenRole::Det, Some("PRO")) => {
                // PRO:POS:NOM:SIN:MAS[:STV|:BEG] or PRO:DEM:... / PRO:IND:...
                if matches!(parts.get(1).copied(), Some("POS" | "DEM" | "IND" | "REL")) {
                    (
                        parts.get(2).copied(),
                        parts.get(3).copied(),
                        parts.get(4).copied(),
                        None,
                    )
                } else {
                    continue;
                }
            }
            (TokenRole::Adj, Some("ADJ" | "PA1" | "PA2")) => {
                // ADJ:NOM:SIN:MAS:GRU:DEF or PA2:NOM:PLU:FEM:GRU:SOL:VER
                (
                    parts.get(1).copied(),
                    parts.get(2).copied(),
                    parts.get(3).copied(),
                    parts.get(5).copied(),
                )
            }
            _ => continue,
        };
        let (Some(kasus), Some(numerus), Some(genus)) = (
            kas_str.and_then(norm_kasus),
            num_str.and_then(norm_numerus),
            gen_str.and_then(norm_genus),
        ) else {
            continue;
        };
        let det = det_str.and_then(norm_det);
        let genera: &[&'static str] = if genus == "ALG" {
            &["MAS", "FEM", "NEU"]
        } else {
            &[genus]
        };
        for &g in genera {
            if role == TokenRole::Adj {
                if let Some(d) = det {
                    out.insert(AgreeCat {
                        kasus,
                        numerus,
                        genus: g,
                        det: Some(d),
                    });
                } else {
                    out.insert(AgreeCat {
                        kasus,
                        numerus,
                        genus: g,
                        det: None,
                    });
                }
            } else {
                out.insert(AgreeCat {
                    kasus,
                    numerus,
                    genus: g,
                    det: None,
                });
            }
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokenRole {
    Det,
    Adj,
    Noun,
}

fn is_det_token(tok: &Token) -> bool {
    if tok.tags.is_empty() {
        return false;
    }
    tok.tags.iter().any(|t| {
        !t.ends_with(":STV")
            && (t.starts_with("ART:")
                || t.starts_with("PRO:POS:")
                || t.starts_with("PRO:DEM:")
                || t.starts_with("PRO:IND:"))
    }) && !tok.tags.iter().any(|t| {
        t == "PRP:AKK"
            || t == "PRP:DAT"
            || t == "PRP:GEN"
            || t == "KON:UNT"
            || t == "KON:NEB"
            || t == "ADV:MOD"
    })
}

fn is_noun_token(tok: &Token) -> bool {
    let starts_upper = tok.text.chars().next().is_some_and(char::is_uppercase);
    starts_upper
        && tok.tags.iter().any(|t| t.starts_with("SUB:"))
        && !tok
            .tags
            .iter()
            .any(|t| t.starts_with("EIG:") || t.starts_with("ABK"))
        && !tok.tags.iter().any(|t| {
            t.ends_with(":GEN")
                && tok.text.ends_with('s')
                && t.starts_with("SUB:")
                && tok.tags.len() == 1
        })
}

fn is_pure_noun_token(tok: &Token) -> bool {
    is_noun_token(tok)
        && !tok.tags.iter().any(|t| {
            (t.starts_with("VER:") && !t.starts_with("VER:IMP:") && !t.ends_with(":NEB"))
                || t.starts_with("ADJ:")
                || t.starts_with("PRP:")
                || t.starts_with("KON:")
                || t.starts_with("ADV:")
                || t.starts_with("PRO:")
                || t.starts_with("ART:")
        })
}

fn is_adj_token(tok: &Token) -> bool {
    let starts_lower = tok.text.chars().next().is_some_and(char::is_lowercase);
    let has_adj = tok
        .tags
        .iter()
        .any(|t| t.starts_with("ADJ:") || t.starts_with("PA1:") || t.starts_with("PA2:"));
    starts_lower
        && has_adj
        && !tok.tags.iter().any(|t| {
            t.starts_with("PRP:")
                || t.starts_with("KON:")
                || t.starts_with("ADV:")
                || t.starts_with("ART:")
                || t.starts_with("PRO:")
                || t.starts_with("VER:INF:")
                || t.starts_with("VER:PA2:")
                || t.starts_with("VER:AUX:")
                || t.starts_with("VER:MOD:")
        })
}

fn cats_agree_pair(a: &HashSet<AgreeCat>, b: &HashSet<AgreeCat>) -> bool {
    a.iter().any(|x| {
        b.iter().any(|y| {
            x.kasus == y.kasus
                && x.numerus == y.numerus
                && x.genus == y.genus
                && (x.det.is_none() || y.det.is_none() || x.det == y.det)
        })
    })
}

fn cats_agree_triple(
    det: &HashSet<AgreeCat>,
    adj: &HashSet<AgreeCat>,
    noun: &HashSet<AgreeCat>,
    det_word: &str,
) -> bool {
    let det_lower: String = fold_case(det_word).collect();
    let check_det_type = matches!(
        det_lower.as_str(),
        "der" | "die" | "das" | "den" | "dem" | "des"
    ) || det_lower.starts_with("dies")
        || det_lower.starts_with("jed")
        || det_lower.starts_with("welch")
        || det_lower.starts_with("all");
    let expected_def = if check_det_type {
        Some("DEF")
    } else if matches!(
        det_lower.as_str(),
        "ein" | "eine" | "einen" | "einem" | "einer" | "eines"
    ) || det_lower.starts_with("kein")
        || det_lower.starts_with("mein")
        || det_lower.starts_with("dein")
        || det_lower.starts_with("sein")
        || det_lower.starts_with("unser")
        || det_lower.starts_with("euer")
        || det_lower.starts_with("ihr")
    {
        Some("IND")
    } else {
        None
    };

    det.iter().any(|d| {
        adj.iter().any(|a| {
            d.kasus == a.kasus
                && d.numerus == a.numerus
                && d.genus == a.genus
                && expected_def.is_none_or(|ed| a.det.is_none() || a.det == Some(ed))
                && noun
                    .iter()
                    .any(|n| n.kasus == d.kasus && n.numerus == d.numerus && n.genus == d.genus)
        })
    })
}

fn is_agreement_exception(sent: &[Token], det_idx: usize, noun_idx: usize) -> bool {
    let det_l: String = fold_case(&sent[det_idx].text).collect();
    let noun_text = sent[noun_idx].text.as_str();
    if sent
        .get(noun_idx + 1)
        .is_some_and(|n| n.text == "/" && n.span.start == sent[noun_idx].span.end)
    {
        return true;
    }
    if sent
        .get(noun_idx + 1)
        .is_some_and(|n| matches!(n.text.as_str(), "-" | "–"))
        && sent
            .get(noun_idx + 2)
            .is_some_and(|c| matches!(c.text.as_str(), "und" | "oder" | "bzw." | "sowie"))
    {
        return true;
    }
    if matches!(det_l.as_str(), "allen" | "allem" | "aller") && noun_text == "Grund" {
        return true;
    }
    if matches!(
        det_l.as_str(),
        "viel" | "wenig" | "etwas" | "mehr" | "genug" | "solch" | "deren" | "dessen"
    ) {
        return true;
    }
    if det_l == "ein" && matches!(noun_text, "Paar" | "paar" | "bisschen" | "wenig") {
        return true;
    }
    // Skip determiner that could also be a relative/demonstrative pronoun across a verb or comma.
    if matches!(
        det_l.as_str(),
        "der" | "die" | "das" | "den" | "dem" | "des" | "dessen" | "deren"
    ) && sent
        .get(noun_idx + 1)
        .is_some_and(|n| has_tag_prefix(n, "SUB:"))
    {
        // Noun compound / apposition chain like "das Buch Peters" or "die Stadt Berlin"
        return true;
    }
    // Skip if preceded by preposition demanding a specific case? No, that helps disambiguate,
    // except skip `mit mir`, `ohne mich`, etc. (handled since personal pronouns aren't Det).
    // Skip `das` / `die` / `der` followed by a noun that forms a separate clause object (e.g.
    // "Er gab ihr das Buch", "Ich sah, die Frau ging", "weil der Mann...").
    // Also skip if `det` is preceded by a comma or verb where `die`/`der`/`das` might be a
    // relative pronoun referring back to an earlier noun!
    if det_idx > 0
        && matches!(
            det_l.as_str(),
            "ein" | "eine" | "einen" | "einem" | "einer" | "eines"
        )
        && {
            let prev_l: String = fold_case(&sent[det_idx - 1].text).collect();
            matches!(
                prev_l.as_str(),
                "der" | "die" | "das" | "den" | "dem" | "des"
            )
        }
    {
        return true;
    }
    if det_idx > 0
        && matches!(sent[det_idx - 1].text.as_str(), "," | ";")
        && matches!(
            det_l.as_str(),
            "der" | "die" | "das" | "den" | "dem" | "des"
        )
    {
        return true;
    }
    false
}

fn expected_adj_def(det_word: &str) -> Option<&'static str> {
    let det_lower: String = fold_case(det_word).collect();
    if matches!(
        det_lower.as_str(),
        "der" | "die" | "das" | "den" | "dem" | "des"
    ) || det_lower.starts_with("dies")
        || det_lower.starts_with("jed")
        || det_lower.starts_with("welch")
        || det_lower.starts_with("all")
    {
        Some("DEF")
    } else if matches!(
        det_lower.as_str(),
        "ein" | "eine" | "einen" | "einem" | "einer" | "eines"
    ) || det_lower.starts_with("kein")
        || det_lower.starts_with("mein")
        || det_lower.starts_with("dein")
        || det_lower.starts_with("sein")
        || det_lower.starts_with("unser")
        || det_lower.starts_with("euer")
        || det_lower.starts_with("ihr")
    {
        Some("IND")
    } else {
        None
    }
}

fn cats_agree_quad(
    det: &HashSet<AgreeCat>,
    adj1: &HashSet<AgreeCat>,
    adj2: &HashSet<AgreeCat>,
    noun: &HashSet<AgreeCat>,
    det_word: &str,
) -> bool {
    let expected_def = expected_adj_def(det_word);
    det.iter().any(|d| {
        adj1.iter().any(|a1| {
            d.kasus == a1.kasus
                && d.numerus == a1.numerus
                && d.genus == a1.genus
                && expected_def.is_none_or(|ed| a1.det.is_none() || a1.det == Some(ed))
                && adj2.iter().any(|a2| {
                    d.kasus == a2.kasus
                        && d.numerus == a2.numerus
                        && d.genus == a2.genus
                        && expected_def.is_none_or(|ed| a2.det.is_none() || a2.det == Some(ed))
                        && noun.iter().any(|n| {
                            n.kasus == d.kasus && n.numerus == d.numerus && n.genus == d.genus
                        })
                })
        })
    })
}

fn det_kind_prefix(det_tok: &Token) -> (&'static str, &'static str) {
    if det_tok.tags.iter().any(|t| t.starts_with("ART:DEF:")) {
        ("ART:DEF", "DEF")
    } else if det_tok.tags.iter().any(|t| t.starts_with("ART:IND:")) {
        ("ART:IND", "IND")
    } else if det_tok.tags.iter().any(|t| t.starts_with("PRO:POS:")) {
        ("PRO:POS", "IND")
    } else if det_tok.tags.iter().any(|t| t.starts_with("PRO:DEM:")) {
        ("PRO:DEM", "DEF")
    } else if det_tok.tags.iter().any(|t| t.starts_with("PRO:IND:")) {
        ("PRO:IND", "IND")
    } else if det_tok.tags.iter().any(|t| t.starts_with("PRO:REL:")) {
        ("PRO:REL", "DEF")
    } else {
        ("ART:IND", "IND")
    }
}

fn adj_grade(adj_tok: &Token) -> &'static str {
    if adj_tok.tags.iter().any(|t| t.contains(":KOM:")) {
        "KOM"
    } else if adj_tok.tags.iter().any(|t| t.contains(":SUP:")) {
        "SUP"
    } else {
        "GRU"
    }
}

fn case_rank(kasus: &str, pref: Option<&str>) -> u8 {
    if pref == Some(kasus) {
        return 0;
    }
    let base = match kasus {
        "NOM" => 1,
        "AKK" => 2,
        "DAT" => 3,
        "GEN" => 4,
        _ => 5,
    };
    if pref.is_some() { base + 1 } else { base }
}

thread_local! {
    static SYNTH_RE_CACHE: RefCell<HashMap<String, Regex>> = RefCell::new(HashMap::new());
}

fn with_cached_regex<R>(pat: &str, f: impl FnOnce(&Regex) -> R) -> Option<R> {
    SYNTH_RE_CACHE.with(|cache| {
        let mut map = cache.borrow_mut();
        if !map.contains_key(pat) {
            let re = Regex::new(pat).ok()?;
            map.insert(pat.to_owned(), re);
        }
        map.get(pat).map(f)
    })
}

fn shared_prefix_len(a: &str, b: &str) -> usize {
    a.chars().zip(b.chars()).take_while(|(x, y)| x == y).count()
}

fn ordered_lemmas(tok: &Token) -> Vec<&str> {
    let lower: String = fold_case(&tok.text).collect();
    let mut lemmas: Vec<&str> = tok.lemmas.iter().map(String::as_str).collect();
    lemmas.sort_by(|a, b| {
        let la: String = fold_case(a).collect();
        let lb: String = fold_case(b).collect();
        shared_prefix_len(&lb, &lower)
            .cmp(&shared_prefix_len(&la, &lower))
            .then_with(|| a.cmp(b))
    });
    lemmas.dedup();
    lemmas
}

fn synth_det_forms(
    det_tok: &Token,
    nc: AgreeCat,
    synth: &dyn Synthesizer,
) -> (Vec<String>, &'static str) {
    let (det_prefix, adj_def) = det_kind_prefix(det_tok);
    let primary_pat = if det_prefix.starts_with("ART:") {
        format!("^{det_prefix}:{}:{}:{}$", nc.kasus, nc.numerus, nc.genus)
    } else {
        format!(
            "^{det_prefix}:{}:{}:{}(?::(?:BEG|B/S))?$",
            nc.kasus, nc.numerus, nc.genus
        )
    };
    let det_is_upper = det_tok.text.chars().next().is_some_and(char::is_uppercase);
    let lemmas = ordered_lemmas(det_tok);
    let mut forms = Vec::new();
    for lemma in &lemmas {
        let synth_forms =
            with_cached_regex(&primary_pat, |re| synth.synthesize_matching(lemma, re))
                .unwrap_or_default();
        for form in synth_forms {
            let f = if det_is_upper {
                uppercase_first_char(&form)
            } else {
                form
            };
            if !forms.contains(&f) {
                forms.push(f);
            }
        }
        if !forms.is_empty() {
            break;
        }
    }
    if forms.is_empty() && det_prefix == "PRO:IND" {
        let art_pat = format!("^ART:IND:{}:{}:{}$", nc.kasus, nc.numerus, nc.genus);
        for lemma in &lemmas {
            let synth_forms =
                with_cached_regex(&art_pat, |re| synth.synthesize_matching(lemma, re))
                    .unwrap_or_default();
            for form in synth_forms {
                let f = if det_is_upper {
                    uppercase_first_char(&form)
                } else {
                    form
                };
                if !forms.contains(&f) {
                    forms.push(f);
                }
            }
            if !forms.is_empty() {
                break;
            }
        }
    }
    if forms.is_empty() && !det_prefix.starts_with("ART:") {
        let fallback_pat = format!(
            "^{det_prefix}:{}:{}:{}:STV$",
            nc.kasus, nc.numerus, nc.genus
        );
        for lemma in &lemmas {
            let synth_forms =
                with_cached_regex(&fallback_pat, |re| synth.synthesize_matching(lemma, re))
                    .unwrap_or_default();
            for form in synth_forms {
                let f = if det_is_upper {
                    uppercase_first_char(&form)
                } else {
                    form
                };
                if !forms.contains(&f) {
                    forms.push(f);
                }
            }
            if !forms.is_empty() {
                break;
            }
        }
    }
    if forms.iter().any(|f| f == "dieses" || f == "Dieses") {
        forms.retain(|f| f != "dies" && f != "Dies");
    }
    (forms, adj_def)
}

fn synth_adj_form(
    adj_tok: &Token,
    nc: AgreeCat,
    adj_def: &str,
    synth: &dyn Synthesizer,
) -> Option<String> {
    let grade = adj_grade(adj_tok);
    // For plural after IND/POS (e.g. "keine neuen Bücher"), German uses DEF/weak ending;
    // try exact expected declension first, then fall back to any matching declension.
    let eff_def = if nc.numerus == "PLU" && adj_def == "IND" {
        "DEF"
    } else {
        adj_def
    };
    let primary = format!(
        "^ADJ:{}:{}:{}:{grade}:{eff_def}$",
        nc.kasus, nc.numerus, nc.genus
    );
    for lemma in ordered_lemmas(adj_tok) {
        if let Some(f) = with_cached_regex(&primary, |re| {
            synth.synthesize_matching(lemma, re).into_iter().next()
        })
        .flatten()
        {
            return Some(f);
        }
    }
    let fallback = format!(
        "^(?:(?:ADJ|PA1|PA2):{}:{}:{}:{grade}:(?:DEF|IND|SOL)(?::VER)?|PRO:IND:{}:{}:{}(?::(?:BEG|B/S))?)$",
        nc.kasus, nc.numerus, nc.genus, nc.kasus, nc.numerus, nc.genus
    );
    for lemma in ordered_lemmas(adj_tok) {
        if let Some(f) = with_cached_regex(&fallback, |re| {
            synth.synthesize_matching(lemma, re).into_iter().next()
        })
        .flatten()
        {
            return Some(f);
        }
    }
    None
}

fn suggest_det_noun_pairs(
    det_tok: &Token,
    noun_tok: &Token,
    det_cats: &HashSet<AgreeCat>,
    noun_cats: &HashSet<AgreeCat>,
    prev_tok: Option<&Token>,
    synth: Option<&dyn Synthesizer>,
) -> Vec<String> {
    let Some(synth) = synth else {
        return Vec::new();
    };
    let pref = preferred_case_from_prep(prev_tok);
    let orig_det = det_tok.text.as_str();
    let orig_pair = format!("{orig_det} {}", noun_tok.text);
    // Tuple: (primary_rank, secondary_rank, cand)
    // When a preposition governs case, prioritize matching case first, then edit distance.
    // Otherwise, prioritize minimum edit distance (e.g. `der Ziel -> dem Ziel`, `dem Gesellschaft -> der Gesellschaft`), then case rank.
    let mut ranked: Vec<(usize, usize, String)> = Vec::new();
    let mut push_cand = |c_rank: u8, cand: String| {
        if cand == orig_pair {
            return;
        }
        let dist = edit_distance_chars(&cand, &orig_pair);
        let key = if pref.is_some() {
            (usize::from(c_rank), dist)
        } else {
            (dist, usize::from(c_rank))
        };
        if let Some(existing) = ranked.iter_mut().find(|(_, _, c)| c == &cand) {
            if key < (existing.0, existing.1) {
                existing.0 = key.0;
                existing.1 = key.1;
            }
        } else {
            ranked.push((key.0, key.1, cand));
        }
    };

    // Option A: inflect determiner to match noun
    for &nc in noun_cats {
        let (forms, _) = synth_det_forms(det_tok, nc, synth);
        let c_rank = case_rank(nc.kasus, pref);
        for df in forms {
            if df != orig_det {
                push_cand(c_rank, format!("{df} {}", noun_tok.text));
            }
        }
    }
    // Option B: inflect noun to match determiner (e.g. `die Lebens -> die Leben`, `Die Räubern -> Die Räuber`)
    let noun_genera: HashSet<&'static str> = noun_cats.iter().map(|c| c.genus).collect();
    for &dc in det_cats {
        if !noun_genera.contains(dc.genus) {
            continue;
        }
        let pat = format!("^SUB:{}:{}:{}$", dc.kasus, dc.numerus, dc.genus);
        let c_rank = case_rank(dc.kasus, pref);
        for lemma in &noun_tok.lemmas {
            let forms = with_cached_regex(&pat, |re| synth.synthesize_matching(lemma, re))
                .unwrap_or_default();
            for nf in forms {
                if nf != noun_tok.text {
                    push_cand(c_rank, format!("{orig_det} {nf}"));
                }
            }
        }
    }

    ranked.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    ranked.into_iter().take(4).map(|(_, _, c)| c).collect()
}

fn preferred_case_from_prep(prev: Option<&Token>) -> Option<&'static str> {
    let p = fold_case(&prev?.text).collect::<String>();
    match p.as_str() {
        "mit" | "bei" | "nach" | "von" | "zu" | "aus" | "seit" | "gegenüber" | "außer" => {
            Some("DAT")
        }
        "für" | "ohne" | "durch" | "um" | "gegen" | "wider" | "bis" => Some("AKK"),
        "wegen" | "während" | "trotz" | "statt" | "anstatt" | "innerhalb" | "außerhalb" => {
            Some("GEN")
        }
        _ => None,
    }
}

fn suggest_det_adjs_for_noun(
    det_tok: &Token,
    adj_toks: &[&Token],
    noun_tok: &Token,
    noun_cats: &HashSet<AgreeCat>,
    prev_tok: Option<&Token>,
    synth: Option<&dyn Synthesizer>,
) -> Vec<String> {
    let Some(synth) = synth else {
        return Vec::new();
    };
    let pref = preferred_case_from_prep(prev_tok);
    let mut orig_parts = Vec::with_capacity(adj_toks.len() + 2);
    orig_parts.push(det_tok.text.as_str());
    for a in adj_toks {
        orig_parts.push(a.text.as_str());
    }
    orig_parts.push(noun_tok.text.as_str());
    let orig = orig_parts.join(" ");

    let mut ranked: Vec<(usize, usize, String)> = Vec::new();
    for &nc in noun_cats {
        let (det_forms, adj_def) = synth_det_forms(det_tok, nc, synth);
        let Some(df) = det_forms.first() else {
            continue;
        };
        let mut adj_forms = Vec::with_capacity(adj_toks.len());
        let mut all_ok = true;
        for a in adj_toks {
            if let Some(af) = synth_adj_form(a, nc, adj_def, synth) {
                adj_forms.push(af);
            } else {
                all_ok = false;
                break;
            }
        }
        if !all_ok {
            continue;
        }
        let mut parts = Vec::with_capacity(adj_toks.len() + 2);
        parts.push(df.as_str());
        for af in &adj_forms {
            parts.push(af.as_str());
        }
        parts.push(noun_tok.text.as_str());
        let cand = parts.join(" ");
        if cand != orig {
            let c_rank = case_rank(nc.kasus, pref);
            let dist = edit_distance_chars(&cand, &orig);
            let key = if pref.is_some() {
                (usize::from(c_rank), dist)
            } else {
                (dist, usize::from(c_rank))
            };
            if let Some(existing) = ranked.iter_mut().find(|(_, _, c)| c == &cand) {
                if key < (existing.0, existing.1) {
                    existing.0 = key.0;
                    existing.1 = key.1;
                }
            } else {
                ranked.push((key.0, key.1, cand));
            }
        }
    }
    ranked.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    ranked.into_iter().take(4).map(|(_, _, c)| c).collect()
}

/// LT 6.8 `AgreementRule` (`DE_AGREEMENT`): noun phrase case/number/gender agreement.
pub(crate) fn agreement(ctx: &RuleCtx<'_>, _data: &DeRuleData, out: &mut Vec<Diagnostic>) {
    for range in ctx.sentences {
        let sent = &ctx.tokens[range.clone()];
        let mut i = 0;
        while i < sent.len() {
            let advance = if !is_sent_start(&sent[i])
                && !sent[i].immunized
                && let Some(step) = check_contracted_prep_agreement(ctx, sent, i, out)
                    .or_else(|| check_stv_det_agreement(ctx, sent, i, out))
            {
                step
            } else {
                check_agreement_at(ctx, sent, i, out)
            };
            i += advance;
        }
    }
}

/// Alternative contraction entry: `(kasus, numerus, genus, expanded_form)` (`genus = "*"` matches
/// any gender in plural).
type ContractedPrepAlt = (&'static str, &'static str, &'static str, &'static str);

fn contracted_prep_cats(word: &str) -> Option<(Vec<AgreeCat>, &'static [ContractedPrepAlt])> {
    // Returns (allowed AgreeCats, alternative contractions [(kasus, numerus, genus, form)])
    let mk = |kasus, genus| AgreeCat {
        kasus,
        numerus: "SIN",
        genus,
        det: Some("DEF"),
    };
    match word {
        "ins" => Some((
            vec![mk("AKK", "NEU")],
            &[
                ("AKK", "SIN", "MAS", "in den"),
                ("AKK", "SIN", "FEM", "in die"),
                ("AKK", "PLU", "*", "in die"),
            ],
        )),
        "fürs" => Some((
            vec![mk("AKK", "NEU")],
            &[
                ("AKK", "SIN", "MAS", "für den"),
                ("AKK", "SIN", "FEM", "für die"),
                ("AKK", "PLU", "*", "für die"),
            ],
        )),
        "aufs" => Some((
            vec![mk("AKK", "NEU")],
            &[
                ("AKK", "SIN", "MAS", "auf den"),
                ("AKK", "SIN", "FEM", "auf die"),
                ("AKK", "PLU", "*", "auf die"),
            ],
        )),
        "ans" => Some((
            vec![mk("AKK", "NEU")],
            &[
                ("AKK", "SIN", "MAS", "an den"),
                ("AKK", "SIN", "FEM", "an die"),
                ("AKK", "PLU", "*", "an die"),
            ],
        )),
        "ums" => Some((
            vec![mk("AKK", "NEU")],
            &[
                ("AKK", "SIN", "MAS", "um den"),
                ("AKK", "SIN", "FEM", "um die"),
                ("AKK", "PLU", "*", "um die"),
            ],
        )),
        "zur" => Some((
            vec![mk("DAT", "FEM")],
            &[
                ("DAT", "SIN", "MAS", "zum"),
                ("DAT", "SIN", "NEU", "zum"),
                ("DAT", "PLU", "*", "zu den"),
            ],
        )),
        "zum" => Some((
            vec![mk("DAT", "MAS"), mk("DAT", "NEU")],
            &[("DAT", "SIN", "FEM", "zur"), ("DAT", "PLU", "*", "zu den")],
        )),
        "im" => Some((
            vec![mk("DAT", "MAS"), mk("DAT", "NEU")],
            &[
                ("DAT", "SIN", "FEM", "in der"),
                ("DAT", "PLU", "*", "in den"),
            ],
        )),
        "am" => Some((
            vec![mk("DAT", "MAS"), mk("DAT", "NEU")],
            &[
                ("DAT", "SIN", "FEM", "an der"),
                ("DAT", "PLU", "*", "an den"),
            ],
        )),
        "vom" => Some((
            vec![mk("DAT", "MAS"), mk("DAT", "NEU")],
            &[
                ("DAT", "SIN", "FEM", "von der"),
                ("DAT", "PLU", "*", "von den"),
            ],
        )),
        "beim" => Some((
            vec![mk("DAT", "MAS"), mk("DAT", "NEU")],
            &[
                ("DAT", "SIN", "FEM", "bei der"),
                ("DAT", "PLU", "*", "bei den"),
            ],
        )),
        _ => None,
    }
}

fn alt_matches_noun(c: AgreeCat, k: &str, n: &str, g: &str) -> bool {
    c.kasus == k && c.numerus == n && (g == "*" || c.genus == g)
}

fn suggest_contracted_prep_adj_noun(
    prep: &Token,
    adj: &Token,
    noun: &Token,
    prep_cats: &HashSet<AgreeCat>,
    noun_cats: &HashSet<AgreeCat>,
    alts: &[ContractedPrepAlt],
    synth: Option<&dyn Synthesizer>,
) -> Vec<String> {
    let mut repls = Vec::new();
    let first_upper = prep.text.chars().next().is_some_and(char::is_uppercase);
    let adj_upper = adj.text.chars().next().is_some_and(char::is_uppercase);
    let match_adj = |nc: AgreeCat| {
        let raw = synth
            .and_then(|s| synth_adj_form(adj, nc, "DEF", s))
            .unwrap_or_else(|| adj.text.clone());
        if adj_upper {
            uppercase_first_char(&raw)
        } else {
            raw
        }
    };
    // 1. Keep the contracted preposition if it already agrees with the noun (e.g.
    //    `Im neue Jahr` -> `Im neuen Jahr`).
    for &pc in prep_cats {
        if noun_cats.contains(&pc) {
            let cand = format!("{} {} {}", prep.text, match_adj(pc), noun.text);
            if !repls.contains(&cand) {
                repls.push(cand);
            }
        }
    }
    // 2. Otherwise expand the preposition to an agreeing alternative (e.g.
    //    `beim privaten Firma` -> `bei der privaten Firma`).
    if repls.is_empty() {
        for (k, n, g, form) in alts {
            if let Some(&nc) = noun_cats.iter().find(|&&c| alt_matches_noun(c, k, n, g)) {
                let f = if first_upper {
                    uppercase_first_char(form)
                } else {
                    (*form).to_owned()
                };
                let cand = format!("{f} {} {}", match_adj(nc), noun.text);
                if !repls.contains(&cand) {
                    repls.push(cand);
                }
            }
        }
    }
    // 3. If the tagger pruned the matching case from a syncretic noun (e.g. `Im neue Jahr`
    //    tagged `Jahr: SUB:AKK:SIN:NEU` without `DAT`), match by number and gender.
    if repls.is_empty() {
        for &pc in prep_cats {
            if noun_cats
                .iter()
                .any(|nc| nc.numerus == pc.numerus && nc.genus == pc.genus)
            {
                let cand = format!("{} {} {}", prep.text, match_adj(pc), noun.text);
                if !repls.contains(&cand) {
                    repls.push(cand);
                }
            }
        }
    }
    repls
}

fn check_contracted_prep_agreement(
    ctx: &RuleCtx<'_>,
    sent: &[Token],
    i: usize,
    out: &mut Vec<Diagnostic>,
) -> Option<usize> {
    const MSG: &str =
        "Möglicherweise fehlende grammatische Übereinstimmung von Kasus, Numerus oder Genus.";
    let prep = &sent[i];
    let prep_l: String = fold_case(&prep.text).collect();
    let (cats_vec, alts) = contracted_prep_cats(&prep_l)?;
    let prep_cats: HashSet<AgreeCat> = cats_vec.into_iter().collect();

    // Case 1: contracted prep + pure noun (`zur Widerstand`, `ins Wirtschaft`, `ins Folge`)
    if let Some(noun) = sent.get(i + 1)
        && !noun.immunized
        && is_pure_noun_token(noun)
    {
        let noun_l = noun.text.as_str();
        if matches!(
            (prep_l.as_str(), noun_l),
            ("im", "Stande" | "Voraus")
                | ("zum", "Teil" | "Beispiel" | "Glück")
                | ("zur", "Zeit" | "Verfügung")
        ) {
            return None;
        }
        let noun_cats = agreement_categories(noun, false, TokenRole::Noun);
        if !noun_cats.is_empty() && !cats_agree_pair(&prep_cats, &noun_cats) {
            let mut repls = Vec::new();
            let first_upper = prep.text.chars().next().is_some_and(char::is_uppercase);
            for (k, n, g, form) in alts {
                if noun_cats.iter().any(|&c| alt_matches_noun(c, k, n, g)) {
                    let f = if first_upper {
                        uppercase_first_char(form)
                    } else {
                        (*form).to_owned()
                    };
                    if *n == "PLU"
                        && let Some(bare) = f.split_whitespace().next()
                    {
                        let bare_cand = format!("{bare} {}", noun.text);
                        if !repls.contains(&bare_cand) {
                            repls.push(bare_cand);
                        }
                    }
                    let cand = format!("{f} {}", noun.text);
                    if !repls.contains(&cand) {
                        repls.push(cand);
                    }
                }
            }
            let span = Span {
                start: prep.span.start,
                end: noun.span.end,
            };
            ctx.push(out, span, "DE_AGREEMENT", "GRAMMAR", MSG, repls);
            return Some(2);
        }
        return None;
    }

    // Case 2: contracted prep + adj + pure noun (`fürs postmodernen Feminismus`)
    if let (Some(adj), Some(noun)) = (sent.get(i + 1), sent.get(i + 2))
        && !adj.immunized
        && !noun.immunized
        && is_adj_token(adj)
        && is_pure_noun_token(noun)
    {
        let adj_cats = agreement_categories(adj, true, TokenRole::Adj);
        let noun_cats = agreement_categories(noun, false, TokenRole::Noun);
        if !adj_cats.is_empty()
            && !noun_cats.is_empty()
            && !cats_agree_triple(&prep_cats, &adj_cats, &noun_cats, "das")
        {
            let repls = suggest_contracted_prep_adj_noun(
                prep,
                adj,
                noun,
                &prep_cats,
                &noun_cats,
                alts,
                ctx.synthesizer,
            );
            let span = Span {
                start: prep.span.start,
                end: noun.span.end,
            };
            ctx.push(out, span, "DE_AGREEMENT", "GRAMMAR", MSG, repls);
            return Some(3);
        }
    }
    None
}

fn is_stv_only_det(tok: &Token) -> bool {
    if tok.tags.is_empty() {
        return false;
    }
    let all_pos_stv = tok
        .tags
        .iter()
        .all(|t| t.starts_with("PRO:POS:") && t.ends_with(":STV"));
    if all_pos_stv {
        return true;
    }
    let all_ind_stv = tok
        .tags
        .iter()
        .all(|t| t.starts_with("PRO:IND:") && t.ends_with(":STV"));
    if all_ind_stv {
        let lower: String = fold_case(&tok.text).collect();
        return matches!(lower.as_str(), "einer" | "eines" | "keiner" | "keines");
    }
    false
}

fn check_stv_det_agreement(
    ctx: &RuleCtx<'_>,
    sent: &[Token],
    i: usize,
    out: &mut Vec<Diagnostic>,
) -> Option<usize> {
    const MSG: &str =
        "Möglicherweise fehlende grammatische Übereinstimmung von Kasus, Numerus oder Genus.";
    let det = &sent[i];
    if !is_stv_only_det(det) {
        return None;
    }
    let det_cats = agreement_categories(det, false, TokenRole::Det);
    if det_cats.is_empty() {
        return None;
    }
    let is_pos = det.tags.iter().all(|t| t.starts_with("PRO:POS:"));
    let prev_tok = (i > 0).then(|| &sent[i - 1]);
    let prev_allows_ind = prev_tok.is_some_and(|p| {
        let pl: String = fold_case(&p.text).collect();
        p.tags.iter().any(|t| t.starts_with("PRP:"))
            || matches!(
                pl.as_str(),
                "nur" | "ist" | "war" | "wird" | "wurde" | "sei" | "bleibt" | "als" | "auch"
            )
    });

    // Case 1: STV-only Det + Adj + Noun (e.g. `In eines fremde Land`)
    if let (Some(adj), Some(noun)) = (sent.get(i + 1), sent.get(i + 2))
        && !adj.immunized
        && !noun.immunized
        && is_adj_token(adj)
        && is_pure_noun_token(noun)
        && !is_agreement_exception(sent, i, i + 2)
    {
        let noun_cats = agreement_categories(noun, false, TokenRole::Noun);
        if !noun_cats.is_empty() && cats_agree_pair(&det_cats, &noun_cats) {
            let orig_prefix = format!("{} ", det.text);
            let repls: Vec<String> =
                suggest_det_adjs_for_noun(det, &[adj], noun, &noun_cats, prev_tok, ctx.synthesizer)
                    .into_iter()
                    .filter(|r| !r.starts_with(&orig_prefix))
                    .collect();
            let span = Span {
                start: det.span.start,
                end: noun.span.end,
            };
            ctx.push(out, span, "DE_AGREEMENT", "GRAMMAR", MSG, repls);
            return Some(3);
        }
    }

    // Case 2: STV-only Det + Noun (e.g. `wurde ihrer Bruder`, `nur einer Teil`)
    if (is_pos || prev_allows_ind)
        && let Some(noun) = sent.get(i + 1)
        && !noun.immunized
        && is_pure_noun_token(noun)
        && !is_agreement_exception(sent, i, i + 1)
    {
        let noun_cats = agreement_categories(noun, false, TokenRole::Noun);
        if !noun_cats.is_empty() && (is_pos || cats_agree_pair(&det_cats, &noun_cats)) {
            let empty = HashSet::new();
            let repls =
                suggest_det_noun_pairs(det, noun, &empty, &noun_cats, prev_tok, ctx.synthesizer);
            let span = Span {
                start: det.span.start,
                end: noun.span.end,
            };
            ctx.push(out, span, "DE_AGREEMENT", "GRAMMAR", MSG, repls);
            return Some(2);
        }
    }
    None
}

fn check_agreement_at(
    ctx: &RuleCtx<'_>,
    sent: &[Token],
    i: usize,
    out: &mut Vec<Diagnostic>,
) -> usize {
    const MSG: &str =
        "Möglicherweise fehlende grammatische Übereinstimmung von Kasus, Numerus oder Genus.";
    if is_sent_start(&sent[i]) || sent[i].immunized || !is_det_token(&sent[i]) {
        return 1;
    }
    let det = &sent[i];
    let det_cats = agreement_categories(det, false, TokenRole::Det);
    if det_cats.is_empty() {
        return 1;
    }
    let prev_tok = (i > 0).then(|| &sent[i - 1]);

    // Case 1: Det + Noun (only when noun is unambiguously a noun to avoid `das Essen war gut` / `der Mannes`)
    if let Some(noun) = sent.get(i + 1)
        && !noun.immunized
        && is_pure_noun_token(noun)
        && !is_agreement_exception(sent, i, i + 1)
    {
        let noun_cats = agreement_categories(noun, false, TokenRole::Noun);
        if !noun_cats.is_empty() && !cats_agree_pair(&det_cats, &noun_cats) {
            let repls =
                suggest_det_noun_pairs(det, noun, &det_cats, &noun_cats, prev_tok, ctx.synthesizer);
            let span = Span {
                start: det.span.start,
                end: noun.span.end,
            };
            ctx.push(out, span, "DE_AGREEMENT", "GRAMMAR", MSG, repls);
            return 2;
        }
    }

    let ignore_sol = !matches!(
        fold_case(&det.text).collect::<String>().as_str(),
        "viele" | "wenige"
    );

    // Case 2: Det + Adj + Noun
    if let (Some(adj), Some(noun)) = (sent.get(i + 1), sent.get(i + 2))
        && !adj.immunized
        && !noun.immunized
        && is_adj_token(adj)
        && is_pure_noun_token(noun)
        && !is_agreement_exception(sent, i, i + 2)
    {
        let adj_cats = agreement_categories(adj, ignore_sol, TokenRole::Adj);
        let sol_only_mismatch = ignore_sol
            && adj_cats.is_empty()
            && !agreement_categories(adj, false, TokenRole::Adj).is_empty()
            && expected_adj_def(&det.text).is_some();
        let noun_cats = agreement_categories(noun, false, TokenRole::Noun);
        if !noun_cats.is_empty()
            && (sol_only_mismatch
                || (!adj_cats.is_empty()
                    && !cats_agree_triple(&det_cats, &adj_cats, &noun_cats, &det.text)))
        {
            let repls =
                suggest_det_adjs_for_noun(det, &[adj], noun, &noun_cats, prev_tok, ctx.synthesizer);
            let span = Span {
                start: det.span.start,
                end: noun.span.end,
            };
            ctx.push(out, span, "DE_AGREEMENT", "GRAMMAR", MSG, repls);
            return 3;
        }
    }

    // Case 3: Det + Adj + Adj + Noun
    if let (Some(adj1), Some(adj2), Some(noun)) =
        (sent.get(i + 1), sent.get(i + 2), sent.get(i + 3))
        && !adj1.immunized
        && !adj2.immunized
        && !noun.immunized
        && is_adj_token(adj1)
        && is_adj_token(adj2)
        && is_pure_noun_token(noun)
        && !is_agreement_exception(sent, i, i + 3)
    {
        let adj1_cats = agreement_categories(adj1, ignore_sol, TokenRole::Adj);
        let adj2_cats = agreement_categories(adj2, ignore_sol, TokenRole::Adj);
        let noun_cats = agreement_categories(noun, false, TokenRole::Noun);
        if !adj1_cats.is_empty()
            && !adj2_cats.is_empty()
            && !noun_cats.is_empty()
            && !cats_agree_quad(&det_cats, &adj1_cats, &adj2_cats, &noun_cats, &det.text)
        {
            let repls = suggest_det_adjs_for_noun(
                det,
                &[adj1, adj2],
                noun,
                &noun_cats,
                prev_tok,
                ctx.synthesizer,
            );
            let span = Span {
                start: det.span.start,
                end: noun.span.end,
            };
            ctx.push(out, span, "DE_AGREEMENT", "GRAMMAR", MSG, repls);
            return 4;
        }
    }

    if check_agreement_with_adv(ctx, sent, i, &det_cats, ignore_sol, prev_tok, out) {
        return 4;
    }
    1
}

fn check_agreement_with_adv(
    ctx: &RuleCtx<'_>,
    sent: &[Token],
    i: usize,
    det_cats: &HashSet<AgreeCat>,
    ignore_sol: bool,
    prev_tok: Option<&Token>,
    out: &mut Vec<Diagnostic>,
) -> bool {
    const MSG: &str =
        "Möglicherweise fehlende grammatische Übereinstimmung von Kasus, Numerus oder Genus.";
    let det = &sent[i];
    if let (Some(adv), Some(adj), Some(noun)) = (sent.get(i + 1), sent.get(i + 2), sent.get(i + 3))
        && !adv.immunized
        && !adj.immunized
        && !noun.immunized
        && adv.text.chars().next().is_some_and(char::is_lowercase)
        && adv.tags.iter().any(|t| t == "ADV:MOD" || t == "ADV:GRD")
        && is_adj_token(adj)
        && is_pure_noun_token(noun)
        && !is_agreement_exception(sent, i, i + 3)
    {
        let adj_cats = agreement_categories(adj, ignore_sol, TokenRole::Adj);
        let sol_only_mismatch = ignore_sol
            && adj_cats.is_empty()
            && !agreement_categories(adj, false, TokenRole::Adj).is_empty()
            && expected_adj_def(&det.text).is_some();
        let noun_cats = agreement_categories(noun, false, TokenRole::Noun);
        if !noun_cats.is_empty()
            && (sol_only_mismatch
                || (!adj_cats.is_empty()
                    && !cats_agree_triple(det_cats, &adj_cats, &noun_cats, &det.text)))
        {
            let repls =
                suggest_det_adjs_for_noun(det, &[adj], noun, &noun_cats, prev_tok, ctx.synthesizer)
                    .into_iter()
                    .filter_map(|r| {
                        let (first, rest) = r.split_once(' ')?;
                        Some(format!("{first} {} {rest}", adv.text))
                    })
                    .collect();
            let span = Span {
                start: det.span.start,
                end: noun.span.end,
            };
            ctx.push(out, span, "DE_AGREEMENT", "GRAMMAR", MSG, repls);
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// DE_VERBAGREEMENT
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PersonNum {
    person: u8, // 1 | 2 | 3
    plural: bool,
}

fn pronoun_person_num(tok: &Token) -> Option<(&'static [PersonNum], bool)> {
    // Returns (allowed person/num combinations, is_polite_sie_or_ambiguous_sie)
    let raw = tok.text.as_str();
    let lower: String = fold_case(raw).collect();
    match lower.as_str() {
        "ich" => Some((
            &[PersonNum {
                person: 1,
                plural: false,
            }],
            false,
        )),
        "du" => Some((
            &[PersonNum {
                person: 2,
                plural: false,
            }],
            false,
        )),
        "er" | "es" | "man" => Some((
            &[PersonNum {
                person: 3,
                plural: false,
            }],
            false,
        )),
        "wir" => Some((
            &[PersonNum {
                person: 1,
                plural: true,
            }],
            false,
        )),
        "ihr" => {
            // `ihr` can be possessive determiner (`ihr Haus`) or dative 3:SIN:FEM (`sagte ihr`)
            // Only treat as 2:PLU nominative subject when followed/preceded by verb, never possessive.
            if has_tag_prefix(tok, "PRO:POS:") {
                None
            } else {
                Some((
                    &[PersonNum {
                        person: 2,
                        plural: true,
                    }],
                    false,
                ))
            }
        }
        "sie" => Some((
            &[
                PersonNum {
                    person: 3,
                    plural: false,
                },
                PersonNum {
                    person: 3,
                    plural: true,
                },
            ],
            true,
        )),
        _ => None,
    }
}

fn is_finite_verb(tok: &Token, at_sent_start: bool) -> bool {
    let text = tok.text.as_str();
    if text.is_empty() {
        return false;
    }
    if text.chars().next().is_some_and(char::is_uppercase) && !at_sent_start {
        return false;
    }
    if text == "einst" {
        return false;
    }
    if !tok.tags.iter().any(|t| t.starts_with("VER:")) {
        return false;
    }
    if tok
        .tags
        .iter()
        .any(|t| t.contains("PA2") || t.starts_with("PRO:") || t.starts_with("ZAL"))
    {
        return false;
    }
    // Must have at least one finite person/number tag (`VER:[MOD|AUX:]1|2|3:SIN|PLU:...`)
    !verb_person_nums(tok).is_empty()
}

fn verb_person_nums(tok: &Token) -> Vec<PersonNum> {
    let mut out = Vec::new();
    for tag in &tok.tags {
        if !tag.starts_with("VER:") {
            continue;
        }
        let parts: Vec<&str> = tag.split(':').collect();
        let (p_idx, n_idx) = if matches!(parts.get(1).copied(), Some("MOD" | "AUX")) {
            (2, 3)
        } else {
            (1, 2)
        };
        let person = match parts.get(p_idx).copied() {
            Some("1") => 1,
            Some("2") => 2,
            Some("3") => 3,
            _ => continue,
        };
        let plural = match parts.get(n_idx).copied() {
            Some("SIN") => false,
            Some("PLU") => true,
            _ => continue,
        };
        let pn = PersonNum { person, plural };
        if !out.contains(&pn) {
            out.push(pn);
        }
    }
    out
}

fn has_only_verb_readings(tok: &Token) -> bool {
    !tok.tags.is_empty()
        && tok
            .tags
            .iter()
            .all(|t| t.starts_with("VER:") || t == "SENT_END" || t == "PARA_END")
}

fn verb_matches_subj(verb: &Token, subj_pns: &[PersonNum]) -> bool {
    let v_pns = verb_person_nums(verb);
    v_pns.iter().any(|vp| subj_pns.contains(vp))
}

fn edit_distance_chars(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut dp: Vec<usize> = (0..=b.len()).collect();
    for (i, &ac) in a.iter().enumerate() {
        let mut prev = dp[0];
        dp[0] = i + 1;
        for (j, &bc) in b.iter().enumerate() {
            let cost = usize::from(ac != bc);
            let next = (dp[j] + 1).min(dp[j + 1] + 1).min(prev + cost);
            prev = dp[j + 1];
            dp[j + 1] = next;
        }
    }
    dp[b.len()]
}

fn suggest_verbs_for_subject(
    subj_tok: &Token,
    verb_tok: &Token,
    subj_pns: &[PersonNum],
    synth: Option<&dyn Synthesizer>,
) -> Vec<String> {
    let Some(synth) = synth else {
        return Vec::new();
    };
    let verb_is_upper = verb_tok.text.chars().next().is_some_and(char::is_uppercase);
    let orig = verb_tok.text.as_str();
    let mut ranked: Vec<(u8, usize, String)> = Vec::new();
    for lemma in &verb_tok.lemmas {
        for pn in subj_pns {
            let num = if pn.plural { "PLU" } else { "SIN" };
            for (tense_rank, tense) in ["PRÄ", "PRT", "KJ1", "KJ2"].into_iter().enumerate() {
                let pat = format!(
                    "^VER(?::AUX|:MOD)?:{}:{num}:{tense}(?::(?:NON|SFT|IND))?$",
                    pn.person
                );
                let forms = with_cached_regex(&pat, |re| synth.synthesize_matching(lemma, re))
                    .unwrap_or_default();
                for f in forms {
                    let f = if verb_is_upper {
                        uppercase_first_char(&f)
                    } else {
                        f
                    };
                    if f != orig && !ranked.iter().any(|(_, _, existing)| existing == &f) {
                        ranked.push((
                            u8::try_from(tense_rank).unwrap_or(u8::MAX),
                            edit_distance_chars(&f, orig),
                            f,
                        ));
                    }
                }
            }
        }
    }
    if ranked.is_empty() {
        // Fallback: allow `:NEB` forms (e.g. separable verbs in subordinate clauses)
        for lemma in &verb_tok.lemmas {
            for pn in subj_pns {
                let num = if pn.plural { "PLU" } else { "SIN" };
                let pat = format!(
                    "^VER(?::AUX|:MOD)?:{}:{num}:(PRÄ|PRT|KJ1|KJ2)(?::[A-Z0-9]+)?$",
                    pn.person
                );
                let forms = with_cached_regex(&pat, |re| synth.synthesize_matching(lemma, re))
                    .unwrap_or_default();
                for f in forms {
                    let f = if verb_is_upper {
                        uppercase_first_char(&f)
                    } else {
                        f
                    };
                    if f != orig && !ranked.iter().any(|(_, _, existing)| existing == &f) {
                        ranked.push((4, edit_distance_chars(&f, orig), f));
                    }
                }
            }
        }
    }
    ranked.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    ranked
        .into_iter()
        .take(4)
        .map(|(_, _, f)| format!("{} {f}", subj_tok.text))
        .collect()
}

/// LT 6.8 `VerbAgreementRule` (`DE_VERBAGREEMENT`): subject-verb person/number agreement.
pub(crate) fn verb_agreement(ctx: &RuleCtx<'_>, _data: &DeRuleData, out: &mut Vec<Diagnostic>) {
    for range in ctx.sentences {
        let sent = &ctx.tokens[range.clone()];
        let mut i = 0;
        while i < sent.len() {
            if check_de_verb_pair(ctx, sent, i, out)
                || check_de_verb_pronoun_pair(ctx, sent, i, out)
                || check_de_noun_verb_pair(ctx, sent, i, out)
            {
                i += 2;
            } else {
                i += 1;
            }
        }
    }
}

fn check_de_noun_verb_pair(
    ctx: &RuleCtx<'_>,
    sent: &[Token],
    i: usize,
    out: &mut Vec<Diagnostic>,
) -> bool {
    let subj = &sent[i];
    if is_sent_start(subj) || subj.immunized || !is_pure_noun_token(subj) {
        return false;
    }
    let Some(verb) = sent.get(i + 1) else {
        return false;
    };
    if verb.immunized
        || verb.span.start <= subj.span.end
        || !verb.text.chars().next().is_some_and(char::is_lowercase)
        || verb.tags.is_empty()
    {
        return false;
    }
    let prev = (i > 0).then(|| &sent[i - 1]);
    if prev.is_some_and(|p| matches!(p.text.as_str(), "," | "und" | "oder")) {
        return false;
    }
    let next_is_apostrophe = sent
        .get(i + 2)
        .is_some_and(|n| matches!(n.text.as_str(), "'" | "’") && n.span.start == verb.span.end);
    if next_is_apostrophe {
        return false;
    }
    // Case A: pure noun + unambiguously 2nd-person singular verb (e.g. `Arbeiter verdienst`).
    let clause_before = || {
        sent[..i]
            .iter()
            .rev()
            .take_while(|t| !matches!(t.text.as_str(), "," | ";" | ":" | "(" | ")"))
    };
    let is_strict_2sg = verb.tags.iter().all(|t| t.starts_with("VER:2:SIN:"));
    if is_strict_2sg && !clause_before().any(|t| t.text.eq_ignore_ascii_case("du")) {
        let pns = [PersonNum {
            person: 3,
            plural: false,
        }];
        let repls: Vec<String> = suggest_verbs_for_subject(subj, verb, &pns, ctx.synthesizer)
            .into_iter()
            .filter_map(|r| r.split_once(' ').map(|(_, v)| v.to_owned()))
            .collect();
        ctx.push(
            out,
            verb.span,
            "DE_VERBAGREEMENT",
            "GRAMMAR",
            format!(
                "Möglicherweise keine Übereinstimmung zwischen Verb („{}“) und Subjekt („{}“).",
                verb.text, subj.text
            ),
            repls,
        );
        return true;
    }
    // Case B: unambiguously plural nominative noun (no SIN/DAT/GEN) + strictly singular verb
    // (e.g. `zwei kleine Kinder war` -> `waren`).
    let is_strict_nom_plu = subj.tags.iter().any(|t| t.starts_with("SUB:NOM:PLU:"))
        && subj
            .tags
            .iter()
            .all(|t| !t.contains(":SIN:") && !t.contains(":DAT:") && !t.contains(":GEN:"));
    let is_strict_sg_verb = verb.tags.iter().all(|t| {
        matches!(t.get(..10), Some("VER:1:SIN:" | "VER:3:SIN:"))
            || t.starts_with("VER:AUX:1:SIN:")
            || t.starts_with("VER:AUX:3:SIN:")
            || t.starts_with("VER:MOD:1:SIN:")
            || t.starts_with("VER:MOD:3:SIN:")
    });
    if is_strict_nom_plu && is_strict_sg_verb && !noun_verb_has_alt_subject(sent, i) {
        let pns = [PersonNum {
            person: 3,
            plural: true,
        }];
        let repls: Vec<String> = suggest_verbs_for_subject(subj, verb, &pns, ctx.synthesizer)
            .into_iter()
            .filter_map(|r| r.split_once(' ').map(|(_, v)| v.to_owned()))
            .collect();
        ctx.push(
            out,
            verb.span,
            "DE_SUBJECT_VERB_AGREEMENT",
            "GRAMMAR",
            format!(
                "Die Pluralform des Subjekts („{}“) stimmt nicht mit dem Verb („{}“) überein.",
                subj.text, verb.text
            ),
            repls,
        );
        return true;
    }
    false
}

fn noun_verb_has_alt_subject(sent: &[Token], i: usize) -> bool {
    let before = sent[..i]
        .iter()
        .rev()
        .take_while(|t| !matches!(t.text.as_str(), "," | ";" | ":" | "(" | ")"))
        .any(|t| {
            matches!(
                t.text.as_str(),
                "es" | "ich"
                    | "du"
                    | "er"
                    | "sie"
                    | "man"
                    | "wir"
                    | "Es"
                    | "Ich"
                    | "Du"
                    | "Er"
                    | "Sie"
                    | "Man"
                    | "Wir"
            ) || t.tags.iter().any(|x| {
                x.starts_with("EIG:")
                    || x.starts_with("PRO:REL:")
                    || x.starts_with("PRO:PER:NOM:SIN:")
                    || x.starts_with("PRO:IND:NOM:SIN:")
                    || x.starts_with("PRO:DEM:NOM:SIN:")
                    || x.starts_with("ART:DEF:NOM:SIN:")
                    || x.starts_with("ART:IND:NOM:SIN:")
                    || x.starts_with("SUB:NOM:SIN:")
            })
        });
    let next_inv = sent.get(i + 2).is_some_and(|n| {
        matches!(
            n.text.as_str(),
            "ich" | "du" | "er" | "sie" | "es" | "man" | "die" | "der" | "das"
        ) || n.tags.iter().any(|x| x.starts_with("VER:MOD:"))
    });
    let next_es = sent
        .get(i + 3)
        .is_some_and(|n| n.text.eq_ignore_ascii_case("es"));
    before || next_inv || next_es
}

fn check_de_verb_pronoun_pair(
    ctx: &RuleCtx<'_>,
    sent: &[Token],
    i: usize,
    out: &mut Vec<Diagnostic>,
) -> bool {
    let verb = &sent[i];
    if is_sent_start(verb) || verb.immunized {
        return false;
    }
    let Some(subj) = sent.get(i + 1) else {
        return false;
    };
    if subj.immunized {
        return false;
    }
    let subj_l: String = fold_case(&subj.text).collect();
    // Only unambiguously nominative `du`/`ich` in any mid/start position, plus `er`/`es`/`wir`
    // at sentence-initial position (avoiding dative/accusative clashes like `Gib ihr`, `Hilft ihm`).
    let at_start = is_sentence_initial_pos(sent, i);
    let after_wh = i > 0 && {
        let prev_l: String = fold_case(&sent[i - 1].text).collect();
        matches!(
            prev_l.as_str(),
            "wie" | "was" | "wo" | "wann" | "warum" | "wieso" | "woher" | "wohin"
        )
    };
    let allowed = matches!(subj_l.as_str(), "du" | "ich")
        || ((at_start || after_wh) && matches!(subj_l.as_str(), "er" | "es" | "wir"));
    if !allowed {
        return false;
    }
    let Some((subj_pns, _)) = pronoun_person_num(subj) else {
        return false;
    };
    // Require a strictly finite verb (not imperative, not infinitive, no noun/adj homograph).
    let is_strict_finite = is_finite_verb(verb, at_start)
        && has_only_verb_readings(verb)
        && verb
            .tags
            .iter()
            .all(|t| t.starts_with("VER:") && !t.contains(":INF") && !t.contains(":IMP"));
    if !is_strict_finite || verb_matches_subj(verb, subj_pns) {
        return false;
    }
    // Do not flag `es` in expletive constructions like `gibt es` (already matches 3:SIN).
    if is_expletive_es_verb(subj, verb) {
        return false;
    }
    // Swap suggested `subj verb` pairs back into inverted `verb subj` order.
    let repls: Vec<String> = suggest_verbs_for_subject(subj, verb, subj_pns, ctx.synthesizer)
        .into_iter()
        .filter_map(|r| {
            let (s, v) = r.split_once(' ')?;
            Some(format!("{v} {s}"))
        })
        .collect();
    ctx.push(
        out,
        Span {
            start: verb.span.start,
            end: subj.span.end,
        },
        "DE_VERBAGREEMENT",
        "GRAMMAR",
        format!(
            "Möglicherweise keine Übereinstimmung zwischen Verb („{}“) und Subjekt („{}“).",
            verb.text, subj.text
        ),
        repls,
    );
    true
}

fn is_expletive_es_verb(subj: &Token, verb: &Token) -> bool {
    subj.text.eq_ignore_ascii_case("es")
        && matches!(
            verb.text.as_str(),
            "sind"
                | "waren"
                | "werden"
                | "wären"
                | "wurden"
                | "würden"
                | "seien"
                | "sollen"
                | "sollten"
                | "müssen"
                | "mussten"
                | "müssten"
                | "können"
                | "konnten"
                | "könnten"
                | "dürfen"
                | "durften"
                | "dürften"
                | "wollen"
                | "wollten"
                | "bleiben"
                | "stehen"
                | "liegen"
                | "hängen"
                | "geben"
                | "kommen"
                | "finden"
                | "folgen"
                | "entstehen"
                | "fehlen"
                | "drohen"
        )
}

fn check_de_verb_pair(
    ctx: &RuleCtx<'_>,
    sent: &[Token],
    i: usize,
    out: &mut Vec<Diagnostic>,
) -> bool {
    let subj = &sent[i];
    if is_sent_start(subj) || subj.immunized {
        return false;
    }
    let Some((subj_pns, is_sie)) = pronoun_person_num(subj) else {
        return false;
    };
    let Some(verb) = sent.get(i + 1) else {
        return false;
    };
    if verb.immunized {
        return false;
    }
    let prev = (i > 0).then(|| &sent[i - 1]);
    let coord_before =
        prev.is_some_and(|p| matches!(p.text.as_str(), "," | "und" | "sowie" | "&" | "oder"));
    let coord_after = sent
        .get(i + 2)
        .is_some_and(|n| matches!(n.text.as_str(), "," | "und" | "sowie" | "&"));
    let is_ihr_possessive = subj.text.eq_ignore_ascii_case("ihr")
        && (prev.is_some_and(|p| has_tag_prefix(p, "VER:"))
            || has_tag_prefix(verb, "SUB:")
            || has_tag_prefix(verb, "ADJ:"));
    let after_pronoun = prev.is_some_and(|p| pronoun_person_num(p).is_some());
    let after_finite = prev.is_some_and(|p| is_finite_verb(p, i == 1));
    let prev_is_modal_or_aux = sent.iter().any(|t| {
        t.tags
            .iter()
            .any(|x| x.starts_with("VER:MOD:") || x.starts_with("VER:AUX:"))
    });
    let is_du_weiss = subj.text.eq_ignore_ascii_case("du")
        && verb.text.eq_ignore_ascii_case("weiß")
        && is_finite_verb(verb, false)
        && !sent[..i].iter().any(|t| {
            matches!(
                t.text.to_lowercase().as_str(),
                "bist" | "warst" | "wirst" | "bleibst" | "scheinst" | "wärst"
            )
        });
    let is_pron_lieb_obj = matches!(
        subj.text.to_lowercase().as_str(),
        "er" | "sie" | "es" | "ich" | "du" | "wir" | "ihr"
    ) && verb.text.eq_ignore_ascii_case("lieb")
        && verb.tags.iter().any(|t| t.starts_with("VER:"))
        && sent.get(i + 2).is_some_and(|n| {
            matches!(
                n.text.to_lowercase().as_str(),
                "dich" | "mich" | "ihn" | "sie" | "es" | "uns" | "euch"
            )
        });
    let is_strict_verb = (is_finite_verb(verb, false)
        && (has_only_verb_readings(verb)
            || verb
                .tags
                .iter()
                .all(|t| t.starts_with("VER:") && !t.contains("INF")))
        && !verb.tags.iter().any(|t| {
            t.contains("INF")
                && (prev_is_modal_or_aux
                    || subj_pns
                        .iter()
                        .any(|p| p.plural && matches!(p.person, 1 | 3)))
        }))
        || is_du_weiss
        || is_pron_lieb_obj;
    let is_inf_mismatch = !is_sie
        && subj_pns.iter().all(|p| !p.plural)
        && verb.tags.iter().any(|t| t.starts_with("VER:INF:"))
        && has_only_verb_readings(verb)
        && !verb.text.chars().next().is_some_and(char::is_uppercase)
        && prev.is_none_or(|p| p.text != "zu")
        && !prev_is_modal_or_aux;
    let is_subj_verb_valid = !coord_before
        && !coord_after
        && !is_ihr_possessive
        && !after_pronoun
        && !after_finite
        && !is_expletive_es_verb(subj, verb)
        && !(is_sie && verb.tags.iter().any(|t| t.starts_with("VER:3:")));

    if is_subj_verb_valid
        && ((is_strict_verb && !verb_matches_subj(verb, subj_pns)) || is_inf_mismatch)
    {
        let repls = suggest_verbs_for_subject(subj, verb, subj_pns, ctx.synthesizer);
        ctx.push(
            out,
            Span {
                start: subj.span.start,
                end: verb.span.end,
            },
            "DE_VERBAGREEMENT",
            "GRAMMAR",
            format!(
                "Möglicherweise keine Übereinstimmung zwischen Subjekt („{}“) und Verb („{}“).",
                subj.text, verb.text
            ),
            repls,
        );
        return true;
    }
    false
}

// ---------------------------------------------------------------------------
// DE_CASE
// ---------------------------------------------------------------------------

static DE_LOWER_PRONOUNS_EXCEPT: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    [
        "ich", "du", "er", "sie", "es", "wir", "ihr", "man", "mich", "dich", "ihn", "uns", "euch",
        "mir", "dir", "ihm", "ihnen", "mein", "dein", "sein", "unser", "euer", "kein", "der",
        "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem", "einer", "eines",
    ]
    .into_iter()
    .collect()
});

static DE_POLITE_PRONOUNS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    [
        "Sie", "Ihnen", "Ihr", "Ihre", "Ihrem", "Ihren", "Ihrer", "Ihres", "Du", "Dir", "Dich",
        "Dein", "Deine", "Deinem", "Deinen", "Deiner", "Deines", "Euch", "Euer", "Eure", "Eurem",
        "Euren", "Eurer", "Eures",
    ]
    .into_iter()
    .collect()
});

static DE_NOUN_INDICATORS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    [
        "der",
        "die",
        "das",
        "den",
        "dem",
        "des",
        "ein",
        "eine",
        "einen",
        "einem",
        "einer",
        "eines",
        "kein",
        "keine",
        "keinen",
        "keinem",
        "keiner",
        "keines",
        "mein",
        "meine",
        "meinen",
        "meinem",
        "meiner",
        "meines",
        "dein",
        "deine",
        "deinen",
        "deinem",
        "deiner",
        "deines",
        "sein",
        "seine",
        "seinen",
        "seinem",
        "seiner",
        "seines",
        "unser",
        "unsere",
        "unseren",
        "unserem",
        "unserer",
        "unseres",
        "euer",
        "eure",
        "euren",
        "eurem",
        "eurer",
        "eures",
        "ihr",
        "ihre",
        "ihren",
        "ihrem",
        "ihrer",
        "ihres",
        "zum",
        "zur",
        "beim",
        "vom",
        "ins",
        "ans",
        "aufs",
        "übers",
        "unters",
        "ums",
        "durchs",
        "fürs",
        "vors",
        "als",
        "etwas",
        "nichts",
        "nix",
        "viel",
        "wenig",
        "alles",
        "allerlei",
        "manches",
        "einiges",
        "vieles",
        "weniges",
        "genug",
        "irgendwas",
        "irgendetwas",
    ]
    .into_iter()
    .collect()
});

fn is_case_exception_at(sent: &[Token], idx: usize, data: &DeRuleData) -> bool {
    let word = sent[idx].text.as_str();
    if data.case_exception_words.contains(word) || data.ambiguous_case.contains(word) {
        return true;
    }
    let lo = idx.saturating_sub(4);
    for start in lo..=idx {
        if let Some(phrases) = data.case_exception_phrases.get(&sent[start].text) {
            for phrase in phrases {
                let len = phrase.len();
                if start + len > idx
                    && start + len <= sent.len()
                    && phrase
                        .iter()
                        .enumerate()
                        .all(|(k, p)| sent[start + k].text == *p)
                {
                    return true;
                }
            }
        }
    }
    false
}

fn has_noun_or_name_tag(tags: &[String]) -> bool {
    tags.iter()
        .any(|t| t.starts_with("SUB:") || t.starts_with("EIG:") || t.starts_with("ABK"))
}

fn has_non_noun_tag(tags: &[String]) -> bool {
    tags.iter().any(|t| {
        t.starts_with("ADJ:")
            || t.starts_with("ADV:")
            || t.starts_with("VER:")
            || t.starts_with("PRP:")
            || t.starts_with("KON:")
            || t.starts_with("ART:")
            || t.starts_with("PRO:")
            || t.starts_with("PA1:")
            || t.starts_with("PA2:")
            || t.starts_with("ZAL")
            || t.starts_with("NEG")
    })
}

fn is_sentence_initial_pos(sent: &[Token], idx: usize) -> bool {
    let mut k = idx;
    while k > 0 {
        k -= 1;
        let prev = &sent[k];
        if is_sent_start(prev)
            || matches!(
                prev.text.as_str(),
                "." | "?" | "!" | "…" | ":" | ";" | "--" | "–" | "—" | "•"
            )
        {
            return true;
        }
        if matches!(
            prev.text.as_str(),
            "\"" | "'"
                | "„"
                | "“"
                | "”"
                | "«"
                | "»"
                | "‚"
                | "‘"
                | "‹"
                | "›"
                | "("
                | "["
                | "{"
                | "-"
        ) {
            continue;
        }
        return false;
    }
    true
}

fn is_de_abbrev_with_dot(tok: &Token, next: Option<&Token>) -> bool {
    next.is_some_and(|n| n.text == ".")
        && matches!(
            tok.text.as_str(),
            "Mo" | "Di" | "Mi" | "Do" | "Fr" | "Sa" | "So" | "Nr" | "Dr" | "Prof" | "St" | "Ca"
        )
}

fn lexicon_tags(lex: Option<&dyn Lexicon>, tok: &Token, word: &str) -> Vec<String> {
    if word == tok.text {
        return tok.tags.clone();
    }
    lex.map(|l| l.word_tags(word)).unwrap_or_default()
}

/// LT 6.8 `CaseRule` (`DE_CASE`): German noun capitalization & false-capitalization checks.
pub(crate) fn case_rule(ctx: &RuleCtx<'_>, data: &DeRuleData, out: &mut Vec<Diagnostic>) {
    for range in ctx.sentences {
        let sent = &ctx.tokens[range.clone()];
        for (i, tok) in sent.iter().enumerate() {
            if is_sent_start(tok) || tok.immunized {
                continue;
            }
            let word = tok.text.as_str();
            if word.chars().count() < 2
                || is_all_uppercase(word)
                || is_mixed_case(word)
                || !word.chars().next().is_some_and(char::is_alphabetic)
                || is_sentence_initial_pos(sent, i)
                || is_case_exception_at(sent, i, data)
                || is_de_abbrev_with_dot(tok, sent.get(i + 1))
            {
                continue;
            }
            if word.chars().next().is_some_and(char::is_uppercase) {
                check_de_case_upper(ctx, sent, i, tok, word, out);
            } else {
                check_de_case_lower(ctx, sent, i, tok, word, out);
            }
        }
    }
}

fn check_de_case_lower(
    ctx: &RuleCtx<'_>,
    sent: &[Token],
    i: usize,
    tok: &Token,
    word: &str,
    out: &mut Vec<Diagnostic>,
) {
    // Only flag lowercase nominalizations after contracted prepositions (`beim essen`, `aufs ganze`).
    // Plain `UNKNOWN` lowercase nouns (`frau`, `mann`, `muß`) stay with `GERMAN_SPELLER_RULE`.
    if DE_LOWER_PRONOUNS_EXCEPT.contains(word) {
        return;
    }
    let prev = (i > 0).then(|| &sent[i - 1]);
    let next = sent.get(i + 1);
    let prev_lower = prev.map(|p| fold_case(&p.text).collect::<String>());
    let after_nom_prep = prev_lower.as_deref().is_some_and(|p| {
        matches!(
            p,
            "beim" | "zum" | "zur" | "vom" | "ins" | "aufs" | "ans" | "übers" | "unters" | "ums"
        )
    });
    if !after_nom_prep {
        return;
    }
    let next_is_noun = next.is_some_and(|n| {
        (n.text.chars().next().is_some_and(char::is_uppercase)
            && (has_noun_or_name_tag(&n.tags)
                || n.tags.is_empty()
                || n.tags.iter().any(|t| t == "UNKNOWN" || t.is_empty())))
            || n.text == "mal"
    });
    if next_is_noun {
        return;
    }
    let cap = uppercase_first_char(word);
    let has_cap_noun = lexicon_tags(ctx.lexicon, tok, &cap)
        .iter()
        .any(|t| t.starts_with("SUB:"));
    let is_nom_inf =
        has_cap_noun && tok.tags.iter().any(|t| t.starts_with("VER:INF:")) && !word.ends_with('s');
    let is_nom_adj = has_cap_noun
        && matches!(
            word,
            "ganze"
                | "ganzen"
                | "beste"
                | "besten"
                | "neue"
                | "neuen"
                | "alte"
                | "alten"
                | "gute"
                | "guten"
                | "große"
                | "großen"
                | "kleine"
                | "kleinen"
                | "schlimmste"
                | "schlimmsten"
                | "erste"
                | "ersten"
                | "letzte"
                | "letzten"
        );
    if is_nom_inf || is_nom_adj {
        ctx.push(
            out,
            tok.span,
            "DE_CASE",
            "CASING",
            "Großschreibung von Nomen und substantivierten Verben/Adjektiven.",
            vec![cap],
        );
    }
}

fn is_de_language_noun(word: &str) -> bool {
    matches!(
        word,
        "Altgriechisch"
            | "Arabisch"
            | "Bulgarisch"
            | "Chinesisch"
            | "Dänisch"
            | "Deutsch"
            | "Englisch"
            | "Finnisch"
            | "Französisch"
            | "Griechisch"
            | "Hebräisch"
            | "Indonesisch"
            | "Italienisch"
            | "Japanisch"
            | "Koreanisch"
            | "Kroatisch"
            | "Niederländisch"
            | "Norwegisch"
            | "Persisch"
            | "Polnisch"
            | "Portugiesisch"
            | "Rumänisch"
            | "Russisch"
            | "Schwedisch"
            | "Serbisch"
            | "Slowakisch"
            | "Slowenisch"
            | "Spanisch"
            | "Tschechisch"
            | "Türkisch"
            | "Ukrainisch"
            | "Ungarisch"
            | "Vietnamesisch"
    )
}

fn is_adj_noun_prev(p: &Token) -> bool {
    let pl: String = fold_case(&p.text).collect();
    matches!(
        pl.as_str(),
        "der"
            | "die"
            | "das"
            | "den"
            | "dem"
            | "des"
            | "ein"
            | "eine"
            | "einen"
            | "einem"
            | "einer"
            | "eines"
            | "und"
            | "oder"
            | "sehr"
            | "zu"
    ) || p.tags.iter().any(|t| {
        t.starts_with("ADJ:")
            || t.starts_with("PRO:POS:")
            || t.starts_with("PRO:DEM:")
            || t.starts_with("KON:UNT")
            || (t.starts_with("SUB:") && t.ends_with(":ADJ"))
    })
}

fn is_de_proper_adj_noun(word: &str, next: Option<&Token>) -> bool {
    let Some(n) = next.map(|t| t.text.as_str()) else {
        return false;
    };
    matches!(
        (word, n),
        ("Süddeutsche" | "Süddeutschen", "Zeitung")
            | ("Europäische" | "Europäischen", "Union")
            | ("Gelbe" | "Gelben", "Seiten")
            | ("Deutsche" | "Deutschen", "Bahn" | "Bank" | "Post" | "Welle")
            | ("Vereinte" | "Vereinten", "Nationen")
            | ("Vereinigte" | "Vereinigten", "Staaten")
            | ("Rote" | "Roten", "Kreuz" | "Kreuzes")
    )
}

fn is_de_non_nominal_tag(t: &str, has_aux_or_mod: bool) -> bool {
    t == "ZUS"
        || t == "ADV"
        || t.starts_with("ADV:")
        || t.starts_with("PRP:")
        || t.starts_with("KON:")
        || t.starts_with("PRT:")
        || t.starts_with("PRO:")
        || t.starts_with("ART:")
        || t.starts_with("ADJ:PRD")
        || t.starts_with("PA1:")
        || t.starts_with("PA2:")
        || t.starts_with("VER:PA1:")
        || t.starts_with("VER:PA2:")
        || t.starts_with("VER:AUX:")
        || t.starts_with("VER:MOD:")
        || t.starts_with("VER:1:")
        || t.starts_with("VER:2:")
        || t.starts_with("VER:3:")
        || t.starts_with("VER:IMP:PLU")
        || (has_aux_or_mod && t.starts_with("VER:"))
}

fn looks_like_de_proper_name(
    word: &str,
    prev: Option<&Token>,
    next: Option<&Token>,
    lower_tags: &[String],
) -> bool {
    // Guard against proper names like `Tony Stark` (ADJ:PRD surname after EIG:/UNKNOWN given name)
    // and `De Panne` (capitalized name particle before capitalized proper name or place noun).
    let prev_is_cap_name_like = prev.is_some_and(|p| {
        !is_sent_start(p)
            && p.text.chars().next().is_some_and(char::is_uppercase)
            && p.tags
                .iter()
                .any(|t| t.starts_with("EIG:") || t == "UNKNOWN")
    });
    let next_is_cap_name_like = matches!(word, "De" | "Van" | "Von" | "La" | "Le" | "Di" | "Du")
        && next.is_some_and(|n| {
            n.text.chars().next().is_some_and(char::is_uppercase)
                && (n
                    .tags
                    .iter()
                    .any(|t| t == "UNKNOWN" || t.starts_with("EIG:"))
                    || prev.is_some_and(|p| {
                        matches!(
                            p.text.as_str(),
                            "Gemeinde" | "Stadt" | "Dorf" | "Ort" | "Provinz" | "Region" | "Bezirk"
                        )
                    }))
        });
    next_is_cap_name_like
        || (prev_is_cap_name_like && lower_tags.iter().any(|t| t.starts_with("ADJ:PRD")))
}

fn check_de_case_upper(
    ctx: &RuleCtx<'_>,
    sent: &[Token],
    i: usize,
    tok: &Token,
    word: &str,
    out: &mut Vec<Diagnostic>,
) {
    if DE_POLITE_PRONOUNS.contains(word) || is_de_language_noun(word) {
        return;
    }
    if word == "Sehr"
        && sent
            .get(i + 1)
            .is_some_and(|n| matches!(n.text.as_str(), "geehrte" | "geehrter" | "geehrten"))
    {
        return;
    }
    let prev = (i > 0).then(|| &sent[i - 1]);
    let next = sent.get(i + 1);
    if prev.is_some_and(|p| {
        matches!(
            p.text.as_str(),
            "\"" | "„" | "“" | "«" | "»" | "(" | "[" | "{" | "'" | "‘" | "‚" | "/"
        )
    }) || next.is_some_and(|n| n.text == "/")
        || is_de_proper_adj_noun(word, next)
    {
        return;
    }
    // Leave `Mit Freundlichen Grüßen/Grüssen` to `MIT_FREUNDLICHEN_SPELLING_RULE`.
    if word == "Freundlichen"
        && prev.is_some_and(|p| matches!(p.text.as_str(), "mit" | "Mit"))
        && next
            .is_some_and(|n| matches!(n.text.as_str(), "Grüßen" | "Grüssen" | "grüßen" | "grüssen"))
    {
        return;
    }
    let lower = lowercase_first(word);
    let lower_tags = lexicon_tags(ctx.lexicon, tok, &lower);
    if lower_tags.is_empty() || !has_non_noun_tag(&lower_tags) {
        return;
    }
    let prev_lower = prev.map(|p| fold_case(&p.text).collect::<String>());
    let after_indicator = prev_lower
        .as_deref()
        .is_some_and(|p| DE_NOUN_INDICATORS.contains(p));
    let next_is_noun = next.is_some_and(|n| {
        n.text.chars().next().is_some_and(char::is_uppercase) && has_tag_prefix(n, "SUB:")
    });
    let has_non_adj_noun = tok.tags.iter().any(|t| {
        (t.starts_with("SUB:") && !t.ends_with(":ADJ"))
            || t.starts_with("EIG:")
            || t.starts_with("ABK")
    });
    let has_non_inf_noun = tok.tags.iter().any(|t| {
        (t.starts_with("SUB:") && !t.ends_with(":INF"))
            || t.starts_with("EIG:")
            || t.starts_with("ABK")
    });
    let is_zu_inf = prev_lower.as_deref() == Some("zu")
        && lower_tags.iter().any(|t| t.starts_with("VER:INF:"))
        && !has_non_inf_noun;
    let is_cap_herzliche = matches!(word, "Herzliche" | "Herzlichen")
        && next.is_some_and(|n| {
            matches!(
                n.text.as_str(),
                "Grüße" | "Grüsse" | "Glückwünsche" | "Dank"
            )
        });
    let is_cap_adj_before_noun = (lower_tags.iter().any(|t| t.starts_with("ADJ:"))
        && next_is_noun
        && prev.is_some_and(is_adj_noun_prev)
        && !has_non_adj_noun)
        || is_cap_herzliche;
    let has_aux_or_mod = lower_tags
        .iter()
        .any(|t| t.starts_with("VER:AUX:") || t.starts_with("VER:MOD:"));
    let looks_like_proper_name = looks_like_de_proper_name(word, prev, next, &lower_tags);
    let is_cap_non_nominal = !has_noun_or_name_tag(&tok.tags)
        && !after_indicator
        && !looks_like_proper_name
        && lower_tags
            .iter()
            .all(|t| is_de_non_nominal_tag(t, has_aux_or_mod));
    if is_zu_inf || is_cap_adj_before_noun || is_cap_non_nominal {
        ctx.push(
            out,
            tok.span,
            "DE_CASE",
            "CASING",
            "Außer am Satzanfang werden nur Nomen und Eigennamen großgeschrieben.",
            vec![lower],
        );
    }
}

/// LT 6.8 `MIT_FREUNDLICHEN_SPELLING_RULE` (`de-DE-AT/grammar.xml`):
/// flags wrong casing in `Mit freundlichen Grüßen` (e.g. `Mit Freundlichen Grüßen`, `Mit freundlichen grüßen`).
pub(crate) fn mit_freundlichen_spelling(ctx: &RuleCtx<'_>, out: &mut Vec<Diagnostic>) {
    for range in ctx.sentences {
        let sent = &ctx.tokens[range.clone()];
        let mut i = 0;
        while i + 2 < sent.len() {
            let t0 = &sent[i];
            let t1 = &sent[i + 1];
            let t2 = &sent[i + 2];
            if !is_sent_start(t0)
                && !t0.immunized
                && !t1.immunized
                && !t2.immunized
                && matches!(t0.text.as_str(), "Mit" | "mit")
            {
                if t1.text == "Freundlichen"
                    && matches!(
                        t2.text.as_str(),
                        "Grüßen" | "Grüssen" | "grüßen" | "grüssen"
                    )
                {
                    ctx.push(
                        out,
                        t1.span,
                        "MIT_FREUNDLICHEN_SPELLING_RULE",
                        "CASING",
                        "In der Grußformel wird „freundlichen“ kleingeschrieben.",
                        vec!["freundlichen".to_owned()],
                    );
                }
                if matches!(t1.text.as_str(), "freundlichen" | "Freundlichen")
                    && matches!(t2.text.as_str(), "grüßen" | "grüssen")
                {
                    let sugg = if t2.text == "grüssen" {
                        "Grüssen"
                    } else {
                        "Grüßen"
                    };
                    ctx.push(
                        out,
                        t2.span,
                        "MIT_FREUNDLICHEN_SPELLING_RULE",
                        "CASING",
                        "In der Grußformel wird „Grüßen“ großgeschrieben.",
                        vec![sugg.to_owned()],
                    );
                }
                i += 3;
                continue;
            }
            i += 1;
        }
    }
}

/// LT 6.8 `EMPFOHLENE_ZUSAMMENSCHREIBUNG` (`de/style.xml`):
/// flags Duden-recommended German compounds written as separate words (e.g. `kennen lernen`,
/// `im Stande`, `so dass`, `kennen zu lernen`, `auf Grund`, `so genannte`).
pub(crate) fn empfohlene_zusammenschreibung(ctx: &RuleCtx<'_>, out: &mut Vec<Diagnostic>) {
    const MSG: &str = "Die Zusammenschreibung wird hier empfohlen.";
    let match_cap = |first: &str, joined: &str| {
        if first.chars().next().is_some_and(char::is_uppercase) {
            uppercase_first_char(joined)
        } else {
            joined.to_owned()
        }
    };
    for range in ctx.sentences {
        let sent = &ctx.tokens[range.clone()];
        let mut i = 0;
        while i < sent.len() {
            let t0 = &sent[i];
            if is_sent_start(t0) || t0.immunized {
                i += 1;
                continue;
            }
            let l0: String = fold_case(&t0.text).collect();
            // 3-word pattern: `kennen zu lernen` -> `kennenzulernen`
            if let (Some(t1), Some(t2)) = (sent.get(i + 1), sent.get(i + 2))
                && !t1.immunized
                && !t2.immunized
                && l0 == "kennen"
                && t1.text == "zu"
                && t2.text == "lernen"
            {
                let span = Span {
                    start: t0.span.start,
                    end: t2.span.end,
                };
                ctx.push(
                    out,
                    span,
                    "EMPFOHLENE_ZUSAMMENSCHREIBUNG",
                    "STYLE",
                    MSG,
                    vec![match_cap(&t0.text, "kennenzulernen")],
                );
                i += 3;
                continue;
            }
            // 2-word patterns
            if let Some(t1) = sent.get(i + 1)
                && !t1.immunized
            {
                let joined = match (l0.as_str(), t1.text.as_str()) {
                    ("kennen", "lernen") => Some("kennenlernen"),
                    ("kennen", "lernt") => Some("kennenlernt"),
                    ("kennen", "lernte") => Some("kennenlernte"),
                    ("kennen", "gelernt") => Some("kennengelernt"),
                    ("im", "Stande") => Some("imstande"),
                    ("so", "dass") => Some("sodass"),
                    ("frei", "haben") => Some("freihaben"),
                    ("in", "Frage") => Some("infrage"),
                    ("mit", "Hilfe") => Some("mithilfe"),
                    ("so", "genannte") => Some("sogenannte"),
                    ("so", "genannten") => Some("sogenannten"),
                    ("so", "genannter") => Some("sogenannter"),
                    ("so", "genanntes") => Some("sogenanntes"),
                    ("so", "genanntem") => Some("sogenanntem"),
                    ("auf", "Grund") => Some("aufgrund"),
                    ("zu", "Gunsten") => Some("zugunsten"),
                    ("zu", "Grunde") => Some("zugrunde"),
                    ("zu", "Folge") => Some("zufolge"),
                    ("auf", "Seiten") => Some("aufseiten"),
                    ("wohl", "fühlen") => Some("wohlfühlen"),
                    _ => None,
                };
                if let Some(word) = joined {
                    let span = Span {
                        start: t0.span.start,
                        end: t1.span.end,
                    };
                    ctx.push(
                        out,
                        span,
                        "EMPFOHLENE_ZUSAMMENSCHREIBUNG",
                        "STYLE",
                        MSG,
                        vec![match_cap(&t0.text, word)],
                    );
                    i += 2;
                    continue;
                }
            }
            i += 1;
        }
    }
}

/// LT 6.8 `CompoundInfinitivRule` (`COMPOUND_INFINITIV_RULE`): flags separable verb
/// zu-infinitives written as three words (`zusammen zu arbeiten` -> `zusammenzuarbeiten`,
/// `gut zu machen` -> `gutzumachen`) when the joined form is valid in the lexicon.
/// Runs at priority `-60` so overlapping XML/style rules (`INFINITIV_MIT_ZU`,
/// `EMPFOHLENE_ZUSAMMENSCHREIBUNG` at `-15`) always win.
pub(crate) fn compound_infinitiv(ctx: &RuleCtx<'_>, out: &mut Vec<Diagnostic>) {
    const MSG: &str = "Dieser Infinitiv mit „zu“ wird zusammengeschrieben.";
    let Some(lexicon) = ctx.lexicon else {
        return;
    };
    for range in ctx.sentences {
        let sent = &ctx.tokens[range.clone()];
        let mut i = 0;
        while i + 2 < sent.len() {
            let t0 = &sent[i];
            let t1 = &sent[i + 1];
            let t2 = &sent[i + 2];
            if is_sent_start(t0)
                || t0.immunized
                || t1.immunized
                || t2.immunized
                || t1.text != "zu"
                || t1.span.start <= t0.span.end
                || t2.span.start <= t1.span.end
                || !t0.text.chars().next().is_some_and(char::is_lowercase)
                || !t2.text.chars().next().is_some_and(char::is_lowercase)
                || matches!(t0.text.as_str(), "um" | "ohne" | "statt" | "anstatt" | "zu")
                || !t0.tags.iter().any(|t| t == "ZUS")
                || t0
                    .tags
                    .iter()
                    .any(|t| t.starts_with("SUB:") || t.starts_with("ART:") || t == "KON:UNT")
                || !t2.tags.iter().any(|t| t.starts_with("VER:INF:"))
            {
                i += 1;
                continue;
            }
            let joined = format!("{}zu{}", t0.text, t2.text);
            let is_valid_eiz = lexicon
                .word_tags(&joined)
                .iter()
                .any(|t| t.starts_with("VER:EIZ:"))
                || matches!(lexicon.is_misspelled(&joined), Some(false));
            if is_valid_eiz {
                let span = Span {
                    start: t0.span.start,
                    end: t2.span.end,
                };
                ctx.push(
                    out,
                    span,
                    "COMPOUND_INFINITIV_RULE",
                    "GRAMMAR",
                    MSG,
                    vec![joined],
                );
                if let Some(d) = out.last_mut() {
                    d.priority = d.priority.min(-60);
                }
                i += 3;
                continue;
            }
            i += 1;
        }
    }
}

/// LT 6.8 `NACH_HAUS` (`de/style.xml`): recommends `nach/zu Hause` over `nach/zu Haus`.
pub(crate) fn nach_haus(ctx: &RuleCtx<'_>, out: &mut Vec<Diagnostic>) {
    for range in ctx.sentences {
        let sent = &ctx.tokens[range.clone()];
        for i in 0..sent.len().saturating_sub(1) {
            let prep = &sent[i];
            let haus = &sent[i + 1];
            if is_sent_start(prep)
                || prep.immunized
                || haus.immunized
                || haus.text != "Haus"
                || !matches!(prep.text.as_str(), "nach" | "Nach" | "zu" | "Zu")
            {
                continue;
            }
            // Skip `je nach Haus`, `Haus zu Haus`, and noun/genitive continuations (`zu Haus und Hof`).
            if i > 0
                && matches!(
                    fold_case(&sent[i - 1].text).collect::<String>().as_str(),
                    "je" | "haus"
                )
            {
                continue;
            }
            if sent.get(i + 2).is_some_and(|n| {
                n.tags.iter().any(|t| {
                    t.starts_with("SUB:")
                        || t.starts_with("EIG:")
                        || t == "UNKNOWN"
                        || t.contains(":GEN:")
                })
            }) {
                continue;
            }
            ctx.push(
                out,
                haus.span,
                "NACH_HAUS",
                "STYLE",
                "Meinten Sie „Hause“?",
                vec!["Hause".to_owned()],
            );
        }
    }
}

/// LT 6.8 `F_ANSTATT_PH` (`de/style.xml`): recommends Duden `f` spellings for common `ph` stems.
pub(crate) fn f_anstatt_ph(ctx: &RuleCtx<'_>, out: &mut Vec<Diagnostic>) {
    const STEMS: &[(&str, &str)] = &[
        ("phantas", "fantas"),
        ("geograph", "geograf"),
        ("biograph", "biograf"),
        ("photograph", "fotograf"),
        ("telephon", "telefon"),
        ("delphin", "delfin"),
        ("mikrophon", "mikrofon"),
        ("graphik", "grafik"),
        ("orthograph", "orthograf"),
    ];
    for range in ctx.sentences {
        let sent = &ctx.tokens[range.clone()];
        let has_en_title = sent.iter().any(|t| {
            matches!(
                fold_case(&t.text).collect::<String>().as_str(),
                "the" | "of"
            )
        });
        if has_en_title {
            continue;
        }
        for tok in sent {
            if is_sent_start(tok)
                || tok.immunized
                || !(tok.text.contains("ph") || tok.text.contains("Ph"))
            {
                continue;
            }
            let lower: String = fold_case(&tok.text).collect();
            for &(ph_stem, f_stem) in STEMS {
                if let Some(rest) = lower.strip_prefix(ph_stem) {
                    let mut repl = format!("{f_stem}{rest}");
                    if tok.text.chars().next().is_some_and(char::is_uppercase) {
                        repl = uppercase_first_char(&repl);
                    }
                    ctx.push(
                        out,
                        tok.span,
                        "F_ANSTATT_PH",
                        "STYLE",
                        "Die Schreibung mit „f“ wird hier empfohlen.",
                        vec![repl],
                    );
                    break;
                }
            }
        }
    }
}

fn is_erste_person_ohne_e_excluded(w: &str) -> bool {
    w.len() < 3
        || !w.chars().all(char::is_lowercase)
        || w.ends_with('e')
        || matches!(
            w,
            "hab"
                | "dank"
                | "bin"
                | "war"
                | "will"
                | "kann"
                | "muss"
                | "soll"
                | "darf"
                | "mag"
                | "weiß"
                | "weis"
                | "vermag"
                | "bedarf"
                | "zweifel"
                | "zwiebel"
                | "berg"
                | "brech"
                | "befehl"
                | "empfehl"
                | "dresch"
                | "seh"
                | "stehl"
                | "durchbrech"
                | "durchstech"
                | "fecht"
                | "fress"
                | "geb"
                | "ess"
                | "melk"
                | "mess"
                | "nehm"
                | "quell"
                | "schelt"
                | "schmelz"
                | "schreck"
                | "schwell"
                | "sprech"
                | "stech"
                | "treff"
                | "trett"
                | "umgeb"
                | "umwerb"
                | "werb"
                | "werf"
                | "probier"
        )
}

/// LT 6.8 `ERSTE_PERSON_SIN_OHNE_E` (`de/style.xml`): recommends `-e` ending on first-person
/// singular verbs adjacent to `ich` (e.g. `ich brauch` -> `brauche`, `denk ich` -> `denke`).
pub(crate) fn erste_person_sin_ohne_e(ctx: &RuleCtx<'_>, out: &mut Vec<Diagnostic>) {
    let Some(lex) = ctx.lexicon else {
        return;
    };
    for range in ctx.sentences {
        let sent = &ctx.tokens[range.clone()];
        for i in 0..sent.len() {
            let tok = &sent[i];
            if is_sent_start(tok) || tok.immunized {
                continue;
            }
            let w = tok.text.as_str();
            if is_erste_person_ohne_e_excluded(w) {
                continue;
            }
            let prev_ich = i > 0
                && !is_sent_start(&sent[i - 1])
                && matches!(sent[i - 1].text.as_str(), "ich" | "Ich");
            let next_ich = sent
                .get(i + 1)
                .is_some_and(|n| matches!(n.text.as_str(), "ich"));
            if !prev_ich && !next_ich {
                continue;
            }
            // Skip elided forms followed by an apostrophe (`denk' ich`).
            if sent
                .get(i + 1)
                .is_some_and(|n| matches!(n.text.as_str(), "'" | "’"))
            {
                continue;
            }
            // Antipattern from LT style.xml: `... ich entzwei`.
            if next_ich
                && sent
                    .get(i + 2)
                    .is_some_and(|n| matches!(n.text.as_str(), "entzwei" | "Entzwei"))
            {
                continue;
            }
            // Match LT's `VER:1:SIN:PRÄ:(SFT|NON)` (or `VER:IMP:SIN:` when `w + "e"` is a valid
            // `VER:1:SIN:PRÄ:` verb). Exclude `PRO:POS:`, `ADV:`, `ADJ:`, modals/aux, and (in
            // inverted `Verb ich` order) `SUB:`.
            let is_target_verb = tok.tags.iter().any(|t| {
                t.starts_with("VER:1:SIN:PRÄ:SFT")
                    || t.starts_with("VER:1:SIN:PRÄ:NON")
                    || t.starts_with("VER:IMP:SIN:")
            });
            if !is_target_verb {
                continue;
            }
            let excluded_pos = tok.tags.iter().any(|t| {
                t.starts_with("VER:MOD:")
                    || t.starts_with("VER:AUX:")
                    || t.starts_with("PRO:POS:")
                    || t.starts_with("PRP:")
                    || t.starts_with("ADV:")
                    || t.starts_with("ADJ:")
                    || t.starts_with("KON:")
                    || (next_ich && t.starts_with("SUB:"))
            });
            if excluded_pos {
                continue;
            }
            let with_e = format!("{w}e");
            if lex
                .word_tags(&with_e)
                .iter()
                .any(|t| t.starts_with("VER:1:SIN:PRÄ:"))
            {
                let with_apos = format!("{w}’");
                ctx.push(
                    out,
                    tok.span,
                    "ERSTE_PERSON_SIN_OHNE_E",
                    "STYLE",
                    "In der Standardsprache endet die 1. Person Singular meist auf „-e“.",
                    vec![with_e, with_apos],
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// COMMA_IN_FRONT_RELATIVE_CLAUSE
// ---------------------------------------------------------------------------

fn is_genitive_np_after_rel(sent: &[Token], i: usize) -> bool {
    let starts_upper = |t: &Token| t.text.chars().next().is_some_and(char::is_uppercase);
    let is_noun_like = |t: &Token| {
        is_noun_token(t)
            || has_tag_prefix(t, "SUB:")
            || (starts_upper(t) && t.tags.iter().any(|tag| tag == "UNKNOWN"))
    };
    let is_adj_like = |t: &Token| {
        is_adj_token(t)
            || has_tag_prefix(t, "PA1:")
            || has_tag_prefix(t, "PA2:")
            || (!starts_upper(t) && t.tags.iter().any(|tag| tag == "UNKNOWN"))
    };
    let next = &sent[i + 2];
    let rel_l: String = fold_case(&sent[i + 1].text).collect();
    let is_gen_rel = matches!(rel_l.as_str(), "der" | "des" | "dessen" | "deren");
    let is_participial_pp = is_gen_rel && has_tag_prefix(next, "PRP:") && {
        let mut found = false;
        let span = &sent[i + 2..];
        for (idx, t) in span.iter().enumerate().take_while(|(_, t)| {
            !matches!(t.text.as_str(), "," | ";" | "." | "?" | "!" | "(" | ")")
        }) {
            if t.tags
                .iter()
                .any(|tag| tag.starts_with("VER:") && !tag.contains("PA1") && !tag.contains("PA2"))
            {
                break;
            }
            if (has_tag_prefix(t, "PA1:") || has_tag_prefix(t, "PA2:"))
                && span.get(idx + 1).is_some_and(is_noun_like)
            {
                found = true;
                break;
            }
        }
        found
    };
    is_noun_like(next)
        || (is_adj_like(next) && sent.get(i + 3).is_some_and(is_noun_like))
        || is_participial_pp
        || (is_gen_rel
            && (has_tag_prefix(next, "PRO:IND:") || is_adj_like(next))
            && sent
                .get(i + 3)
                .is_some_and(|t| has_tag_prefix(t, "PRO:POS:")))
        || (has_tag_prefix(next, "ADV:")
            && sent.get(i + 3).is_some_and(is_adj_like)
            && sent.get(i + 4).is_some_and(is_noun_like))
}

/// Conservative port of LT 6.8 `COMMA_IN_FRONT_RELATIVE_CLAUSE`:
/// flags missing commas before relative pronouns (`der/die/das/den/dem/dessen/deren/welch*`
/// after a noun, or `was` after `alles/etwas/nichts/einzige/...`) when a verb follows in
/// the same clause and the pronoun is not introducing a genitive noun phrase.
pub(crate) fn comma_relative_clause(ctx: &RuleCtx<'_>, out: &mut Vec<Diagnostic>) {
    const MSG: &str = "Vor einem Relativsatz steht in der Regel ein Komma.";
    for range in ctx.sentences {
        let sent = &ctx.tokens[range.clone()];
        let mut i = 0;
        while i + 2 < sent.len() {
            let ant = &sent[i];
            let rel = &sent[i + 1];
            let next = &sent[i + 2];
            if is_sent_start(ant)
                || ant.immunized
                || rel.immunized
                || rel.span.start <= ant.span.end
                || matches!(
                    next.text.as_str(),
                    "." | "," | ";" | ":" | "?" | "!" | ")" | "\"" | "“"
                )
            {
                i += 1;
                continue;
            }
            let rel_text = rel.text.as_str();
            let ant_l: String = fold_case(&ant.text).collect();
            let is_was_rel = rel_text == "was"
                && (matches!(
                    ant_l.as_str(),
                    "alles"
                        | "etwas"
                        | "nichts"
                        | "einzige"
                        | "einziges"
                        | "einzigen"
                        | "vieles"
                        | "weniges"
                        | "manches"
                ) || (ant_l == "das" && i > 0 && has_tag_prefix(&sent[i - 1], "PRP:"))
                    || (is_pure_noun_token(ant) && ant.tags.iter().any(|t| t.contains(":NEU"))));
            let is_dem_rel = matches!(
                rel_text,
                "der"
                    | "die"
                    | "das"
                    | "den"
                    | "dem"
                    | "dessen"
                    | "deren"
                    | "welcher"
                    | "welche"
                    | "welches"
                    | "welchen"
                    | "welchem"
            ) && is_pure_noun_token(ant)
                && !matches!(ant_l.as_str(), "all" | "alle" | "alles");
            if (!is_was_rel && !is_dem_rel) || (is_dem_rel && is_genitive_np_after_rel(sent, i)) {
                i += 1;
                continue;
            }
            // Require a verb (`VER:`) later in the clause before the next punctuation break
            // (not merely an attributive `PA2:` participle adjective).
            let has_verb = sent[i + 2..]
                .iter()
                .take_while(|t| !matches!(t.text.as_str(), "," | ";" | "." | "?" | "!" | "(" | ")"))
                .any(|t| has_tag_prefix(t, "VER:"));
            if has_verb {
                let span = Span {
                    start: ant.span.start,
                    end: rel.span.end,
                };
                let suggestion = format!("{}, {}", ant.text, rel.text);
                ctx.push(
                    out,
                    span,
                    "COMMA_IN_FRONT_RELATIVE_CLAUSE",
                    "PUNCTUATION",
                    MSG,
                    vec![suggestion],
                );
                i += 2;
                continue;
            }
            i += 1;
        }
    }
}

fn is_finite_rel_end_verb(tok: &Token) -> bool {
    !tok.tags.iter().any(|t| {
        t.starts_with("VER:INF:")
            || t.starts_with("VER:MOD:INF")
            || t.starts_with("ADJ:")
            || t.starts_with("SUB:")
            || t.starts_with("PRP:")
            || t.starts_with("KON:")
    }) && tok.tags.iter().any(|t| {
        t.starts_with("VER:1:")
            || t.starts_with("VER:2:")
            || t.starts_with("VER:3:")
            || t.starts_with("VER:AUX:1:")
            || t.starts_with("VER:AUX:2:")
            || t.starts_with("VER:AUX:3:")
            || t.starts_with("VER:MOD:1:")
            || t.starts_with("VER:MOD:2:")
            || t.starts_with("VER:MOD:3:")
    })
}

fn is_strict_finite_main_verb(tok: &Token) -> bool {
    !tok.tags.is_empty()
        && is_finite_rel_end_verb(tok)
        && tok
            .tags
            .iter()
            .all(|t| t.starts_with("VER:") && !t.contains(":INF") && !t.contains(":PA2"))
}

fn is_pa2_aux_pair(t: &Token, next: &Token) -> bool {
    t.tags
        .iter()
        .any(|tag| tag.starts_with("PA2:") || tag.starts_with("VER:PA2:"))
        && next.tags.iter().any(|tag| tag.starts_with("VER:AUX:"))
}

/// Conservative port of LT 6.8 `COMMA_BEHIND_RELATIVE_CLAUSE`:
/// flags two adjacent finite verbs closing a relative clause introduced by
/// `, (der|die|das|den|dem|dessen|deren|welch*|was)` or `<indef/neuter> was`
/// (e.g. `Das, was man lernt sollte der Student...`, `alles was passiert könnte wert ist`).
pub(crate) fn comma_behind_relative_clause(ctx: &RuleCtx<'_>, out: &mut Vec<Diagnostic>) {
    const MSG: &str = "Nach einem Relativsatz steht in der Regel ein Komma.";
    for range in ctx.sentences {
        let sent = &ctx.tokens[range.clone()];
        let mut i = 1;
        while i + 2 < sent.len() {
            let prev = &sent[i - 1];
            let rel = &sent[i];
            if is_sent_start(rel) || rel.immunized {
                i += 1;
                continue;
            }
            let rel_is_after_comma = prev.text == ","
                && (matches!(
                    rel.text.as_str(),
                    "der"
                        | "die"
                        | "das"
                        | "den"
                        | "dem"
                        | "dessen"
                        | "deren"
                        | "welcher"
                        | "welche"
                        | "welches"
                        | "welchen"
                        | "welchem"
                        | "was"
                ));
            let prev_l: String = fold_case(&prev.text).collect();
            let rel_is_bare_was = rel.text == "was"
                && (matches!(
                    prev_l.as_str(),
                    "alles" | "etwas" | "nichts" | "einzige" | "einziges" | "einzigen"
                ) || (prev_l == "das" && i >= 2 && has_tag_prefix(&sent[i - 2], "PRP:"))
                    || (is_pure_noun_token(prev) && prev.tags.iter().any(|t| t.contains(":NEU"))));
            if !rel_is_after_comma && !rel_is_bare_was {
                i += 1;
                continue;
            }
            let mut j = i + 1;
            let mut emitted = false;
            while j + 1 < sent.len() {
                let t = &sent[j];
                if matches!(t.text.as_str(), "," | ";" | "." | "?" | "!" | "(" | ")") {
                    break;
                }
                let next = &sent[j + 1];
                let after_als = j > 0 && sent[j - 1].text.eq_ignore_ascii_case("als");
                if !t.immunized
                    && !next.immunized
                    && !after_als
                    && next.span.start > t.span.end
                    && is_finite_rel_end_verb(t)
                    && is_strict_finite_main_verb(next)
                    && !is_pa2_aux_pair(t, next)
                    && !t.text.eq_ignore_ascii_case(&next.text)
                {
                    let span = Span {
                        start: t.span.start,
                        end: next.span.end,
                    };
                    let suggestion = format!("{}, {}", t.text, next.text);
                    ctx.push(
                        out,
                        span,
                        "COMMA_BEHIND_RELATIVE_CLAUSE",
                        "PUNCTUATION",
                        MSG,
                        vec![suggestion],
                    );
                    i = j + 2;
                    emitted = true;
                    break;
                }
                j += 1;
            }
            if !emitted {
                i += 1;
            }
        }
    }
}

/// LT 6.8 `PRP_WAS_WO` (`de/style.xml`): recommends pronominal adverbs (`wovon`, `womit`,
/// `wofür`, `worauf`, `worüber`) over `<prep> was`, skipping `was für` constructions.
pub(crate) fn prp_was_wo(ctx: &RuleCtx<'_>, out: &mut Vec<Diagnostic>) {
    const MSG: &str = "Hier wird statt Präposition + „was“ meist ein Pronominaladverb verwendet.";
    for range in ctx.sentences {
        let sent = &ctx.tokens[range.clone()];
        let mut i = 0;
        while i + 1 < sent.len() {
            let p = &sent[i];
            let w = &sent[i + 1];
            if is_sent_start(p)
                || p.immunized
                || w.immunized
                || w.span.start <= p.span.end
                || w.text != "was"
                || sent.get(i + 2).is_some_and(|n| n.text == "für")
            {
                i += 1;
                continue;
            }
            let pl: String = fold_case(&p.text).collect();
            let repl = match pl.as_str() {
                "von" => Some("wovon"),
                "mit" => Some("womit"),
                "für" => Some("wofür"),
                "auf" => Some("worauf"),
                "über" => Some("worüber"),
                _ => None,
            };
            if let Some(word) = repl {
                let sug = if p.text.chars().next().is_some_and(char::is_uppercase) {
                    uppercase_first_char(word)
                } else {
                    word.to_owned()
                };
                ctx.push(
                    out,
                    Span {
                        start: p.span.start,
                        end: w.span.end,
                    },
                    "PRP_WAS_WO",
                    "STYLE",
                    MSG,
                    vec![sug],
                );
                i += 2;
                continue;
            }
            i += 1;
        }
    }
}

/// LT 6.8 `OLD_SPELLING_RULE`: flags deprecated pre-reform German spellings listed in
/// `resource/de/alt_neu.csv` (single-word and multi-word entries, e.g. `daß` -> `dass`,
/// `beiseite legen` -> `beiseitelegen`, `gut tun` -> `guttun`).
pub(crate) fn old_spelling(ctx: &RuleCtx<'_>, data: &DeRuleData, out: &mut Vec<Diagnostic>) {
    const MSG: &str = "Diese Schreibweise entspricht nicht der neuen Rechtschreibung.";
    if data.old_spelling_words.is_empty() && data.old_spelling_phrases.is_empty() {
        return;
    }
    for range in ctx.sentences {
        let sent = &ctx.tokens[range.clone()];
        let mut i = 0;
        while i < sent.len() {
            let tok = &sent[i];
            if is_sent_start(tok) || tok.immunized {
                i += 1;
                continue;
            }
            if let Some(entries) = data.old_spelling_phrases.get(&tok.text) {
                let mut matched_len = 0;
                for (words, repls) in entries {
                    let n = words.len();
                    if i + n > sent.len() {
                        continue;
                    }
                    let mut ok = true;
                    for (k, w) in words.iter().enumerate() {
                        let t = &sent[i + k];
                        if t.immunized || t.text != *w {
                            ok = false;
                            break;
                        }
                        if k > 0 {
                            let between = ctx
                                .text
                                .get(sent[i + k - 1].span.end..t.span.start)
                                .unwrap_or("");
                            if between.is_empty() || !between.chars().all(char::is_whitespace) {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        ctx.push(
                            out,
                            Span {
                                start: tok.span.start,
                                end: sent[i + n - 1].span.end,
                            },
                            "OLD_SPELLING_RULE",
                            "TYPOS",
                            MSG,
                            repls.clone(),
                        );
                        matched_len = n;
                        break;
                    }
                }
                if matched_len > 0 {
                    i += matched_len;
                    continue;
                }
            }
            if let Some(repls) = data.old_spelling_words.get(&tok.text) {
                ctx.push(
                    out,
                    tok.span,
                    "OLD_SPELLING_RULE",
                    "TYPOS",
                    MSG,
                    repls.clone(),
                );
            } else if i == 1
                && tok.text.chars().next().is_some_and(char::is_uppercase)
                && !is_all_uppercase(&tok.text)
            {
                let lc = lowercase_first(&tok.text);
                if let Some(repls) = data.old_spelling_words.get(&lc) {
                    let cap: Vec<String> = repls.iter().map(|s| uppercase_first_char(s)).collect();
                    ctx.push(out, tok.span, "OLD_SPELLING_RULE", "TYPOS", MSG, cap);
                }
            }
            i += 1;
        }
    }
}
