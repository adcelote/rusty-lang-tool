//! German LanguageTool 6.8 core Java rules:
//! - `DE_AGREEMENT` (`org.languagetool.rules.de.AgreementRule`)
//! - `DE_VERBAGREEMENT` (`org.languagetool.rules.de.VerbAgreementRule`)
//! - `DE_CASE` (`org.languagetool.rules.de.CaseRule`)

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use super::{JavaRulesData, RuleCtx, has_tag_prefix, is_sent_start};
use crate::string_tools::{is_all_uppercase, is_mixed_case, uppercase_first_char};
use crate::{Diagnostic, Lexicon, Span, Synthesizer, Token, fold_case, lowercase_first};

/// Parsed runtime data for German Java rules (from LT's `resource/de/*.txt` when present).
#[derive(Debug, Default)]
pub(crate) struct DeRuleData {
    /// Exact single-word case-sensitive exceptions from `case_rule_exceptions.txt`.
    case_exception_words: HashSet<String>,
    /// Multi-word exception patterns keyed by first exact token.
    case_exception_phrases: HashMap<String, Vec<Vec<String>>>,
    /// Ambiguous capitalized words (`ambiguous_case.txt`).
    ambiguous_case: HashSet<String>,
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
        Self {
            case_exception_words,
            case_exception_phrases,
            ambiguous_case,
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
        "ALG" => Some("ALG"),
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
    for tag in &tok.tags {
        if ignore_sol && tag.ends_with(":SOL") {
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
            (TokenRole::Adj, Some("ADJ")) => {
                // ADJ:NOM:SIN:MAS:GRU:DEF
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
        t.starts_with("ART:")
            || t.starts_with("PRO:POS:")
            || t.starts_with("PRO:DEM:")
            || t.starts_with("PRO:IND:")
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
            t.starts_with("VER:")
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
    starts_lower
        && tok.tags.iter().any(|t| t.starts_with("ADJ:"))
        && !tok.tags.iter().any(|t| {
            t.starts_with("PRP:")
                || t.starts_with("KON:")
                || t.starts_with("ADV:")
                || t.starts_with("VER:")
                || t.starts_with("ART:")
                || t.starts_with("PRO:")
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
    if matches!(det_l.as_str(), "allen" | "allem" | "aller") && noun_text == "Grund" {
        return true;
    }
    if matches!(
        det_l.as_str(),
        "viel" | "wenig" | "etwas" | "mehr" | "genug" | "solch"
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

fn suggest_det_for_noun(
    det_tok: &Token,
    noun_cats: &HashSet<AgreeCat>,
    synth: Option<&dyn Synthesizer>,
) -> Vec<String> {
    let Some(synth) = synth else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let Some(lemma) = det_tok.lemmas.first() else {
        return Vec::new();
    };
    let det_is_art = has_tag_prefix(det_tok, "ART:");
    let det_def = if det_tok.tags.iter().any(|t| t.starts_with("ART:DEF:")) {
        "DEF"
    } else {
        "IND"
    };
    let det_is_upper = det_tok.text.chars().next().is_some_and(char::is_uppercase);
    for nc in noun_cats {
        let target_tag = if det_is_art {
            format!("ART:{det_def}:{}:{}:{}", nc.kasus, nc.numerus, nc.genus)
        } else {
            format!("PRO:POS:{}:{}:{}", nc.kasus, nc.numerus, nc.genus)
        };
        for form in synth.synthesize(lemma, &target_tag) {
            let f = if det_is_upper {
                uppercase_first_char(&form)
            } else {
                form
            };
            if f != det_tok.text && !out.contains(&f) {
                out.push(f);
            }
        }
    }
    out.truncate(4);
    out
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

fn suggest_det_adj_for_noun(
    det_tok: &Token,
    adj_tok: &Token,
    noun_tok: &Token,
    noun_cats: &HashSet<AgreeCat>,
    prev_tok: Option<&Token>,
    synth: Option<&dyn Synthesizer>,
) -> Vec<String> {
    let Some(synth) = synth else {
        return Vec::new();
    };
    let (Some(det_lemma), Some(adj_lemma)) = (det_tok.lemmas.first(), adj_tok.lemmas.first())
    else {
        return Vec::new();
    };
    let det_is_art = has_tag_prefix(det_tok, "ART:");
    let det_def = if det_tok.tags.iter().any(|t| t.starts_with("ART:DEF:")) {
        "DEF"
    } else {
        "IND"
    };
    let det_is_upper = det_tok.text.chars().next().is_some_and(char::is_uppercase);
    let pref = preferred_case_from_prep(prev_tok);
    let mut ranked: Vec<(u8, String)> = Vec::new();
    for nc in noun_cats {
        let det_tag = if det_is_art {
            format!("ART:{det_def}:{}:{}:{}", nc.kasus, nc.numerus, nc.genus)
        } else {
            format!("PRO:POS:{}:{}:{}", nc.kasus, nc.numerus, nc.genus)
        };
        let adj_tag = format!("ADJ:{}:{}:{}:GRU:{det_def}", nc.kasus, nc.numerus, nc.genus);
        let det_forms = synth.synthesize(det_lemma, &det_tag);
        let adj_forms = synth.synthesize(adj_lemma, &adj_tag);
        if let (Some(df), Some(af)) = (det_forms.first(), adj_forms.first()) {
            let df = if det_is_upper {
                uppercase_first_char(df)
            } else {
                df.clone()
            };
            let cand = format!("{df} {af} {}", noun_tok.text);
            let orig = format!("{} {} {}", det_tok.text, adj_tok.text, noun_tok.text);
            let score = u8::from(pref != Some(nc.kasus));
            if cand != orig && !ranked.iter().any(|(_, c)| c == &cand) {
                ranked.push((score, cand));
            }
        }
    }
    ranked.sort_by_key(|(s, _)| *s);
    ranked.into_iter().take(4).map(|(_, c)| c).collect()
}

/// LT 6.8 `AgreementRule` (`DE_AGREEMENT`): noun phrase case/number/gender agreement.
pub(crate) fn agreement(ctx: &RuleCtx<'_>, _data: &DeRuleData, out: &mut Vec<Diagnostic>) {
    for range in ctx.sentences {
        let sent = &ctx.tokens[range.clone()];
        let mut i = 0;
        while i < sent.len() {
            if is_sent_start(&sent[i]) || sent[i].immunized {
                i += 1;
                continue;
            }
            if !is_det_token(&sent[i]) {
                i += 1;
                continue;
            }
            let det = &sent[i];
            let det_cats = agreement_categories(det, false, TokenRole::Det);
            if det_cats.is_empty() {
                i += 1;
                continue;
            }

            // Case 1: Det + Noun (only when noun is unambiguously a noun to avoid `das Essen war gut` / `der Mannes`)
            if let Some(noun) = sent.get(i + 1)
                && !noun.immunized
                && is_pure_noun_token(noun)
                && !is_agreement_exception(sent, i, i + 1)
            {
                let noun_cats = agreement_categories(noun, false, TokenRole::Noun);
                if !noun_cats.is_empty() && !cats_agree_pair(&det_cats, &noun_cats) {
                    let mut repls = Vec::new();
                    for df in suggest_det_for_noun(det, &noun_cats, ctx.synthesizer) {
                        repls.push(format!("{df} {}", noun.text));
                    }
                    let span = Span {
                        start: det.span.start,
                        end: noun.span.end,
                    };
                    ctx.push(
                        out,
                        span,
                        "DE_AGREEMENT",
                        "GRAMMAR",
                        "Möglicherweise fehlende grammatische Übereinstimmung von Kasus, Numerus oder Genus.",
                        repls,
                    );
                    i += 2;
                    continue;
                }
            }

            // Case 2: Det + Adj + Noun
            if let (Some(adj), Some(noun)) = (sent.get(i + 1), sent.get(i + 2))
                && !adj.immunized
                && !noun.immunized
                && is_adj_token(adj)
                && is_pure_noun_token(noun)
                && !is_agreement_exception(sent, i, i + 2)
            {
                let ignore_sol = !matches!(
                    fold_case(&det.text).collect::<String>().as_str(),
                    "viele" | "wenige"
                );
                let adj_cats = agreement_categories(adj, ignore_sol, TokenRole::Adj);
                let noun_cats = agreement_categories(noun, false, TokenRole::Noun);
                if !adj_cats.is_empty()
                    && !noun_cats.is_empty()
                    && !cats_agree_triple(&det_cats, &adj_cats, &noun_cats, &det.text)
                {
                    let prev_tok = (i > 0).then(|| &sent[i - 1]);
                    let repls = suggest_det_adj_for_noun(
                        det,
                        adj,
                        noun,
                        &noun_cats,
                        prev_tok,
                        ctx.synthesizer,
                    );
                    let span = Span {
                        start: det.span.start,
                        end: noun.span.end,
                    };
                    ctx.push(
                        out,
                        span,
                        "DE_AGREEMENT",
                        "GRAMMAR",
                        "Möglicherweise fehlende grammatische Übereinstimmung von Kasus, Numerus oder Genus.",
                        repls,
                    );
                    i += 3;
                    continue;
                }
            }
            i += 1;
        }
    }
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
    let mut out = Vec::new();
    let Some(synth) = synth else {
        return out;
    };
    let verb_is_upper = verb_tok.text.chars().next().is_some_and(char::is_uppercase);
    let mut forms = Vec::new();
    for lemma in &verb_tok.lemmas {
        for pn in subj_pns {
            let num = if pn.plural { "PLU" } else { "SIN" };
            for prefix in ["VER", "VER:AUX", "VER:MOD"] {
                for tense in ["PRÄ", "PRT", "KJ1", "KJ2"] {
                    let tag = format!("{prefix}:{}:{num}:{tense}", pn.person);
                    for f in synth.synthesize(lemma, &tag) {
                        let f = if verb_is_upper {
                            uppercase_first_char(&f)
                        } else {
                            f
                        };
                        if f != verb_tok.text && !forms.contains(&f) {
                            forms.push(f);
                        }
                    }
                }
            }
        }
    }
    let orig = verb_tok.text.as_str();
    forms.sort_by_key(|f| edit_distance_chars(f, orig));
    for f in forms.into_iter().take(4) {
        out.push(format!("{} {f}", subj_tok.text));
    }
    out
}

/// LT 6.8 `VerbAgreementRule` (`DE_VERBAGREEMENT`): subject-verb person/number agreement.
pub(crate) fn verb_agreement(ctx: &RuleCtx<'_>, _data: &DeRuleData, out: &mut Vec<Diagnostic>) {
    for range in ctx.sentences {
        let sent = &ctx.tokens[range.clone()];
        let mut i = 0;
        while i < sent.len() {
            if check_de_verb_pair(ctx, sent, i, out) {
                i += 2;
            } else {
                i += 1;
            }
        }
    }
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
    let is_strict_verb = is_finite_verb(verb, false)
        && (has_only_verb_readings(verb)
            || verb
                .tags
                .iter()
                .all(|t| t.starts_with("VER:") && !t.contains("INF")))
        && !verb.tags.iter().any(|t| {
            t.contains("INF")
                && subj_pns
                    .iter()
                    .any(|p| p.plural && matches!(p.person, 1 | 3))
        });
    let prev_is_modal_or_aux = sent.iter().any(|t| {
        t.tags
            .iter()
            .any(|x| x.starts_with("VER:MOD:") || x.starts_with("VER:AUX:"))
    });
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
    tags.iter().any(|t| {
        t.starts_with("SUB:")
            || t.starts_with("EIG:")
            || t.starts_with("ABK")
            || t == "UNKNOWN"
            || t.is_empty()
    })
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
        n.text.chars().next().is_some_and(char::is_uppercase)
            && (has_noun_or_name_tag(&n.tags) || n.tags.is_empty())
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

fn check_de_case_upper(
    ctx: &RuleCtx<'_>,
    sent: &[Token],
    i: usize,
    tok: &Token,
    word: &str,
    out: &mut Vec<Diagnostic>,
) {
    if DE_POLITE_PRONOUNS.contains(word) {
        return;
    }
    let lower = lowercase_first(word);
    let lower_tags = lexicon_tags(ctx.lexicon, tok, &lower);
    if lower_tags.is_empty() || !has_non_noun_tag(&lower_tags) {
        return;
    }
    let prev = (i > 0).then(|| &sent[i - 1]);
    let next = sent.get(i + 1);
    let prev_lower = prev.map(|p| fold_case(&p.text).collect::<String>());
    let after_indicator = prev_lower
        .as_deref()
        .is_some_and(|p| DE_NOUN_INDICATORS.contains(p));
    let next_is_noun = next.is_some_and(|n| {
        n.text.chars().next().is_some_and(char::is_uppercase) && has_tag_prefix(n, "SUB:")
    });
    let has_real_noun = tok
        .tags
        .iter()
        .any(|t| t.starts_with("SUB:") || t.starts_with("EIG:") || t.starts_with("ABK"));
    let is_zu_inf = prev_lower.as_deref() == Some("zu")
        && lower_tags.iter().any(|t| t.starts_with("VER:INF:"))
        && !has_real_noun;
    let is_cap_adj_before_noun = lower_tags.iter().any(|t| t.starts_with("ADJ:"))
        && next_is_noun
        && prev_lower.as_deref().is_some_and(|p| {
            matches!(
                p,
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
            )
        })
        && !has_real_noun;
    let is_cap_non_nominal = !has_noun_or_name_tag(&tok.tags)
        && !after_indicator
        && lower_tags.iter().all(|t| {
            t.starts_with("ADV:")
                || t.starts_with("PRP:")
                || t.starts_with("KON:")
                || t.starts_with("PRT:")
                || t.starts_with("PRO:")
                || t.starts_with("ART:")
                || t.starts_with("ADJ:PRD")
                || t.starts_with("PA2:")
        });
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
