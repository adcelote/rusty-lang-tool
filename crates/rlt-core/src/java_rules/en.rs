//! English LanguageTool 6.8 Java rules (`EN_A_VS_AN`).

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use regex::Regex;

use super::{RuleCtx, has_tag, has_ws_before, is_sent_start};
use crate::Diagnostic;
use crate::string_tools::{is_all_uppercase, is_mixed_case};

static CLEANUP_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[^αa-zA-Z0-9.;,:']").expect("valid"));
static DELIM_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"^[-"“'‘()\[\]]+$"#).expect("valid"));
static DASH_QUOTE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[-']").expect("valid"));
static AN_PREFIXES_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(unidentif|uni[mn])[a-z]+$").expect("valid"));
static AN_EXCEPTION_PREFIXES_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(eu|one|uni|u[rst][aeiou])[a-z]*$").expect("valid"));

/// Parsed `rules/en/det_a.txt` and `rules/en/det_an.txt` word lists for `EN_A_VS_AN`.
#[derive(Debug, Clone)]
pub(crate) struct AvsAnData {
    words_a: HashSet<String>,
    words_an: HashSet<String>,
}

fn parse_list(raw: &str) -> HashSet<String> {
    let mut set = HashSet::new();
    for line in raw.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(cs) = line.strip_prefix('*') {
            set.insert(cs.trim().to_owned());
        } else {
            set.insert(line.to_lowercase());
        }
    }
    set
}

impl AvsAnData {
    pub(crate) fn parse(det_a: &str, det_an: &str) -> Self {
        Self {
            words_a: parse_list(det_a),
            words_an: parse_list(det_an),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Det {
    A,
    An,
    AOrAn,
    Unknown,
}

fn is_vowel(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'A' | 'E' | 'I' | 'O' | 'U')
}

fn correct_determiner(token: &str, ws_before: bool, data: &AvsAnData) -> Det {
    let mut parts_iter = DASH_QUOTE_RE.split(token).filter(|p| !p.is_empty());
    let mut word = token.to_owned();
    if let Some(first) = parts_iter.next()
        && !first.eq_ignore_ascii_case("a")
    {
        first.clone_into(&mut word);
    }
    if ws_before || word != "-" {
        word = CLEANUP_RE.replace_all(&word, "").into_owned();
        if word.is_empty() {
            return Det::Unknown;
        }
    }
    let lower = word.to_lowercase();
    let mut det = Det::Unknown;
    if data.words_a.contains(&lower) || data.words_a.contains(&word) {
        det = Det::A;
    }
    if data.words_an.contains(&lower) || data.words_an.contains(&word) {
        det = if det == Det::A { Det::AOrAn } else { Det::An };
    }
    if det == Det::Unknown {
        if is_all_uppercase(&word) || is_mixed_case(&word) {
            return Det::Unknown;
        }
        let first = word.chars().next().unwrap_or(' ');
        if AN_PREFIXES_RE.is_match(&word)
            || (is_vowel(first) && !AN_EXCEPTION_PREFIXES_RE.is_match(token))
        {
            det = Det::An;
        } else {
            det = Det::A;
        }
    }
    det
}

/// LT 6.8 `AvsAnRule` (`EN_A_VS_AN`).
pub(crate) fn a_vs_an(ctx: &RuleCtx<'_>, data: &AvsAnData, out: &mut Vec<Diagnostic>) {
    for range in ctx.sentences {
        let sent = &ctx.tokens[range.clone()];
        let mut prev_pos: Option<usize> = None;
        for i in 1..sent.len() {
            let tok = &sent[i];
            if is_sent_start(tok) {
                continue;
            }
            if let Some(pi) = prev_pos
                && !sent[pi].immunized
                && !tok.immunized
            {
                let prev_text = sent[pi].text.as_str();
                // Sentence-initial `A` can be a list item only? LT checks `prev_pos == 1`
                // strictly lowercase/exact (`"a"`/`"an"` vs case-insensitive after start).
                let (is_a, is_an) = if pi == 1 {
                    (prev_text == "a", prev_text == "an")
                } else {
                    (
                        prev_text.eq_ignore_ascii_case("a"),
                        prev_text.eq_ignore_ascii_case("an"),
                    )
                };
                if is_a || is_an {
                    let det = correct_determiner(&tok.text, has_ws_before(sent, i), data);
                    let starts_upper = prev_text.chars().next().is_some_and(char::is_uppercase);
                    if is_a && det == Det::An {
                        let repl = if starts_upper { "An" } else { "an" };
                        ctx.push(
                            out,
                            sent[pi].span,
                            "EN_A_VS_AN",
                            "MISC",
                            format!("Use \"{repl}\" instead of \"{prev_text}\" if the following word starts with a vowel sound, e.g. \"an article\", \"an hour\"."),
                            vec![repl.to_owned()],
                        );
                    } else if is_an && det == Det::A {
                        let repl = if starts_upper { "A" } else { "a" };
                        ctx.push(
                            out,
                            sent[pi].span,
                            "EN_A_VS_AN",
                            "MISC",
                            format!("Use \"{repl}\" instead of \"{prev_text}\" if the following word doesn't start with a vowel sound, e.g. \"a sentence\", \"a university\"."),
                            vec![repl.to_owned()],
                        );
                    }
                }
            }
            let next_len = sent.get(i + 1).map_or(0, |t| t.text.len());
            if has_tag(tok, "DT") {
                prev_pos = Some(i);
            } else if next_len > 1 && DELIM_RE.is_match(&tok.text) {
                // Keep `prev_pos` pointing at the determiner across opening quotes/brackets.
            } else {
                prev_pos = None;
            }
        }
    }
}

/// LT 6.8 `EN_CONTRACTION_SPELLING`: flags unambiguous English contractions written without an
/// apostrophe (`dont` -> `don't`, `Dont` -> `Don't`, `shouldnt` -> `shouldn't`, `theyre` ->
/// `they're`). Excludes words that are also valid English nouns/verbs (`cant`, `wont`, `its`,
/// `were`, `well`, `hell`, `ill`, `shed`, `wed`).
pub(crate) fn contraction_spelling(ctx: &RuleCtx<'_>, out: &mut Vec<Diagnostic>) {
    for range in ctx.sentences {
        let sent = &ctx.tokens[range.clone()];
        for tok in sent {
            if is_sent_start(tok) || tok.immunized || is_all_uppercase(&tok.text) {
                continue;
            }
            let lower: String = crate::fold_case(&tok.text).collect();
            let repl = match lower.as_str() {
                "dont" => "don't",
                "doesnt" => "doesn't",
                "didnt" => "didn't",
                "isnt" => "isn't",
                "arent" => "aren't",
                "wasnt" => "wasn't",
                "werent" => "weren't",
                "havent" => "haven't",
                "hasnt" => "hasn't",
                "hadnt" => "hadn't",
                "couldnt" => "couldn't",
                "shouldnt" => "shouldn't",
                "wouldnt" => "wouldn't",
                "mustnt" => "mustn't",
                "neednt" => "needn't",
                "shant" => "shan't",
                "aint" => "ain't",
                "theyre" => "they're",
                "youre" => "you're",
                "youve" => "you've",
                "theyve" => "they've",
                "weve" => "we've",
                "mightnt" => "mightn't",
                "darent" => "daren't",
                "oughtnt" => "oughtn't",
                "yall" => "y'all",
                "oclock" => "o'clock",
                _ => continue,
            };
            let first_upper = tok.text.chars().next().is_some_and(char::is_uppercase);
            let suggestion = if first_upper {
                crate::string_tools::uppercase_first_char(repl)
            } else {
                repl.to_owned()
            };
            ctx.push(
                out,
                tok.span,
                "EN_CONTRACTION_SPELLING",
                "TYPOS",
                format!("Possible spelling mistake. Did you mean \"{suggestion}\"?"),
                vec![suggestion],
            );
        }
    }
}

#[derive(Debug, Clone)]
struct SpecificCaseEntry {
    lower: Vec<String>,
    canonical: String,
    canon_words: Vec<String>,
}

/// Compiled `resource/en/specific_case.txt` phrases indexed by lower-cased first word (longest
/// first) for LT 6.8 `EN_SPECIFIC_CASE`.
#[derive(Debug, Clone)]
pub(crate) struct SpecificCaseData {
    by_first: HashMap<String, Vec<SpecificCaseEntry>>,
}

impl SpecificCaseData {
    pub(crate) fn parse(raw: &str) -> Self {
        let mut by_first: HashMap<String, Vec<SpecificCaseEntry>> = HashMap::new();
        for line in raw.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let canon_words: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
            if canon_words.len() < 2 {
                continue;
            }
            let lower: Vec<String> = canon_words
                .iter()
                .map(|w| crate::fold_case(w).collect())
                .collect();
            let first = lower[0].clone();
            by_first.entry(first).or_default().push(SpecificCaseEntry {
                lower,
                canonical: canon_words.join(" "),
                canon_words,
            });
        }
        for entries in by_first.values_mut() {
            entries.sort_unstable_by_key(|a| std::cmp::Reverse(a.canon_words.len()));
        }
        Self { by_first }
    }
}

/// LT 6.8 `EN_SPECIFIC_CASE`: flags multi-word proper-noun phrases listed in `specific_case.txt`
/// when their capitalization differs from the canonical form (e.g. `discovery channel` ->
/// `Discovery Channel`, `Vietnam war` -> `Vietnam War`, `northern Europe` -> `Northern Europe`).
pub(crate) fn specific_case(ctx: &RuleCtx<'_>, data: &SpecificCaseData, out: &mut Vec<Diagnostic>) {
    for range in ctx.sentences {
        let sent = &ctx.tokens[range.clone()];
        let folded: Vec<String> = sent
            .iter()
            .map(|t| crate::fold_case(&t.text).collect())
            .collect();
        let mut i = 0;
        while i < sent.len() {
            if is_sent_start(&sent[i]) || sent[i].immunized {
                i += 1;
                continue;
            }
            let Some(entries) = data.by_first.get(&folded[i]) else {
                i += 1;
                continue;
            };
            let mut matched_len = 0;
            for entry in entries {
                let n = entry.lower.len();
                if i + n > sent.len() {
                    continue;
                }
                let mut ok = true;
                let mut exact = true;
                let mut all_upper = true;
                for k in 0..n {
                    let tok = &sent[i + k];
                    if tok.immunized || folded[i + k] != entry.lower[k] {
                        ok = false;
                        break;
                    }
                    if k > 0 {
                        let between = ctx
                            .text
                            .get(sent[i + k - 1].span.end..tok.span.start)
                            .unwrap_or("");
                        if between.is_empty() || !between.chars().all(char::is_whitespace) {
                            ok = false;
                            break;
                        }
                    }
                    if tok.text != entry.canon_words[k] {
                        exact = false;
                    }
                    if !is_all_uppercase(&tok.text) {
                        all_upper = false;
                    }
                }
                // Skip exact canonical matches and all-caps spans (e.g. headlines).
                if ok && !exact && !all_upper {
                    let span = crate::Span {
                        start: sent[i].span.start,
                        end: sent[i + n - 1].span.end,
                    };
                    ctx.push(
                        out,
                        span,
                        "EN_SPECIFIC_CASE",
                        "CASING",
                        format!(
                            "If the term is a proper noun, use initial capitals: “{}”.",
                            entry.canonical
                        ),
                        vec![entry.canonical.clone()],
                    );
                    matched_len = n;
                    break;
                }
            }
            i += matched_len.max(1);
        }
    }
}
