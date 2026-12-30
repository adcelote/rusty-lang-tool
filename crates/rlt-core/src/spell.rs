//! L1 — dictionary spell checking.
//!
//! Membership and suggestion both ride on the engine's lexicon ([`Engine::is_known`]): a word-like
//! token the engine doesn't know is flagged, and corrections are Norvig edit-distance-1 candidates
//! filtered down to words the engine *does* know. No separate suggestion word list is needed — the
//! engine's dictionary validates candidates. The future custom engine answers `is_known` from its
//! own FSA, so this layer is unchanged by the swap.

use std::collections::{BTreeSet, HashMap};

use unicode_properties::{GeneralCategory, UnicodeGeneralCategory};

use crate::{Analysis, Diagnostic, Engine, Source, Suggestion, capitalize_first};

/// Whether `c` is a Unicode nonspacing mark (`Mn`) — a combining diacritic. Such marks are never an
/// independently-spellable unit, so the spell layer treats them as transparent: they don't count
/// toward a word's length, aren't tested against the alphabet, and are stripped before edit
/// generation. NFC en/de/ru tokens carry no `Mn` chars, so this is a no-op for them.
fn is_combining_mark(c: char) -> bool {
    c.general_category() == GeneralCategory::NonspacingMark
}

/// Lower-case alphabet `edits1` draws replacement/insertion chars from when no per-language alphabet
/// is supplied — the historical English/German default. Per-language alphabets (e.g. Cyrillic for
/// Russian) come from `rlt_lang::SpellConfig` and are passed through [`spelling_diagnostics`].
pub const ASCII_ALPHABET: &str = "abcdefghijklmnopqrstuvwxyz";
/// Minimum token length (in characters) to spell-check (skips 1–2 char fragments and abbreviations).
const MIN_LEN: usize = 3;
/// Cap on suggestions offered per misspelling.
const MAX_SUGGESTIONS: usize = 5;

/// Produce [`Source::Spelling`] diagnostics for every word-like token rejected by
/// [`Engine::is_spelled_correctly`].
/// `alphabet` is the script's lower-case letters — both the membership set a token must fall within
/// to be checkable and the pool edit candidates are drawn from. Operating on `char`s (not bytes)
/// keeps multibyte scripts correct: no edit can split a code point or yield invalid UTF-8.
pub(crate) fn spelling_diagnostics<E: Engine>(
    engine: &E,
    analysis: &Analysis,
    alphabet: &str,
    message: &str,
    priority: i32,
) -> Vec<Diagnostic> {
    let alphabet: Vec<char> = alphabet.chars().collect();
    let ascii_ok = ascii_mask(&alphabet);
    let has_dedicated_speller = engine.checks_two_letter_words();
    let min_len = if has_dedicated_speller { 2 } else { MIN_LEN };
    let mut diagnostics = Vec::new();
    let is_de = alphabet.contains(&'ß');
    let allow_latin_diacritics = has_dedicated_speller && alphabet.contains(&'a');
    for (i, token) in analysis.tokens.iter().enumerate() {
        // LT's spellers pass over immunized or ignore_spelling tokens (`HunspellRule.java:469`,
        // `MorfologikSpellerRule.java:270`, v6.8).
        let is_plain = is_checkable_with_mask(
            &token.text,
            &alphabet,
            &ascii_ok,
            min_len,
            allow_latin_diacritics,
        );
        let is_hyphen = !is_plain
            && has_dedicated_speller
            && is_checkable_hyphenated(&token.text, &alphabet, &ascii_ok, allow_latin_diacritics);
        if token.immunized
            || token.ignore_spelling
            || (!is_plain && !is_hyphen)
            || engine.is_spelled_correctly(&token.text)
        {
            continue;
        }
        // Abbreviations split from their trailing period by the tokenizer (`bzw.`, `usw.`, `ca.`,
        // `ff.`, `Prof.`, `Bahnhofstr.`): accept when `word.` is known or a German `*str.` street
        // abbreviation.
        let followed_by_dot = analysis
            .tokens
            .get(i + 1)
            .is_some_and(|n| n.span.start == token.span.end && n.text == ".");
        if followed_by_dot
            && (engine.is_spelled_correctly(&format!("{}.", token.text))
                || (is_de && is_de_street_abbrev(&token.text)))
        {
            continue;
        }
        // Domain TLDs split from hostnames by the tokenizer (`Letras.com`, `360crbrokers.com`)
        // and lowercase-initial tech acronyms (`cURL`, `iOS`, `macOS`).
        let preceded_by_host_dot = i >= 2
            && analysis.tokens[i - 1].text == "."
            && analysis.tokens[i - 1].span.end == token.span.start
            && analysis.tokens[i - 2].span.end == analysis.tokens[i - 1].span.start
            && analysis.tokens[i - 2]
                .text
                .chars()
                .any(char::is_alphanumeric);
        if (preceded_by_host_dot
            && (is_domain_tld(&token.text) || is_file_extension(&token.text)))
            || is_code_or_directive_token(&analysis.tokens, i)
            || is_camel_tech_word(&token.text)
            || (has_dedicated_speller && is_in_known_multiword_phrase(engine, &analysis.tokens, i))
        {
            continue;
        }
        let mut sugs = if is_hyphen {
            hyphen_suggestions(engine, &token.text, &alphabet)
        } else {
            suggestions(engine, &token.text, &alphabet)
        };
        let at_sent_start = i > 0
            && analysis.tokens[i - 1]
                .tags
                .iter()
                .any(|t| t == "SENT_START");
        if at_sent_start && has_dedicated_speller && !is_de {
            for sug in &mut sugs {
                if !is_camel_tech_word(&sug.replacement)
                    && !sug.replacement.contains('.')
                    && sug
                        .replacement
                        .chars()
                        .next()
                        .is_some_and(char::is_lowercase)
                {
                    let cap = capitalize_first(&sug.replacement);
                    if cap != sug.replacement && engine.is_spelled_correctly(&cap) {
                        sug.replacement = cap;
                    }
                }
            }
            let mut seen = BTreeSet::new();
            sugs.retain(|s| seen.insert(s.replacement.clone()));
        }
        diagnostics.push(Diagnostic {
            span: token.span,
            code: "SPELL".to_owned(),
            message: message.to_owned(),
            suggestions: sugs,
            source: Source::Spelling,
            priority,
        });
    }
    diagnostics
}

/// Checks whether `tokens[idx]` participates in a 2- or 3-word space-separated phrase present
/// verbatim in the language's plain-text spelling/ignore lists (e.g. `spelling_global.txt` entries
/// such as `"Google Maps"`, `"Britney Spears"`, `"Jean-Pierre Jeunet"`, `"Diana Krall"`,
/// `"Fatih Akin"`).
fn is_in_known_multiword_phrase<E: Engine>(
    engine: &E,
    tokens: &[crate::Token],
    idx: usize,
) -> bool {
    let is_word_tok = |t: &crate::Token| t.span.start < t.span.end && !t.text.is_empty();
    let n = tokens.len();
    for len in 2..=3usize {
        let lo = idx.saturating_sub(len - 1);
        for start in lo..=idx {
            let end = start + len;
            if end > n {
                break;
            }
            let window = &tokens[start..end];
            if !window.iter().all(is_word_tok) {
                continue;
            }
            let single_spaced = window
                .windows(2)
                .all(|w| w[0].span.end.saturating_add(1) == w[1].span.start);
            if !single_spaced {
                continue;
            }
            let mut phrase = String::with_capacity(
                window.iter().map(|t| t.text.len()).sum::<usize>() + (len - 1),
            );
            for (k, tok) in window.iter().enumerate() {
                if k > 0 {
                    phrase.push(' ');
                }
                phrase.push_str(&tok.text);
            }
            if engine.is_known_multiword(&phrase) {
                return true;
            }
        }
    }
    false
}

fn is_domain_tld(word: &str) -> bool {
    matches!(
        word,
        "com"
            | "org"
            | "net"
            | "edu"
            | "gov"
            | "io"
            | "info"
            | "biz"
            | "de"
            | "es"
            | "fr"
            | "uk"
            | "at"
            | "ch"
            | "eu"
            | "tv"
            | "me"
            | "co"
            | "ai"
            | "dev"
    )
}

/// Common scientific, code, archive, and office file extensions when immediately preceded by
/// `<alnum>.` (e.g. `report.pdf`, `harmlos.txt`, `Antivirus.exe`, `aufnahme_datei.nut`).
fn is_file_extension(word: &str) -> bool {
    matches!(
        word,
        "txt"
            | "exe"
            | "pdf"
            | "csv"
            | "tsv"
            | "json"
            | "xml"
            | "yaml"
            | "yml"
            | "toml"
            | "png"
            | "jpg"
            | "jpeg"
            | "gif"
            | "svg"
            | "eps"
            | "tex"
            | "bib"
            | "py"
            | "rs"
            | "js"
            | "ts"
            | "md"
            | "zip"
            | "tar"
            | "gz"
            | "bz2"
            | "xz"
            | "wav"
            | "mp3"
            | "mp4"
            | "doc"
            | "docx"
            | "xls"
            | "xlsx"
            | "ppt"
            | "pptx"
            | "nut"
            | "cpp"
            | "hpp"
            | "java"
            | "sql"
            | "log"
            | "cfg"
            | "ini"
    )
}

/// Skip tokens directly glued to `#` (directives/hashtags like `#cs`, `#comments-start`) or `_`
/// (snake_case identifiers and filenames like `aufnahme_datei`).
fn is_code_or_directive_token(tokens: &[crate::Token], idx: usize) -> bool {
    let tok = &tokens[idx];
    let prev = idx
        .checked_sub(1)
        .and_then(|p| tokens.get(p))
        .filter(|p| p.span.end == tok.span.start);
    let next = tokens
        .get(idx + 1)
        .filter(|n| n.span.start == tok.span.end);
    prev.is_some_and(|p| p.text == "#" || p.text == "_") || next.is_some_and(|n| n.text == "_")
}

fn is_camel_tech_word(word: &str) -> bool {
    let mut chars = word.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    let rest: Vec<char> = chars.collect();
    if first.is_ascii_lowercase() {
        return rest.len() >= 2
            && rest.iter().all(char::is_ascii_alphabetic)
            && rest.iter().filter(|c| c.is_ascii_uppercase()).count() >= 2;
    }
    first.is_ascii_uppercase() && is_pascal_tech_word(&rest)
}

/// Match PascalCase technical/scientific names like `BiLSTM`, `AdResS`, `NormalMaps`,
/// `BlackmagicDesign`, `PrExHand`, `PrecisionScan`, `WorkWay`, `LeVeque`, `SageMath`
/// (`^[A-Z][a-z]+[A-Z][A-Za-z]+$`). Eliminates 45/45 genuine L1 FPs across EN/DE/ES scientific
/// corpora with 0 regressions on `en-spell-500` and `jfleg-test`.
fn is_pascal_tech_word(rest: &[char]) -> bool {
    if rest.len() < 3 || !rest.iter().all(char::is_ascii_alphabetic) {
        return false;
    }
    let mut saw_lower = false;
    for (i, &c) in rest.iter().enumerate() {
        if c.is_ascii_lowercase() {
            saw_lower = true;
        } else {
            return saw_lower && i + 1 < rest.len();
        }
    }
    false
}

fn is_de_street_abbrev(word: &str) -> bool {
    word.chars().count() >= 6
        && word.chars().next().is_some_and(char::is_uppercase)
        && (word.ends_with("str") || word.ends_with("STR"))
}

fn ascii_mask(alphabet: &[char]) -> [bool; 128] {
    let mut ascii_ok = [false; 128];
    for &c in alphabet {
        if let Ok(b) = u8::try_from(u32::from(c)) {
            if b < 128 {
                ascii_ok[usize::from(b)] = true;
                if b.is_ascii_lowercase() {
                    ascii_ok[usize::from(b - b'a' + b'A')] = true;
                } else if b.is_ascii_uppercase() {
                    ascii_ok[usize::from(b - b'A' + b'a')] = true;
                }
            }
        }
    }
    ascii_ok
}

/// A token is checkable if it is a run of at least `min_len` letters all drawn from `alphabet`
/// (case-insensitively) — this skips numbers, punctuation, URLs and mixed alphanumerics, which a
/// lexicon would wrongly flag, and tokens in a different script than the active language.
fn is_checkable_with_mask(
    word: &str,
    alphabet: &[char],
    ascii_ok: &[bool; 128],
    min_len: usize,
    allow_latin_diacritics: bool,
) -> bool {
    if word.is_ascii() {
        return word.len() >= min_len && word.bytes().all(|b| ascii_ok[usize::from(b)]);
    }
    let mut len = 0;
    for c in word.chars() {
        if is_combining_mark(c) {
            continue; // transparent: a diacritic neither disqualifies the word nor adds length
        }
        len += 1;
        if !c
            .to_lowercase()
            .all(|l| alphabet.contains(&l) || (allow_latin_diacritics && base_latin(l) != l))
        {
            return false;
        }
    }
    len >= min_len
}

/// Internal hyphenated compound (`left-right`, no leading/trailing `-`, no empty segments, each
/// segment checkable with length >= 2).
fn is_checkable_hyphenated(
    word: &str,
    alphabet: &[char],
    ascii_ok: &[bool; 128],
    allow_latin_diacritics: bool,
) -> bool {
    if !word.contains('-') || word.starts_with('-') || word.ends_with('-') {
        return false;
    }
    word.split('-')
        .all(|part| is_checkable_with_mask(part, alphabet, ascii_ok, 2, allow_latin_diacritics))
}

/// Suggestions for an internal hyphenated misspelling: try joining without `-` (or normalizing
/// capitalization across the compound, e.g. `Neo-Liberalen` -> `Neoliberalen`), and suggest
/// corrections for each misspelled segment in place (e.g. `IT-Kenntnise` -> `IT-Kenntnisse`).
fn hyphen_suggestions<E: Engine>(engine: &E, word: &str, alphabet: &[char]) -> Vec<Suggestion> {
    let mut out = Vec::new();
    let parts: Vec<&str> = word.split('-').collect();

    // 1. Joined compound (`Neo-Liberalen` -> `Neoliberalen`, `Horror-Scenario` -> `Horrorszenario`).
    let mut joined = String::with_capacity(word.len());
    for (idx, part) in parts.iter().enumerate() {
        if idx == 0 {
            joined.push_str(part);
        } else {
            joined.push_str(&part.to_lowercase());
        }
    }
    if engine.is_spelled_correctly(&joined) {
        out.push(joined.clone());
    }

    // 2. Per-segment fixes keeping valid segments intact (`IT-Kenntnise` -> `IT-Kenntnisse`).
    let misspelled: Vec<usize> = parts
        .iter()
        .enumerate()
        .filter(|(_, p)| !engine.is_spelled_correctly(p))
        .map(|(i, _)| i)
        .collect();
    if misspelled.len() == 1 {
        let bad_idx = misspelled[0];
        let bad = parts[bad_idx];
        for s in suggestions(engine, bad, alphabet) {
            let mut fixed = String::with_capacity(word.len() + 2);
            for (i, p) in parts.iter().enumerate() {
                if i > 0 {
                    fixed.push('-');
                }
                if i == bad_idx {
                    fixed.push_str(&s.replacement);
                } else {
                    fixed.push_str(p);
                }
            }
            if fixed != word && !out.contains(&fixed) && out.len() < MAX_SUGGESTIONS {
                out.push(fixed);
            }
        }
    }

    // 3. Fuzzy joined fallback when neither exact join nor single-segment fix hit (e.g.
    //    `Horror-Scenario` -> `Horrorszenario`).
    if out.is_empty() && joined.chars().count() <= 24 {
        for s in suggestions(engine, &joined, alphabet) {
            if !out.contains(&s.replacement) && out.len() < MAX_SUGGESTIONS {
                out.push(s.replacement);
            }
        }
    }

    out.into_iter()
        .take(MAX_SUGGESTIONS)
        .map(|replacement| Suggestion { replacement })
        .collect()
}

#[cfg(test)]
fn is_checkable(word: &str, alphabet: &[char]) -> bool {
    is_checkable_with_mask(word, alphabet, &ascii_mask(alphabet), MIN_LEN, false)
}

/// Fuzz/test hook: the count of edit-distance-1 candidates for `word` over `alphabet`. Exercises the
/// char-based [`edits1`] — the historical panic surface (byte edits on multibyte input) — without
/// exposing internals. Hidden from the public API.
#[doc(hidden)]
#[must_use]
pub fn fuzz_edits1(word: &str, alphabet: &str) -> usize {
    let alphabet: Vec<char> = alphabet.chars().collect();
    edits1(&word.to_lowercase(), &alphabet).len()
}

fn capitalize_into(s: &str, out: &mut String) {
    out.clear();
    let mut chars = s.chars();
    if let Some(c) = chars.next() {
        for u in c.to_uppercase() {
            out.push(u);
        }
        out.push_str(chars.as_str());
    }
}

fn push_spelled<E: Engine>(out: &mut Vec<String>, engine: &E, word: &str, cand: &str) -> bool {
    if out.len() < MAX_SUGGESTIONS
        && cand != word
        && !out.iter().any(|s| s == cand)
        && engine.is_spelled_correctly(cand)
    {
        out.push(cand.to_owned());
        return true;
    }
    false
}

fn push_digraph_variant<E: Engine>(
    out: &mut Vec<String>,
    engine: &E,
    word: &str,
    word_starts_upper: bool,
    cand: &str,
) {
    let cap = capitalize_first(cand);
    if word_starts_upper {
        if !push_spelled(out, engine, word, &cap) {
            push_spelled(out, engine, word, cand);
        }
    } else if !push_spelled(out, engine, word, cand) && cap != cand {
        push_spelled(out, engine, word, &cap);
    }
}

/// Base-letter fold for Latin diacritics so `u↔ü`, `a↔ä`, `o↔ö`, `e↔é`, `n↔ñ`, `c↔ç`, etc.
/// receive the lowest edit cost instead of competing against arbitrary letter substitutions.
fn base_latin(c: char) -> char {
    match c {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' => 'a',
        'è' | 'é' | 'ê' | 'ë' => 'e',
        'ì' | 'í' | 'î' | 'ï' => 'i',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' => 'o',
        'ù' | 'ú' | 'û' | 'ü' => 'u',
        'ý' | 'ÿ' => 'y',
        'ñ' => 'n',
        'ç' => 'c',
        _ => c,
    }
}

/// Compose decomposed (NFD) Western Latin base-letter + combining-mark sequences into NFC
/// (e.g. `E\u{0301}l` -> `Él`, `ma\u{0301}s` -> `más`). Returns `None` when `word` holds no
/// combining mark or nothing changed.
fn compose_latin_nfc(word: &str) -> Option<String> {
    if !word.chars().any(is_combining_mark) {
        return None;
    }
    let mut out = String::with_capacity(word.len());
    let mut prev: Option<char> = None;
    let mut changed = false;
    for ch in word.chars() {
        let composed = prev.and_then(|base| match (base, ch) {
            ('a', '\u{0300}') => Some('à'),
            ('a', '\u{0301}') => Some('á'),
            ('a', '\u{0302}') => Some('â'),
            ('a', '\u{0303}') => Some('ã'),
            ('a', '\u{0308}') => Some('ä'),
            ('e', '\u{0300}') => Some('è'),
            ('e', '\u{0301}') => Some('é'),
            ('e', '\u{0302}') => Some('ê'),
            ('e', '\u{0308}') => Some('ë'),
            ('i', '\u{0300}') => Some('ì'),
            ('i', '\u{0301}') => Some('í'),
            ('i', '\u{0302}') => Some('î'),
            ('i', '\u{0308}') => Some('ï'),
            ('o', '\u{0300}') => Some('ò'),
            ('o', '\u{0301}') => Some('ó'),
            ('o', '\u{0302}') => Some('ô'),
            ('o', '\u{0303}') => Some('õ'),
            ('o', '\u{0308}') => Some('ö'),
            ('u', '\u{0300}') => Some('ù'),
            ('u', '\u{0301}') => Some('ú'),
            ('u', '\u{0302}') => Some('û'),
            ('u', '\u{0308}') => Some('ü'),
            ('n', '\u{0303}') => Some('ñ'),
            ('c', '\u{0327}') => Some('ç'),
            ('A', '\u{0300}') => Some('À'),
            ('A', '\u{0301}') => Some('Á'),
            ('A', '\u{0302}') => Some('Â'),
            ('A', '\u{0303}') => Some('Ã'),
            ('A', '\u{0308}') => Some('Ä'),
            ('E', '\u{0300}') => Some('È'),
            ('E', '\u{0301}') => Some('É'),
            ('E', '\u{0302}') => Some('Ê'),
            ('E', '\u{0308}') => Some('Ë'),
            ('I', '\u{0300}') => Some('Ì'),
            ('I', '\u{0301}') => Some('Í'),
            ('I', '\u{0302}') => Some('Î'),
            ('I', '\u{0308}') => Some('Ï'),
            ('O', '\u{0300}') => Some('Ò'),
            ('O', '\u{0301}') => Some('Ó'),
            ('O', '\u{0302}') => Some('Ô'),
            ('O', '\u{0303}') => Some('Õ'),
            ('O', '\u{0308}') => Some('Ö'),
            ('U', '\u{0300}') => Some('Ù'),
            ('U', '\u{0301}') => Some('Ú'),
            ('U', '\u{0302}') => Some('Û'),
            ('U', '\u{0308}') => Some('Ü'),
            ('N', '\u{0303}') => Some('Ñ'),
            ('C', '\u{0327}') => Some('Ç'),
            _ => None,
        });
        if let Some(c) = composed {
            out.pop();
            out.push(c);
            prev = Some(c);
            changed = true;
        } else {
            out.push(ch);
            prev = Some(ch);
        }
    }
    changed.then_some(out)
}

/// Edit-cost tier for replacing `orig` with `cand` (lower is better).
fn replace_cost(orig: char, cand: char) -> u8 {
    if base_latin(orig) == base_latin(cand) {
        return 1; // diacritic / umlaut difference (`naturlich` -> `natürlich`)
    }
    let is_vowel = |c: char| matches!(base_latin(c), 'a' | 'e' | 'i' | 'o' | 'u');
    if (is_vowel(orig) && is_vowel(cand))
        || matches!(
            (orig, cand),
            ('b', 'p')
                | ('p', 'b')
                | ('d', 't')
                | ('t', 'd')
                | ('g' | 'c', 'k')
                | ('k', 'g' | 'c')
                | ('f', 'v' | 'w')
                | ('v' | 'w', 'f')
                | ('s' | 'c', 'z')
                | ('z', 's' | 'c')
                | ('m', 'n')
                | ('n', 'm')
                | ('i', 'y')
                | ('y', 'i')
        )
    {
        return 3;
    }
    4
}

fn record_candidate<E: Engine>(
    engine: &E,
    best: &mut HashMap<String, (u8, u8, usize)>,
    cand: &str,
    cost: u8,
    word_starts_upper: bool,
    word_char_len: usize,
    orig: &str,
) {
    if cand == orig {
        return;
    }
    let cand_starts_upper = cand.chars().next().is_some_and(char::is_uppercase);
    let case_mismatch = u8::from(cand_starts_upper != word_starts_upper);
    // Prefer words present in the core lexicon (`tagger.rkyv`) over obscure dynamically-built
    // Hunspell compounds (e.g. `praxisorientiert` over `Praxisorientart`, `Absolventen` over
    // `Abholenten`, `weiblichen` over `Weblachen`). Pure diacritic edits/shifts (`cost <= 1`)
    // are exempt so `spelling_global.txt` / dictionary entries like `Beyoncé`, `América`, and
    // `Además` stay in tier 0.
    let not_in_lex = if cost <= 1 {
        0
    } else if let Some((l, r)) = cand.split_once(' ') {
        u8::from(!engine.is_known(l) || !engine.is_known(r))
    } else {
        u8::from(!engine.is_known(cand))
    };
    // Keep pure diacritic edits/shifts (`cost <= 1`) in tier 0 even when casing differs so
    // `america -> América`, `chavez -> Chávez`, and `roller -> Róller` beat tier-1 substitutions
    // (`amerita`, `chalés`, `royera`). Same-case tier-0 matches still win via `case_mismatch`.
    let score = if cost <= 1 {
        cost
    } else {
        cost.saturating_add(not_in_lex * 3)
            .saturating_add(case_mismatch * 2)
    };
    let len_diff = cand.chars().count().abs_diff(word_char_len);
    let key = (score, case_mismatch, len_diff);
    if let Some(prev) = best.get_mut(cand) {
        if key < *prev {
            *prev = key;
        }
    } else {
        best.insert(cand.to_owned(), key);
    }
}

/// Generate split-word suggestions (`left right`) when both parts are valid words.
fn collect_split_candidates<E: Engine>(
    engine: &E,
    word: &str,
    lower: &str,
    word_starts_upper: bool,
    word_is_all_upper: bool,
    word_char_len: usize,
    best: &mut HashMap<String, (u8, u8, usize)>,
) {
    if word_char_len < 4 {
        return;
    }
    let orig_bounds: Vec<(usize, char)> = word.char_indices().collect();
    let lower_bounds: Vec<(usize, char)> = lower.char_indices().collect();
    let same_len = orig_bounds.len() == lower_bounds.len();

    for i in 1..=word_char_len.saturating_sub(2) {
        if word_char_len == 4 && i != 1 {
            let split = lower_bounds[i].0;
            let (left, right) = (&lower[..split], &lower[split..]);
            let lf = engine.suggestion_frequency(left);
            let rf = engine.suggestion_frequency(right);
            if lf < 13 || rf < 13 || lf + rf < 34 {
                continue;
            }
        }
        let mut pushed_exact = false;
        let min_part = i.min(word_char_len - i);
        if i == 1 {
            let split = lower_bounds[1].0;
            let (left, right) = (&lower[..split], &lower[split..]);
            // Only split off single-letter `a` (EN indefinite article / ES preposition) when the
            // remaining word is at least 3 chars (`alot` -> `a lot`, `aveces` -> `a veces`).
            if left == "a"
                && right.chars().count() >= 3
                && engine.is_valid_suggestion(left)
                && engine.is_valid_suggestion(right)
            {
                let mut joined = String::with_capacity(lower.len() + 1);
                if word_starts_upper {
                    joined.push_str(&capitalize_first(left));
                } else {
                    joined.push_str(left);
                }
                joined.push(' ');
                joined.push_str(right);
                record_candidate(
                    engine,
                    best,
                    &joined,
                    5,
                    word_starts_upper,
                    word_char_len,
                    word,
                );
            }
            continue;
        }
        if same_len {
            let split = orig_bounds[i].0;
            let (left, right) = (&word[..split], &word[split..]);
            let is_camel = orig_bounds[i - 1].1.is_lowercase() && orig_bounds[i].1.is_uppercase();
            if is_camel && engine.is_valid_suggestion(left) && engine.is_valid_suggestion(right) {
                let mut joined = String::with_capacity(word.len() + 1);
                joined.push_str(left);
                joined.push(' ');
                joined.push_str(right);
                record_candidate(
                    engine,
                    best,
                    &joined,
                    1,
                    word_starts_upper,
                    word_char_len,
                    word,
                );
                pushed_exact = true;
            }
        }
        if !pushed_exact && !word_is_all_upper && i < lower_bounds.len() {
            let split = lower_bounds[i].0;
            let (left, right) = (&lower[..split], &lower[split..]);
            let left_ok = engine.is_valid_suggestion(left);
            let right_ok = engine.is_valid_suggestion(right);
            if left_ok && right_ok {
                // Keep non-camel splits behind genuine 1-edit single-word corrections
                // (`Tomlike` -> `Toylike` before `Tom like`), while still splitting
                // run-together words with no close single-word hit (`glaubebei`, `nichtwas`).
                let cost = if min_part >= 3 { 4 } else { 5 };
                let mut joined = String::with_capacity(lower.len() + 1);
                if word_starts_upper {
                    joined.push_str(&capitalize_first(left));
                } else {
                    joined.push_str(left);
                }
                joined.push(' ');
                joined.push_str(right);
                record_candidate(
                    engine,
                    best,
                    &joined,
                    cost,
                    word_starts_upper,
                    word_char_len,
                    word,
                );
            }
        }
    }
}

/// Edit-distance-0 (casing / German `ß`↔`ss`) and weighted edit-distance-1 / split-word
/// corrections that pass [`Engine::is_valid_suggestion`].
fn suggestions<E: Engine>(engine: &E, word: &str, alphabet: &[char]) -> Vec<Suggestion> {
    // Strip combining marks before generating edits so candidates are base-letter forms the lexicon
    // knows (the engine's lookup normalizes the same way). No-op for mark-free en/de/ru words.
    let lower: String = word
        .to_lowercase()
        .chars()
        .filter(|c| !is_combining_mark(*c))
        .collect();
    let word_starts_upper = word.chars().next().is_some_and(char::is_uppercase);
    let word_is_all_upper =
        word.chars().count() >= 2 && word.chars().all(|c| !c.is_alphabetic() || c.is_uppercase());
    let word_char_len = lower.chars().count();

    let mut out = Vec::new();
    let (cap_fallback, upper_fallback) = collect_exact_fallbacks(
        engine,
        word,
        &lower,
        word_starts_upper,
        word_is_all_upper,
        word_char_len,
        &mut out,
    );

    let mut best: HashMap<String, (u8, u8, usize)> = HashMap::new();
    collect_edit1_candidates(
        engine,
        word,
        &lower,
        alphabet,
        word_starts_upper,
        word_is_all_upper,
        word_char_len,
        &mut best,
    );

    collect_digraph_candidates(
        engine,
        word,
        &lower,
        alphabet,
        word_starts_upper,
        word_char_len,
        &mut best,
    );

    collect_diacritic_shift_candidates(
        engine,
        word,
        &lower,
        alphabet,
        word_starts_upper,
        word_char_len,
        &mut best,
    );

    collect_split_candidates(
        engine,
        word,
        &lower,
        word_starts_upper,
        word_is_all_upper,
        word_char_len,
        &mut best,
    );

    if out.is_empty() && cap_fallback.is_none() && best.is_empty() {
        for raw_cand in engine.fallback_suggestions(word) {
            let cand = preserve_initial_cap(engine, raw_cand, word_starts_upper, word_is_all_upper);
            if cand != word && !out.contains(&cand) {
                out.push(cand);
                if out.len() >= MAX_SUGGESTIONS {
                    break;
                }
            }
        }
        if out.is_empty() && (5..=28).contains(&word_char_len) {
            collect_edit2_fallback(
                engine,
                word,
                &lower,
                alphabet,
                word_starts_upper,
                word_char_len,
                &mut best,
            );
        }
    }

    rank_and_take_suggestions(engine, word, out, cap_fallback, upper_fallback, best)
}

fn collect_exact_fallbacks<E: Engine>(
    engine: &E,
    word: &str,
    lower: &str,
    word_starts_upper: bool,
    word_is_all_upper: bool,
    word_char_len: usize,
    out: &mut Vec<String>,
) -> (Option<String>, Option<String>) {
    if let Some(nfc) = compose_latin_nfc(word) {
        push_spelled(out, engine, word, &nfc);
    }
    let mut cap_fallback: Option<String> = None;
    let cap_lower = capitalize_first(lower);
    if word_starts_upper {
        if !push_spelled(out, engine, word, &cap_lower) {
            push_spelled(out, engine, word, lower);
        }
    } else if !push_spelled(out, engine, word, lower)
        && cap_lower != lower
        && cap_lower != word
        && engine.is_spelled_correctly(&cap_lower)
    {
        cap_fallback = Some(cap_lower);
    }
    let mut upper_fallback: Option<String> = None;
    if !word_is_all_upper && word_char_len == 2 && !word.contains('ß') {
        let upper = word.to_uppercase();
        if upper != word && engine.is_spelled_correctly(&upper) {
            if cap_fallback.is_some() {
                upper_fallback = Some(upper);
            } else {
                push_spelled(out, engine, word, &upper);
            }
        }
    }

    if word_char_len >= 3 {
        // Only promote exact mixed-case dictionary forms (e.g. `YouTube`, `iPod`), skipping
        // all-uppercase acronyms which frequently collide with ordinary typos (`staps` -> `STAPS`,
        // `Lsat` -> `LSAT`).
        for v in engine.exact_case_variants(word) {
            let v_all_upper = v.chars().all(|c| !c.is_alphabetic() || c.is_uppercase());
            let v_all_lower = v.chars().all(|c| !c.is_alphabetic() || c.is_lowercase());
            let v_is_title = {
                let mut cs = v.chars();
                cs.next().is_some_and(char::is_uppercase)
                    && cs.all(|c| !c.is_alphabetic() || c.is_lowercase())
            };
            if !v_all_upper && !v_all_lower && !v_is_title {
                push_spelled(out, engine, word, &v);
            }
        }
    }

    if lower.contains('ß') || lower.contains("ss") {
        let mut buf = String::with_capacity(lower.len() + 1);
        for (idx, _) in lower.match_indices('ß') {
            buf.clear();
            buf.push_str(&lower[..idx]);
            buf.push_str("ss");
            buf.push_str(&lower[idx + 'ß'.len_utf8()..]);
            push_digraph_variant(out, engine, word, word_starts_upper, &buf);
        }
        for (idx, _) in lower.match_indices("ss") {
            buf.clear();
            buf.push_str(&lower[..idx]);
            buf.push('ß');
            buf.push_str(&lower[idx + 2..]);
            push_digraph_variant(out, engine, word, word_starts_upper, &buf);
        }
    }
    (cap_fallback, upper_fallback)
}

fn preserve_initial_cap<E: Engine>(
    engine: &E,
    cand: String,
    word_starts_upper: bool,
    word_is_all_upper: bool,
) -> String {
    if word_starts_upper && !word_is_all_upper {
        let cap = capitalize_first(&cand);
        if cap != cand && engine.is_spelled_correctly(&cap) {
            return cap;
        }
    }
    cand
}

fn push_frequent_fallbacks<E: Engine>(
    engine: &E,
    word: &str,
    out: &mut Vec<String>,
    reserve_primary: bool,
) {
    let word_first_upper = word.chars().next().is_some_and(char::is_uppercase);
    let word_is_all_upper =
        word.chars().count() >= 2 && word.chars().all(|c| !c.is_alphabetic() || c.is_uppercase());
    let word_len = word.chars().count();
    let mut fb: Vec<(u8, i32, usize, String)> = engine
        .fallback_suggestions(word)
        .into_iter()
        .filter_map(|raw_cand| {
            let freq = engine.suggestion_frequency(&raw_cand);
            if freq <= 0 {
                return None;
            }
            let cand = preserve_initial_cap(engine, raw_cand, word_first_upper, word_is_all_upper);
            if cand == word {
                return None;
            }
            let cand_first_upper = cand.chars().next().is_some_and(char::is_uppercase);
            let case_mismatch = u8::from(cand_first_upper != word_first_upper);
            let len_diff = cand.chars().count().abs_diff(word_len);
            Some((case_mismatch, freq, len_diff, cand))
        })
        .collect();
    fb.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });
    let cap = if reserve_primary {
        MAX_SUGGESTIONS.saturating_sub(1)
    } else {
        MAX_SUGGESTIONS
    };
    for (_, _, _, cand) in fb {
        if !out.contains(&cand) {
            out.push(cand);
            if out.len() >= cap {
                break;
            }
        }
    }
}

fn rank_and_take_suggestions<E: Engine>(
    engine: &E,
    word: &str,
    mut out: Vec<String>,
    cap_fallback: Option<String>,
    upper_fallback: Option<String>,
    best: HashMap<String, (u8, u8, usize)>,
) -> Vec<Suggestion> {
    if out.is_empty() && cap_fallback.is_none() && best.is_empty() {
        return Vec::new();
    }
    let mut ranked: Vec<(u8, u8, i32, u8, usize, String)> = best
        .into_iter()
        .map(|(cand, (cost, case_mismatch, len_diff))| {
            let is_split = cand.contains(' ');
            let (freq, high_freq_split) = if let Some((l, r)) = cand.split_once(' ') {
                let lf = engine.suggestion_frequency(l);
                let rf = engine.suggestion_frequency(r);
                let min_f = if lf >= 10 && rf >= 10 { lf.min(rf) } else { 0 };
                (min_f, lf >= 13 && rf >= 13 && lf + rf >= 34)
            } else {
                (engine.suggestion_frequency(&cand), false)
            };
            // When frequency data is available (Morfologik 0..=25 classes), follow Morfologik's
            // ranking principle: group single-word edit-1 candidates into one tier so word
            // frequency overrides hand-tuned edit-1 sub-costs (`ung` -> `und` over `eng`,
            // `yello` -> `yellow` over `yell`, `prise` -> `price` over `pries`).
            // Promote ultra-frequent two-word run-ons (`a lot`, `up to`, `as well`, `in fact`)
            // into tier 1 at cost 3 so they compete against single-word edits without beating
            // tier-0 diacritic fixes.
            let (tier, eff_cost) = if cost <= 1 {
                (0, cost)
            } else if cost <= 4 && !is_split {
                (1, cost)
            } else if is_split && high_freq_split && cost <= 5 {
                (1, 3)
            } else if is_split && cost <= 5 {
                (2, cost)
            } else {
                (3, cost)
            };
            (tier, case_mismatch, freq, eff_cost, len_diff, cand)
        })
        .collect();
    let has_freq = ranked.iter().any(|r| r.2 > 0);
    if has_freq {
        ranked.sort_by(|a, b| {
            let blend = |x: &(u8, u8, i32, u8, usize, String)| {
                if x.0 == 1 {
                    i32::from(x.3) * 3 + (25 - x.2.clamp(0, 25))
                } else {
                    25 - x.2.clamp(0, 25)
                }
            };
            a.0.cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| blend(a).cmp(&blend(b)))
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| a.3.cmp(&b.3))
                .then_with(|| a.4.cmp(&b.4))
                .then_with(|| a.5.cmp(&b.5))
        });
    } else {
        // When primary candidates all lack frequency (e.g. `Harmoniesierung` -> obscure
        // `Harmonieirrung` while `Harmonisierung` lives in `de_DE.dict`), prefer frequent
        // dictionary fallback suggestions ahead of them. Do not override valid word splits
        // whose components merely fall below the split-frequency threshold (`eco certify`,
        // `non fluoridated`, `orig only`) or tier-0 diacritic fixes (`Chavez` -> `Chávez`,
        // `Beyonce` -> `Beyoncé`) with higher-distance fallbacks.
        let only_splits = !ranked.is_empty() && ranked.iter().all(|r| r.5.contains(' '));
        let has_tier0 = ranked.iter().any(|r| r.0 == 0);
        if out.is_empty() && cap_fallback.is_none() && !only_splits && !has_tier0 {
            push_frequent_fallbacks(engine, word, &mut out, !ranked.is_empty());
        }
        ranked.sort_by(|a, b| {
            a.3.cmp(&b.3)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.4.cmp(&b.4))
                .then_with(|| a.5.cmp(&b.5))
        });
    }

    if let Some(cap) = cap_fallback {
        push_cap_and_upper_fallbacks(engine, cap, upper_fallback, has_freq, &ranked, &mut out);
    }

    for (_, _, _, _, _, cand) in ranked {
        if out.len() >= MAX_SUGGESTIONS {
            break;
        }
        if !out.contains(&cand) {
            out.push(cand);
        }
    }
    out.into_iter()
        .take(MAX_SUGGESTIONS)
        .map(|replacement| Suggestion { replacement })
        .collect()
}

fn push_cap_and_upper_fallbacks<E: Engine>(
    engine: &E,
    cap: String,
    upper_fallback: Option<String>,
    has_freq: bool,
    ranked: &[(u8, u8, i32, u8, usize, String)],
    out: &mut Vec<String>,
) {
    let cap_freq = if has_freq {
        engine.suggestion_frequency(&cap)
    } else {
        i32::MAX
    };
    // Let strictly more frequent same-case diacritic fixes (e.g. `nino` -> `niño`,
    // `alla` -> `allá`) beat a rare capitalized proper noun (`Nino`, `Alla`), and let
    // frequent same-case edit-1 fixes (e.g. `mus` -> `muss`, `wil` -> `will`) beat
    // zero-frequency capitalized fallbacks (`Mus`, `Wil`), while keeping genuine
    // lowercase-noun casing fixes (`haus` -> `Haus`) at rank 1.
    for (tier, case_mismatch, freq, eff_cost, _, cand) in ranked {
        if out.len() >= MAX_SUGGESTIONS {
            break;
        }
        let beat_cap = has_freq
            && *case_mismatch == 0
            && ((*tier == 0 && *freq > cap_freq)
                || (*tier == 1 && *eff_cost <= 2 && cap_freq == 0 && *freq >= 8));
        if beat_cap {
            if !out.contains(cand) {
                out.push(cand.clone());
            }
        } else {
            break;
        }
    }
    if out.len() < MAX_SUGGESTIONS && !out.contains(&cap) {
        out.push(cap);
    }
    if let Some(upper) = upper_fallback
        && out.len() < MAX_SUGGESTIONS
        && !out.contains(&upper)
    {
        out.push(upper);
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_edit1_candidates<E: Engine>(
    engine: &E,
    word: &str,
    lower: &str,
    alphabet: &[char],
    word_starts_upper: bool,
    word_is_all_upper: bool,
    word_char_len: usize,
    best: &mut HashMap<String, (u8, u8, usize)>,
) {
    let mut cap_buf = String::with_capacity(lower.len() + 8);
    for_each_edit1_scored(lower, alphabet, |cand, cost| {
        // Pure diacritic-only edits (`cost <= 1`) are rare (~0-10 per word), so check the full
        // speller directly rather than gating on the POS FST — catches proper nouns and dictionary
        // entries such as `Beyonce -> Beyoncé` and `america -> América`.
        let valid = |w: &str| {
            if cost <= 1 {
                engine.is_spelled_correctly(w)
            } else {
                engine.is_valid_suggestion(w)
            }
        };
        if word_is_all_upper {
            let upper = cand.to_uppercase();
            if valid(&upper) {
                record_candidate(
                    engine,
                    best,
                    &upper,
                    cost,
                    word_starts_upper,
                    word_char_len,
                    word,
                );
                return;
            }
        }
        if word_starts_upper {
            capitalize_into(cand, &mut cap_buf);
            if valid(&cap_buf) {
                record_candidate(
                    engine,
                    best,
                    &cap_buf,
                    cost,
                    word_starts_upper,
                    word_char_len,
                    word,
                );
            } else if valid(cand) {
                record_candidate(
                    engine,
                    best,
                    cand,
                    cost,
                    word_starts_upper,
                    word_char_len,
                    word,
                );
            }
        } else if valid(cand) {
            record_candidate(
                engine,
                best,
                cand,
                cost,
                word_starts_upper,
                word_char_len,
                word,
            );
        } else {
            capitalize_into(cand, &mut cap_buf);
            if cap_buf != cand && valid(&cap_buf) {
                record_candidate(
                    engine,
                    best,
                    &cap_buf,
                    cost,
                    word_starts_upper,
                    word_char_len,
                    word,
                );
            }
        }
    });
}

/// High-frequency phonetic and orthographic digraph rewrites (`f↔ph`, `ie↔ei`, and — when the
/// language alphabet contains German umlauts — `ae→ä`, `oe→ö`, `ue→ü`, `eu↔äu`, `ai↔ei`, `th→t`).
fn collect_digraph_candidates<E: Engine>(
    engine: &E,
    word: &str,
    lower: &str,
    alphabet: &[char],
    word_starts_upper: bool,
    word_char_len: usize,
    best: &mut HashMap<String, (u8, u8, usize)>,
) {
    let has_umlauts = alphabet.contains(&'ä') && alphabet.contains(&'ö') && alphabet.contains(&'ü');
    let mut rules: Vec<(&str, &str)> = vec![("ph", "f"), ("f", "ph"), ("ie", "ei"), ("ei", "ie")];
    if has_umlauts {
        rules.extend_from_slice(&[
            ("ae", "ä"),
            ("oe", "ö"),
            ("ue", "ü"),
            ("eu", "äu"),
            ("äu", "eu"),
            ("ai", "ei"),
            ("ei", "ai"),
            ("th", "t"),
        ]);
    }
    let mut buf = String::with_capacity(lower.len() + 2);
    for (from, to) in rules {
        for (idx, _) in lower.match_indices(from) {
            buf.clear();
            buf.push_str(&lower[..idx]);
            buf.push_str(to);
            buf.push_str(&lower[idx + from.len()..]);
            let cand = if word_starts_upper {
                capitalize_first(&buf)
            } else {
                buf.clone()
            };
            if engine.is_valid_suggestion(&cand) {
                record_candidate(
                    engine,
                    best,
                    &cand,
                    2,
                    word_starts_upper,
                    word_char_len,
                    word,
                );
            } else if !word_starts_upper {
                let cap = capitalize_first(&buf);
                if cap != cand && engine.is_valid_suggestion(&cap) {
                    record_candidate(
                        engine,
                        best,
                        &cap,
                        2,
                        word_starts_upper,
                        word_char_len,
                        word,
                    );
                }
            }
        }
    }
}

/// Detect misplaced diacritics (e.g. Spanish `sintío -> sintió`, `murío -> murió`, `tió -> tío`,
/// `Adémas -> Además`, `créo -> creó`) by stripping diacritics and probing single-diacritic
/// variants against [`Engine::is_spelled_correctly`]. No-op when `lower` carries no diacritics.
fn collect_diacritic_shift_candidates<E: Engine>(
    engine: &E,
    word: &str,
    lower: &str,
    alphabet: &[char],
    word_starts_upper: bool,
    word_char_len: usize,
    best: &mut HashMap<String, (u8, u8, usize)>,
) {
    if !lower.chars().any(|c| base_latin(c) != c) {
        return;
    }
    let stripped: String = lower.chars().map(base_latin).collect();
    let bounds: Vec<(usize, usize, char)> = stripped
        .char_indices()
        .map(|(s, c)| (s, s + c.len_utf8(), c))
        .collect();
    let mut buf = String::with_capacity(stripped.len() + 4);
    let mut cap_buf = String::with_capacity(stripped.len() + 4);
    for &(s, e, orig) in &bounds {
        for &c in alphabet {
            if c == orig || base_latin(c) != orig {
                continue;
            }
            buf.clear();
            buf.push_str(&stripped[..s]);
            buf.push(c);
            buf.push_str(&stripped[e..]);
            if buf == lower {
                continue;
            }
            if word_starts_upper {
                capitalize_into(&buf, &mut cap_buf);
                if engine.is_spelled_correctly(&cap_buf) {
                    record_candidate(
                        engine,
                        best,
                        &cap_buf,
                        1,
                        word_starts_upper,
                        word_char_len,
                        word,
                    );
                } else if engine.is_spelled_correctly(&buf) {
                    record_candidate(
                        engine,
                        best,
                        &buf,
                        1,
                        word_starts_upper,
                        word_char_len,
                        word,
                    );
                }
            } else if engine.is_spelled_correctly(&buf) {
                record_candidate(
                    engine,
                    best,
                    &buf,
                    1,
                    word_starts_upper,
                    word_char_len,
                    word,
                );
            } else {
                capitalize_into(&buf, &mut cap_buf);
                if cap_buf != buf && engine.is_spelled_correctly(&cap_buf) {
                    record_candidate(
                        engine,
                        best,
                        &cap_buf,
                        1,
                        word_starts_upper,
                        word_char_len,
                        word,
                    );
                }
            }
        }
    }
}

/// Targeted edit-distance-2 fallback, run **only** when edit-0, edit-1, digraphs, and splits
/// yielded zero candidates. Hop 1 restricts to deletes, transposes, double-letter inserts,
/// vowel/diacritic swaps, and keeps FST probes lean; hop 2 checks `engine.is_known` (core lexicon
/// only) to avoid Hunspell compound expansion overhead and keep precision high.
fn collect_edit2_fallback<E: Engine>(
    engine: &E,
    word: &str,
    lower: &str,
    alphabet: &[char],
    word_starts_upper: bool,
    word_char_len: usize,
    best: &mut HashMap<String, (u8, u8, usize)>,
) {
    let bounds: Vec<(usize, usize, char)> = lower
        .char_indices()
        .map(|(s, c)| (s, s + c.len_utf8(), c))
        .collect();
    let n = bounds.len();
    let mut hop1 = BTreeSet::new();
    let mut buf = String::with_capacity(lower.len() + 2);
    // Seed ASCII-umlaut replacements (`ae→ä`, `oe→ö`, `ue→ü`) for long German learner typos
    // like `oeffentllichen -> öffentlichen`, `Univesitaeten -> Universitäten`.
    if alphabet.contains(&'ä') && alphabet.contains(&'ö') && alphabet.contains(&'ü') {
        for (from, to) in [("ae", "ä"), ("oe", "ö"), ("ue", "ü")] {
            for (idx, _) in lower.match_indices(from) {
                buf.clear();
                buf.push_str(&lower[..idx]);
                buf.push_str(to);
                buf.push_str(&lower[idx + from.len()..]);
                hop1.insert(buf.clone());
            }
        }
    }
    // Deletes (full set up to length 16; on 17..=28 chars keep only duplicate/same-base collapses
    // such as `Errinnerungsprocess` or `Universitäatskursus` to avoid latency spikes).
    for (i, &(s, e, ch)) in bounds.iter().enumerate() {
        let is_dup_or_base = (i > 0 && base_latin(bounds[i - 1].2) == base_latin(ch))
            || (i + 1 < n && base_latin(bounds[i + 1].2) == base_latin(ch));
        if word_char_len <= 16 || is_dup_or_base {
            buf.clear();
            buf.push_str(&lower[..s]);
            buf.push_str(&lower[e..]);
            hop1.insert(buf.clone());
        }
    }
    // Transposes (up to length 16)
    if word_char_len <= 16 {
        for i in 0..n.saturating_sub(1) {
            let (s1, _, c1) = bounds[i];
            let (_, e2, c2) = bounds[i + 1];
            buf.clear();
            buf.push_str(&lower[..s1]);
            buf.push(c2);
            buf.push(c1);
            buf.push_str(&lower[e2..]);
            hop1.insert(buf.clone());
        }
    }
    // Targeted vowel / diacritic swaps and double-letter inserts (covers `elagent`, `enormas`,
    // `vacinnation`, `tyrrany`, `disparingly` without blowing up hop-1 on 12-16 char words).
    if word_char_len <= 11 {
        for &(s, e, orig) in &bounds {
            let is_orig_vowel = matches!(base_latin(orig), 'a' | 'e' | 'i' | 'o' | 'u');
            if !is_orig_vowel {
                continue;
            }
            for &c in alphabet {
                if c == orig {
                    continue;
                }
                if base_latin(c) == base_latin(orig) || matches!(c, 'a' | 'e' | 'i' | 'o' | 'u') {
                    buf.clear();
                    buf.push_str(&lower[..s]);
                    buf.push(c);
                    buf.push_str(&lower[e..]);
                    hop1.insert(buf.clone());
                }
            }
        }
        // Double-letter inserts (e.g. missing doubled consonant)
        for &(at, _, ch) in &bounds {
            buf.clear();
            buf.push_str(&lower[..at]);
            buf.push(ch);
            buf.push_str(&lower[at..]);
            hop1.insert(buf.clone());
        }
    }

    // For hop 2, skip inserting letters that inflate a word far beyond its target length,
    // and avoid doubling FST probes with `capitalize_into` unless the input was already capitalized.
    let mut cap_buf = String::with_capacity(lower.len() + 4);
    let mut edit_bounds: Vec<(usize, usize, char)> = Vec::with_capacity(n + 2);
    let mut edit_buf = String::with_capacity(lower.len() + 4);
    for mid in &hop1 {
        let mid_short = mid.chars().count() <= word_char_len;
        for_each_edit1_scored_with_scratch(mid, alphabet, &mut edit_bounds, &mut edit_buf, |cand, cost| {
            if !mid_short && cand.len() > mid.len() {
                return;
            }
            let probe = if word_starts_upper {
                capitalize_into(cand, &mut cap_buf);
                cap_buf.as_str()
            } else {
                cand
            };
            if engine.is_valid_suggestion(probe) {
                record_candidate(
                    engine,
                    best,
                    probe,
                    cost.saturating_add(4),
                    word_starts_upper,
                    word_char_len,
                    word,
                );
            }
        });
    }
}

/// Yield every string one edit (delete / transpose / replace / insert from `alphabet`) away from
/// `word` along with its weighted edit cost, reusing a single buffer to avoid per-candidate
/// allocations.
fn for_each_edit1_scored(word: &str, alphabet: &[char], f: impl FnMut(&str, u8)) {
    let mut bounds = Vec::new();
    let mut buf = String::with_capacity(word.len() + 4);
    for_each_edit1_scored_with_scratch(word, alphabet, &mut bounds, &mut buf, f);
}

fn for_each_edit1_scored_with_scratch(
    word: &str,
    alphabet: &[char],
    bounds: &mut Vec<(usize, usize, char)>,
    buf: &mut String,
    mut f: impl FnMut(&str, u8),
) {
    bounds.clear();
    bounds.extend(word.char_indices().map(|(s, c)| (s, s + c.len_utf8(), c)));
    let n = bounds.len();
    buf.clear();
    buf.reserve(word.len() + 4);

    // Deletes (double-letter collapse is cheaper than arbitrary deletion)
    for (i, &(s, e, ch)) in bounds.iter().enumerate() {
        let is_dup = (i > 0 && bounds[i - 1].2 == ch) || (i + 1 < n && bounds[i + 1].2 == ch);
        let cost = if is_dup { 2 } else { 3 };
        buf.clear();
        buf.push_str(&word[..s]);
        buf.push_str(&word[e..]);
        f(buf, cost);
    }
    // Transposes
    for i in 0..n.saturating_sub(1) {
        let (s1, _, c1) = bounds[i];
        let (_, e2, c2) = bounds[i + 1];
        buf.clear();
        buf.push_str(&word[..s1]);
        buf.push(c2);
        buf.push(c1);
        buf.push_str(&word[e2..]);
        f(buf, 2);
    }
    // Replaces (diacritic folds cost 1, phonetic/vowel swaps 3, others 4). On very long words
    // (>= 18 chars) inside hop-2 expansion, full-alphabet replace/insert explodes to tens of
    // thousands of probes per compound word with near-zero yield; keep deletes/transposes +
    // diacritic/same-base folds there.
    let long_word = n >= 18;
    for &(s, e, orig) in bounds.iter() {
        for &c in alphabet {
            if c == orig {
                continue;
            }
            if long_word && base_latin(orig) != base_latin(c) {
                continue;
            }
            let cost = replace_cost(orig, c);
            buf.clear();
            buf.push_str(&word[..s]);
            buf.push(c);
            buf.push_str(&word[e..]);
            f(buf, cost);
        }
    }
    if long_word {
        return;
    }
    // Inserts (doubling an adjacent letter costs 2, others 4)
    for (i, &(at, _, ch)) in bounds.iter().enumerate() {
        let prev_ch = (i > 0).then(|| bounds[i - 1].2);
        for &c in alphabet {
            let cost = if c == ch || prev_ch == Some(c) { 2 } else { 4 };
            buf.clear();
            buf.push_str(&word[..at]);
            buf.push(c);
            buf.push_str(&word[at..]);
            f(buf, cost);
        }
    }
    if let Some(&(_, _, last_ch)) = bounds.last() {
        for &c in alphabet {
            let cost = if c == last_ch { 2 } else { 4 };
            buf.clear();
            buf.push_str(word);
            buf.push(c);
            f(buf, cost);
        }
    }
}

fn for_each_edit1(word: &str, alphabet: &[char], mut f: impl FnMut(&str)) {
    for_each_edit1_scored(word, alphabet, |cand, _| f(cand));
}

/// All strings one edit (delete / transpose / replace / insert from `alphabet`) away from `word`.
/// Operates on `char`s so it is correct — and panic-free — for multibyte scripts.
pub(crate) fn edits1(word: &str, alphabet: &[char]) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for_each_edit1(word, alphabet, |cand| {
        out.insert(cand.to_owned());
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Span, Token};

    /// A tiny fake engine whose lexicon is a fixed word set — lets us test L1 without nlprule.
    struct FakeEngine {
        lexicon: &'static [&'static str],
    }

    impl Engine for FakeEngine {
        fn analyze(&self, _text: &str) -> Analysis {
            Analysis::default()
        }
        fn is_known(&self, word: &str) -> bool {
            let w = word.to_ascii_lowercase();
            self.lexicon.iter().any(|k| *k == w)
        }
    }

    fn token(text: &str) -> Token {
        Token {
            text: text.to_owned(),
            span: Span {
                start: 0,
                end: text.len(),
            },
            ..Default::default()
        }
    }

    #[test]
    fn flags_misspelling_and_suggests_correction() {
        let engine = FakeEngine {
            lexicon: &["receive", "the", "message"],
        };
        let analysis = Analysis {
            tokens: vec![token("recieve")],
        };

        let diags = spelling_diagnostics(&engine, &analysis, ASCII_ALPHABET, "misspelled", 0);
        assert_eq!(diags.len(), 1);
        assert_eq!(diags[0].source, Source::Spelling);
        assert!(
            diags[0]
                .suggestions
                .iter()
                .any(|s| s.replacement == "receive"),
            "expected 'receive' among {:?}",
            diags[0].suggestions,
        );
    }

    #[test]
    fn passes_over_immunized_tokens() {
        let engine = FakeEngine { lexicon: &[] };
        let analysis = Analysis {
            tokens: vec![Token {
                immunized: true,
                ..token("Sambal")
            }],
        };
        let diags = spelling_diagnostics(&engine, &analysis, ASCII_ALPHABET, "misspelled", 0);
        assert_eq!(diags, []);
    }

    #[test]
    fn leaves_known_words_alone() {
        let engine = FakeEngine {
            lexicon: &["receive", "the", "message"],
        };
        let analysis = Analysis {
            tokens: vec![token("the"), token("message")],
        };
        let diags = spelling_diagnostics(&engine, &analysis, ASCII_ALPHABET, "misspelled", 0);
        assert_eq!(diags, [], "expected no diagnostics, got {diags:?}");
    }

    #[test]
    fn skips_short_and_non_alpha_tokens() {
        let engine = FakeEngine {
            lexicon: &["receive"],
        };
        let analysis = Analysis {
            tokens: vec![token("42"), token("a"), token("x1y")],
        };
        let diags = spelling_diagnostics(&engine, &analysis, ASCII_ALPHABET, "misspelled", 0);
        assert_eq!(diags, [], "expected no diagnostics, got {diags:?}");
    }

    #[test]
    fn preserves_leading_capitalization() {
        let engine = FakeEngine {
            lexicon: &["receive"],
        };
        let diags = spelling_diagnostics(
            &engine,
            &Analysis {
                tokens: vec![token("Recieve")],
            },
            ASCII_ALPHABET,
            "misspelled",
            0,
        );
        assert!(
            diags[0]
                .suggestions
                .iter()
                .any(|s| s.replacement == "Receive")
        );
    }

    /// 33-letter lower-case Russian alphabet (а–я + ё), the `RU` `SpellConfig` value.
    const RU_ALPHABET: &str = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя";

    /// Cyrillic engine whose lexicon is matched case-insensitively (Unicode, not ASCII).
    struct CyrillicEngine {
        lexicon: &'static [&'static str],
    }
    impl Engine for CyrillicEngine {
        fn analyze(&self, _text: &str) -> Analysis {
            Analysis::default()
        }
        fn is_known(&self, word: &str) -> bool {
            let w = word.to_lowercase();
            self.lexicon.iter().any(|k| *k == w)
        }
    }

    #[test]
    fn flags_cyrillic_misspelling_and_suggests() {
        // "превет" (one replace from "привет" = hello) should be flagged with the fix suggested.
        let engine = CyrillicEngine {
            lexicon: &["привет", "мир"],
        };
        let diags = spelling_diagnostics(
            &engine,
            &Analysis {
                tokens: vec![token("превет")],
            },
            RU_ALPHABET,
            "misspelled",
            0,
        );
        assert_eq!(diags.len(), 1, "expected one Cyrillic misspelling");
        assert!(
            diags[0]
                .suggestions
                .iter()
                .any(|s| s.replacement == "привет"),
            "expected 'привет' among {:?}",
            diags[0].suggestions,
        );
    }

    #[test]
    fn leaves_known_cyrillic_alone_and_preserves_caps() {
        let engine = CyrillicEngine {
            lexicon: &["привет", "мир"],
        };
        // Known word is left alone; a capitalized misspelling round-trips the leading capital.
        let diags = spelling_diagnostics(
            &engine,
            &Analysis {
                tokens: vec![token("Мир")],
            },
            RU_ALPHABET,
            "misspelled",
            0,
        );
        assert_eq!(diags, [], "expected no diagnostics, got {diags:?}");
        let diags = spelling_diagnostics(
            &engine,
            &Analysis {
                tokens: vec![token("Превет")],
            },
            RU_ALPHABET,
            "misspelled",
            0,
        );
        assert!(
            diags[0]
                .suggestions
                .iter()
                .any(|s| s.replacement == "Привет"),
            "expected capitalized 'Привет' among {:?}",
            diags[0].suggestions,
        );
    }

    /// 37-letter Arabic alphabet (base letters, no tashkeel) — the `AR` `SpellConfig` value.
    const AR_ALPHABET: &str = "ءآأؤإئابةتثجحخدذرزسشصضطظعغـفقكلمنهوىي";

    #[test]
    fn combining_marks_are_transparent_to_spelling() {
        // Tashkeel (combining marks) are transparent: a vocalized word is checkable iff its BASE
        // letters are in the alphabet, and marks don't count toward MIN_LEN. So vocalized Arabic
        // reaches the (engine-normalized) membership check instead of being silently skipped.
        let alphabet: Vec<char> = AR_ALPHABET.chars().collect();
        assert!(
            is_checkable("كِتَاب", &alphabet),
            "vocalized 4-letter word must be checkable"
        );
        assert!(is_checkable("مَكْتَبَة", &alphabet));
        // Only base letters count toward length: "اَ" is 1 letter + 1 mark → below MIN_LEN.
        assert!(!is_checkable("اَ", &alphabet));
        // edits1 strips marks first, so candidates are clean base-letter strings (no Mn leaks).
        let cands = edits1(
            &"كِتَاب"
                .chars()
                .filter(|c| !is_combining_mark(*c))
                .collect::<String>(),
            &alphabet,
        );
        assert!(cands.iter().all(|c| !c.chars().any(is_combining_mark)));
    }

    /// Regression: the previous byte-based `edits1` did `String::from_utf8(..).expect("ascii")` on
    /// individual byte edits, which panics on multibyte input. The char-based rewrite must produce
    /// only valid UTF-8 candidates and never panic. (Latent before only because `is_checkable`
    /// gated `edits1` to ASCII; now Cyrillic reaches it.)
    #[test]
    fn edits1_is_panic_free_on_multibyte() {
        let alphabet: Vec<char> = RU_ALPHABET.chars().collect();
        for word in ["привет", "ёж", "мир", "съешь"] {
            let cands = edits1(word, &alphabet);
            assert!(!cands.is_empty());
            // Every candidate is valid UTF-8 (it's a String) and contains no replacement char.
            assert!(cands.iter().all(|c| !c.contains('\u{fffd}')));
        }
    }

    #[test]
    fn skips_tokens_marked_ignore_spelling() {
        let engine = FakeEngine {
            lexicon: &["receive", "the", "message"],
        };
        let mut ignored = token("recieve");
        ignored.ignore_spelling = true;
        let analysis = Analysis {
            tokens: vec![ignored, token("recieve")],
        };
        let diags = spelling_diagnostics(&engine, &analysis, ASCII_ALPHABET, "misspelled", 0);
        assert_eq!(diags.len(), 1);
    }

    struct CaseSensitiveSpellerEngine {
        known: &'static [&'static str],
        spelled_ok: &'static [&'static str],
    }

    impl Engine for CaseSensitiveSpellerEngine {
        fn analyze(&self, _text: &str) -> Analysis {
            Analysis::default()
        }
        fn is_known(&self, word: &str) -> bool {
            self.known.contains(&word)
        }
        fn is_spelled_correctly(&self, word: &str) -> bool {
            self.spelled_ok.contains(&word)
        }
        fn is_valid_suggestion(&self, candidate: &str) -> bool {
            self.known.contains(&candidate) && self.spelled_ok.contains(&candidate)
        }
    }

    #[test]
    fn case_sensitive_speller_suggests_casing_umlauts_and_blocks_prohibited() {
        let engine = CaseSensitiveSpellerEngine {
            known: &[
                "Haus", "müssen", "dass", "daß", "the", "The", "Straße", "Fluss",
            ],
            spelled_ok: &["Haus", "müssen", "dass", "the", "The", "Straße", "Fluss"],
        };
        let de_alpha = "abcdefghijklmnopqrstuvwxyzäöüß";
        // Lowercase noun -> edit-0 capitalization "Haus".
        let diags = spelling_diagnostics(
            &engine,
            &Analysis {
                tokens: vec![token("haus")],
            },
            de_alpha,
            "Tippfehler",
            -3,
        );
        assert_eq!(diags.len(), 1);
        assert_eq!(diags[0].priority, -3);
        assert_eq!(diags[0].suggestions[0].replacement, "Haus");

        // Mixed-case lowercase word -> prefers "the" over "The".
        let diags = spelling_diagnostics(
            &engine,
            &Analysis {
                tokens: vec![token("tHe")],
            },
            ASCII_ALPHABET,
            "misspelled",
            -10,
        );
        assert_eq!(diags.len(), 1);
        assert_eq!(diags[0].suggestions[0].replacement, "the");

        // Lowercase typo on capitalized noun -> suggests "Haus".
        let diags = spelling_diagnostics(
            &engine,
            &Analysis {
                tokens: vec![token("hauss")],
            },
            de_alpha,
            "Tippfehler",
            -3,
        );
        assert_eq!(diags[0].suggestions[0].replacement, "Haus");

        // Umlaut + ß<->ss digraph suggestions, while prohibiting `daß` even though `known`.
        let diags = spelling_diagnostics(
            &engine,
            &Analysis {
                tokens: vec![
                    token("müßen"),
                    token("daß"),
                    token("Strasse"),
                    token("fluß"),
                ],
            },
            de_alpha,
            "Tippfehler",
            -3,
        );
        assert_eq!(diags.len(), 4);
        assert_eq!(diags[0].suggestions[0].replacement, "müssen");
        let dass_sugs: Vec<&str> = diags[1]
            .suggestions
            .iter()
            .map(|s| s.replacement.as_str())
            .collect();
        assert!(dass_sugs.contains(&"dass"));
        assert!(!dass_sugs.contains(&"daß"));
        assert_eq!(diags[2].suggestions[0].replacement, "Straße");
        assert_eq!(diags[3].suggestions[0].replacement, "Fluss");
    }

    #[test]
    fn weighted_ranking_splits_and_all_caps() {
        let words = &[
            "natürlich",
            "Naturlicht",
            "Naturloch",
            "glaube",
            "bei",
            "Tom",
            "nicht",
            "was",
            "CAPO",
            "Capo",
            "Toylike",
            "Tom",
            "like",
        ];
        let engine = CaseSensitiveSpellerEngine {
            known: words,
            spelled_ok: words,
        };
        let de_alpha = "abcdefghijklmnopqrstuvwxyzäöüß";

        let diags = spelling_diagnostics(
            &engine,
            &Analysis {
                tokens: vec![
                    token("naturlich"),
                    token("glaubebei"),
                    token("glaubeTom"),
                    token("nichtwas"),
                    token("CAPCO"),
                    token("Tomlike"),
                ],
            },
            de_alpha,
            "Tippfehler",
            -3,
        );
        assert_eq!(diags.len(), 6);
        assert_eq!(diags[0].suggestions[0].replacement, "natürlich");
        assert_eq!(diags[1].suggestions[0].replacement, "glaube bei");
        assert_eq!(diags[2].suggestions[0].replacement, "glaube Tom");
        assert_eq!(diags[3].suggestions[0].replacement, "nicht was");
        assert_eq!(diags[4].suggestions[0].replacement, "CAPO");
        assert_eq!(diags[5].suggestions[0].replacement, "Toylike");
    }

    #[test]
    fn digraph_and_edit2_fallback() {
        let words = &["peripheral", "vaccination", "elegant", "tyranny"];
        let engine = CaseSensitiveSpellerEngine {
            known: words,
            spelled_ok: words,
        };
        let diags = spelling_diagnostics(
            &engine,
            &Analysis {
                tokens: vec![
                    token("periferal"),
                    token("vacinnation"),
                    token("elagent"),
                    token("tyrrany"),
                ],
            },
            ASCII_ALPHABET,
            "misspelled",
            -10,
        );
        assert_eq!(diags.len(), 4);
        assert_eq!(diags[0].suggestions[0].replacement, "peripheral");
        assert_eq!(diags[1].suggestions[0].replacement, "vaccination");
        assert_eq!(diags[2].suggestions[0].replacement, "elegant");
        assert_eq!(diags[3].suggestions[0].replacement, "tyranny");
    }

    #[test]
    fn extended_digraphs_and_umlaut_edit2() {
        let de_alpha = "abcdefghijklmnopqrstuvwxyzäöüß";
        let words = &["receive", "Männer", "Möglichkeiten", "öffentlichen"];
        let engine = CaseSensitiveSpellerEngine {
            known: words,
            spelled_ok: words,
        };
        let diags = spelling_diagnostics(
            &engine,
            &Analysis {
                tokens: vec![
                    token("recieve"),
                    token("maenner"),
                    token("Moeglichkeiten"),
                    token("oeffentllichen"),
                ],
            },
            de_alpha,
            "Tippfehler",
            -3,
        );
        assert_eq!(diags.len(), 4);
        assert_eq!(diags[0].suggestions[0].replacement, "receive");
        assert_eq!(diags[1].suggestions[0].replacement, "Männer");
        assert_eq!(diags[2].suggestions[0].replacement, "Möglichkeiten");
        assert_eq!(diags[3].suggestions[0].replacement, "öffentlichen");
    }

    #[test]
    fn frequency_breaks_equal_cost_ties() {
        struct FreqEngine;
        impl Engine for FreqEngine {
            fn analyze(&self, _text: &str) -> Analysis {
                Analysis::default()
            }
            fn is_known(&self, word: &str) -> bool {
                matches!(word, "subspace" | "substance" | "und" | "eng")
            }
            fn suggestion_frequency(&self, candidate: &str) -> i32 {
                match candidate {
                    "substance" => 15,
                    "subspace" => 3,
                    "und" => 25,
                    "eng" => 10,
                    _ => 0,
                }
            }
        }
        let diags = spelling_diagnostics(
            &FreqEngine,
            &Analysis {
                tokens: vec![token("substace"), token("ung")],
            },
            ASCII_ALPHABET,
            "misspelled",
            -10,
        );
        assert_eq!(diags.len(), 2);
        assert_eq!(
            diags[0]
                .suggestions
                .iter()
                .map(|s| s.replacement.as_str())
                .collect::<Vec<_>>(),
            ["substance", "subspace"]
        );
        assert_eq!(
            diags[1]
                .suggestions
                .iter()
                .map(|s| s.replacement.as_str())
                .collect::<Vec<_>>(),
            ["und", "eng"]
        );
    }

    #[test]
    fn two_letter_words_when_enabled() {
        struct ShortEngine(bool);
        impl Engine for ShortEngine {
            fn analyze(&self, _text: &str) -> Analysis {
                Analysis::default()
            }
            fn is_known(&self, word: &str) -> bool {
                matches!(word, "und" | "PC" | "in")
            }
            fn suggestion_frequency(&self, candidate: &str) -> i32 {
                match candidate {
                    "und" => 25,
                    "in" => 15,
                    _ => 0,
                }
            }
            fn checks_two_letter_words(&self) -> bool {
                self.0
            }
        }
        let analysis = Analysis {
            tokens: vec![token("un"), token("Pc"), token("in")],
        };
        assert_eq!(
            spelling_diagnostics(&ShortEngine(false), &analysis, ASCII_ALPHABET, "m", -10),
            [] as [Diagnostic; 0]
        );
        let diags = spelling_diagnostics(&ShortEngine(true), &analysis, ASCII_ALPHABET, "m", -10);
        assert_eq!(diags.len(), 2);
        assert_eq!(diags[0].suggestions[0].replacement, "und");
        assert_eq!(diags[1].suggestions[0].replacement, "PC");
    }

    #[test]
    fn hyphenated_words_when_enabled() {
        struct HyphenEngine;
        impl Engine for HyphenEngine {
            fn analyze(&self, _text: &str) -> Analysis {
                Analysis::default()
            }
            fn is_known(&self, word: &str) -> bool {
                matches!(word, "IT" | "Kenntnisse" | "Neoliberalen" | "IT-Kenntnisse")
            }
            fn checks_two_letter_words(&self) -> bool {
                true
            }
        }
        let analysis = Analysis {
            tokens: vec![
                token("IT-Kenntnise"),
                token("Neo-Liberalen"),
                token("gesellschaft-"),
                token("IT-Kenntnisse"),
            ],
        };
        let diags = spelling_diagnostics(&HyphenEngine, &analysis, ASCII_ALPHABET, "m", -10);
        assert_eq!(diags.len(), 2);
        assert_eq!(diags[0].suggestions[0].replacement, "IT-Kenntnisse");
        assert_eq!(diags[1].suggestions[0].replacement, "Neoliberalen");
    }

    #[test]
    fn fallback_suggestions_used_on_empty_primary() {
        struct FallbackEngine;
        impl Engine for FallbackEngine {
            fn analyze(&self, _text: &str) -> Analysis {
                Analysis::default()
            }
            fn is_known(&self, _word: &str) -> bool {
                false
            }
            fn fallback_suggestions(&self, word: &str) -> Vec<String> {
                if word == "Ignorirung" {
                    vec!["Ignorierung".to_owned()]
                } else {
                    vec![]
                }
            }
        }
        let analysis = Analysis {
            tokens: vec![token("Ignorirung")],
        };
        let diags = spelling_diagnostics(&FallbackEngine, &analysis, ASCII_ALPHABET, "m", -10);
        assert_eq!(diags.len(), 1);
        assert_eq!(diags[0].suggestions[0].replacement, "Ignorierung");
    }

    #[test]
    fn fallback_suggestions_prepend_sorted_when_primary_unfrequent() {
        struct UnfreqPrimaryEngine;
        impl Engine for UnfreqPrimaryEngine {
            fn analyze(&self, _text: &str) -> Analysis {
                Analysis::default()
            }
            fn is_known(&self, word: &str) -> bool {
                word == "intul"
            }
            fn suggestion_frequency(&self, word: &str) -> i32 {
                match word {
                    "Intela" => 12,
                    "intela" => 8,
                    _ => 0,
                }
            }
            fn fallback_suggestions(&self, word: &str) -> Vec<String> {
                if word == "intal" {
                    vec!["Intela".to_owned(), "intela".to_owned()]
                } else {
                    vec![]
                }
            }
        }
        let analysis = Analysis {
            tokens: vec![token("intal")],
        };
        let diags = spelling_diagnostics(&UnfreqPrimaryEngine, &analysis, ASCII_ALPHABET, "m", -10);
        assert_eq!(diags.len(), 1);
        let repls: Vec<&str> = diags[0]
            .suggestions
            .iter()
            .map(|s| s.replacement.as_str())
            .collect();
        assert_eq!(repls[0], "intela");
        assert_eq!(repls[1], "Intela");
        assert!(repls.contains(&"intul"));
    }

    #[test]
    fn skips_abbreviations_with_glued_trailing_dot() {
        struct AbbrevEngine;
        impl Engine for AbbrevEngine {
            fn analyze(&self, _text: &str) -> Analysis {
                Analysis::default()
            }
            fn is_known(&self, word: &str) -> bool {
                matches!(word, "bzw." | "usw.")
            }
            fn checks_two_letter_words(&self) -> bool {
                true
            }
        }
        let mk = |s: &str, start: usize| Token {
            text: s.to_owned(),
            span: Span {
                start,
                end: start + s.len(),
            },
            ..Default::default()
        };
        let analysis = Analysis {
            tokens: vec![
                mk("bzw", 0),
                mk(".", 3),
                mk("Bahnhofstr", 5),
                mk(".", 15),
                mk("usw", 17),
                mk("welt", 21),
                mk(".", 25),
            ],
        };
        let diags = spelling_diagnostics(
            &AbbrevEngine,
            &analysis,
            "abcdefghijklmnopqrstuvwxyzß",
            "m",
            -10,
        );
        let flagged: Vec<&str> = diags
            .iter()
            .map(|d| {
                analysis
                    .tokens
                    .iter()
                    .find(|t| t.span == d.span)
                    .unwrap()
                    .text
                    .as_str()
            })
            .collect();
        // `bzw.` and `Bahnhofstr.` skipped; `usw` without dot and typo `welt.` still flagged.
        assert_eq!(flagged, vec!["usw", "welt"]);
    }

    #[test]
    fn skips_domain_tlds_and_camel_tech_words() {
        struct EmptyEngine;
        impl Engine for EmptyEngine {
            fn analyze(&self, _text: &str) -> Analysis {
                Analysis::default()
            }
            fn is_known(&self, word: &str) -> bool {
                word == "Letras"
            }
            fn checks_two_letter_words(&self) -> bool {
                true
            }
        }
        let mk = |s: &str, start: usize| Token {
            text: s.to_owned(),
            span: Span {
                start,
                end: start + s.len(),
            },
            ..Default::default()
        };
        let analysis = Analysis {
            tokens: vec![
                mk("Letras", 0),
                mk(".", 6),
                mk("com", 7),
                mk("cURL", 11),
                mk("iOS", 16),
                mk("com", 20),
                mk("hEllo", 24),
                mk("BiLSTM", 30),
                mk("NormalMaps", 37),
                mk("PrExHand", 48),
                mk("AdResS", 57),
                mk("HEllo", 64),
            ],
        };
        let diags = spelling_diagnostics(&EmptyEngine, &analysis, ASCII_ALPHABET, "m", -10);
        let flagged: Vec<&str> = diags
            .iter()
            .map(|d| {
                analysis
                    .tokens
                    .iter()
                    .find(|t| t.span == d.span)
                    .unwrap()
                    .text
                    .as_str()
            })
            .collect();
        // `Letras.com`, `cURL`, `iOS`, and PascalCase tech names skipped; `com`, `hEllo`, `HEllo` flagged.
        assert_eq!(flagged, vec!["com", "hEllo", "HEllo"]);
    }

    #[test]
    fn prefers_fallback_suggestions_over_edit2() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct CountingFallbackEngine {
            fallback_calls: AtomicUsize,
            edit_probes: AtomicUsize,
        }
        impl Engine for CountingFallbackEngine {
            fn analyze(&self, _text: &str) -> Analysis {
                Analysis::default()
            }
            fn is_known(&self, word: &str) -> bool {
                self.edit_probes.fetch_add(1, Ordering::Relaxed);
                word == "correct"
            }
            fn is_valid_suggestion(&self, candidate: &str) -> bool {
                self.edit_probes.fetch_add(1, Ordering::Relaxed);
                candidate == "correct"
            }
            fn fallback_suggestions(&self, _word: &str) -> Vec<String> {
                self.fallback_calls.fetch_add(1, Ordering::Relaxed);
                vec!["fallback".to_owned()]
            }
        }
        let eng = CountingFallbackEngine {
            fallback_calls: AtomicUsize::new(0),
            edit_probes: AtomicUsize::new(0),
        };
        let alpha: Vec<char> = ASCII_ALPHABET.chars().collect();
        let sugs = suggestions(&eng, "zzzzzz", &alpha);
        assert_eq!(
            sugs.iter()
                .map(|s| s.replacement.as_str())
                .collect::<Vec<_>>(),
            vec!["fallback"]
        );
        assert_eq!(eng.fallback_calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn diacritic_edit_beats_rare_cap_fallback_when_more_frequent() {
        struct DiacriticEngine;
        impl Engine for DiacriticEngine {
            fn analyze(&self, _text: &str) -> Analysis {
                Analysis::default()
            }
            fn is_known(&self, word: &str) -> bool {
                matches!(word, "Nino" | "niño" | "Haus" | "raus" | "Te" | "TE")
            }
            fn is_spelled_correctly(&self, word: &str) -> bool {
                self.is_known(word)
            }
            fn suggestion_frequency(&self, candidate: &str) -> i32 {
                match candidate {
                    "niño" => 20,
                    "Nino" => 4,
                    "Haus" => 22,
                    "raus" => 25,
                    "Te" | "TE" => 5,
                    _ => 0,
                }
            }
            fn checks_two_letter_words(&self) -> bool {
                true
            }
        }
        let alpha: Vec<char> = "abcdefghijklmnopqrstuvwxyzñäöüß".chars().collect();
        let nino: Vec<String> = suggestions(&DiacriticEngine, "nino", &alpha)
            .into_iter()
            .map(|s| s.replacement)
            .collect();
        assert_eq!(nino, vec!["niño", "Nino"]);

        let haus: Vec<String> = suggestions(&DiacriticEngine, "haus", &alpha)
            .into_iter()
            .map(|s| s.replacement)
            .collect();
        assert_eq!(haus[0], "Haus");

        let te: Vec<String> = suggestions(&DiacriticEngine, "te", &alpha)
            .into_iter()
            .map(|s| s.replacement)
            .collect();
        assert_eq!(te, vec!["Te", "TE"]);
    }

    #[test]
    fn fallback_suggestions_preserve_leading_capitalization() {
        struct CapFallbackEngine;
        impl Engine for CapFallbackEngine {
            fn analyze(&self, _text: &str) -> Analysis {
                Analysis::default()
            }
            fn is_known(&self, word: &str) -> bool {
                matches!(word, "específicamente" | "Específicamente")
            }
            fn is_spelled_correctly(&self, word: &str) -> bool {
                self.is_known(word)
            }
            fn fallback_suggestions(&self, word: &str) -> Vec<String> {
                if word == "Especifícamente" {
                    vec!["específicamente".to_owned()]
                } else {
                    Vec::new()
                }
            }
        }
        let alpha: Vec<char> = "abcdefghijklmnopqrstuvwxyzáéíóúñ".chars().collect();
        let sugs: Vec<String> = suggestions(&CapFallbackEngine, "Especifícamente", &alpha)
            .into_iter()
            .map(|s| s.replacement)
            .collect();
        assert_eq!(sugs, vec!["Específicamente"]);
    }

    #[test]
    fn skips_tokens_in_known_multiword_phrase() {
        struct PhraseEngine;
        impl Engine for PhraseEngine {
            fn analyze(&self, _text: &str) -> Analysis {
                Analysis::default()
            }
            fn is_known(&self, word: &str) -> bool {
                matches!(word, "Google" | "y")
            }
            fn is_spelled_correctly(&self, word: &str) -> bool {
                // Simulate Morfologik accepting any digit-bearing string via `ignore_numbers`.
                self.is_known(word) || word.chars().any(char::is_numeric)
            }
            fn is_known_multiword(&self, phrase: &str) -> bool {
                matches!(phrase, "Google Maps" | "Britney Spears")
            }
            fn checks_two_letter_words(&self) -> bool {
                true
            }
        }
        let mk = |s: &str, start: usize| Token {
            text: s.to_owned(),
            span: Span {
                start,
                end: start + s.len(),
            },
            ..Default::default()
        };
        let analysis = Analysis {
            tokens: vec![
                mk("Google", 0),
                mk("Maps", 7),
                mk("y", 12),
                mk("Britney", 14),
                mk("Spears", 22),
                mk("y", 29),
                mk("Britney", 31),
                mk("y", 39),
                mk("cannto", 41),
                mk("37", 48),
            ],
        };
        let diags = spelling_diagnostics(&PhraseEngine, &analysis, ASCII_ALPHABET, "m", -10);
        let flagged: Vec<(usize, &str)> = diags
            .iter()
            .map(|d| {
                (
                    d.span.start,
                    analysis
                        .tokens
                        .iter()
                        .find(|t| t.span == d.span)
                        .unwrap()
                        .text
                        .as_str(),
                )
            })
            .collect();
        // `Google Maps` and `Britney Spears` are suppressed; standalone `Britney` and digit-adjacent
        // typo `cannto 37` are still flagged.
        assert_eq!(flagged, vec![(31, "Britney"), (41, "cannto")]);
    }

    #[test]
    fn capitalizes_sentence_start_suggestions() {
        struct SentStartEngine;
        impl Engine for SentStartEngine {
            fn analyze(&self, _text: &str) -> Analysis {
                Analysis::default()
            }
            fn is_known(&self, word: &str) -> bool {
                matches!(word, "because" | "Because")
            }
            fn is_spelled_correctly(&self, word: &str) -> bool {
                self.is_known(word)
            }
            fn checks_two_letter_words(&self) -> bool {
                true
            }
        }
        let sent_start = |pos: usize| Token {
            text: String::new(),
            span: Span {
                start: pos,
                end: pos,
            },
            tags: vec!["SENT_START".to_owned()],
            ..Default::default()
        };
        let w = |s: &str, start: usize| Token {
            text: s.to_owned(),
            span: Span {
                start,
                end: start + s.len(),
            },
            ..Default::default()
        };
        let analysis = Analysis {
            tokens: vec![sent_start(0), w("becuse", 0), w("becuse", 7)],
        };
        let diags = spelling_diagnostics(&SentStartEngine, &analysis, ASCII_ALPHABET, "m", -10);
        assert_eq!(diags.len(), 2);
        assert_eq!(diags[0].suggestions[0].replacement, "Because");
        assert_eq!(diags[1].suggestions[0].replacement, "because");

        let de_diags = spelling_diagnostics(
            &SentStartEngine,
            &analysis,
            "abcdefghijklmnopqrstuvwxyzäöüß",
            "m",
            -10,
        );
        assert_eq!(de_diags[0].suggestions[0].replacement, "because");
    }

    #[test]
    fn splits_a_prefix_and_scores_split_frequency() {
        struct SplitFreqEngine;
        impl Engine for SplitFreqEngine {
            fn analyze(&self, _text: &str) -> Analysis {
                Analysis::default()
            }
            fn is_known(&self, word: &str) -> bool {
                matches!(
                    word,
                    "a" | "lot"
                        | "alto"
                        | "up"
                        | "to"
                        | "unto"
                        | "in"
                        | "In"
                        | "order"
                        | "chance"
                        | "of"
                )
            }
            fn is_spelled_correctly(&self, word: &str) -> bool {
                self.is_known(word)
            }
            fn suggestion_frequency(&self, candidate: &str) -> i32 {
                match candidate {
                    "a" | "in" | "In" | "of" | "to" => 21,
                    "up" => 16,
                    "lot" | "order" | "chance" => 13,
                    "unto" => 10,
                    "alto" => 9,
                    "Insider" => 12,
                    _ => 0,
                }
            }
            fn fallback_suggestions(&self, word: &str) -> Vec<String> {
                if word == "Inorder" {
                    vec!["Insider".to_owned()]
                } else {
                    Vec::new()
                }
            }
            fn checks_two_letter_words(&self) -> bool {
                true
            }
        }
        let alpha: Vec<char> = ASCII_ALPHABET.chars().collect();
        let inorder: Vec<String> = suggestions(&SplitFreqEngine, "Inorder", &alpha)
            .into_iter()
            .map(|s| s.replacement)
            .collect();
        assert_eq!(inorder, vec!["In order"]);

        let alot: Vec<String> = suggestions(&SplitFreqEngine, "alot", &alpha)
            .into_iter()
            .map(|s| s.replacement)
            .collect();
        assert_eq!(alot[0], "a lot", "got {alot:?}");

        let upto: Vec<String> = suggestions(&SplitFreqEngine, "upto", &alpha)
            .into_iter()
            .map(|s| s.replacement)
            .collect();
        assert_eq!(upto[0], "up to", "got {upto:?}");
    }

    #[test]
    fn pure_splits_not_overridden_by_fallback() {
        struct SplitFallbackEngine;
        impl Engine for SplitFallbackEngine {
            fn analyze(&self, _text: &str) -> Analysis {
                unreachable!()
            }
            fn is_known(&self, word: &str) -> bool {
                matches!(word, "eco" | "certify" | "orig" | "only")
            }
            fn is_spelled_correctly(&self, word: &str) -> bool {
                self.is_known(word)
            }
            fn suggestion_frequency(&self, candidate: &str) -> i32 {
                match candidate {
                    "eco" => 7,
                    "certify" | "orig" | "only" => 12,
                    "original" => 18,
                    _ => 0,
                }
            }
            fn fallback_suggestions(&self, word: &str) -> Vec<String> {
                match word {
                    "ecocertify" => vec!["certify".to_owned()],
                    "origonly" => vec!["original".to_owned()],
                    _ => Vec::new(),
                }
            }
            fn checks_two_letter_words(&self) -> bool {
                true
            }
        }
        let alpha: Vec<char> = ASCII_ALPHABET.chars().collect();
        let eco: Vec<String> = suggestions(&SplitFallbackEngine, "ecocertify", &alpha)
            .into_iter()
            .map(|s| s.replacement)
            .collect();
        assert_eq!(eco, vec!["eco certify"], "got {eco:?}");

        let orig: Vec<String> = suggestions(&SplitFallbackEngine, "origonly", &alpha)
            .into_iter()
            .map(|s| s.replacement)
            .collect();
        assert_eq!(orig, vec!["orig only"], "got {orig:?}");
    }

    #[test]
    fn diacritic_edits_use_speller_and_shifts_beat_splits() {
        struct EsDiacriticEngine;
        impl Engine for EsDiacriticEngine {
            fn analyze(&self, _text: &str) -> Analysis {
                unreachable!()
            }
            fn is_known(&self, word: &str) -> bool {
                // Intentionally omit `Beyoncé`, `América`, `sintió`, `Además`, `murió` from POS FST
                // to verify tier-0 diacritic edits and shifts validate against `is_spelled_correctly`.
                matches!(
                    word,
                    "Bey" | "once" | "sin" | "tío" | "Chávez" | "Ademas" | "amerita"
                )
            }
            fn is_spelled_correctly(&self, word: &str) -> bool {
                self.is_known(word)
                    || matches!(word, "Beyoncé" | "América" | "sintió" | "Además" | "murió")
            }
            fn suggestion_frequency(&self, candidate: &str) -> i32 {
                match candidate {
                    "América" => 13,
                    "amerita" => 12,
                    "Además" => 16,
                    "murió" => 14,
                    "sintió" => 11,
                    "Chalés" => 7,
                    _ => 0,
                }
            }
            fn fallback_suggestions(&self, word: &str) -> Vec<String> {
                if word == "Chavez" {
                    vec!["Chalés".to_owned()]
                } else {
                    Vec::new()
                }
            }
            fn checks_two_letter_words(&self) -> bool {
                true
            }
        }
        let alpha: Vec<char> = "abcdefghijklmnopqrstuvwxyzáéíóúüñ".chars().collect();
        let top = |w: &str| {
            suggestions(&EsDiacriticEngine, w, &alpha)
                .into_iter()
                .map(|s| s.replacement)
                .collect::<Vec<_>>()
        };
        assert_eq!(top("Beyonce")[0], "Beyoncé");
        assert_eq!(top("Chavez")[0], "Chávez");
        assert_eq!(top("america")[0], "América");
        assert_eq!(top("sintío")[0], "sintió");
        assert_eq!(top("Adémas")[0], "Además");
        assert_eq!(top("murío")[0], "murió");
    }

    #[test]
    fn exact_case_variants_prefers_mixed_case_not_acronyms() {
        struct CaseVariantEngine;
        impl Engine for CaseVariantEngine {
            fn analyze(&self, _text: &str) -> Analysis {
                unreachable!()
            }
            fn is_known(&self, word: &str) -> bool {
                matches!(word, "steps" | "Last" | "YouTube" | "iPod")
            }
            fn is_spelled_correctly(&self, word: &str) -> bool {
                self.is_known(word) || matches!(word, "STAPS" | "LSAT")
            }
            fn suggestion_frequency(&self, candidate: &str) -> i32 {
                match candidate {
                    "steps" => 18,
                    "Last" => 19,
                    _ => 0,
                }
            }
            fn exact_case_variants(&self, word: &str) -> Vec<String> {
                match word {
                    "Youtube" | "youtube" => vec!["YouTube".to_owned()],
                    "ipod" => vec!["iPod".to_owned()],
                    "staps" => vec!["STAPS".to_owned()],
                    "Lsat" => vec!["LSAT".to_owned()],
                    _ => Vec::new(),
                }
            }
        }
        let alpha: Vec<char> = ASCII_ALPHABET.chars().collect();
        let top = |w: &str| {
            suggestions(&CaseVariantEngine, w, &alpha)
                .into_iter()
                .map(|s| s.replacement)
                .collect::<Vec<_>>()
        };
        assert_eq!(top("Youtube")[0], "YouTube");
        assert_eq!(top("youtube")[0], "YouTube");
        assert_eq!(top("ipod")[0], "iPod");
        assert_eq!(top("staps")[0], "steps");
        assert_eq!(top("Lsat")[0], "Last");
    }

    #[test]
    fn freq_0_cap_fallback_yields_to_frequent_edit1() {
        struct RareCapEngine;
        impl Engine for RareCapEngine {
            fn analyze(&self, _text: &str) -> Analysis {
                unreachable!()
            }
            fn is_known(&self, word: &str) -> bool {
                matches!(word, "Wil" | "will" | "Mus" | "muss" | "Haus" | "raus")
            }
            fn is_spelled_correctly(&self, word: &str) -> bool {
                self.is_known(word)
            }
            fn suggestion_frequency(&self, candidate: &str) -> i32 {
                match candidate {
                    "will" | "muss" => 22,
                    "Haus" => 18,
                    "raus" => 15,
                    _ => 0,
                }
            }
        }
        let alpha: Vec<char> = ASCII_ALPHABET.chars().collect();
        let top = |w: &str| {
            suggestions(&RareCapEngine, w, &alpha)
                .into_iter()
                .map(|s| s.replacement)
                .collect::<Vec<_>>()
        };
        assert_eq!(top("wil"), vec!["will", "Wil"]);
        assert_eq!(top("mus"), vec!["muss", "Mus"]);
        assert_eq!(top("haus")[0], "Haus");
    }

    #[test]
    fn latin_diacritics_checked_with_dedicated_speller() {
        struct DiacriticSpellEngine;
        impl Engine for DiacriticSpellEngine {
            fn analyze(&self, _text: &str) -> Analysis {
                Analysis::default()
            }
            fn is_known(&self, word: &str) -> bool {
                matches!(word, "Café" | "nació")
            }
            fn is_spelled_correctly(&self, word: &str) -> bool {
                self.is_known(word)
            }
            fn checks_two_letter_words(&self) -> bool {
                true
            }
            fn fallback_suggestions(&self, word: &str) -> Vec<String> {
                match word {
                    "Cáfe" => vec!["Café".to_owned()],
                    "nacìo" => vec!["nació".to_owned()],
                    _ => Vec::new(),
                }
            }
        }
        let de_alpha = "abcdefghijklmnopqrstuvwxyzäöüß";
        let es_alpha = "abcdefghijklmnopqrstuvwxyzáéíóúüñ";
        let mask_de = ascii_mask(&de_alpha.chars().collect::<Vec<_>>());
        assert!(!is_checkable_with_mask(
            "Cáfe",
            &de_alpha.chars().collect::<Vec<_>>(),
            &mask_de,
            2,
            false
        ));
        assert!(is_checkable_with_mask(
            "Cáfe",
            &de_alpha.chars().collect::<Vec<_>>(),
            &mask_de,
            2,
            true
        ));
        let cafe = suggestions(
            &DiacriticSpellEngine,
            "Cáfe",
            &de_alpha.chars().collect::<Vec<_>>(),
        );
        assert_eq!(cafe[0].replacement, "Café");
        let nacio = suggestions(
            &DiacriticSpellEngine,
            "nacìo",
            &es_alpha.chars().collect::<Vec<_>>(),
        );
        assert_eq!(nacio[0].replacement, "nació");
    }

    #[test]
    fn nfd_latin_word_prefers_nfc_over_stripped_ascii() {
        struct NfdEngine;
        impl Engine for NfdEngine {
            fn analyze(&self, _text: &str) -> Analysis {
                Analysis::default()
            }
            fn is_known(&self, word: &str) -> bool {
                matches!(word, "más" | "mas" | "Él" | "El" | "está" | "esta")
            }
            fn is_spelled_correctly(&self, word: &str) -> bool {
                self.is_known(word)
            }
            fn checks_two_letter_words(&self) -> bool {
                true
            }
        }
        let alpha: Vec<char> = "abcdefghijklmnopqrstuvwxyzáéíóúüñ".chars().collect();
        let top = |w: &str| {
            suggestions(&NfdEngine, w, &alpha)
                .into_iter()
                .map(|s| s.replacement)
                .collect::<Vec<_>>()
        };
        assert_eq!(top("ma\u{0301}s")[0], "más");
        assert_eq!(top("E\u{0301}l")[0], "Él");
        assert_eq!(top("esta\u{0301}")[0], "está");
    }

    #[test]
    fn skips_file_extensions_hash_directives_and_snake_case() {
        struct SimpleEngine;
        impl Engine for SimpleEngine {
            fn analyze(&self, _text: &str) -> Analysis {
                Analysis::default()
            }
            fn is_known(&self, word: &str) -> bool {
                matches!(word, "See" | "and" | "or" | "harmlos" | "data")
            }
            fn is_spelled_correctly(&self, word: &str) -> bool {
                self.is_known(word)
            }
            fn checks_two_letter_words(&self) -> bool {
                true
            }
        }
        let tok = |text: &str, start: usize| crate::Token {
            text: text.to_owned(),
            span: Span {
                start,
                end: start + text.len(),
            },
            ..crate::Token::default()
        };
        let analysis = Analysis {
            tokens: vec![
                tok("harmlos", 0),
                tok(".", 7),
                tok("txt", 8),
                tok("#", 12),
                tok("cs", 13),
                tok("aufnahme", 16),
                tok("_", 24),
                tok("datei", 25),
                tok("recieve", 31),
            ],
        };
        let diags = spelling_diagnostics(&SimpleEngine, &analysis, ASCII_ALPHABET, "typo", 0);
        assert_eq!(diags.len(), 1, "{diags:?}");
        assert_eq!(diags[0].span, Span { start: 31, end: 38 });
    }
}
