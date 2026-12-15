//! Spanish word tokenizer matching LanguageTool v6.8 `SpanishWordTokenizer`.
//!
//! Mirrors `SpanishWordTokenizer`: preserves decimal separators (`1.5`, `1,5`) and ordinal periods
//! (`1.º`, `2.a`, `1.er`) inside numeric tokens, scans `SpanishWordTokenizer.tokenizerPattern`,
//! keeps hyphenated words whole only when known to `SpanishTagger` (or one of the six fixed
//! scientific/company exemptions), attaches variation selectors, normalizes typographic apostrophes,
//! and joins emails and URLs via [`crate::url_join::join_emails_and_urls`].

use std::sync::LazyLock;

use regex::Regex;
use rlt_core::{Span, Token};
use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};

static DECIMAL_POINT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[0-9]\.[0-9]").expect("valid decimal point regex"));
static DECIMAL_COMMA_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[0-9],[0-9]").expect("valid decimal comma regex"));
static ORDINAL_POINT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b[0-9]+\.(?:º|ª|o|a|er|os|as)\b").expect("valid ordinal regex")
});

const KEEP_WHOLE: [&str; 6] = [
    "mers-cov",
    "mcgraw-hill",
    "sars-cov-2",
    "sars-cov",
    "ph-metre",
    "ph-metres",
];

fn is_word_char(c: char) -> bool {
    matches!(
        c,
        '§' | '©'
            | '@'
            | '€'
            | '£'
            | '$'
            | '_'
            | '·'
            | '-'
            | '\u{2010}'
            | '\u{2011}'
            | '\u{0300}'..='\u{036F}'
            | '¨'
            | '\u{2070}'..='\u{209F}'
            | '°'
            | '%'
            | '‰'
            | '‱'
            | '&'
            | '\u{FFFD}'
            | '\u{00AD}'
            | '¬'
    ) || c.is_ascii_digit()
        || c.general_category_group() == GeneralCategoryGroup::Letter
}

fn is_ws_boundary(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{200B}' | '\u{FEFF}')
}

fn mark_preserved_punct(sentence: &str) -> Vec<usize> {
    if !sentence.contains(['.', ',']) {
        return Vec::new();
    }
    let mut dots_and_commas = Vec::new();
    for m in DECIMAL_POINT_RE.find_iter(sentence) {
        dots_and_commas.push(m.start() + 1);
    }
    for m in DECIMAL_COMMA_RE.find_iter(sentence) {
        dots_and_commas.push(m.start() + 1);
    }
    for m in ORDINAL_POINT_RE.find_iter(sentence) {
        if let Some(rel) = sentence[m.start()..m.end()].find('.') {
            dots_and_commas.push(m.start() + rel);
        }
    }
    dots_and_commas.sort_unstable();
    dots_and_commas.dedup();
    dots_and_commas
}

fn normalize_text(raw: &str) -> String {
    let mut s: String = raw
        .chars()
        .map(|c| {
            if c == '\u{2010}' || c == '\u{2011}' {
                '-'
            } else {
                c
            }
        })
        .collect();
    if s.chars().nth(1).is_some() && s.contains('’') {
        s = s.replace('’', "'");
    }
    s
}

fn words_to_add(
    sentence: &str,
    start: usize,
    end: usize,
    base: usize,
    is_tagged: &dyn Fn(&str) -> bool,
    out: &mut Vec<Token>,
) {
    let raw = &sentence[start..end];
    if raw.is_empty() {
        return;
    }
    let has_dash = raw.contains(['-', '\u{2010}', '\u{2011}']);
    if !has_dash {
        out.push(Token {
            text: normalize_text(raw),
            span: Span {
                start: base + start,
                end: base + end,
            },
            tags: Vec::new(),
            lemmas: Vec::new(),
            chunks: None,
            immunized: false,
            ignore_spelling: false,
        });
        return;
    }

    let lookup: String = raw
        .chars()
        .filter(|&c| c != '\u{00AD}')
        .map(|c| match c {
            '\u{2010}' | '\u{2011}' => '-',
            '’' => '\'',
            _ => c,
        })
        .collect();

    if is_tagged(&lookup)
        || KEEP_WHOLE
            .iter()
            .any(|k| rlt_core::fold_case(k).eq(rlt_core::fold_case(&lookup)))
    {
        out.push(Token {
            text: normalize_text(raw),
            span: Span {
                start: base + start,
                end: base + end,
            },
            tags: Vec::new(),
            lemmas: Vec::new(),
            chunks: None,
            immunized: false,
            ignore_spelling: false,
        });
        return;
    }

    // Unknown hyphenated form: `StringTokenizer(s, "-", true)` splits at hyphens and keeps `-`.
    let mut piece = 0;
    for (i, c) in raw.char_indices() {
        if matches!(c, '-' | '\u{2010}' | '\u{2011}') {
            if piece < i {
                out.push(Token {
                    text: normalize_text(&raw[piece..i]),
                    span: Span {
                        start: base + start + piece,
                        end: base + start + i,
                    },
                    tags: Vec::new(),
                    lemmas: Vec::new(),
                    chunks: None,
                    immunized: false,
                    ignore_spelling: false,
                });
            }
            out.push(Token {
                text: "-".to_owned(),
                span: Span {
                    start: base + start + i,
                    end: base + start + i + c.len_utf8(),
                },
                tags: Vec::new(),
                lemmas: Vec::new(),
                chunks: None,
                immunized: false,
                ignore_spelling: false,
            });
            piece = i + c.len_utf8();
        }
    }
    if piece < raw.len() {
        out.push(Token {
            text: normalize_text(&raw[piece..]),
            span: Span {
                start: base + start + piece,
                end: base + end,
            },
            tags: Vec::new(),
            lemmas: Vec::new(),
            chunks: None,
            immunized: false,
            ignore_spelling: false,
        });
    }
}

/// Tokenize a single Spanish sentence slice (`sentence`), offset by `base` bytes into the outer text,
/// appending tokens to `out`.
pub(crate) fn tokenize(
    sentence: &str,
    base: usize,
    is_tagged: &dyn Fn(&str) -> bool,
    out: &mut Vec<Token>,
) {
    let start_idx = out.len();
    let preserved = mark_preserved_punct(sentence);

    let mut word_start: Option<usize> = None;
    for (i, c) in sentence.char_indices() {
        if is_word_char(c) || preserved.binary_search(&i).is_ok() {
            word_start.get_or_insert(i);
            continue;
        }
        if let Some(s) = word_start.take() {
            words_to_add(sentence, s, i, base, is_tagged, out);
        }
        if is_ws_boundary(c) {
            continue;
        }
        if ('\u{FE00}'..='\u{FE0F}').contains(&c) {
            if let Some(last) = out.last_mut().filter(|t| t.span.end == base + i) {
                last.span.end += c.len_utf8();
                last.text.push(c);
                continue;
            }
        }
        out.push(Token {
            text: sentence[i..i + c.len_utf8()].to_owned(),
            span: Span {
                start: base + i,
                end: base + i + c.len_utf8(),
            },
            tags: Vec::new(),
            lemmas: Vec::new(),
            chunks: None,
            immunized: false,
            ignore_spelling: false,
        });
    }
    if let Some(s) = word_start {
        words_to_add(sentence, s, sentence.len(), base, is_tagged, out);
    }

    for k in start_idx..out.len() {
        if out[k].text == "’" {
            let prev_ld = k > start_idx
                && (out[k - 1].text.eq_ignore_ascii_case("l")
                    || out[k - 1].text.eq_ignore_ascii_case("d"));
            let next_s = k + 1 < out.len() && out[k + 1].text.eq_ignore_ascii_case("s");
            if prev_ld || next_s {
                "'".clone_into(&mut out[k].text);
            }
        }
    }

    crate::url_join::join_emails_and_urls(base + sentence.len(), out, start_idx);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn surfaces(text: &str, known: &[&str]) -> Vec<(usize, usize, String)> {
        let mut out = Vec::new();
        tokenize(text, 0, &|w| known.contains(&w), &mut out);
        out.into_iter()
            .map(|t| (t.span.start, t.span.end, t.text))
            .collect()
    }

    #[test]
    fn preserves_decimals_and_ordinals() {
        assert_eq!(
            surfaces("Cuesta 12,50 € el 1.º día y 3.14 veces.", &[]),
            vec![
                (0, 6, "Cuesta".to_owned()),
                (7, 12, "12,50".to_owned()),
                (13, 16, "€".to_owned()),
                (17, 19, "el".to_owned()),
                (20, 24, "1.º".to_owned()),
                (25, 29, "día".to_owned()),
                (30, 31, "y".to_owned()),
                (32, 36, "3.14".to_owned()),
                (37, 42, "veces".to_owned()),
                (42, 43, ".".to_owned()),
            ]
        );
    }

    #[test]
    fn hyphenated_splits_unknown_and_keeps_known_or_exempt() {
        assert_eq!(
            surfaces(
                "sars-cov-2 y físico-químico y algo-desconocido",
                &["físico-químico"]
            ),
            vec![
                (0, 10, "sars-cov-2".to_owned()),
                (11, 12, "y".to_owned()),
                (13, 29, "físico-químico".to_owned()),
                (30, 31, "y".to_owned()),
                (32, 36, "algo".to_owned()),
                (36, 37, "-".to_owned()),
                (37, 48, "desconocido".to_owned()),
            ]
        );
    }

    #[test]
    fn joins_spanish_emails_and_urls() {
        assert_eq!(
            surfaces(
                "Escribe a ana@ejemplo.es o mira https://ejemplo.es/hola.",
                &[]
            ),
            vec![
                (0, 7, "Escribe".to_owned()),
                (8, 9, "a".to_owned()),
                (10, 24, "ana@ejemplo.es".to_owned()),
                (25, 26, "o".to_owned()),
                (27, 31, "mira".to_owned()),
                (32, 55, "https://ejemplo.es/hola".to_owned()),
                (55, 56, ".".to_owned()),
            ]
        );
    }

    #[test]
    fn normalizes_curly_apostrophes_adjacent_to_l_d_or_s() {
        assert_eq!(
            surfaces("l’home d’or x’s x’y", &[]),
            vec![
                (0, 1, "l".to_owned()),
                (1, 4, "'".to_owned()),
                (4, 8, "home".to_owned()),
                (9, 10, "d".to_owned()),
                (10, 13, "'".to_owned()),
                (13, 15, "or".to_owned()),
                (16, 17, "x".to_owned()),
                (17, 20, "'".to_owned()),
                (20, 21, "s".to_owned()),
                (22, 23, "x".to_owned()),
                (23, 26, "’".to_owned()),
                (26, 27, "y".to_owned()),
            ]
        );
    }
}
