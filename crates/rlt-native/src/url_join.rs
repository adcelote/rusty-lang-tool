//! Email and URL token joining matching LanguageTool v6.8 `WordTokenizer.joinEMailsAndUrls`.
//!
//! Each tokenizer (`en`, `de`, `es`) splits punctuation eagerly so `foo@bar.com` becomes
//! `["foo@bar", ".", "com"]` (or `["foo", "@", "bar", ".", "com"]`) and `https://a.org/b`
//! becomes `["https", ":", "/", "/", "a", ".", "org", "/", "b"]`. Passing each maximal
//! whitespace-free run of tokens through [`join_emails`] and then [`join_urls`] merges those
//! fragments back into a single token with the outer span while preserving sentence-trailing
//! punctuation and unmatched delimiters.

use std::sync::LazyLock;

use regex::Regex;
use rlt_core::{Span, Token};

/// Regex corresponding to LT's `WordTokenizer.E_MAIL`:
/// `(?<!:)@?\b[a-zA-Z0-9.!#$%&'*+/=?^_`{|}~-]+@((\[[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\])|(([a-zA-Z\-0-9]+\.)+[a-zA-Z]{2,}))\b`.
/// Rust's `regex` crate has no look-behind, so the `(?<!:)` check is enforced in [`join_emails_run`].
static EMAIL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"@?\b[a-zA-Z0-9.!#$%&'*+/=?^_`{|}~-]+@((\[[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\])|(([a-zA-Z0-9-]+\.)+[a-zA-Z]{2,}))\b",
    )
    .expect("valid static email regex")
});

/// Merge email and URL token sequences in `out[start_idx..]` inside the enclosing sentence ending
/// at byte offset `sentence_end`.
pub(crate) fn join_emails_and_urls(sentence_end: usize, out: &mut Vec<Token>, start_idx: usize) {
    if out.len() <= start_idx {
        return;
    }
    let tail = out.split_off(start_idx);
    let mut i = 0;
    while i < tail.len() {
        let lo = i;
        i += 1;
        while i < tail.len() && tail[i - 1].span.end == tail[i].span.start {
            i += 1;
        }
        let run = tail[lo..i].to_vec();
        let has_trailing_ws = run.last().is_some_and(|t| t.span.end < sentence_end);
        let after_email = join_emails_run(run);
        let mut after_url = join_urls_run(after_email, has_trailing_ws);
        out.append(&mut after_url);
    }
}

fn join_emails_run(run: Vec<Token>) -> Vec<Token> {
    if run.len() <= 1 {
        return run;
    }
    let mut joined = String::with_capacity(run.iter().map(|t| t.text.len()).sum());
    for tok in &run {
        joined.push_str(&tok.text);
    }
    if !joined.contains('@') {
        return run;
    }

    let mut matches: Vec<(usize, usize)> = Vec::new();
    let mut search_from = 0;
    while search_from < joined.len() {
        let Some(m) = EMAIL_RE.find_at(&joined, search_from) else {
            break;
        };
        if m.start() > 0 && joined.as_bytes()[m.start() - 1] == b':' {
            // `(?<!:)` guard: skip matches preceded by `:`. If the match started with an optional
            // `@`, retrying right after `@` can still match `user@domain` after `x:@`.
            if joined[m.start()..].starts_with('@') {
                search_from = m.start() + 1;
            } else {
                search_from = m.end();
            }
            continue;
        }
        matches.push((m.start(), m.end()));
        search_from = m.end();
    }

    if matches.is_empty() {
        return run;
    }

    let mut result = Vec::with_capacity(run.len());
    let mut tok_idx = 0usize;
    let mut char_pos = 0usize;
    let mut match_idx = 0usize;

    while tok_idx < run.len() && match_idx < matches.len() {
        let (m_start, m_end) = matches[match_idx];
        while tok_idx < run.len() && char_pos < m_end {
            let tok_len = run[tok_idx].text.len();
            if char_pos < m_start {
                result.push(run[tok_idx].clone());
                if char_pos + tok_len > m_start {
                    char_pos += tok_len;
                    tok_idx += 1;
                    break;
                }
            } else if char_pos == m_start {
                // Consume all tokens covered by `[m_start..m_end]`. If a token extends past
                // `m_end` (e.g. a German hyphenated suffix `-uk`), trim/emit only if on boundary;
                // otherwise mirror LT and emit the matched text up to `m_end` while advancing span.
                let first_span_start = run[tok_idx].span.start;
                let mut last_idx = tok_idx;
                let mut end_pos = char_pos + tok_len;
                while last_idx + 1 < run.len() && end_pos < m_end {
                    last_idx += 1;
                    end_pos += run[last_idx].text.len();
                }
                let span_end = if end_pos == m_end {
                    run[last_idx].span.end
                } else {
                    (first_span_start + (m_end - m_start)).min(run[last_idx].span.end)
                };
                result.push(Token {
                    text: joined[m_start..m_end].to_owned(),
                    span: Span {
                        start: first_span_start,
                        end: span_end,
                    },
                    tags: Vec::new(),
                    lemmas: Vec::new(),
                    chunks: None,
                    immunized: false,
                    ignore_spelling: false,
                });
                char_pos = end_pos;
                tok_idx = last_idx + 1;
                break;
            }
            char_pos += tok_len;
            tok_idx += 1;
        }
        match_idx += 1;
    }

    while tok_idx < run.len() {
        result.push(run[tok_idx].clone());
        tok_idx += 1;
    }
    result
}

fn is_protocol(s: &str) -> bool {
    matches!(s, "http" | "https" | "ftp")
}

fn is_domain_chars(s: &str) -> bool {
    let bytes = s.as_bytes();
    bytes.len() >= 2
        && bytes[0].is_ascii_alphanumeric()
        && bytes[1..]
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || b == b'-')
}

/// Matches LT's `WordTokenizer.URL_CHARS`: `[a-zA-ZÄÖÜäöü0-9/%$-_.+!*'(),?#~]+`.
/// Note Java's regex engine interprets `$-_` inside a character class as ASCII `0x24..=0x5F`.
fn is_url_chars(s: &str) -> bool {
    !s.is_empty()
        && s.chars().all(|c| {
            matches!(c, '!' | '#' | '~' | 'Ä' | 'Ö' | 'Ü' | 'ä' | 'ö' | 'ü')
                || (c.is_ascii() && (b'$'..=b'z').contains(&(c as u8)) && c != '`')
        })
}

fn url_starts_at(tokens: &[Token], idx: usize) -> bool {
    let tok = &tokens[idx].text;
    if is_protocol(tok)
        && idx + 3 < tokens.len()
        && tokens[idx + 1].text == ":"
        && tokens[idx + 2].text == "/"
        && tokens[idx + 3].text == "/"
    {
        return true;
    }
    if idx + 1 < tokens.len() && tok == "www" && tokens[idx + 1].text == "." {
        return true;
    }
    if idx + 3 < tokens.len()
        && tokens[idx + 1].text == "."
        && tokens[idx + 3].text == "/"
        && is_domain_chars(tok)
        && is_domain_chars(&tokens[idx + 2].text)
    {
        return true;
    }
    if idx + 5 < tokens.len()
        && tokens[idx + 1].text == "."
        && tokens[idx + 3].text == "."
        && tokens[idx + 5].text == "/"
        && is_domain_chars(tok)
        && is_domain_chars(&tokens[idx + 2].text)
        && is_domain_chars(&tokens[idx + 4].text)
    {
        return true;
    }
    false
}

fn url_ends_at(
    tokens: &[Token],
    idx: usize,
    opening_char: Option<&str>,
    has_trailing_ws: bool,
) -> bool {
    let tok = tokens[idx].text.as_str();
    if tok == ")" || tok == "]" {
        return true;
    }
    let has_next_in_sentence = idx + 1 < tokens.len() || has_trailing_ws;
    if has_next_in_sentence {
        let next_is_boundary = if idx + 1 < tokens.len() {
            matches!(
                tokens[idx + 1].text.as_str(),
                "\"" | "»" | "«" | "‘" | "’" | "“" | "”" | "'" | "."
            )
        } else {
            // Followed by whitespace inside the sentence.
            true
        };
        if next_is_boundary
            && (matches!(tok, "." | "," | ";" | ":" | "!" | "?") || Some(tok) == opening_char)
        {
            return true;
        }
        return !is_url_chars(tok);
    }
    !is_url_chars(tok) || tok == "." || Some(tok) == opening_char
}

fn flush_url(out: &mut Vec<Token>, run: &[Token], start: usize, end_exclusive: usize) {
    let slice = &run[start..end_exclusive];
    let mut text = String::with_capacity(slice.iter().map(|t| t.text.len()).sum());
    for tok in slice {
        text.push_str(&tok.text);
    }
    out.push(Token {
        text,
        span: Span {
            start: slice[0].span.start,
            end: slice[slice.len() - 1].span.end,
        },
        tags: Vec::new(),
        lemmas: Vec::new(),
        chunks: None,
        immunized: false,
        ignore_spelling: false,
    });
}

fn join_urls_run(run: Vec<Token>, has_trailing_ws: bool) -> Vec<Token> {
    if run.len() <= 1 {
        return run;
    }
    let mut out = Vec::with_capacity(run.len());
    let mut url_start: Option<usize> = None;
    let mut opening_char: Option<&str> = None;

    for i in 0..run.len() {
        if url_start.is_none() && url_starts_at(&run, i) {
            url_start = Some(i);
            opening_char = i.checked_sub(1).map(|p| run[p].text.as_str());
        } else if let Some(start) = url_start {
            if url_ends_at(&run, i, opening_char, has_trailing_ws) {
                flush_url(&mut out, &run, start, i);
                url_start = None;
                opening_char = None;
                out.push(run[i].clone());
            }
        } else {
            out.push(run[i].clone());
        }
    }

    if let Some(start) = url_start {
        flush_url(&mut out, &run, start, run.len());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(text: &str, start: usize) -> Token {
        Token {
            text: text.to_owned(),
            span: Span {
                start,
                end: start + text.len(),
            },
            tags: Vec::new(),
            lemmas: Vec::new(),
            chunks: None,
            immunized: false,
            ignore_spelling: false,
        }
    }

    fn run_join(sentence: &str, pieces: &[(&str, usize)]) -> Vec<(usize, usize, String)> {
        let mut out: Vec<Token> = pieces.iter().map(|&(s, pos)| tok(s, pos)).collect();
        join_emails_and_urls(sentence.len(), &mut out, 0);
        out.into_iter()
            .map(|t| (t.span.start, t.span.end, t.text))
            .collect()
    }

    #[test]
    fn joins_emails_and_respects_colon_guard() {
        let s = "foo@bar.de mailto:a@b.de x:@u@v.es";
        let pieces = [
            ("foo@bar", 0),
            (".", 7),
            ("de", 8),
            ("mailto", 11),
            (":", 17),
            ("a@b", 18),
            (".", 21),
            ("de", 22),
            ("x", 25),
            (":", 26),
            ("@u@v", 27),
            (".", 31),
            ("es", 32),
        ];
        assert_eq!(
            run_join(s, &pieces),
            vec![
                (0, 10, "foo@bar.de".to_owned()),
                (11, 17, "mailto".to_owned()),
                (17, 18, ":".to_owned()),
                (18, 21, "a@b".to_owned()),
                (21, 22, ".".to_owned()),
                (22, 24, "de".to_owned()),
                (25, 26, "x".to_owned()),
                (26, 27, ":".to_owned()),
                (27, 31, "@u@v".to_owned()),
                (31, 32, ".".to_owned()),
                (32, 34, "es".to_owned()),
            ]
        );
    }

    #[test]
    fn joins_urls_and_handles_parens_quotes_and_trailing_punct() {
        let s1 = "https://a.de/x?k=1.";
        let p1 = [
            ("https", 0),
            (":", 5),
            ("/", 6),
            ("/", 7),
            ("a", 8),
            (".", 9),
            ("de", 10),
            ("/", 12),
            ("x", 13),
            ("?", 14),
            ("k", 15),
            ("=", 16),
            ("1", 17),
            (".", 18),
        ];
        assert_eq!(
            run_join(s1, &p1),
            vec![
                (0, 18, "https://a.de/x?k=1".to_owned()),
                (18, 19, ".".to_owned()),
            ]
        );

        let s2 = "(https://a.de/x)";
        let p2 = [
            ("(", 0),
            ("https", 1),
            (":", 6),
            ("/", 7),
            ("/", 8),
            ("a", 9),
            (".", 10),
            ("de", 11),
            ("/", 13),
            ("x", 14),
            (")", 15),
        ];
        assert_eq!(
            run_join(s2, &p2),
            vec![
                (0, 1, "(".to_owned()),
                (1, 15, "https://a.de/x".to_owned()),
                (15, 16, ")".to_owned()),
            ]
        );

        let s3 = "'https://a.de/x'";
        let p3 = [
            ("'", 0),
            ("https", 1),
            (":", 6),
            ("/", 7),
            ("/", 8),
            ("a", 9),
            (".", 10),
            ("de", 11),
            ("/", 13),
            ("x", 14),
            ("'", 15),
        ];
        assert_eq!(
            run_join(s3, &p3),
            vec![
                (0, 1, "'".to_owned()),
                (1, 15, "https://a.de/x".to_owned()),
                (15, 16, "'".to_owned()),
            ]
        );

        let s4 = "www.example.com/a, next";
        let p4 = [
            ("www", 0),
            (".", 3),
            ("example", 4),
            (".", 11),
            ("com", 12),
            ("/", 15),
            ("a", 16),
            (",", 17),
            ("next", 19),
        ];
        assert_eq!(
            run_join(s4, &p4),
            vec![
                (0, 17, "www.example.com/a".to_owned()),
                (17, 18, ",".to_owned()),
                (19, 23, "next".to_owned()),
            ]
        );
    }
}
