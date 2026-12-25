//! Paket C — cross-language LanguageTool 6.8 Java base rules.
//!
//! Covers:
//! - `UPPERCASE_SENTENCE_START` (`UppercaseSentenceStartRule`)
//! - `ENGLISH_WORD_REPEAT_RULE` / `GERMAN_WORD_REPEAT_RULE` / `SPANISH_WORD_REPEAT_RULE`
//! - `COMMA_PARENTHESIS_WHITESPACE` (`CommaWhitespaceRule` + `GermanCommaWhitespaceRule`)
//! - `DOUBLE_PUNCTUATION` / `DE_DOUBLE_PUNCTUATION` (`DoublePunctuationRule`)
//! - `EN_UNPAIRED_BRACKETS` / `UNPAIRED_BRACKETS` (de) / `ES_UNPAIRED_BRACKETS`
//! - `EN_UNPAIRED_QUOTES` / `DE_UNPAIRED_QUOTES`
//! - `DE_SIMPLE_REPLACE` / `EN_SIMPLE_REPLACE` / `ES_SIMPLE_REPLACE_SIMPLE`

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use regex::Regex;
use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};

use super::{RuleCtx, has_ws_before, is_sent_start, is_url_or_email};
use crate::string_tools::{is_all_uppercase, is_not_all_lowercase, uppercase_first_char};
use crate::{Diagnostic, Span, Token, fold_case};

// ---------------------------------------------------------------------------
// UPPERCASE_SENTENCE_START
// ---------------------------------------------------------------------------

const QUOTE_STARTS: &[&str] = &[
    "\"", "'", "„", "“", "”", "«", "»", "‘", "’", "‚", "‹", "›", "(", "[", "{", "¡", "¿",
];

fn is_quote_start(s: &str) -> bool {
    QUOTE_STARTS.contains(&s)
}

fn is_sentence_end_tok(s: &str) -> bool {
    matches!(s, "." | "?" | "!" | "…")
}

fn uppercase_msg(lang: &str) -> &'static str {
    match lang {
        "de" => "Dieser Satz fängt nicht mit einem großgeschriebenen Wort an.",
        "es" => "Esta frase no empieza con mayúscula.",
        _ => "This sentence does not start with an uppercase letter.",
    }
}

fn is_german_sentence_start_exception(tokens: &[Token], idx: usize) -> bool {
    let tok = &tokens[idx].text;
    matches!(
        tok.as_str(),
        "z" | "b" | "d" | "h" | "u" | "a" | "s" | "vgl"
    ) && tokens.get(idx + 1).is_some_and(|n| n.text == ".")
}

fn is_spanish_sentence_start_exception(tokens: &[Token], idx: usize) -> bool {
    let tok = &tokens[idx].text;
    matches!(tok.as_str(), "p" | "ej" | "etc" | "núm" | "n" | "vs")
        && tokens.get(idx + 1).is_some_and(|n| n.text == ".")
}

fn ends_with_abbrev_dot(lang: &str, sent: &[Token]) -> bool {
    let len = sent.len();
    if len < 2 || sent[len - 1].text != "." {
        return false;
    }
    let prev = sent[len - 2].text.as_str();
    let prev_l: String = fold_case(prev).collect();
    if lang == "de" {
        if matches!(
            prev_l.as_str(),
            "z" | "b"
                | "d"
                | "h"
                | "u"
                | "a"
                | "s"
                | "v"
                | "o"
                | "vgl"
                | "usw"
                | "bzw"
                | "ca"
                | "dr"
                | "prof"
                | "nr"
                | "abs"
                | "etc"
                | "inkl"
                | "evtl"
                | "ggf"
                | "bspw"
                | "mind"
                | "max"
                | "mio"
                | "mrd"
                | "std"
                | "str"
                | "tel"
                | "co"
                | "inc"
                | "jr"
                | "sr"
                | "st"
                | "vs"
        ) {
            return true;
        }
        // Single-letter abbreviation followed by dot (`z. B.`)
        if prev.chars().count() == 1 && prev.chars().all(char::is_alphabetic) {
            return true;
        }
    } else if lang == "en" {
        if matches!(
            prev_l.as_str(),
            "al" | "approx"
                | "cf"
                | "ch"
                | "dept"
                | "dr"
                | "ed"
                | "eds"
                | "eq"
                | "eqs"
                | "etc"
                | "fig"
                | "figs"
                | "inc"
                | "jr"
                | "mr"
                | "mrs"
                | "ms"
                | "no"
                | "nos"
                | "p"
                | "pp"
                | "prof"
                | "ref"
                | "refs"
                | "rev"
                | "sec"
                | "sect"
                | "sr"
                | "st"
                | "tab"
                | "vol"
                | "vs"
        ) {
            return true;
        }
        // Single-letter dotted abbreviation (`e. g.`, `i.i.d.`, `r.h.s.`)
        if prev.chars().count() == 1 && prev.chars().all(char::is_alphabetic) {
            return true;
        }
    } else if lang == "es"
        && matches!(
            prev_l.as_str(),
            "ej" | "etc" | "núm" | "p" | "pp" | "vs" | "sr" | "sra" | "dr" | "dra" | "st"
        )
    {
        return true;
    }
    false
}

/// LT 6.8 `UppercaseSentenceStartRule` across `de`, `en`, `es`.
pub(crate) fn uppercase_sentence_start(ctx: &RuleCtx<'_>, out: &mut Vec<Diagnostic>) {
    let mut last_sent_end: Option<String> = None;
    let mut prev_ended_with_digit_dot = false;
    let mut prev_ended_with_abbrev = false;

    for (s_idx, range) in ctx.sentences.iter().enumerate() {
        let sent = &ctx.tokens[range.clone()];
        if sent.len() < 2 {
            continue;
        }
        let skip = prev_ended_with_digit_dot
            || prev_ended_with_abbrev
            || last_sent_end
                .as_deref()
                .is_some_and(|p| matches!(p, "," | ";" | ":") || !is_sentence_end_tok(p))
            || (s_idx > 0
                && last_sent_end
                    .as_deref()
                    .is_some_and(|p| !is_sentence_end_tok(p)));

        check_sentence_start_token(ctx, sent, skip, last_sent_end.as_deref(), out);

        let sent_text = ctx
            .text
            .get(sent.first().map_or(0, |t| t.span.start)..sent.last().map_or(0, |t| t.span.end))
            .unwrap_or_default();
        let mut last_tok = sent.last().map(|t| t.text.as_str()).unwrap_or_default();
        if sent.len() >= 2 && (is_quote_start(last_tok) || last_tok == "—") {
            last_tok = sent[sent.len() - 2].text.as_str();
        }
        if !sent_text.replace('\u{00a0}', " ").trim().is_empty() {
            last_sent_end = Some(last_tok.to_owned());
        }
        prev_ended_with_abbrev = ends_with_abbrev_dot(ctx.lang, sent);
        prev_ended_with_digit_dot = matches!(
            sent.iter().rev().find(|t| !t.text.is_empty()),
            Some(t) if t.text == "."
                && sent.len() >= 2
                && sent[sent.len() - 2]
                    .text
                    .chars()
                    .all(|c| c.is_ascii_digit())
        );
    }
}

fn check_sentence_start_token(
    ctx: &RuleCtx<'_>,
    sent: &[Token],
    skip: bool,
    last_sent_end: Option<&str>,
    out: &mut Vec<Diagnostic>,
) {
    if skip {
        return;
    }
    let mut idx = 0;
    while idx < sent.len() && is_sent_start(&sent[idx]) {
        idx += 1;
    }
    let Some(first_tok) = sent.get(idx) else {
        return;
    };
    let first_raw = first_tok.text.as_str();
    if idx + 1 < sent.len() && is_quote_start(first_raw) {
        idx += 1;
    }
    let Some(tok) = sent.get(idx) else {
        return;
    };
    let word = tok.text.as_str();
    let next_text = sent.get(idx + 1).map(|t| t.text.as_str());
    let valid_candidate = !tok.immunized
        && !word.is_empty()
        && !word.chars().any(char::is_numeric)
        && !is_not_all_lowercase(word)
        && !is_all_uppercase(word)
        && word.chars().next().is_some_and(char::is_alphabetic)
        && !is_url_or_email(word)
        && !(word.chars().count() == 1 && matches!(next_text, Some("." | ")")))
        && !(first_raw == "("
            && next_text == Some(")")
            && matches!(
                word,
                "ii" | "iii" | "iv" | "vi" | "vii" | "viii" | "ix" | "xi" | "xii"
            ))
        && !(word == "i" && ctx.lang == "en" && matches!(next_text, Some("'" | "’")))
        && !(ctx.lang == "de" && is_german_sentence_start_exception(sent, idx))
        && !(ctx.lang == "es" && is_spanish_sentence_start_exception(sent, idx));
    if !valid_candidate {
        return;
    }
    let starts_with_ellipsis = first_raw == "…"
        || first_raw == "..."
        || (first_raw == "." && sent.get(1).is_some_and(|t| t.text == "."));
    let preceded_by_three_dots = idx >= 3
        && sent[idx - 1].text == "."
        && sent[idx - 2].text == "."
        && sent[idx - 3].text == ".";
    if starts_with_ellipsis || preceded_by_three_dots || last_sent_end == Some("…") {
        return;
    }
    let looks_like_domain = next_text == Some(".")
        && sent
            .get(idx + 2)
            .is_some_and(|t| t.span.start == sent[idx + 1].span.end);
    let lower_word: String = fold_case(word).collect();
    if !looks_like_domain && lower_word != "www" {
        let repl = uppercase_first_char(word);
        if repl != word {
            ctx.push(
                out,
                tok.span,
                "UPPERCASE_SENTENCE_START",
                "CASING",
                uppercase_msg(ctx.lang),
                vec![repl],
            );
        }
    }
}

// ---------------------------------------------------------------------------
// WORD_REPEAT_RULE
// ---------------------------------------------------------------------------

fn word_repeat_id(lang: &str) -> &'static str {
    match lang {
        "de" => "GERMAN_WORD_REPEAT_RULE",
        "es" => "SPANISH_WORD_REPEAT_RULE",
        _ => "ENGLISH_WORD_REPEAT_RULE",
    }
}

fn word_repeat_msg(lang: &str) -> &'static str {
    match lang {
        "de" => "Möglicher Tippfehler: ein Wort wird wiederholt",
        "es" => "Posible error: repetición de una palabra",
        _ => "Possible typo: you repeated a word.",
    }
}

fn is_repeat_word(s: &str) -> bool {
    if s.is_empty() {
        return false;
    }
    if s.chars().all(|c| c.is_ascii_digit() || c.is_whitespace()) {
        return false;
    }
    let mut chars = s.chars();
    if let (Some(c), None) = (chars.next(), chars.next()) {
        return c.is_alphabetic();
    }
    s.chars().any(char::is_alphabetic)
}

fn en_ignore_repeat(sent: &[Token], i: usize) -> bool {
    let cur = sent[i].text.as_str();
    let prev = sent[i - 1].text.as_str();
    let lower: String = fold_case(cur).collect();
    if matches!(
        lower.as_str(),
        "had"
            | "that"
            | "did"
            | "do"
            | "does"
            | "can"
            | "her"
            | "aye"
            | "blah"
            | "ha"
            | "heh"
            | "hi"
            | "ho"
            | "hey"
            | "oh"
            | "ah"
            | "la"
            | "na"
            | "ta"
            | "boo"
            | "beep"
            | "honk"
            | "quack"
            | "meow"
            | "yum"
            | "yummy"
            | "yeah"
            | "bye"
            | "shh"
            | "uh"
            | "hip"
            | "boom"
            | "ring"
            | "chop"
            | "tick"
            | "wait"
            | "whoa"
            | "x"
            | "so"
    ) {
        // Common legitimate English repetitions (`had had`, `that that`, `do do`, `ha ha`, etc.)
        // For `did`/`do`/`does`/`had`/`that`/`her`/`can`, LT checks POS tags; allow the unambiguous
        // exact-case/common cases and require tag confirmation where available.
        if matches!(lower.as_str(), "had" | "that" | "can" | "her") {
            let next_ok = |tag: &str| {
                sent.get(i + 1)
                    .is_some_and(|t| t.tags.iter().any(|x| x == tag || x.starts_with(tag)))
            };
            let prev_ok = |tag: &str| {
                i >= 2
                    && sent[i - 2]
                        .tags
                        .iter()
                        .any(|x| x == tag || x.starts_with(tag))
            };
            return match lower.as_str() {
                "had" => prev_ok("PRP") || prev_ok("NN"),
                "that" => {
                    next_ok("MD")
                        || next_ok("NN")
                        || next_ok("PRP$")
                        || next_ok("JJ")
                        || next_ok("VBZ")
                        || next_ok("VBD")
                        || next_ok("DT")
                }
                "can" => next_ok("NN"),
                "her" => prev_ok("VB"),
                _ => false,
            };
        }
        return true;
    }
    // Single-letter repetition when capitalized (e.g. initials) is allowed only rarely; keep
    // exact case check for `X X` vs `x x`.
    prev == cur && cur.eq_ignore_ascii_case("o")
}

fn de_ignore_repeat(sent: &[Token], i: usize) -> bool {
    let cur = sent[i].text.as_str();
    let prev = sent[i - 1].text.as_str();
    let lower: String = fold_case(cur).collect();
    if matches!(
        lower.as_str(),
        "sie"
            | "die"
            | "der"
            | "das"
            | "den"
            | "dem"
            | "waren"
            | "fragen"
            | "ha"
            | "la"
            | "na"
            | "bla"
            | "blah"
            | "oh"
            | "moin"
            | "klopf"
            | "piep"
            | "marsch"
            | "teils"
            | "ne"
            | "hip"
            | "bora"
            | "tuk"
            | "miu"
            | "gout"
            | "klein"
            | "möp"
    ) {
        // LT specifically allows `Sie sie` / `sie Sie` (polite + pronoun), `die die` (relative
        // clause: "Die Partei, die die letzte Wahl gewann"), `der der`, `das das`, `den den`,
        // `Waren waren` / `Fragen fragen` (noun + verb), and interjections.
        return true;
    }
    // Single-letter German repetitions like `a a`.
    if cur.chars().count() == 1 && prev.eq_ignore_ascii_case("a") {
        return true;
    }
    // German noun + verb figura etymologica (`mein Leben leben`, `Fragen fragen`).
    let prev_tok = &sent[i - 1];
    let cur_tok = &sent[i];
    prev.chars().next().is_some_and(char::is_uppercase)
        && cur.chars().next().is_some_and(char::is_lowercase)
        && prev_tok.tags.iter().any(|t| t.starts_with("SUB:"))
        && cur_tok.tags.iter().any(|t| t.starts_with("VER:"))
}

fn es_ignore_repeat(sent: &[Token], i: usize) -> bool {
    let cur = sent[i].text.as_str();
    let lower: String = fold_case(cur).collect();
    // Base WordRepeatRule ignores + Spanish common legitimate repetitions
    matches!(
        lower.as_str(),
        "ja" | "je" | "ji" | "jo" | "ju" | "ha" | "la" | "bla" | "muy" | "no" | "sí"
    ) || (cur == "como" && sent.get(i + 1).is_some_and(|t| t.text == "como"))
}

/// LT 6.8 `WordRepeatRule` with language-specific exceptions (`de`, `en`, `es`).
pub(crate) fn word_repeat(ctx: &RuleCtx<'_>, out: &mut Vec<Diagnostic>) {
    let code = word_repeat_id(ctx.lang);
    let msg = word_repeat_msg(ctx.lang);
    for range in ctx.sentences {
        let sent = &ctx.tokens[range.clone()];
        let mut prev_idx: Option<usize> = None;
        for (i, tok) in sent.iter().enumerate() {
            if is_sent_start(tok) {
                continue;
            }
            if tok.immunized {
                prev_idx = None;
                continue;
            }
            if let Some(pi) = prev_idx {
                let prev = &sent[pi];
                if is_repeat_word(&tok.text)
                    && fold_case(&prev.text).eq(fold_case(&tok.text))
                    && !match ctx.lang {
                        "de" => de_ignore_repeat(sent, i),
                        "es" => es_ignore_repeat(sent, i),
                        _ => en_ignore_repeat(sent, i),
                    }
                {
                    ctx.push(
                        out,
                        Span {
                            start: prev.span.start,
                            end: tok.span.end,
                        },
                        code,
                        "MISC",
                        msg,
                        vec![prev.text.clone()],
                    );
                }
            }
            prev_idx = Some(i);
        }
    }
}

// ---------------------------------------------------------------------------
// COMMA_PARENTHESIS_WHITESPACE
// ---------------------------------------------------------------------------

static FILE_EXT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^([a-z]{3,4}|[A-Z]{3,4}|ai|mp[34]|MP[34])(-.+)?$").expect("valid")
});
static DOMAIN_TLD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?i)(com|org|net|int|edu|gov|mil|[a-z]{2})$").expect("valid"));
static DE_DOMAINS_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[a-z]{2,10}-Domains?$").expect("valid"));

fn is_left_bracket(s: &str) -> bool {
    matches!(s, "(" | "[" | "{")
}

fn is_right_bracket(s: &str) -> bool {
    matches!(s, ")" | "]" | "}")
}

fn is_comma_ws_quote(s: &str) -> bool {
    matches!(s, "\"" | "'" | "”" | "“" | "„" | "’" | "‘" | "«" | "»")
}

fn comma_ws_msg(lang: &str, kind: &str) -> &'static str {
    match (lang, kind) {
        ("de", "no_space_after") => {
            "Hinter einer öffnenden Klammer wird kein Leerzeichen eingefügt."
        }
        ("de", "no_space_before") => {
            "Vor einer schließenden Klammer wird kein Leerzeichen eingefügt."
        }
        ("de", "no_space_before_dot") => "Vor dem Punkt sollte kein Leerzeichen stehen.",
        ("de", "no_space_before_colon") => "Vor dem Doppelpunkt sollte kein Leerzeichen stehen.",
        ("de", "no_space_before_semicolon") => "Vor dem Semikolon sollte kein Leerzeichen stehen.",
        ("de", "no_space_before_percentage") => {
            "Vor dem Prozentzeichen sollte kein Leerzeichen stehen."
        }
        ("de", "no_space_around_quotes") => {
            "Ein Leerzeichen sollte nicht auf beiden Seiten eines Anführungszeichens stehen."
        }
        ("de", "space_after_comma") => {
            "Nur hinter einem Komma steht ein Leerzeichen, aber nicht davor."
        }
        ("de", "missing_space_after_comma") => "Hinter einem Komma steht ein Leerzeichen.",
        ("es", "no_space_after") => "No se deja un espacio después de un paréntesis izquierdo.",
        ("es", "no_space_before") => "No se deja un espacio antes de un paréntesis derecho.",
        ("es", "no_space_before_dot") => "No se deja un espacio antes del punto.",
        ("es", "no_space_before_colon") => "No se pone un espacio antes de los dos puntos.",
        ("es", "no_space_before_semicolon") => "No se pone un espacio antes del punto y coma.",
        ("es", "no_space_before_percentage") => "No se pone un espacio antes del porcentaje.",
        ("es", "no_space_around_quotes") => "No se deja un espacio a ambos lados de las comillas.",
        ("es", "space_after_comma") => {
            "Se deja un espacio después de coma y nunca antes del signo ortográfico."
        }
        ("es", "missing_space_after_comma") => "Se deja un espacio después de una coma.",
        (_, "no_space_after") => "Don't put a space after the opening parenthesis.",
        (_, "no_space_before") => "Don't put a space before the closing parenthesis.",
        (_, "no_space_before_dot") => "Don't put a space before the full stop.",
        (_, "no_space_before_colon") => "Don't put a space before the colon.",
        (_, "no_space_before_semicolon") => "Don't put a space before the semicolon.",
        (_, "no_space_before_percentage") => "Don't put a space before the percentage.",
        (_, "no_space_around_quotes") => "Don't put a space on both sides of a quote symbol.",
        (_, "space_after_comma") => "Put a space after the comma, but not before the comma.",
        _ => "Put a space after the comma.",
    }
}

fn is_only_horizontal_ws(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c == ' ' || c == '\t' || c == '\u{00a0}')
}

/// LT 6.8 `CommaWhitespaceRule` (+ `GermanCommaWhitespaceRule` domain exception).
pub(crate) fn comma_whitespace(ctx: &RuleCtx<'_>, out: &mut Vec<Diagnostic>) {
    for range in ctx.sentences {
        let sent = &ctx.tokens[range.clone()];
        let mut prev_non_start: Option<usize> = None;
        for (i, tok) in sent.iter().enumerate() {
            if is_sent_start(tok) || tok.immunized {
                continue;
            }
            if let Some(pi) = prev_non_start {
                check_comma_ws_pair(ctx, sent, pi, i, out);
            }
            prev_non_start = Some(i);
        }
    }
}

fn push_comma_ws(
    ctx: &RuleCtx<'_>,
    span: Span,
    kind: &str,
    repls: Vec<String>,
    out: &mut Vec<Diagnostic>,
) {
    ctx.push(
        out,
        span,
        "COMMA_PARENTHESIS_WHITESPACE",
        "TYPOGRAPHY",
        comma_ws_msg(ctx.lang, kind),
        repls,
    );
}

fn check_comma_ws_dot(
    ctx: &RuleCtx<'_>,
    sent: &[Token],
    i: usize,
    prev: &Token,
    tok: &Token,
    out: &mut Vec<Diagnostic>,
) {
    let pt = prev.text.as_str();
    let next = sent.get(i + 1);
    let next_glued = next.is_some_and(|n| n.span.start == tok.span.end);
    let is_ext_or_domain = next_glued
        && next.is_some_and(|n| {
            DOMAIN_TLD_RE.is_match(&n.text)
                || FILE_EXT_RE.is_match(&n.text)
                || (ctx.lang == "de" && DE_DOMAINS_RE.is_match(&n.text))
        });
    let is_ellipsis = next.is_some_and(|n| n.text == ".") || pt == "." || pt == "…" || pt == "—";
    let prev_is_quote_or_punct =
        is_comma_ws_quote(pt) || is_left_bracket(pt) || pt == "," || pt == ":";
    if !is_ext_or_domain && !is_ellipsis && !prev_is_quote_or_punct && !pt.ends_with('.') {
        push_comma_ws(
            ctx,
            Span {
                start: prev.span.end,
                end: tok.span.end,
            },
            "no_space_before_dot",
            vec![".".to_owned()],
            out,
        );
    }
}

fn check_comma_ws_colon_semi(
    ctx: &RuleCtx<'_>,
    sent: &[Token],
    i: usize,
    prev: &Token,
    tok: &Token,
    out: &mut Vec<Diagnostic>,
) {
    // LT 6.8 default mode does not emit COMMA_PARENTHESIS_WHITESPACE before `:` or `;`
    // in en/de (es handles them via XML INCORRECT_SPACES).
    if matches!(ctx.lang, "en" | "de" | "es") {
        return;
    }
    let t = tok.text.as_str();
    let pt = prev.text.as_str();
    let next_glued = sent.get(i + 1).is_some_and(|n| {
        n.span.start == tok.span.end
            && (matches!(n.text.as_str(), ")" | "(" | "-")
                || (t == ":" && matches!(n.text.as_str(), "D" | "P")))
    });
    if !next_glued && !is_comma_ws_quote(pt) && !is_left_bracket(pt) {
        let kind = if t == ":" {
            "no_space_before_colon"
        } else {
            "no_space_before_semicolon"
        };
        push_comma_ws(
            ctx,
            Span {
                start: prev.span.end,
                end: tok.span.end,
            },
            kind,
            vec![t.to_owned()],
            out,
        );
    }
}

fn check_comma_ws_pair(
    ctx: &RuleCtx<'_>,
    sent: &[Token],
    pi: usize,
    i: usize,
    out: &mut Vec<Diagnostic>,
) {
    let prev = &sent[pi];
    let tok = &sent[i];
    let t = tok.text.as_str();
    let pt = prev.text.as_str();
    let gap = ctx.text.get(prev.span.end..tok.span.start).unwrap_or("");
    let ws_between = is_only_horizontal_ws(gap);

    if ws_between && is_left_bracket(pt) {
        push_comma_ws(
            ctx,
            Span {
                start: prev.span.start,
                end: tok.span.start,
            },
            "no_space_after",
            vec![pt.to_owned()],
            out,
        );
    } else if ws_between
        && is_right_bracket(t)
        && !matches!(pt, "." | "," | "!" | "?" | ":" | ";")
        && !is_left_bracket(pt)
    {
        push_comma_ws(
            ctx,
            Span {
                start: prev.span.end,
                end: tok.span.end,
            },
            "no_space_before",
            vec![t.to_owned()],
            out,
        );
    } else if ws_between && t == "," {
        push_comma_ws(
            ctx,
            Span {
                start: prev.span.end,
                end: tok.span.end,
            },
            "space_after_comma",
            vec![",".to_owned()],
            out,
        );
    } else if ws_between && t == "." {
        check_comma_ws_dot(ctx, sent, i, prev, tok, out);
    } else if ws_between && matches!(t, ":" | ";") {
        check_comma_ws_colon_semi(ctx, sent, i, prev, tok, out);
    } else if !ws_between
        && gap.is_empty()
        && pt == ","
        && t != ","
        && !is_right_bracket(t)
        && !is_comma_ws_quote(t)
        && !matches!(t, "." | ";" | ":" | "!" | "?" | "-" | "–" | "—" | "/")
        && !(sent
            .get(pi.saturating_sub(1))
            .is_some_and(|p2| p2.text.chars().any(|c| c.is_ascii_digit()))
            && t.chars().any(|c| c.is_ascii_digit()))
        && t.chars().any(char::is_alphabetic)
    {
        push_comma_ws(
            ctx,
            prev.span,
            "missing_space_after_comma",
            vec![", ".to_owned()],
            out,
        );
    }

    if ws_between
        && matches!(pt, "\"" | "'")
        && pi > 0
        && let Some(prev2) = sent.get(pi - 1)
        && !is_sent_start(prev2)
        && is_only_horizontal_ws(ctx.text.get(prev2.span.end..prev.span.start).unwrap_or(""))
    {
        push_comma_ws(
            ctx,
            Span {
                start: prev2.span.end,
                end: tok.span.start,
            },
            "no_space_around_quotes",
            vec![format!("{pt} "), format!(" {pt}")],
            out,
        );
    }
}

// ---------------------------------------------------------------------------
// DOUBLE_PUNCTUATION / DE_DOUBLE_PUNCTUATION
// ---------------------------------------------------------------------------

/// LT 6.8 `DoublePunctuationRule` (+ `GermanDoublePunctuationRule`).
pub(crate) fn double_punctuation(ctx: &RuleCtx<'_>, out: &mut Vec<Diagnostic>) {
    let (code, dot_msg, comma_msg) = match ctx.lang {
        "de" => (
            "DE_DOUBLE_PUNCTUATION",
            "Zwei aufeinander folgende Punkte. Auch wenn ein Satz mit einer Abkürzung endet, endet er nur mit einem Punkt (§103 Regelwerk).",
            "Zwei aufeinanderfolgende Kommas",
        ),
        "es" => (
            "DOUBLE_PUNCTUATION",
            "Dos puntos consecutivos",
            "Dos comas consecutivas",
        ),
        _ => (
            "DOUBLE_PUNCTUATION",
            "Two consecutive dots",
            "Two consecutive commas",
        ),
    };
    let push_dot = |out: &mut Vec<Diagnostic>, start: usize, end: usize| {
        ctx.push(
            out,
            Span { start, end },
            code,
            "TYPOGRAPHY",
            dot_msg,
            vec![".".to_owned(), "…".to_owned()],
        );
    };
    let push_comma = |out: &mut Vec<Diagnostic>, start: usize, end: usize| {
        ctx.push(
            out,
            Span { start, end },
            code,
            "TYPOGRAPHY",
            comma_msg,
            vec![",".to_owned()],
        );
    };

    for range in ctx.sentences {
        let sent = &ctx.tokens[range.clone()];
        let (mut dot_count, mut comma_count) = (0usize, 0usize);
        let (mut start_dot, mut start_comma, mut prev_end) = (0usize, 0usize, 0usize);

        for (i, tok) in sent.iter().enumerate() {
            if is_sent_start(tok) {
                continue;
            }
            let t = tok.text.as_str();
            let glued = i > 0 && !has_ws_before(sent, i);
            if t == "." && (dot_count == 0 || glued) {
                if dot_count == 0 {
                    start_dot = tok.span.start;
                }
                dot_count += 1;
                prev_end = tok.span.end;
                comma_count = 0;
            } else if t == "," && (comma_count == 0 || glued) {
                if dot_count == 2 {
                    push_dot(out, start_dot, prev_end);
                }
                dot_count = 0;
                if comma_count == 0 {
                    start_comma = tok.span.start;
                }
                comma_count += 1;
                prev_end = tok.span.end;
            } else {
                if dot_count == 2
                    && !matches!(t, "/" | "\\" | "?" | "!" | "…")
                    && !sent[i.saturating_sub(3)].text.eq("/")
                {
                    push_dot(out, start_dot, prev_end);
                }
                if comma_count == 2 {
                    push_comma(out, start_comma, prev_end);
                }
                dot_count = 0;
                comma_count = 0;
            }
        }
        if dot_count == 2 {
            push_dot(out, start_dot, prev_end);
        }
        if comma_count == 2 {
            push_comma(out, start_comma, prev_end);
        }
    }
}

// ---------------------------------------------------------------------------
// UNPAIRED_BRACKETS / UNPAIRED_QUOTES
// ---------------------------------------------------------------------------

fn unpaired_msg(lang: &str, missing: &str) -> String {
    match lang {
        "de" => format!("Zeichen ohne sein Gegenstück: '{missing}' scheint zu fehlen"),
        "es" => format!("Símbolo desparejado: Parece que falta un ‘{missing}’."),
        _ => format!("Unpaired symbol: '{missing}' seems to be missing"),
    }
}

fn unpaired_suggestions(lang: &str, open: &str, close: &str) -> Vec<String> {
    if lang == "es" {
        vec![format!("{open}{close}"), String::new()]
    } else {
        vec![]
    }
}

fn check_paired_symbols(
    ctx: &RuleCtx<'_>,
    code: &str,
    pairs: &[(&str, &str)],
    skip_token: impl Fn(&[Token], usize, &str, bool) -> bool,
    out: &mut Vec<Diagnostic>,
) {
    let mut stack: Vec<(Span, usize)> = Vec::new(); // (span, pair_index)
    for range in ctx.sentences {
        let sent = &ctx.tokens[range.clone()];
        for (i, tok) in sent.iter().enumerate() {
            if is_sent_start(tok) {
                continue;
            }
            let s = tok.text.as_str();
            let has_open_paren = stack.iter().any(|(_, p)| pairs[*p].0 == "(");
            if skip_token(sent, i, s, has_open_paren) {
                continue;
            }
            let close_open_asym = pairs.iter().enumerate().find_map(|(pidx, (open, close))| {
                if open != close && *close == s {
                    stack.iter().rposition(|(_, p)| *p == pidx)
                } else {
                    None
                }
            });
            if let Some(pos) = close_open_asym {
                for (inner_span, inner_pidx) in stack.drain(pos + 1..) {
                    let (inner_open, inner_close) = pairs[inner_pidx];
                    ctx.push(
                        out,
                        inner_span,
                        code,
                        "TYPOGRAPHY",
                        unpaired_msg(ctx.lang, inner_close),
                        unpaired_suggestions(ctx.lang, inner_open, inner_close),
                    );
                }
                stack.pop();
            } else if let Some(pidx) = pairs.iter().position(|(open, _)| *open == s) {
                let (open, close) = pairs[pidx];
                if open == close {
                    // Self-closing symmetric quote (`"` or `'`).
                    let ws_before_close = ctx.lang == "en"
                        && has_ws_before(sent, i)
                        && !sent[i - 1].text.chars().all(|c| c.is_ascii_punctuation())
                        && sent
                            .get(i + 1)
                            .is_some_and(|n| n.span.start == tok.span.end);
                    if !ws_before_close
                        && let Some(pos) = stack.iter().rposition(|(_, p)| *p == pidx)
                    {
                        stack.remove(pos);
                    } else {
                        stack.push((tok.span, pidx));
                    }
                } else {
                    stack.push((tok.span, pidx));
                }
            } else if let Some(pidx) = pairs.iter().position(|(_, close)| *close == s) {
                if let Some(pos) = stack.iter().rposition(|(_, p)| *p == pidx) {
                    for (inner_span, inner_pidx) in stack.drain(pos + 1..) {
                        let (inner_open, inner_close) = pairs[inner_pidx];
                        ctx.push(
                            out,
                            inner_span,
                            code,
                            "TYPOGRAPHY",
                            unpaired_msg(ctx.lang, inner_close),
                            unpaired_suggestions(ctx.lang, inner_open, inner_close),
                        );
                    }
                    stack.pop();
                } else {
                    let (open, close) = pairs[pidx];
                    ctx.push(
                        out,
                        tok.span,
                        code,
                        "TYPOGRAPHY",
                        unpaired_msg(ctx.lang, open),
                        unpaired_suggestions(ctx.lang, open, close),
                    );
                }
            }
        }
    }
    for (span, pidx) in stack {
        let (open, close) = pairs[pidx];
        ctx.push(
            out,
            span,
            code,
            "TYPOGRAPHY",
            unpaired_msg(ctx.lang, close),
            unpaired_suggestions(ctx.lang, open, close),
        );
    }
}

/// LT 6.8 `UnpairedBracketsRule` (`EN_UNPAIRED_BRACKETS`, `UNPAIRED_BRACKETS`, `ES_UNPAIRED_BRACKETS`).
pub(crate) fn unpaired_brackets(ctx: &RuleCtx<'_>, out: &mut Vec<Diagnostic>) {
    match ctx.lang {
        "es" => {
            static VALID_BEFORE_PAREN: LazyLock<Regex> =
                LazyLock::new(|| Regex::new(r"^(\d+|[a-zA-Z])$").expect("valid"));
            let pairs = [
                ("[", "]"),
                ("(", ")"),
                ("{", "}"),
                ("“", "”"),
                ("«", "»"),
                ("\"", "\""),
                ("'", "'"),
                ("‘", "’"),
            ];
            check_paired_symbols(
                ctx,
                "ES_UNPAIRED_BRACKETS",
                &pairs,
                |sent, i, s, has_open_paren| {
                    // Skip list enumerations like `1)` / `a)` at sentence start or after space.
                    if s == ")"
                        && i > 0
                        && VALID_BEFORE_PAREN.is_match(&sent[i - 1].text)
                        && !has_open_paren
                    {
                        return true;
                    }
                    // Skip apostrophes inside contractions / elisions / quotes on numbers (`5'`).
                    if matches!(s, "'" | "’") {
                        let prev = sent.get(i.saturating_sub(1));
                        let next = sent.get(i + 1);
                        if i > 0 && prev.is_some_and(|p| p.text.chars().all(|c| c.is_ascii_digit()))
                        {
                            return true;
                        }
                        if next.is_some_and(|n| {
                            n.tags
                                .iter()
                                .any(|t| t == "_allow_apostrophe" || t == "POS")
                                && n.span.start == sent[i].span.end
                        }) {
                            return true;
                        }
                        if i > 0
                            && prev.is_some_and(|p| {
                                p.span.end == sent[i].span.start
                                    && p.text.chars().any(char::is_alphabetic)
                            })
                            && next.is_some_and(|n| {
                                n.span.start == sent[i].span.end
                                    && n.text.chars().any(char::is_alphabetic)
                            })
                        {
                            return true;
                        }
                    }
                    false
                },
                out,
            );
        }
        "de" => {
            static LIST_MARKER: LazyLock<Regex> =
                LazyLock::new(|| Regex::new(r"^(\d+|[a-zA-Z])$").expect("valid"));
            let pairs = [("[", "]"), ("(", ")"), ("{", "}")];
            check_paired_symbols(
                ctx,
                "UNPAIRED_BRACKETS",
                &pairs,
                |sent, i, s, has_open_paren| {
                    s == ")" && i > 0 && LIST_MARKER.is_match(&sent[i - 1].text) && !has_open_paren
                },
                out,
            );
        }
        _ => {
            static LIST_MARKER: LazyLock<Regex> =
                LazyLock::new(|| Regex::new(r"^(\d+|[a-zA-Z])$").expect("valid"));
            let pairs = [("[", "]"), ("(", ")"), ("{", "}")];
            check_paired_symbols(
                ctx,
                "EN_UNPAIRED_BRACKETS",
                &pairs,
                |sent, i, s, has_open_paren| {
                    s == ")" && i > 0 && LIST_MARKER.is_match(&sent[i - 1].text) && !has_open_paren
                },
                out,
            );
        }
    }
}

/// LT 6.8 `UnpairedQuotesRule` (`EN_UNPAIRED_QUOTES`, `DE_UNPAIRED_QUOTES`).
/// (Spanish covers quotes inside `ES_UNPAIRED_BRACKETS`.)
pub(crate) fn unpaired_quotes(ctx: &RuleCtx<'_>, out: &mut Vec<Diagnostic>) {
    match ctx.lang {
        "en" => {
            let pairs = [("“", "”"), ("\"", "\""), ("‘", "’"), ("'", "'")];
            check_paired_symbols(
                ctx,
                "EN_UNPAIRED_QUOTES",
                &pairs,
                |sent, i, s, _| {
                    if !matches!(s, "'" | "’") {
                        return false;
                    }
                    let tok = &sent[i];
                    // Skip contractions / possessives (`_apostrophe_contraction_`, `POS`, `NNP`).
                    if tok
                        .tags
                        .iter()
                        .any(|t| t == "_apostrophe_contraction_" || t == "POS" || t == "NNP")
                    {
                        return true;
                    }
                    // Also skip apostrophes glued between letters (e.g. `don't`, `it's`, `O'Connor`).
                    let prev_glued_alpha = i > 0
                        && sent[i - 1].span.end == tok.span.start
                        && sent[i - 1].text.chars().any(char::is_alphabetic);
                    let next_glued_alpha = sent.get(i + 1).is_some_and(|n| {
                        n.span.start == tok.span.end && n.text.chars().any(char::is_alphabetic)
                    });
                    let next_is_s = sent.get(i + 1).is_some_and(|n| {
                        n.span.start == tok.span.end
                            && (n.text == "s"
                                || n.text == "t"
                                || n.text == "d"
                                || n.text == "m"
                                || n.text == "ll"
                                || n.text == "re"
                                || n.text == "ve")
                    });
                    let prev_ends_s = i > 0
                        && sent[i - 1].span.end == tok.span.start
                        && sent[i - 1].text.ends_with('s');
                    // Prime/feet marker after digit (`5'`)
                    let prev_digit = i > 0
                        && !sent[i - 1].text.is_empty()
                        && sent[i - 1].span.end == tok.span.start
                        && sent[i - 1].text.chars().all(|c| c.is_ascii_digit());
                    (prev_glued_alpha && (next_glued_alpha || next_is_s || prev_ends_s))
                        || prev_digit
                },
                out,
            );
        }
        "de" => {
            let pairs = [
                ("„", "“"),
                ("»", "«"),
                ("‚", "‘"),
                ("›", "‹"),
                ("‘", "’"),
                ("\"", "\""),
                ("'", "'"),
            ];
            check_paired_symbols(
                ctx,
                "DE_UNPAIRED_QUOTES",
                &pairs,
                |sent, i, s, _| {
                    if matches!(s, "'" | "’") {
                        // Skip German elisions / apostrophes inside words (`geht's`, `Hans'`, `D'Artagnan`).
                        let tok = &sent[i];
                        let prev_glued = i > 0
                            && !sent[i - 1].text.is_empty()
                            && sent[i - 1].span.end == tok.span.start
                            && sent[i - 1].text.chars().any(char::is_alphabetic);
                        let next_glued = sent.get(i + 1).is_some_and(|n| {
                            n.span.start == tok.span.end && n.text.chars().any(char::is_alphabetic)
                        });
                        if prev_glued && next_glued {
                            return true;
                        }
                        if prev_glued && sent[i - 1].text.ends_with(['s', 'ß', 'x', 'z']) {
                            let closes_open_single =
                                s == "’" && sent[..i].iter().any(|t| t.text == "‘");
                            if !closes_open_single {
                                return true;
                            }
                        }
                    }
                    // Skip straight quote used as inch/arcsecond mark after digits (`5"`).
                    s == "\""
                        && i > 0
                        && !sent[i - 1].text.is_empty()
                        && sent[i - 1].span.end == sent[i].span.start
                        && sent[i - 1].text.chars().all(|c| c.is_ascii_digit())
                },
                out,
            );
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// SIMPLE_REPLACE (AbstractSimpleReplaceRule / AbstractSimpleReplaceRule2)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(crate) struct ReplaceEntry {
    pub suggestions: Vec<String>,
    pub message: Option<String>,
    pub sub_id: String,
}

#[derive(Debug, Clone)]
pub(crate) struct SimpleReplaceData {
    /// Keyed by lowercased phrase tokens joined by single ASCII spaces.
    entries: HashMap<String, ReplaceEntry>,
    /// Keyed by first lowercased token -> max phrase token length starting with it.
    first_word_max_len: HashMap<String, usize>,
}

fn to_sub_id(phrase: &str) -> String {
    let mut out = String::with_capacity(phrase.len());
    for c in phrase.chars() {
        if c.is_alphanumeric() {
            for u in c.to_uppercase() {
                out.push(u);
            }
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    out.trim_matches('_').to_owned()
}

impl SimpleReplaceData {
    pub(crate) fn parse(lang: &str, raw: &str) -> Option<Self> {
        let mut entries = HashMap::new();
        let mut first_word_max_len: HashMap<String, usize> = HashMap::new();
        let mut seen_first: HashSet<String> = HashSet::new();
        for line in raw.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let (mapping, msg) = match line.split_once('\t') {
                Some((m, rest)) => {
                    let rest = rest.trim();
                    let msg = if rest.is_empty()
                        || rest.starts_with("http://")
                        || rest.starts_with("https://")
                    {
                        None
                    } else {
                        Some(rest.to_owned())
                    };
                    (m.trim(), msg)
                }
                None => (line, None),
            };
            let Some((lhs, rhs)) = mapping.split_once('=') else {
                continue;
            };
            let suggestions: Vec<String> = rhs
                .split('|')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect();
            if suggestions.is_empty() {
                continue;
            }
            let prefix = match lang {
                "de" => "DE_SIMPLE_REPLACE_",
                "es" => "ES_SIMPLE_REPLACE_SIMPLE_",
                _ => "EN_SIMPLE_REPLACE_",
            };
            for wrong in lhs.split('|').map(str::trim).filter(|s| !s.is_empty()) {
                let words: Vec<String> = wrong
                    .split_whitespace()
                    .map(|w| fold_case(w).collect())
                    .collect();
                if words.is_empty() {
                    continue;
                }
                let key = words.join(" ");
                let sub_id = format!("{prefix}{}", to_sub_id(wrong));
                let max_l = first_word_max_len.entry(words[0].clone()).or_insert(0);
                *max_l = (*max_l).max(words.len());
                seen_first.insert(words[0].clone());
                entries.insert(
                    key,
                    ReplaceEntry {
                        suggestions: suggestions.clone(),
                        message: msg.clone(),
                        sub_id,
                    },
                );
            }
        }
        (!entries.is_empty()).then_some(Self {
            entries,
            first_word_max_len,
        })
    }
}

fn default_replace_msg(lang: &str, suggestions: &[String]) -> String {
    let joined = suggestions
        .iter()
        .map(|s| format!("„{s}“"))
        .collect::<Vec<_>>()
        .join(", ");
    let joined_en = suggestions
        .iter()
        .map(|s| format!("\"{s}\""))
        .collect::<Vec<_>>()
        .join(", ");
    match lang {
        "de" => format!("Meinten Sie vielleicht {joined}?"),
        "es" => format!("¿Quizá quiso decir {joined_en}?"),
        _ => format!("Did you mean {joined_en}?"),
    }
}

fn apply_leading_case(source: &str, repl: &str) -> String {
    let mut chars = source.chars();
    let Some(first) = chars.next() else {
        return repl.to_owned();
    };
    if first.is_uppercase()
        && source
            .chars()
            .skip(1)
            .all(|c| c.general_category_group() != GeneralCategoryGroup::Letter || c.is_lowercase())
    {
        uppercase_first_char(repl)
    } else {
        repl.to_owned()
    }
}

/// LT 6.8 `SimpleReplaceRule` (`DE_SIMPLE_REPLACE`, `EN_SIMPLE_REPLACE`, `ES_SIMPLE_REPLACE_SIMPLE`).
pub(crate) fn simple_replace(
    ctx: &RuleCtx<'_>,
    data: &SimpleReplaceData,
    out: &mut Vec<Diagnostic>,
) {
    for range in ctx.sentences {
        let sent = &ctx.tokens[range.clone()];
        let lowered: Vec<String> = sent.iter().map(|t| fold_case(&t.text).collect()).collect();
        let mut i = 0;
        while i < sent.len() {
            if is_sent_start(&sent[i]) || sent[i].immunized || sent[i].ignore_spelling {
                i += 1;
                continue;
            }
            let Some(&max_len) = data.first_word_max_len.get(&lowered[i]) else {
                i += 1;
                continue;
            };
            let mut matched = false;
            let hi = max_len.min(sent.len() - i);
            for len in (1..=hi).rev() {
                if sent[i..i + len]
                    .iter()
                    .any(|t| t.immunized || t.ignore_spelling)
                {
                    continue;
                }
                let key = lowered[i..i + len].join(" ");
                if let Some(entry) = data.entries.get(&key) {
                    let span = Span {
                        start: sent[i].span.start,
                        end: sent[i + len - 1].span.end,
                    };
                    let orig = ctx.text.get(span.start..span.end).unwrap_or(&sent[i].text);
                    let repls: Vec<String> = entry
                        .suggestions
                        .iter()
                        .map(|r| {
                            // Keep exact casing if suggestion differs only by case (e.g. `Köln` -> `Cologne`)
                            if r.chars().next().is_some_and(char::is_uppercase) {
                                r.clone()
                            } else {
                                apply_leading_case(orig, r)
                            }
                        })
                        .collect();
                    let msg = entry
                        .message
                        .clone()
                        .unwrap_or_else(|| default_replace_msg(ctx.lang, &repls));
                    ctx.push(out, span, &entry.sub_id, "TYPOS", msg, repls);
                    i += len;
                    matched = true;
                    break;
                }
            }
            if !matched {
                i += 1;
            }
        }
    }
}

/// LT 6.8 `WordRepeatBeginningRule` (`ENGLISH_WORD_REPEAT_BEGINNING_RULE`,
/// `GERMAN_WORD_REPEAT_BEGINNING_RULE`, `SPANISH_WORD_REPEAT_BEGINNING_RULE`):
/// flags 3 consecutive sentences starting with the exact same content/pronoun word.
pub(crate) fn word_repeat_beginning(ctx: &RuleCtx<'_>, out: &mut Vec<Diagnostic>) {
    let (rule_id, msg, is_en_the) = match ctx.lang {
        "en" => (
            "ENGLISH_WORD_REPEAT_BEGINNING_RULE",
            "Three successive sentences begin with the same word. Consider rewording the sentence or use a thesaurus to find a synonym.",
            true,
        ),
        "de" => (
            "GERMAN_WORD_REPEAT_BEGINNING_RULE",
            "Drei aufeinanderfolgende Sätze beginnen mit demselben Wort. Formulieren Sie den Satz um oder nutzen Sie ein Synonym.",
            false,
        ),
        "es" => (
            "SPANISH_WORD_REPEAT_BEGINNING_RULE",
            "Tres oraciones seguidas empiezan con la misma palabra.",
            false,
        ),
        _ => return,
    };

    let mut last_word = String::new();
    let mut prev_word = String::new();
    for range in ctx.sentences {
        let sent = &ctx.tokens[range.clone()];
        let Some(first) = sent
            .iter()
            .find(|t| !is_sent_start(t) && !t.text.chars().all(|c| !c.is_alphabetic()))
        else {
            last_word.clear();
            prev_word.clear();
            continue;
        };
        let word = first.text.as_str();
        let lower: String = fold_case(word).collect();
        let skip = matches!(
            lower.as_str(),
            "the"
                | "a"
                | "an"
                | "der"
                | "die"
                | "das"
                | "ein"
                | "eine"
                | "el"
                | "la"
                | "los"
                | "las"
                | "un"
                | "una"
        ) || (is_en_the && lower == "it");
        let is_repeat = !skip
            && !first.immunized
            && (word.chars().count() >= 2 || (is_en_the && word == "I"))
            && lower == prev_word
            && lower == last_word;
        // Require a minimum of 3 sentences and do not flag very short fragments
        if is_repeat && sent.len() >= 4 {
            ctx.push(out, first.span, rule_id, "STYLE", msg, Vec::new());
        }
        last_word = std::mem::take(&mut prev_word);
        prev_word = lower;
    }
}

/// LT 6.8 `SentenceWhitespaceRule` (`DE_SENTENCE_WHITESPACE` / `SENTENCE_WHITESPACE`): flags a
/// sentence starting immediately after `.`, `!`, `?`, or `…` with no separating whitespace
/// (e.g. `Stadt .Hier` -> ` Hier`). Requires title-case start (upper followed by lower) to avoid
/// domains, file extensions, and acronyms like `.NET` or `z.B.`.
pub(crate) fn sentence_whitespace(ctx: &RuleCtx<'_>, out: &mut Vec<Diagnostic>) {
    let (rule_id, msg) = match ctx.lang {
        "de" => (
            "DE_SENTENCE_WHITESPACE",
            "Zwischen Sätzen sollte ein Leerzeichen stehen.",
        ),
        "es" => (
            "SENTENCE_WHITESPACE",
            "Añada un espacio entre el punto y la siguiente oración.",
        ),
        _ => ("SENTENCE_WHITESPACE", "Add a space between sentences."),
    };
    for pair in ctx.sentences.windows(2) {
        let prev_sent = &ctx.tokens[pair[0].clone()];
        let next_sent = &ctx.tokens[pair[1].clone()];
        let Some(prev_end) = prev_sent.iter().rev().find(|t| !is_sent_start(t)) else {
            continue;
        };
        let Some(next_first) = next_sent.iter().find(|t| !is_sent_start(t)) else {
            continue;
        };
        if !matches!(prev_end.text.as_str(), "." | "!" | "?" | "…")
            || next_first.span.start != prev_end.span.end
            || next_first.immunized
            || ends_with_abbrev_dot(ctx.lang, prev_sent)
        {
            continue;
        }
        let mut chars = next_first.text.chars();
        let is_title_word = chars.next().is_some_and(char::is_uppercase)
            && chars.next().is_some_and(char::is_lowercase);
        if is_title_word {
            ctx.push(
                out,
                next_first.span,
                rule_id,
                "TYPOGRAPHY",
                msg,
                vec![format!(" {}", next_first.text)],
            );
        }
    }
}
