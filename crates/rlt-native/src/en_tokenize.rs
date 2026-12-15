//! English word tokenization, ported from LanguageTool's `EnglishWordTokenizer` (v6.8,
//! `languagetool-language-modules/en/src/main/java/org/languagetool/tokenizers/en/
//! EnglishWordTokenizer.java`, commit c0964b6).
//!
//! LT's English rules are written against its tokens: "it's" is "it" + "'s", "shouldn't" is
//! "should" + "n't", "well-known" stays one token. The steps, with the Java's line numbers:
//!
//! - A word is a run of the characters of `wordCharacters` (line 38) and apostrophes, which
//!   `tokenize` hides as letters while it matches (lines 81-82); any other character is a token
//!   of its own (line 42), and whitespace is dropped here as everywhere in this engine.
//! - A word holding an apostrophe is split by the first of four patterns that matches it in full
//!   (lines 46-53, 101-115): `n't` after a closed list of auxiliaries, `'m 're 'll 've 'd 's` off
//!   any word, `'t` before was/were/is, and a few abbreviations kept whole.
//! - Each piece goes through `wordsToAdd` (lines 119-174): leading and trailing hyphens become
//!   tokens; a piece with a hyphen or apostrophe stays whole when the English tagger knows it,
//!   and is otherwise split at its apostrophes (never at its hyphens).
//!
//! Email addresses and URLs are joined back via [`crate::url_join::join_emails_and_urls`]
//! (mirroring `WordTokenizer.joinEMailsAndUrls`).
//!
//! LT's `EnglishTagger.tag` then replaces a typographic apostrophe with a straight one in every
//! token longer than one character (lines 52-57 of `EnglishTagger.java`), so rules written with
//! `'` match text typed with `’`; that is done here too, on the token text (the span still points
//! at the source).

use std::sync::LazyLock;

use regex::Regex;
use rlt_core::{Span, Token};
use unicode_properties::{GeneralCategory, UnicodeGeneralCategory};

/// The splitting patterns of `EnglishWordTokenizer.patternList` (lines 46-53), in order, compiled
/// case-insensitively as the Java's `CASE_INSENSITIVE | UNICODE_CASE`.
static PATTERNS: LazyLock<[Regex; 4]> = LazyLock::new(|| {
    [
        r"^(fo['’]c['’]sle|rec['’][ds]|OK['’]d|cc['’][ds]|DJ['’][d]|[pd]m['’]d|rsvp['’]d)$",
        r"^(['’]?)(are|is|were|was|do|does|did|have|has|had|wo|would|ca|could|sha|should|must|ai|ought|might|need|may|am|dare|das|dass|hai|used|use)(n['’]t)$",
        r"^(.+)(['’]m|['’]re|['’]ll|['’]ve|['’]d|['’]s)(['’-]?)$",
        r"^(['’]t)(was|were|is)$",
    ]
    .map(|p| Regex::new(&format!("(?i){p}")).expect("valid tokenizer pattern"))
});

/// Hyphenated words `wordsToAdd` keeps whole although the tagger does not know them (lines
/// 141-145), compared ignoring case as Java's `equalsIgnoreCase` does.
const KEEP_WHOLE: [&str; 10] = [
    "mers-cov",
    "mcgraw-hill",
    "sars-cov-2",
    "sars-cov",
    "ph-metre",
    "ph-metres",
    "anti-ivg",
    "anti-uv",
    "anti-vih",
    "al-qaida",
];

/// Whether `c` is in LT's `wordCharacters` (line 38) or is an apostrophe (which `tokenize` turns
/// into letters while matching). `\d` is ASCII in Java without `UNICODE_CHARACTER_CLASS`.
fn is_word_char(c: char) -> bool {
    matches!(
        c,
        '±' | '§'
            | '©'
            | '@'
            | '€'
            | '£'
            | '¥'
            | '$'
            | '-'
            | '\u{A8}'
            | '°'
            | '%'
            | '‰'
            | '‱'
            | '&'
            | '\u{FFFD}'
            | '\u{AD}'
            | '\u{AC}'
            | '\u{FF0C}'
            | '\u{FF1F}'
            | '\''
            | '’'
            | '0'..='9'
            | '\u{300}'..='\u{36F}'
    ) || is_letter(c)
}

/// Java's `\p{L}`: the general categories Lu, Ll, Lt, Lm and Lo.
fn is_letter(c: char) -> bool {
    matches!(
        c.general_category(),
        GeneralCategory::UppercaseLetter
            | GeneralCategory::LowercaseLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
    )
}

/// Tokenize one sentence as LT's `EnglishWordTokenizer` does, appending tokens with spans offset
/// by `base`. `is_tagged` answers whether the English tagger has a reading for a word (LT's
/// `EnglishTagger.tag(…).isTagged()`), given with straight apostrophes and no soft hyphens.
pub(crate) fn tokenize(
    sentence: &str,
    base: usize,
    is_tagged: &dyn Fn(&str) -> bool,
    out: &mut Vec<Token>,
) {
    let start_idx = out.len();
    let emit = |start: usize, end: usize, out: &mut Vec<Token>| {
        let raw = &sentence[start..end];
        let text = if raw.chars().nth(1).is_some() && raw.contains('’') {
            raw.replace('’', "'")
        } else {
            raw.to_owned()
        };
        out.push(Token {
            text,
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
    };
    let mut word_start: Option<usize> = None;
    for (i, c) in sentence.char_indices() {
        if is_word_char(c) {
            word_start.get_or_insert(i);
            continue;
        }
        if let Some(s) = word_start.take() {
            split_word(sentence, s, i, is_tagged, &mut |a, b| emit(a, b, out));
        }
        if c.is_whitespace() {
            continue;
        }
        // A variation selector joins the token before it (lines 87-90).
        if ('\u{FE00}'..='\u{FE0F}').contains(&c) {
            if let Some(last) = out.last_mut().filter(|t| t.span.end == base + i) {
                last.span.end += c.len_utf8();
                last.text.push(c);
                continue;
            }
        }
        emit(i, i + c.len_utf8(), out);
    }
    if let Some(s) = word_start {
        split_word(sentence, s, sentence.len(), is_tagged, &mut |a, b| {
            emit(a, b, out);
        });
    }
    crate::url_join::join_emails_and_urls(base + sentence.len(), out, start_idx);
}

/// Split the word `sentence[start..end]` (lines 96-115), reporting each token's byte range.
fn split_word(
    sentence: &str,
    start: usize,
    end: usize,
    is_tagged: &dyn Fn(&str) -> bool,
    emit: &mut dyn FnMut(usize, usize),
) {
    let word = &sentence[start..end];
    if word.contains(['\'', '’']) {
        if let Some(caps) = PATTERNS.iter().find_map(|p| p.captures(word)) {
            for m in caps.iter().skip(1).flatten() {
                words_to_add(
                    sentence,
                    start + m.start(),
                    start + m.end(),
                    is_tagged,
                    emit,
                );
            }
            return;
        }
    }
    words_to_add(sentence, start, end, is_tagged, emit);
}

/// LT's `wordsToAdd` (lines 119-174) over `sentence[start..end]`.
fn words_to_add(
    sentence: &str,
    mut start: usize,
    mut end: usize,
    is_tagged: &dyn Fn(&str) -> bool,
    emit: &mut dyn FnMut(usize, usize),
) {
    while sentence[start..end].starts_with('-') {
        emit(start, start + 1);
        start += 1;
    }
    let mut hyphens_at_end = 0;
    while end > start && sentence[start..end].ends_with('-') {
        end -= 1;
        hyphens_at_end += 1;
    }
    let s = &sentence[start..end];
    // Whole unless it holds a hyphen or apostrophe and the tagger does not know it.
    let whole = || {
        let normalized: String = s
            .chars()
            .filter(|&c| c != '\u{AD}')
            .map(|c| if c == '’' { '\'' } else { c })
            .collect();
        is_tagged(&normalized)
            || KEEP_WHOLE
                .iter()
                .any(|w| rlt_core::fold_case(w).eq(rlt_core::fold_case(s)))
    };
    if s.is_empty() {
        // Nothing but hyphens.
    } else if !s.contains(['-', '\'', '’']) || whole() {
        emit(start, end);
    } else {
        // `StringTokenizer(s, "’'", true)`: the apostrophes and the runs between them.
        let mut piece = start;
        for (i, c) in s.char_indices() {
            if c == '\'' || c == '’' {
                if piece < start + i {
                    emit(piece, start + i);
                }
                emit(start + i, start + i + c.len_utf8());
                piece = start + i + c.len_utf8();
            }
        }
        if piece < end {
            emit(piece, end);
        }
    }
    for k in 0..hyphens_at_end {
        emit(end + k, end + k + 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tokens of `text`, with a tagger that knows the words in `known`.
    fn toks(text: &str, known: &[&str]) -> Vec<String> {
        let is_tagged = |w: &str| known.iter().any(|k| k.eq_ignore_ascii_case(w));
        let mut out = Vec::new();
        tokenize(text, 0, &is_tagged, &mut out);
        for t in &out {
            // Every token's span points at its own source text (apostrophes aside).
            assert_eq!(
                text[t.span.start..t.span.end].replace('’', "'"),
                t.text.replace('’', "'")
            );
        }
        out.into_iter().map(|t| t.text).collect()
    }

    #[test]
    fn contractions_split_as_lt_s_patterns_do() {
        // patternList[1] (line 48): n't after a closed list of auxiliaries.
        assert_eq!(toks("shouldn't", &["n't"]), ["should", "n't"]);
        assert_eq!(toks("can't", &["n't"]), ["ca", "n't"]);
        assert_eq!(toks("Won't", &["n't"]), ["Wo", "n't"]);
        // patternList[2] (line 51): 'm 're 'll 've 'd 's off any word.
        assert_eq!(toks("it's", &["'s"]), ["it", "'s"]);
        assert_eq!(toks("they're", &["'re"]), ["they", "'re"]);
        assert_eq!(toks("Jones's", &["'s"]), ["Jones", "'s"]);
        // patternList[3] (line 53): 'twas.
        assert_eq!(toks("'Twas", &["'t"]), ["'T", "was"]);
    }

    #[test]
    fn a_typographic_apostrophe_splits_the_same_and_reads_as_straight() {
        let mut out = Vec::new();
        tokenize("It’s", 0, &|w: &str| w == "'s", &mut out);
        let got: Vec<_> = out
            .iter()
            .map(|t| (t.text.as_str(), t.span.start, t.span.end))
            .collect();
        // EnglishTagger.tag replaces ’ in tokens longer than one character (lines 52-57).
        assert_eq!(got, [("It", 0, 2), ("'s", 2, 6)]);
        assert_eq!(toks("’", &[]), ["’"]);
    }

    #[test]
    fn hyphenated_words_stay_whole_and_edge_hyphens_are_tokens() {
        assert_eq!(
            toks("a well-known u-turn", &[]),
            ["a", "well-known", "u-turn"]
        );
        // wordsToAdd lines 123-130: leading and trailing hyphens are tokens of their own.
        assert_eq!(toks("-25", &[]), ["-", "25"]);
        assert_eq!(
            toks("pre- and post-war", &[]),
            ["pre", "-", "and", "post-war"]
        );
    }

    #[test]
    fn unknown_apostrophe_words_split_at_apostrophes_known_ones_stay() {
        assert_eq!(toks("o'clock", &["o'clock"]), ["o'clock"]);
        assert_eq!(toks("rock'n'roll", &[]), ["rock", "'", "n", "'", "roll"]);
        assert_eq!(toks("Jones'", &[]), ["Jones", "'"]);
        // patternList[0] keeps the abbreviation as one group, which wordsToAdd still splits
        // when the tagger does not know it.
        assert_eq!(toks("rsvp'd", &["rsvp'd"]), ["rsvp'd"]);
    }

    #[test]
    fn word_characters_follow_lt_s_list() {
        assert_eq!(
            toks("50% of $10, A&B @home", &[]),
            ["50%", "of", "$10", ",", "A&B", "@home"]
        );
        assert_eq!(toks("snake_case", &[]), ["snake", "_", "case"]);
    }
}
