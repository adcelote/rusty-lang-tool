//! Translate LanguageTool's Java regex syntax into what the `regex` crate reads the same way.
//!
//! LT writes its rules for `java.util.regex`. Most of that syntax means the same in the `regex`
//! crate, but escapes differ:
//!
//! - Java lets `\` escape any non-alphanumeric character as a literal (`\–`, `\ä`, `\=`); `regex`
//!   accepts only escapes of its own meta characters and rejects the rest, so the rule is dropped.
//! - `\<` and `\>` are literals in Java but word-boundary assertions in `regex`, which changes the
//!   meaning without an error.
//! - `\uXXXX` is a UTF-16 code unit in Java, so supplementary characters are written as surrogate
//!   pairs (`\ud83c\udc00`); `regex` takes code points and rejects surrogates.
//!
//! - `(?)` is an empty flag group in Java and an error in `regex`; it is dropped.
//! - Without `UNICODE_CHARACTER_CLASS` (`(?U)`), Java's `\s` and `\S` match ASCII whitespace only
//!   (`[ \t\n\x0B\f\r]` / `[^ \t\n\x0B\f\r]`), unlike `regex`'s Unicode `\s` (which matches
//!   `\u{00A0}`, `\u{202F}`, etc.).
//! - Java's inline flag `(?U)` enables `UNICODE_CHARACTER_CLASS` (Rust `(?u)`), whereas `regex`
//!   reads `(?U)` as ungreedy (`swap_greed`).
//!
//! Look-around has no equivalent here and is left as it is (the regex then fails to compile).

use std::borrow::Cow;
use std::fmt::Write as _;

/// `src` with the Java-only syntax above rewritten; unchanged when it needs no translation.
#[must_use]
pub fn translate(src: &str) -> Cow<'_, str> {
    if !src.contains('\\') && !src.contains("(?") {
        return Cow::Borrowed(src);
    }
    let chars: Vec<char> = src.chars().collect();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    let mut in_class = false;
    let mut class_allow_close_lit = false;
    let mut unicode_class = false;
    while i < chars.len() {
        let c = chars[i];
        if in_class {
            if c == '\\' {
                class_allow_close_lit = false;
            } else if c == '^' && class_allow_close_lit && out.ends_with('[') {
                out.push(c);
                i += 1;
                continue;
            } else if c == ']' && !class_allow_close_lit {
                in_class = false;
                out.push(c);
                i += 1;
                continue;
            } else {
                class_allow_close_lit = false;
                out.push(c);
                i += 1;
                continue;
            }
        } else if c == '[' {
            in_class = true;
            class_allow_close_lit = true;
            out.push(c);
            i += 1;
            continue;
        } else if let Some(next_i) = translate_flag_group(&chars, i, &mut unicode_class, &mut out) {
            i = next_i;
            continue;
        }
        let Some(&next) = chars.get(i + 1).filter(|_| c == '\\') else {
            out.push(c);
            i += 1;
            continue;
        };
        if next == 'u' {
            if let Some((cp, used)) = utf16_escape(&chars[i..]) {
                let _ = write!(out, "\\x{{{cp:X}}}");
                i += used;
                continue;
            }
        }
        if !unicode_class && next == 's' {
            if in_class {
                out.push_str(r" \t\n\x0B\f\r");
            } else {
                out.push_str(r"[ \t\n\x0B\f\r]");
            }
            i += 2;
            continue;
        }
        if !unicode_class && next == 'S' && !in_class {
            out.push_str(r"[^ \t\n\x0B\f\r]");
            i += 2;
            continue;
        }
        if next.is_ascii_alphanumeric() || next == '\\' {
            out.push(c);
            out.push(next); // a class, an assertion, or another escape `regex` reads like Java
        } else if is_meta(next) && next != '<' && next != '>' {
            out.push(c);
            out.push(next);
        } else {
            out.push(next); // an escaped literal
        }
        i += 2;
    }
    Cow::Owned(out)
}

/// If `chars[i..]` opens an inline flag group `(?flags)` or `(?flags:...)`, rewrite Java's `U`
/// flag (`UNICODE_CHARACTER_CLASS`) to Rust `regex`'s `u`, strip empty groups, and return the next
/// index after the header.
fn translate_flag_group(
    chars: &[char],
    i: usize,
    unicode_class: &mut bool,
    out: &mut String,
) -> Option<usize> {
    if chars.get(i) != Some(&'(') || chars.get(i + 1) != Some(&'?') {
        return None;
    }
    let mut j = i + 2;
    while chars
        .get(j)
        .is_some_and(|ch| matches!(ch, 'i' | 'd' | 'm' | 's' | 'u' | 'x' | 'U' | '-'))
    {
        j += 1;
    }
    let term = *chars.get(j).filter(|&&ch| ch == ')' || ch == ':')?;
    let slice = &chars[i + 2..j];
    if slice.iter().filter(|&&ch| ch == '-').count() > 1 {
        return None;
    }
    let is_scoped = term == ':';
    let (pos, neg) = match slice.iter().position(|&ch| ch == '-') {
        Some(p) => (&slice[..p], &slice[p + 1..]),
        None => (slice, &[][..]),
    };
    if !is_scoped {
        if pos.contains(&'U') {
            *unicode_class = true;
        }
        if neg.contains(&'U') {
            *unicode_class = false;
        }
    }
    let mut new_pos = Vec::with_capacity(pos.len());
    for &f in pos {
        let mapped = if f == 'U' { 'u' } else { f };
        if !new_pos.contains(&mapped) {
            new_pos.push(mapped);
        }
    }
    let new_neg: Vec<char> = neg.iter().copied().filter(|&f| f != 'U').collect();
    if new_pos.is_empty() && new_neg.is_empty() {
        if is_scoped {
            out.push_str("(?:");
        }
    } else {
        out.push_str("(?");
        out.extend(new_pos);
        if !new_neg.is_empty() {
            out.push('-');
            out.extend(new_neg);
        }
        out.push(if is_scoped { ':' } else { ')' });
    }
    Some(j + 1)
}

/// `rep`, a Java `Matcher.replaceAll` replacement for a pattern with `groups` capture groups, in the
/// `regex` crate's replacement syntax.
///
/// Java reads `$1s` as group 1 followed by `s`; `regex` reads it as a group named `1s` and inserts
/// nothing. Java's `\x` is a literal `x`; a literal `$` is `$$` in `regex`. Further digits after
/// `$` extend the group number only while it stays a group of the pattern (`Matcher.appendReplacement`,
/// JDK 21): `$12` is group 12 for a pattern with twelve groups, else group 1 followed by `2`.
#[must_use]
pub fn translate_replacement(rep: &str, groups: usize) -> String {
    let mut out = String::with_capacity(rep.len() + 4);
    let mut chars = rep.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' => match chars.next() {
                Some('$') => out.push_str("$$"),
                Some(lit) => out.push(lit),
                None => out.push('\\'),
            },
            '$' if chars.peek().is_some_and(char::is_ascii_digit) => {
                let mut group = chars.next().and_then(|d| d.to_digit(10)).unwrap_or(0) as usize;
                while let Some(d) = chars.peek().and_then(|d| d.to_digit(10)) {
                    let longer = group * 10 + d as usize;
                    if longer > groups {
                        break;
                    }
                    group = longer;
                    chars.next();
                }
                let _ = write!(out, "${{{group}}}");
            }
            '$' if chars.peek() == Some(&'{') => out.push('$'), // `${name}` reads the same
            '$' => out.push_str("$$"),
            _ => out.push(c),
        }
    }
    out
}

/// Whether `regex` treats `c` as a meta character (so `\c` is a valid escape there).
fn is_meta(c: char) -> bool {
    let mut buf = [0; 4];
    regex::escape(c.encode_utf8(&mut buf)).len() > c.len_utf8()
}

/// A `\uXXXX` escape at the start of `s` (with its low surrogate when it is a high one): the code
/// point and how many characters it spans.
fn utf16_escape(s: &[char]) -> Option<(u32, usize)> {
    let unit = |at: usize| -> Option<u32> {
        if s.get(at) != Some(&'\\') || s.get(at + 1) != Some(&'u') {
            return None;
        }
        let hex: String = s.get(at + 2..at + 6)?.iter().collect();
        u32::from_str_radix(&hex, 16).ok()
    };
    let high = unit(0)?;
    if (0xD800..0xDC00).contains(&high) {
        let low = unit(6).filter(|l| (0xDC00..0xE000).contains(l))?;
        return Some((0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00), 12));
    }
    Some((high, 6))
}

#[cfg(test)]
mod tests {
    use super::translate;

    #[test]
    fn escaped_literals_lose_their_backslash() {
        assert_eq!(translate(r"(,|\-|\–|\()"), r"(,|\-|–|\()");
        assert_eq!(translate(r"[a-z0-9\äöüß]+e"), "[a-z0-9äöüß]+e");
        assert_eq!(translate(r"[:\{\=\<\>\[]"), r"[:\{=<>\[]");
    }

    #[test]
    fn classes_and_assertions_are_kept() {
        assert_eq!(translate(r"\p{Lu}\d+\b\.\\"), r"\p{Lu}\d+\b\.\\");
        assert_eq!(translate("plain"), "plain");
    }

    #[test]
    fn replacements_keep_java_group_boundaries() {
        use super::translate_replacement as rep;
        assert_eq!(rep("$1s", 1), "${1}s");
        assert_eq!(rep("Grü$1e", 1), "Grü${1}e");
        assert_eq!(rep(r"\$$1 \\x", 1), r"$$${1} \x");
        let re = regex::Regex::new("(a)").unwrap();
        assert_eq!(re.replace_all("a", rep("$1x", 1).as_str()), "ax");
    }

    #[test]
    fn a_longer_group_number_is_read_only_while_the_group_exists() {
        use super::translate_replacement as rep;
        // LT's `VER:$12:PLU:$2` for a pattern with two groups: group 1, then the digit 2.
        assert_eq!(rep("VER:$12:PLU:$2", 2), "VER:${1}2:PLU:${2}");
        assert_eq!(rep("$12", 12), "${12}");
        assert_eq!(rep("$10", 3), "${1}0");
    }

    #[test]
    fn an_empty_flag_group_is_dropped() {
        // LT v6.8 en/grammar.xml, LIFE_LIVE and ID_CASING: `regexp_match="(?)ife"`.
        assert_eq!(translate("(?)ife"), "ife");
        // An escaped parenthesis is not a group.
        assert_eq!(translate(r"a\(?)b"), r"a\(?)b");
    }

    #[test]
    fn surrogate_pairs_become_code_points() {
        assert_eq!(
            translate(r"[\ud83c\udc00-\ud83c\udfff]+|[\u2600-\u27ff]+"),
            r"[\x{1F000}-\x{1F3FF}]+|[\x{2600}-\x{27FF}]+"
        );
    }

    #[test]
    fn translated_lt_regexes_compile() {
        for src in [
            r"(,|;|und|oder|—|\-|\–|\()",
            r"[\.\)\]\…\?\!\:;]",
            r"[:\{\=\<\>\[]",
            r"[\ud83c\udc00-\ud83c\udfff]+|[\ud83d\udc00-\ud83d\udfff]+|[\u2600-\u27ff]+",
        ] {
            assert!(regex::Regex::new(&translate(src)).is_ok(), "{src}");
        }
    }

    #[test]
    fn java_ascii_whitespace_and_unicode_class_flag() {
        // Without `(?U)`, `\s` in Java matches ASCII whitespace only (not NBSP / narrow NBSP).
        let re_s = regex::Regex::new(&translate(r"u\.\sv\.")).unwrap();
        assert!(re_s.is_match("u. v."));
        assert!(re_s.is_match("u.\tv."));
        assert!(re_s.is_match("u.\nv."));
        assert!(!re_s.is_match("u.\u{00A0}v."));
        assert!(!re_s.is_match("u.\u{202F}v."));

        // `smart_regexp_spaces` bracket form keeps explicit `\u00A0`/`\u202F` alongside ASCII `\s`.
        let smart = translate(r"a(?:[\s\u{00A0}\u{202F}]+)b");
        let re_smart = regex::Regex::new(&smart).unwrap();
        assert!(re_smart.is_match("a b"));
        assert!(re_smart.is_match("a\u{00A0}b"));
        assert!(re_smart.is_match("a\u{202F}b"));

        // `\S` outside `[...]` matches narrow NBSP and letters, not ASCII space.
        let re_big_s = regex::Regex::new(&translate(r"^\S+$")).unwrap();
        assert!(re_big_s.is_match("a\u{202F}b"));
        assert!(!re_big_s.is_match("a b"));

        // `(?U)` maps to `(?u)` (Unicode character class, NOT Rust's ungreedy `swap_greed`) and
        // activates Unicode `\s` afterwards.
        assert_eq!(translate("(?U)[0-9]{1,5}"), "(?u)[0-9]{1,5}");
        assert_eq!(translate("(?iU)foo"), "(?iu)foo");
        assert_eq!(translate("(?-U)foo"), "foo");
        assert_eq!(translate("(?U:foo)"), "(?u:foo)");
        assert_eq!(translate(r"(?U)\s"), r"(?u)\s");

        let re_greedy = regex::Regex::new(&translate("(?U)[0-9]{1,5}")).unwrap();
        assert_eq!(re_greedy.find("12345").unwrap().as_str(), "12345");
        let re_uni_s = regex::Regex::new(&translate(r"(?U)\s")).unwrap();
        assert!(re_uni_s.is_match("\u{202F}"));
    }
}
