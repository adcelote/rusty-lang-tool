//! The Java string semantics the ported code depends on.
//!
//! Java strings are sequences of UTF-16 code units, and `Character` methods taking a `char` see the
//! two halves of a supplementary character as two non-letters. The helpers here take Rust strings
//! and reproduce those results: lengths and indices count code units, and per-character tests on a
//! character outside the BMP answer as Java does for a lone surrogate. The tests in
//! `org.languagetool.tools.StringTools` cited below are LanguageTool 6.8's
//! (`languagetool-core/src/main/java/org/languagetool/tools/StringTools.java`).

use icu_casemap::CaseMapper;
use icu_normalizer::DecomposingNormalizerBorrowed;
use icu_properties::CodePointMapData;
use icu_properties::props::GeneralCategory;

/// `String.length()`: the number of UTF-16 code units.
pub(crate) fn len16(s: &str) -> usize {
    s.chars().map(char::len_utf16).sum()
}

/// `String.hashCode()`: $h = \sum_i s_i \cdot 31^{n-1-i}$ over the UTF-16 code units, wrapping.
pub(crate) fn hash_code(s: &str) -> i32 {
    s.encode_utf16()
        .fold(0i32, |h, u| h.wrapping_mul(31).wrapping_add(i32::from(u)))
}

/// The `char` a Java `char`-taking method sees: `None` for a supplementary character, whose
/// surrogate halves are neither letters nor cased.
fn bmp(c: char) -> Option<char> {
    (c.len_utf16() == 1).then_some(c)
}

fn general_category(c: char) -> GeneralCategory {
    CodePointMapData::<GeneralCategory>::new().get(c)
}

/// `Character.isLetter(char)`: general category `L*`.
pub(crate) fn is_letter(c: char) -> bool {
    bmp(c).is_some_and(|c| {
        matches!(
            general_category(c),
            GeneralCategory::UppercaseLetter
                | GeneralCategory::LowercaseLetter
                | GeneralCategory::TitlecaseLetter
                | GeneralCategory::ModifierLetter
                | GeneralCategory::OtherLetter
        )
    })
}

/// `Character.isDigit(char)`: general category `Nd`.
pub(crate) fn is_digit(c: char) -> bool {
    bmp(c).is_some_and(|c| general_category(c) == GeneralCategory::DecimalNumber)
}

/// `Character.isAlphabetic(char)`: the Unicode `Alphabetic` property.
pub(crate) fn is_alphabetic(c: char) -> bool {
    bmp(c).is_some_and(char::is_alphabetic)
}

/// `Character.isUpperCase(char)`: `Lu` or `Other_Uppercase`.
pub(crate) fn is_upper(c: char) -> bool {
    bmp(c).is_some_and(char::is_uppercase)
}

/// `Character.isLowerCase(char)`: `Ll` or `Other_Lowercase`.
pub(crate) fn is_lower(c: char) -> bool {
    bmp(c).is_some_and(char::is_lowercase)
}

/// `Character.isSpaceChar(char)`: general category `Zs`, `Zl` or `Zp`.
pub(crate) fn is_space_char(c: char) -> bool {
    bmp(c).is_some_and(|c| {
        matches!(
            general_category(c),
            GeneralCategory::SpaceSeparator
                | GeneralCategory::LineSeparator
                | GeneralCategory::ParagraphSeparator
        )
    })
}

/// `Character.toTitleCase(char)`: the simple title-case mapping, unchanged outside the BMP.
pub(crate) fn to_title_char(c: char) -> char {
    bmp(c).map_or(c, |c| keep_bmp(c, CaseMapper::new().simple_titlecase(c)))
}

/// `Character.toUpperCase(char)`: the simple upper-case mapping, unchanged outside the BMP.
pub(crate) fn to_upper_char(c: char) -> char {
    bmp(c).map_or(c, |c| keep_bmp(c, CaseMapper::new().simple_uppercase(c)))
}

/// `Character.toLowerCase(char)`: the simple lower-case mapping, unchanged outside the BMP.
pub(crate) fn to_lower_char(c: char) -> char {
    bmp(c).map_or(c, |c| keep_bmp(c, CaseMapper::new().simple_lowercase(c)))
}

/// A `char`-to-`char` mapping whose result left the BMP cannot be stored in a Java `char`; Java's
/// tables never do that, so keep the input then.
fn keep_bmp(orig: char, mapped: char) -> char {
    if mapped.len_utf16() == 1 {
        mapped
    } else {
        orig
    }
}

/// `String.toLowerCase()` (full mappings, final sigma included; the same in Java's root and German
/// locales).
pub(crate) fn to_lower(s: &str) -> String {
    s.to_lowercase()
}

/// `String.toUpperCase()` (full mappings: `ß` becomes `SS`).
pub(crate) fn to_upper(s: &str) -> String {
    s.to_uppercase()
}

/// `String.split(sep)` for a one-character, non-special `sep`: the pieces between separators, with
/// trailing empty pieces removed; an empty string yields one empty piece.
pub(crate) fn split(s: &str, sep: char) -> Vec<&str> {
    if s.is_empty() {
        return vec![s];
    }
    let mut parts: Vec<&str> = s.split(sep).collect();
    while parts.last().is_some_and(|p| p.is_empty()) {
        parts.pop();
    }
    parts
}

/// `String.split("[...]")` for a single-char character class `seps`: pieces between any separator in
/// `seps`, with trailing empty pieces removed; an empty string yields one empty piece.
pub(crate) fn split_any<'a>(s: &'a str, seps: &[char]) -> Vec<&'a str> {
    if s.is_empty() {
        return vec![s];
    }
    let mut parts: Vec<&str> = s.split(seps).collect();
    while parts.last().is_some_and(|p| p.is_empty()) {
        parts.pop();
    }
    parts
}

/// `StringUtils.split(s, ' ')` (commons-lang3): the non-empty pieces between spaces.
pub(crate) fn split_by_space(s: &str) -> Vec<&str> {
    s.split(' ').filter(|p| !p.is_empty()).collect()
}

/// `StringUtils.substringBefore(s, sep)`: everything before the first `sep`, or all of `s`.
pub(crate) fn substring_before(s: &str, sep: char) -> &str {
    s.split_once(sep).map_or(s, |(before, _)| before)
}

/// `String.trim()`: strips code units up to U+0020 at both ends (not Unicode white space).
pub(crate) fn trim(s: &str) -> &str {
    s.trim_matches(|c: char| c <= ' ')
}

/// `StringTools.removeDiacritics` (line 615): NFD, then drop the combining diacritical marks
/// (`\p{InCombiningDiacriticalMarks}`, the block U+0300-U+036F).
pub(crate) fn remove_diacritics(s: &str) -> String {
    DecomposingNormalizerBorrowed::new_nfd()
        .normalize_iter(s.chars())
        .filter(|c| !('\u{0300}'..='\u{036F}').contains(c))
        .collect()
}

/// `StringTools.isCapitalizedWord` (line 236): an upper-case first unit, and no letter after it
/// that is not lower case.
pub(crate) fn is_capitalized_word(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(first) if is_upper(first) => !chars.any(|c| is_letter(c) && !is_lower(c)),
        _ => false,
    }
}

/// `StringTools.convertToTitleCaseIteratingChars` (line 898): title-case the first unit of every
/// run after a space character or `-`, lower-case the rest.
pub(crate) fn convert_to_title_case_iterating_chars(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut convert_next = true;
    for c in s.chars() {
        if is_space_char(c) || c == '-' {
            convert_next = true;
            out.push(c);
        } else if convert_next {
            out.push(to_title_char(c));
            convert_next = false;
        } else {
            out.push(to_lower_char(c));
        }
    }
    out
}

/// `StringTools.isAnagram` (line 986): the same multiset of UTF-16 code units.
pub(crate) fn is_anagram(a: &str, b: &str) -> bool {
    let mut x: Vec<u16> = a.encode_utf16().collect();
    let mut y: Vec<u16> = b.encode_utf16().collect();
    if x.len() != y.len() {
        return false;
    }
    x.sort_unstable();
    y.sort_unstable();
    x == y
}

/// The first UTF-16 code unit of `s` (`s.charAt(0)`), `None` for an empty string.
pub(crate) fn first_unit(s: &str) -> Option<u16> {
    s.encode_utf16().next()
}

/// `s.substring(from, to)` over UTF-16 units; a cut through a surrogate pair leaves a lone
/// surrogate in Java, which a Rust string cannot hold, so it becomes U+FFFD.
pub(crate) fn substring16(s: &str, from: usize, to: usize) -> String {
    let units: Vec<u16> = s.encode_utf16().collect();
    String::from_utf16_lossy(&units[from.min(units.len())..to.min(units.len())])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_follows_java_string_split() {
        // "".split("#") is [""]; "#".split("#") is []; trailing empties are dropped, leading kept.
        assert_eq!(split("", '#'), [""]);
        assert_eq!(split("#", '#'), [] as [&str; 0]);
        assert_eq!(split("a#b#", '#'), ["a", "b"]);
        assert_eq!(split("-a--b", '-'), ["", "a", "", "b"]);
    }

    #[test]
    fn hash_code_matches_java() {
        // "Aa" and "BB" collide in Java (2112); "hello".hashCode() is 99162322.
        assert_eq!(hash_code("Aa"), 2112);
        assert_eq!(hash_code("BB"), 2112);
        assert_eq!(hash_code("hello"), 99_162_322);
        assert_eq!(hash_code(""), 0);
    }

    #[test]
    fn case_tests_follow_string_tools() {
        assert!(is_capitalized_word("Haus"));
        assert!(!is_capitalized_word("HAus"));
        assert_eq!(
            convert_to_title_case_iterating_chars("new york-city"),
            "New York-City"
        );
        assert_eq!(remove_diacritics("Ångström café"), "Angstrom cafe");
        assert!(is_anagram("abc", "cab"));
        assert_eq!(trim("\t a b \u{a0}"), "a b \u{a0}");
    }
}
