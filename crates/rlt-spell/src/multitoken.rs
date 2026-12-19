//! `MultitokenSpeller` (LT 6.8, `languagetool-core/.../multitoken/MultitokenSpeller.java`): spelling
//! suggestions for phrases (names, multi-word terms) from word lists.
//!
//! The search walks the candidates sharing the phrase's first character in the iteration order of
//! a `java.util.HashMap`, and both an early `return` (an exception candidate, line 109) and an early
//! `break` (two exact candidates, line 124) depend on that order. [`java_hashmap_order`] reproduces
//! it, so the suggestions come out as Java's do.

use std::collections::HashMap;

use regex::Regex;

use crate::java::{self, len16};
use crate::lines::{prepare_line_de, prepare_line_en, prepare_line_es, read_lines};

/// `MAX_LENGTH_DIFF` (line 45).
const MAX_LENGTH_DIFF: usize = 3;

/// Which language's subclass and `prepareLineForSpeller` apply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Flavour {
    /// `EnglishMultitokenSpeller` with `English.prepareLineForSpeller`.
    English,
    /// `GermanMultitokenSpeller` (its `isException`) with `German.prepareLineForSpeller`.
    German,
    /// `SpanishMultitokenSpeller` with `Spanish.prepareLineForSpeller`.
    Spanish,
}

/// The word lists of each subclass, in order (`EnglishMultitokenSpeller.java:31-32`,
/// `GermanMultitokenSpeller.java:31-32`, `SpanishMultitokenSpeller.java:24-27`), as paths under
/// `org/languagetool/resource/`.
pub(crate) fn files(flavour: Flavour) -> &'static [&'static str] {
    match flavour {
        Flavour::English => &["en/multiwords.txt", "spelling_global.txt"],
        Flavour::German => &[
            "de/multitoken-suggest.txt",
            "spelling_global.txt",
            "de/hunspell/spelling.txt",
        ],
        Flavour::Spanish => &[
            "es/multiwords.txt",
            "spelling_global.txt",
            "es/hyphenated_words.txt",
        ],
    }
}

/// One `(normalized key, candidates)` entry of `suggestionsMap`'s inner map for a first character.
struct Entry {
    key: String,
    candidates: Vec<String>,
}

pub(crate) struct MultitokenSpeller {
    flavour: Flavour,
    /// `suggestionsMap`: per first UTF-16 unit of the key, the entries in Java iteration order.
    by_first: HashMap<u16, Vec<Entry>>,
    /// `suggestionsMapNoSpacesKey`.
    no_spaces: HashMap<String, Vec<String>>,
    whitespace: Regex,
}

/// A step of `computeSuggestions` that would throw in Java (an index past a string or array).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct JavaException;

impl MultitokenSpeller {
    /// `initMultitokenSpeller` (lines 293-326) over the files' bytes, in [`files`] order.
    pub(crate) fn new(flavour: Flavour, contents: &[Vec<u8>]) -> Self {
        let mut inner: HashMap<u16, (Vec<Entry>, HashMap<String, usize>)> = HashMap::new();
        let mut no_spaces: HashMap<String, Vec<String>> = HashMap::new();
        for bytes in contents {
            for original in read_lines(bytes) {
                if original.is_empty() || original.starts_with('#') {
                    continue;
                }
                let trimmed = java::trim(java::substring_before(&original, '#'));
                let prepared = match flavour {
                    Flavour::English => prepare_line_en(trimmed),
                    Flavour::German => prepare_line_de(trimmed),
                    Flavour::Spanish => prepare_line_es(trimmed),
                };
                for line in prepared {
                    if line.is_empty() {
                        continue;
                    }
                    let key = normalize_key(&line);
                    if !key.contains(' ') {
                        continue;
                    }
                    let Some(first) = java::first_unit(&key) else {
                        continue;
                    };
                    let (entries, index) = inner.entry(first).or_default();
                    let i = *index.entry(key.clone()).or_insert_with(|| {
                        entries.push(Entry {
                            key: key.clone(),
                            candidates: Vec::new(),
                        });
                        entries.len() - 1
                    });
                    // `addToMap` (lines 328-333): append unless present. `line` is never empty
                    // (lines 308-310), so `push_unique`'s empty check changes nothing.
                    rlt_core::push_unique(&mut entries[i].candidates, &line);
                    rlt_core::push_unique(
                        no_spaces.entry(key.replace(' ', "")).or_default(),
                        &line,
                    );
                }
            }
        }
        let by_first = inner
            .into_iter()
            .map(|(c, (entries, _))| (c, java_hashmap_order(entries)))
            .collect();
        Self {
            flavour,
            by_first,
            no_spaces,
            whitespace: Regex::new(r"\p{Zs}+").expect("valid regex"),
        }
    }

    /// `getSuggestions(originalWord, areTokensAcceptedBySpeller)` (lines 75-84) without its cache
    /// (see the crate docs), with `is_misspelled` the language's spelling verdict.
    pub(crate) fn suggestions(
        &self,
        original: &str,
        accepted: bool,
        is_misspelled: &dyn Fn(&str) -> bool,
    ) -> Result<Vec<String>, JavaException> {
        let original = self.whitespace.replace_all(original, " ");
        self.compute(&original, accepted, is_misspelled)
    }

    /// `computeSuggestions` (lines 86-180).
    fn compute(
        &self,
        original: &str,
        accepted: bool,
        is_misspelled: &dyn Fn(&str) -> bool,
    ) -> Result<Vec<String>, JavaException> {
        let word = original.replace("- ", "-").replace(" -", "-");
        if discard_run_on_words(&word, is_misspelled) {
            return Ok(Vec::new());
        }
        let normalized = normalize_key(&word);
        let mut weighted: Vec<(String, i32)> = Vec::new();
        if let Some(candidates) = self.no_spaces.get(&normalized.replace(' ', "")) {
            if self.stop_searching(candidates, original) {
                return Ok(Vec::new());
            }
            weighted.extend(candidates.iter().map(|c| (c.clone(), 0)));
        }
        let first = java::first_unit(&normalized).ok_or(JavaException)?;
        if weighted.is_empty() {
            if let Some(entries) = self.by_first.get(&first) {
                if self.scan(entries, original, &word, &normalized, &mut weighted)? {
                    return Ok(Vec::new());
                }
            }
        }
        // `getAdditionalSuggestions` returns nothing in both subclasses.
        if weighted.is_empty() {
            return Ok(Vec::new());
        }
        // `Collections.sort` is stable and compares weights only.
        weighted.sort_by_key(|w| w.1);
        let first_weight = weighted[0].1;
        if accepted && java::to_upper(&weighted[0].0) == original {
            // "don't correct all-upper case words accepted by the speller"
            return Ok(Vec::new());
        }
        if accepted && first_weight > 1 {
            return Ok(Vec::new());
        }
        let mut results: Vec<String> = Vec::new();
        for (cand, weight) in weighted {
            if weight - first_weight < 1 && !results.contains(&cand) {
                results.push(cand);
            }
        }
        Ok(results)
    }

    /// The loop over `suggestionsMap.get(firstChar)` (lines 106-150). `Ok(true)` is the early
    /// `return Collections.emptyList()` of line 110.
    fn scan(
        &self,
        entries: &[Entry],
        original: &str,
        word: &str,
        normalized: &str,
        weighted: &mut Vec<(String, i32)>,
    ) -> Result<bool, JavaException> {
        let word_len = len16(word);
        let word_parts = java::split_by_space(normalized);
        for Entry { key, candidates } in entries {
            if self.stop_searching(candidates, original) {
                return Ok(true);
            }
            if len16(key).abs_diff(word_len) > MAX_LENGTH_DIFF {
                continue;
            }
            let cand_parts = java::split_by_space(key);
            let distances = distances_per_word(&cand_parts, &word_parts, key, normalized);
            let total: i32 = distances.iter().sum();
            if total < 1 {
                weighted.extend(candidates.iter().map(|c| (c.clone(), 0)));
                // "continue" allows several candidates with different casing
                if weighted.len() == 2 {
                    break;
                }
                continue;
            }
            // for very short candidates, allow only distance=0 (casing and diacritics differences)
            if len16(key) < 7 {
                continue;
            }
            let mut exceeds = false;
            for (i, &d) in distances.iter().enumerate() {
                let (Some(wp), Some(cp)) = (word_parts.get(i), cand_parts.get(i)) else {
                    return Err(JavaException);
                };
                let max = if len16(wp) > 5 && len16(cp) > 4 { 2 } else { 1 };
                if d > max {
                    exceeds = true;
                    break;
                }
            }
            if exceeds {
                continue;
            }
            if total <= max_edit_distance(key, normalized)? {
                weighted.extend(candidates.iter().map(|c| (c.clone(), total)));
            }
        }
        Ok(false)
    }

    /// `stopSearching` (lines 182-198).
    fn stop_searching(&self, candidates: &[String], original: &str) -> bool {
        candidates
            .iter()
            .any(|c| self.is_exception(original, c) || c == original)
            || candidates.iter().any(|c| {
                *c == java::to_lower(c)
                    && java::convert_to_title_case_iterating_chars(c) == original
            })
    }

    /// `isException`: `false` in the base class; `GermanMultitokenSpeller.java:35-42` rejects a
    /// candidate that is the phrase less a final `s` or `-`.
    fn is_exception(&self, original: &str, candidate: &str) -> bool {
        if self.flavour != Flavour::German {
            return false;
        }
        let n = len16(original);
        // `original.substring(0, original.length()-1)` throws on "", which never reaches here:
        // the phrase has at least the character the lookup key started with.
        n > 0
            && java::substring16(original, 0, n - 1) == candidate
            && (original.ends_with('s') || original.ends_with('-'))
    }
}

/// `getNormalizeKey` (lines 335-337).
fn normalize_key(word: &str) -> String {
    java::remove_diacritics(&java::to_lower(word)).replace('-', " ")
}

/// `discardRunOnWords` (lines 339-359): a two-word phrase whose words, with the boundary moved by
/// one character either way, are both correct is a run-on word, not a phrase to correct.
fn discard_run_on_words(underlined: &str, is_misspelled: &dyn Fn(&str) -> bool) -> bool {
    let parts = java::split_by_space(underlined);
    let [a, b] = parts.as_slice() else {
        return false;
    };
    if java::is_capitalized_word(b) {
        return false;
    }
    // `parts[i].isEmpty()` (line 345) cannot hold after `StringUtils.split`.
    let (la, lb) = (len16(a), len16(b));
    // Move the boundary one character left: `sugg1a`, `sugg1b` in Java.
    let left = (
        java::substring16(a, 0, la - 1),
        java::substring16(a, la - 1, la) + b,
    );
    if !is_misspelled(&left.0) && !is_misspelled(&left.1) {
        return true;
    }
    // One character right: `sugg2a`, `sugg2b`.
    let right = (
        (*a).to_owned() + &java::substring16(b, 0, 1),
        java::substring16(b, 1, lb),
    );
    !is_misspelled(&right.0) && !is_misspelled(&right.1)
}

/// `maxEditDistance` (lines 200-208), with Java's `float` sum and `double` arithmetic.
fn max_edit_distance(candidate: &str, word: &str) -> Result<i32, JavaException> {
    let total = i32::try_from(len16(word)).map_err(|_| JavaException)?;
    let correct = total - number_of_correct_chars(candidate, word);
    let first_char_wrong: f32 = first_character_distances(candidate, word)
        .into_iter()
        .fold(0.0f32, |a, b| a + b);
    if correct <= 7 {
        return Ok(java_float_to_int(2.0 - first_char_wrong));
    }
    let v = 2.0 + 0.25 * f64::from(correct - 7) - 0.6 * f64::from(first_char_wrong);
    Ok(java_double_to_int(v))
}

/// `(int) f` for a float: truncation toward zero.
#[allow(
    clippy::cast_possible_truncation,
    reason = "Java's (int) cast truncates"
)]
fn java_float_to_int(f: f32) -> i32 {
    f as i32
}

/// `(int) d` for a double: truncation toward zero.
#[allow(
    clippy::cast_possible_truncation,
    reason = "Java's (int) cast truncates"
)]
fn java_double_to_int(d: f64) -> i32 {
    d as i32
}

/// `distancesPerWord` (lines 210-220).
fn distances_per_word(parts1: &[&str], parts2: &[&str], s1: &str, s2: &str) -> Vec<i32> {
    if parts1.len() == parts2.len() && parts1.len() > 1 {
        parts1
            .iter()
            .zip(parts2)
            .map(|(a, b)| levenshtein(a, b))
            .collect()
    } else {
        vec![levenshtein(s1, s2)]
    }
}

/// `firstCharacterDistances` (lines 222-235): only two-word phrases are compared.
fn first_character_distances(s1: &str, s2: &str) -> Vec<f32> {
    let p1 = java::split_by_space(s1);
    let p2 = java::split_by_space(s2);
    if p1.len() == p2.len() && p1.len() == 2 {
        p1.iter()
            .zip(&p2)
            .map(|(a, b)| char_distance(java::first_unit(a), java::first_unit(b)))
            .collect()
    } else {
        vec![0.0]
    }
}

/// `charDistance` (lines 237-252).
fn char_distance(a: Option<u16>, b: Option<u16>) -> f32 {
    let unit = |c: char| u16::try_from(u32::from(c)).ok();
    let pair = |x: char, y: char| a == unit(x) && b == unit(y);
    if a == b || pair('i', 'y') || pair('y', 'i') {
        0.0
    } else if pair('s', 'z') || pair('z', 's') || pair('b', 'v') || pair('v', 'b') {
        0.2
    } else {
        1.0
    }
}

/// `levenshteinDistance` (lines 254-273): commons-text's plain edit distance over UTF-16 units,
/// lowered for similar characters and for anagrams.
fn levenshtein(s1: &str, s2: &str) -> i32 {
    if s1.replace(' ', "") == s2.replace(' ', "") {
        return 0;
    }
    let mut distance = lev16(s1, s2);
    let n1 = normalize_similar_chars(s1);
    let n2 = normalize_similar_chars(s2);
    if s1 != n1 || s2 != n2 {
        distance = distance.min(lev16(&n1, &n2));
    }
    let anagram = java::is_anagram(s1, s2);
    if distance > 1 && anagram {
        distance -= 1;
    }
    if distance > 0 && len16(s1) == len16(s2) && anagram {
        distance = 1;
    }
    distance
}

fn lev16(a: &str, b: &str) -> i32 {
    let a: Vec<u16> = a.encode_utf16().collect();
    let b: Vec<u16> = b.encode_utf16().collect();
    i32::try_from(strsim::generic_levenshtein(&a, &b)).unwrap_or(i32::MAX)
}

/// `normalizeSimilarChars` (lines 275-277).
fn normalize_similar_chars(s: &str) -> String {
    s.replace('y', "i").replace("ko", "co").replace("ka", "ca")
}

/// `numberOfCorrectChars` (lines 279-291), with `String.split(" ")`.
fn number_of_correct_chars(s1: &str, s2: &str) -> i32 {
    let p1 = java::split(s1, ' ');
    let p2 = java::split(s2, ' ');
    if p1.len() == p2.len() && p1.len() > 1 {
        p1.iter()
            .zip(&p2)
            .filter(|(a, b)| a == b)
            .map(|(a, _)| i32::try_from(len16(a)).unwrap_or(i32::MAX))
            .sum()
    } else {
        0
    }
}

/// The iteration order of a `java.util.HashMap<String, _>` filled with `entries`' keys in order
/// (JDK 8+): buckets in index order, each in insertion order. The table starts at 16 buckets and
/// doubles whenever the size passes three quarters of it; a bucket's index is the low bits of
/// $h \oplus (h \gg 16)$ for the key's `hashCode` $h$. A resize splits buckets keeping their order,
/// so the final table alone decides the order.
///
/// A bucket that reaches nine keys in a table of 64 or more buckets becomes a red-black tree whose
/// list order differs; none of LT's word lists makes one (`no_hashmap_bucket_is_treeified` checks
/// it), and a debug log records it should one appear.
fn java_hashmap_order(entries: Vec<Entry>) -> Vec<Entry> {
    let n = entries.len();
    let mut cap = 16usize;
    while n * 4 > cap * 3 {
        cap *= 2;
    }
    let bucket = |key: &str| {
        let h = u32::from_ne_bytes(java::hash_code(key).to_ne_bytes());
        (h ^ (h >> 16)) as usize & (cap - 1)
    };
    let mut keyed: Vec<(usize, Entry)> = entries.into_iter().map(|e| (bucket(&e.key), e)).collect();
    keyed.sort_by_key(|(b, _)| *b);
    if cap >= 64 {
        let mut run = 0;
        for i in 0..keyed.len() {
            run = if i > 0 && keyed[i - 1].0 == keyed[i].0 {
                run + 1
            } else {
                1
            };
            if run > 8 {
                tracing::debug!(
                    bucket = keyed[i].0,
                    "a HashMap bucket would be a tree in Java"
                );
            }
        }
    }
    keyed.into_iter().map(|(_, e)| e).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(key: &str) -> Entry {
        Entry {
            key: key.to_owned(),
            candidates: Vec::new(),
        }
    }

    #[test]
    fn hashmap_order_is_by_bucket_then_insertion() {
        // In a 16-bucket table: "b" (98 -> bucket 2), "a" (97 -> 1), "q" (113 -> 1).
        let keys: Vec<String> = java_hashmap_order(vec![entry("b"), entry("q"), entry("a")])
            .into_iter()
            .map(|e| e.key)
            .collect();
        assert_eq!(keys, ["q", "a", "b"]);
    }

    #[test]
    fn levenshtein_follows_the_java_adjustments() {
        // Equal without spaces: 0 (line 255).
        assert_eq!(levenshtein("new york", "newyork"), 0);
        // A transposition is an anagram of the same length: 1 (lines 264-271).
        assert_eq!(levenshtein("jordan", "jodran"), 1);
        // y and i are similar (line 276): "britney" and "britnei" normalise to the same string.
        assert_eq!(levenshtein("britney", "britnei"), 0);
        assert_eq!(levenshtein("speers", "spears"), 1);
    }

    #[test]
    fn max_edit_distance_uses_correct_words_and_first_letters() {
        // "michael jordan" vs "michaiel jodan": no word equal, 14 units > 7, first letters equal:
        // (int)(2 + 0.25 * 7) = 3.
        assert_eq!(max_edit_distance("michael jordan", "michaiel jodan"), Ok(3));
        // Short phrase with a wrong first letter: (int)(2 - 1) = 1.
        assert_eq!(max_edit_distance("ab cd", "xb cd"), Ok(1));
    }
}
