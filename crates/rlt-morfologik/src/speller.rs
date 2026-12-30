//! Spelling suggestions from a morfologik dictionary, ported from morfologik-speller 2.1.9.
//!
//! [`Speller`] is a line-by-line port of `morfologik.speller.Speller` and [`HMatrix`] of
//! `morfologik.speller.HMatrix` (morfologik 2.1.9, commit `a8cca784`). The search is K. Oflazer's
//! error-tolerant walk of the automaton ("Error-Tolerant Finite-State Recognition with Applications
//! to Morphological Analysis and Spelling Correction", Computational Linguistics 22 (1), 1996),
//! with the replacement pairs and equivalent characters morfologik adds to it. The aim is the same
//! suggestions as the Java library, in the same order, so line references to `Speller.java` are
//! given throughout.
//!
//! The port keeps three behaviours of the Java class that look like accidents, because results
//! depend on them:
//!
//! - Strings are sequences of UTF-16 code units, as Java `char`s are. Case conversion, indexing and
//!   the edit distance all work on code units.
//! - A `Speller` keeps state between calls: the edit-distance matrix is never reset, and the
//!   `containsSeparators` flag, once cleared by a word found as an exact match
//!   (`Speller.java:262-270`), stays cleared. With edit distance 2 the matrix left over from one
//!   word changed the suggestions for a later one in the Java library (21 of 542 probe words on
//!   `en_US`), so methods take `&mut self`. LanguageTool's `MorfologikSpeller.getSuggestions`
//!   builds a new `Speller` for every word; [`Speller::new`] is cheap for that reason.
//! - Candidates are sorted with a stable sort on a distance that folds in the word frequency
//!   (`Speller.java:955`), so ties keep the order the walk found them in.
//!
//! Where the Java code would throw (an index past an array, a buffer underflow), the port returns
//! what a guard gives instead; each place says so. Where the Java code could run without bound on
//! a crafted dictionary, the port stops after a measured budget.

use std::collections::{HashMap, HashSet};

use anyhow::{Result, ensure};
use icu_casemap::CaseMapper;
use icu_normalizer::DecomposingNormalizerBorrowed;
use icu_properties::CodePointMapData;
use icu_properties::props::GeneralCategory;

use super::{CFSA2_VERSION, Cfsa2, DictMeta, Dictionary, Fsa, Fsa5, ReplacementPairs, find_arc};

/// Longest word, in UTF-16 code units, the speller checks (`Speller.java:38`).
pub const MAX_WORD_LENGTH: usize = 120;
/// [`MAX_WORD_LENGTH`] as the Java `int` the search arithmetic uses.
const MAX_WORD_LEN: i32 = 120;
/// Number of frequency classes, `'Z' - 'A' + 1` (`Speller.java:39`).
const FREQ_RANGES: i32 = 26;
/// The frequency byte of the least frequent words, `'A'` (`Speller.java:40`).
const FIRST_RANGE_CODE: i32 = 65;
/// At most this many replacement variants, less one, are searched (`Speller.java:44`).
const UPPER_SEARCH_LIMIT: i32 = 15;
/// Variants shorter than this are searched only for the word itself (`Speller.java:45`).
const MIN_WORD_LENGTH: i32 = 4;
/// Deepest recursion of `getAllReplacements` (`Speller.java:46`).
const MAX_RECURSION_LEVEL: i32 = 6;

/// Arcs one suggestion search may visit, across every variant of the word.
///
/// Not in the Java library. A crafted automaton with many invalid UTF-8 paths could make the walk
/// exponential, since undecodable bytes are followed without the edit-distance cut-off
/// (`Speller.java:519-527`). Measured by `search_work_on_the_real_dictionaries` (2026-12-06): over
/// the 542 probe words, one search visited at most 5,802 arcs on the English POS dictionary and
/// 24,870 (edit distance 1) or 146,181 (edit distance 2) on `en_US`; this is 114 times the largest.
const SEARCH_BUDGET: usize = 1 << 24;

/// Replacement variants one word may expand to.
///
/// Not in the Java library, whose `getAllReplacements` grows exponentially with the number of
/// replacement pairs that match. Measured by `search_work_on_the_real_dictionaries` (2026-12-06):
/// at most 5 variants of one probe word with `en_US`'s pairs.
const VARIANT_BUDGET: usize = 1 << 14;

/// Arcs the frequency lookup below one word may visit, as [`super::LOOKUP_BUDGET`] bounds a lookup.
const FREQUENCY_BUDGET: usize = 1 << 16;

/// The edit-distance matrix of Oflazer's algorithm, kept as a band around the diagonal.
///
/// A port of `HMatrix.java`. Only `2 * distance + 1` diagonals are stored, plus one guard
/// diagonal on each side holding `distance + 1` ("too far"), so neighbours of the band can be read
/// without bounds checks. The cell for `H(i, j)` is `p[(j - i + distance + 1) * row_length + j]`;
/// a negative `j` reads the end of the row before, as in Java.
#[derive(Debug, Clone)]
pub struct HMatrix {
    p: Vec<i32>,
    row_length: i32,
    edit_distance: i32,
}

impl HMatrix {
    /// A matrix for `distance` edits on words of up to `max_length` code units.
    ///
    /// Initialises the guard diagonals and the first row and column as `HMatrix.java:26-47` does,
    /// including the clamp of line 45 that keeps distance 2 inside the array.
    #[must_use]
    pub fn new(distance: i32, max_length: i32) -> Self {
        let row_length = max_length + 2;
        let column_height = 2 * distance + 3;
        let size = usize::try_from(row_length * column_height).unwrap_or(0);
        let mut p = vec![0; size];
        let mut put = |at: i32, value: i32| {
            if let Some(cell) = usize::try_from(at).ok().and_then(|at| p.get_mut(at)) {
                *cell = value;
            }
        };
        let last = i32::try_from(size).unwrap_or(i32::MAX) - 1;
        for i in 0..row_length - distance - 1 {
            put(i, distance + 1);
            put(last - i, distance + 1);
        }
        for j in 0..=2 * distance {
            put(j * row_length, distance + 1 - j);
            put(last.min((j + distance + 1) * row_length + j), j);
        }
        Self {
            p,
            row_length,
            edit_distance: distance,
        }
    }

    fn index(&self, i: i32, j: i32) -> Option<usize> {
        let at = (j - i + self.edit_distance + 1) * self.row_length + j;
        usize::try_from(at).ok().filter(|&at| at < self.p.len())
    }

    /// `H(i, j)`.
    ///
    /// Outside the array (where Java throws `ArrayIndexOutOfBoundsException`) this reads
    /// `distance + 1`, the "too far" value.
    #[must_use]
    pub fn get(&self, i: i32, j: i32) -> i32 {
        self.index(i, j)
            .map_or(self.edit_distance + 1, |at| self.p[at])
    }

    /// Set `H(i, j)`; outside the array (where Java throws) nothing is written.
    pub fn set(&mut self, i: i32, j: i32, value: i32) {
        if let Some(at) = self.index(i, j) {
            self.p[at] = value;
        }
    }
}

/// A suggestion with its distances (`Speller.CandidateData`, `Speller.java:947-976`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    /// The suggested word.
    pub word: String,
    /// The sort key `edit_distance * 26 + 25 - frequency` (`getDistance()`), where `frequency`
    /// is the word's class 0-25 in a dictionary with frequencies and 0 otherwise.
    pub distance: i32,
    /// The edit distance the search found (`origDistance`, private in Java).
    pub edit_distance: i32,
}

/// A candidate while the search runs: the word as UTF-16 code units.
#[derive(Debug, Clone)]
struct CandidateData {
    word: Vec<u16>,
    orig_distance: i32,
    distance: i32,
}

/// The automaton a [`Dictionary`] holds, whichever format it is.
enum AnyFsa<'a> {
    Cfsa2(Cfsa2<'a>),
    Fsa5(Fsa5<'a>),
}

macro_rules! delegate {
    ($self:ident, $f:ident($($arg:expr),*)) => {
        match $self {
            AnyFsa::Cfsa2(fsa) => fsa.$f($($arg),*),
            AnyFsa::Fsa5(fsa) => fsa.$f($($arg),*),
        }
    };
}

impl Fsa for AnyFsa<'_> {
    fn root(&self) -> usize {
        delegate!(self, root())
    }
    fn label(&self, arc: usize) -> u8 {
        delegate!(self, label(arc))
    }
    fn is_final(&self, arc: usize) -> bool {
        delegate!(self, is_final(arc))
    }
    fn is_last(&self, arc: usize) -> bool {
        delegate!(self, is_last(arc))
    }
    fn target(&self, arc: usize) -> Option<usize> {
        delegate!(self, target(arc))
    }
    fn next_arc(&self, arc: usize) -> usize {
        delegate!(self, next_arc(arc))
    }
    fn len(&self) -> usize {
        delegate!(self, len())
    }
    fn arc_fits(&self, arc: usize) -> bool {
        delegate!(self, arc_fits(arc))
    }
}

/// What `FSATraversal.match` reports (`FSATraversal.java:121-159`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MatchKind {
    /// The whole sequence ends on a final arc.
    Exact,
    /// The first byte has no arc.
    NoMatch,
    /// A proper prefix of the sequence is in the automaton.
    AutomatonHasPrefix,
    /// The whole sequence was consumed and continues from this node.
    SequenceIsAPrefix(usize),
}

/// One step of decoding the bytes on the current path (`Speller.java:508-532`).
enum Decoded {
    /// The bytes form a character; this is its first UTF-16 code unit.
    Char(u16),
    /// The bytes are an incomplete (or invalid) sequence: keep collecting.
    Malformed,
    /// The bytes cannot be mapped: the path is dropped.
    Unmappable,
}

/// Suggests corrections for misspelled words from a morfologik dictionary.
///
/// See the [module documentation](self) for how closely it follows the Java class and why its
/// methods take `&mut self`.
pub struct Speller<'d> {
    fsa: AnyFsa<'d>,
    meta: &'d DictMeta,
    edit_distance: i32,
    effect_edit_distance: i32,
    h_matrix: HMatrix,
    candidate: Vec<u16>,
    word_len: i32,
    word_processed: Vec<u16>,
    /// Target character → the sources it replaces (`replacementsAnyToOne`).
    any_to_one: HashMap<u16, Vec<Vec<u16>>>,
    /// Two-character target → the sources it replaces (`replacementsAnyToTwo`).
    any_to_two: HashMap<[u16; 2], Vec<Vec<u16>>>,
    /// Source → its longer targets, in `.info` order (`replacementsTheRest`).
    the_rest: ReplacementPairs,
    contains_separators: bool,
    /// Arcs visited by the current search, against [`SEARCH_BUDGET`].
    work: usize,
}

impl std::fmt::Debug for Speller<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Speller")
            .field("edit_distance", &self.edit_distance)
            .finish_non_exhaustive()
    }
}

impl<'d> Speller<'d> {
    /// A speller over `dictionary` that suggests words up to `edit_distance` edits away.
    ///
    /// LanguageTool's `MorfologikSpeller` uses 1 unless a language asks for more.
    ///
    /// # Errors
    /// Returns an error if `edit_distance` exceeds [`MAX_WORD_LENGTH`]: the effective distance is
    /// capped at the word's length less one, so a larger value only makes the matrix larger.
    pub fn new(dictionary: &'d Dictionary, edit_distance: u32) -> Result<Self> {
        ensure!(
            edit_distance <= MAX_WORD_LEN.unsigned_abs(),
            "edit distance {edit_distance} exceeds the longest word the speller checks \
             ({MAX_WORD_LENGTH}); distances above a word's length act like its length"
        );
        let edit_distance = i32::try_from(edit_distance)?;
        // `Dictionary::new` validated the header and the automaton.
        let fsa = if dictionary.bytes[4] == CFSA2_VERSION {
            AnyFsa::Cfsa2(Cfsa2::parse(&dictionary.bytes)?)
        } else {
            AnyFsa::Fsa5(Fsa5::parse(&dictionary.bytes)?)
        };
        let meta = &dictionary.meta;
        let mut speller = Self {
            fsa,
            meta,
            edit_distance,
            effect_edit_distance: 0,
            h_matrix: HMatrix::new(edit_distance, MAX_WORD_LEN),
            candidate: Vec::new(),
            word_len: 0,
            word_processed: Vec::new(),
            any_to_one: HashMap::new(),
            any_to_two: HashMap::new(),
            the_rest: Vec::new(),
            contains_separators: true,
            work: 0,
        };
        speller.create_replacements_maps();
        Ok(speller)
    }

    /// Sort the replacement pairs by the length of their target (`Speller.java:143-178`).
    fn create_replacements_maps(&mut self) {
        for (source, targets) in &self.meta.speller.replacement_pairs {
            for target in targets {
                match target[..] {
                    [one] => self.any_to_one.entry(one).or_default().push(source.clone()),
                    [a, b] => self
                        .any_to_two
                        .entry([a, b])
                        .or_default()
                        .push(source.clone()),
                    _ => match self.the_rest.iter_mut().find(|(k, _)| k == source) {
                        Some((_, list)) => list.push(target.clone()),
                        None => self.the_rest.push((source.clone(), vec![target.clone()])),
                    },
                }
            }
        }
    }

    fn separator_unit(&self) -> u16 {
        u16::from(self.meta.separator)
    }

    /// The bytes of `word` in the dictionary's encoding, or `None` where Java's encoder reports an
    /// error (a lone surrogate, a character the encoding lacks).
    fn encode(&self, word: &[u16]) -> Option<Vec<u8>> {
        let word = String::from_utf16(word).ok()?;
        match self.meta.encoding {
            None => Some(word.into_bytes()),
            Some(enc) => {
                let (bytes, _, had_errors) = enc.encode(&word);
                (!had_errors).then(|| bytes.into_owned())
            }
        }
    }

    /// Decode the bytes on the current path as the Java decoder does with `endOfInput` set.
    fn decode(&self, bytes: &[u8]) -> Decoded {
        let decoded = match self.meta.encoding {
            None => std::str::from_utf8(bytes).ok().map(str::to_owned),
            Some(enc) => enc
                .decode_without_bom_handling_and_without_replacement(bytes)
                .map(std::borrow::Cow::into_owned),
        };
        match decoded.and_then(|s| s.encode_utf16().next()) {
            Some(unit) => Decoded::Char(unit),
            // A single-byte charset never has an incomplete sequence: Java reports the byte as
            // unmappable, and the path is dropped (`Speller.java:528`).
            None if self
                .meta
                .encoding
                .is_some_and(encoding_rs::Encoding::is_single_byte) =>
            {
                Decoded::Unmappable
            }
            None => Decoded::Malformed,
        }
    }

    /// `FSATraversal.match` from the root.
    fn match_bytes(&self, bytes: &[u8]) -> MatchKind {
        let mut node = self.fsa.root();
        for (i, &byte) in bytes.iter().enumerate() {
            let Some(arc) = find_arc(&self.fsa, node, byte) else {
                return if i > 0 {
                    MatchKind::AutomatonHasPrefix
                } else {
                    MatchKind::NoMatch
                };
            };
            if i + 1 == bytes.len() && self.fsa.is_final(arc) {
                return MatchKind::Exact;
            }
            match self.fsa.target(arc) {
                Some(next) => node = next,
                None => return MatchKind::AutomatonHasPrefix,
            }
        }
        MatchKind::SequenceIsAPrefix(node)
    }

    /// Whether `word` is in the dictionary (`isInDictionary`).
    pub fn is_in_dictionary(&mut self, word: &str) -> bool {
        self.in_dict(&utf16(word))
    }

    /// `isInDictionary`, `Speller.java:251-278`.
    fn in_dict(&mut self, word: &[u16]) -> bool {
        let Some(bytes) = self.encode(word) else {
            return false;
        };
        let found = self.match_bytes(&bytes);
        // Java compares each `char` with the separator *byte*, sign-extended (line 265).
        let separator = i32::from(i8::from_ne_bytes([self.meta.separator]));
        if self.contains_separators && found == MatchKind::Exact {
            self.contains_separators = word.iter().any(|&c| i32::from(c) == separator);
        }
        if found == MatchKind::Exact && !self.contains_separators {
            return true;
        }
        match found {
            MatchKind::SequenceIsAPrefix(node) => {
                self.contains_separators
                    && !bytes.is_empty()
                    && find_arc(&self.fsa, node, self.meta.separator).is_some()
            }
            _ => false,
        }
    }

    /// The frequency class 0-25 of `word`, 0 when the dictionary has none (`getFrequency`).
    #[must_use]
    pub fn frequency(&self, word: &str) -> i32 {
        self.frequency_of(&utf16(word))
    }

    /// `getFrequency`, `Speller.java:289-316`: the last byte of the first entry below
    /// `word SEPARATOR`, less `'A'`.
    fn frequency_of(&self, word: &[u16]) -> i32 {
        if !self.meta.frequency_included {
            return 0;
        }
        let Some(bytes) = self.encode(word) else {
            return 0;
        };
        let MatchKind::SequenceIsAPrefix(node) = self.match_bytes(&bytes) else {
            return 0;
        };
        let Some(arc) = find_arc(&self.fsa, node, self.meta.separator) else {
            return 0;
        };
        if self.fsa.is_final(arc) {
            return 0;
        }
        self.fsa
            .target(arc)
            .and_then(|below| first_final_label(&self.fsa, below))
            .map_or(0, |label| {
                i32::from(i8::from_ne_bytes([label])) - FIRST_RANGE_CODE
            })
    }

    /// Whether `word` is misspelled, after the dictionary's ignore rules (`isMisspelled`).
    ///
    /// Port of `Speller.java:221-238`; the conditions run in the Java order, which matters
    /// because the dictionary lookups update the speller's state.
    pub fn is_misspelled(&mut self, word: &str) -> bool {
        let sm = &self.meta.speller;
        let mut w = utf16(word);
        if !sm.input_conversion.is_empty() {
            w = apply_replacements(&w, &sm.input_conversion);
        }
        let (ignore_punctuation, ignore_numbers, ignore_camel, ignore_upper, convert_case) = (
            sm.ignore_punctuation,
            sm.ignore_numbers,
            sm.ignore_camel_case,
            sm.ignore_all_uppercase,
            sm.convert_case,
        );
        let is_alpha = w.len() != 1 || is_alphabetic(w[0]);
        // One early return per conjunct of the Java expression, in its order.
        if w.is_empty()
            || (ignore_punctuation && !is_alpha)
            || (ignore_numbers && w.iter().any(|&c| is_digit(c)))
            || (ignore_camel && is_camel_case_units(&w))
            || (ignore_upper && is_alpha && is_all_uppercase(&w))
            || self.in_dict(&w)
        {
            return false;
        }
        // `!(!mixed && (lower || upper))` in Java.
        !convert_case
            || is_mixed_case(&w)
            || !(self.in_dict(&self.to_lower(&w))
                || is_all_uppercase(&w) && self.in_dict(&self.initial_uppercase(&w)))
    }

    /// The first unit as is, the rest lower-cased (`initialUppercase`, `Speller.java:240-242`).
    fn initial_uppercase(&self, w: &[u16]) -> Vec<u16> {
        let split = w.len().min(1);
        let mut out = w[..split].to_vec();
        out.extend(self.to_lower(&w[split..]));
        out
    }

    /// Whether `word` is in `CamelCase` (`isCamelCase`, `Speller.java:839-846`).
    #[must_use]
    pub fn is_camel_case(&self, word: &str) -> bool {
        is_camel_case_units(&utf16(word))
    }

    /// Whether the dictionary treats upper and lower case as equivalent (`convertsCase`).
    #[must_use]
    pub fn converts_case(&self) -> bool {
        self.meta.speller.convert_case
    }

    /// `String.toLowerCase(locale)`.
    fn to_lower(&self, w: &[u16]) -> Vec<u16> {
        convert_case(w, self.turkic(), CaseDirection::Lower)
    }

    /// `String.toUpperCase(locale)`.
    fn to_upper(&self, w: &[u16]) -> Vec<u16> {
        convert_case(w, self.turkic(), CaseDirection::Upper)
    }

    fn turkic(&self) -> bool {
        matches!(self.meta.speller.locale.as_deref(), Some("tr" | "az"))
    }

    /// Suggestions for a misspelled run-on word, as `prefix suffix` (`replaceRunOnWords`).
    pub fn replace_run_on_words(&mut self, original: &str) -> Vec<String> {
        self.replace_run_on_word_candidates(original)
            .into_iter()
            .map(|c| c.word)
            .collect()
    }

    /// [`Self::replace_run_on_words`] with distances (`replaceRunOnWordCandidates`).
    ///
    /// Port of `Speller.java:326-351`: every split whose two halves are words (the second also
    /// when it is capitalised and its lower case is a word, the first also when its lower case is
    /// one), with edit distance 1.
    pub fn replace_run_on_word_candidates(&mut self, original: &str) -> Vec<Candidate> {
        let mut out = Vec::new();
        let mut w = utf16(original);
        if !self.meta.speller.input_conversion.is_empty() {
            w = apply_replacements(&w, &self.meta.speller.input_conversion);
        }
        if !self.in_dict(&w) && self.meta.speller.runon_words {
            for i in 1..w.len() {
                let (prefix, suffix) = w.split_at(i);
                if self.in_dict(suffix)
                    || (!is_not_capitalized_word(suffix) && self.in_dict(&self.to_lower(suffix)))
                {
                    let joined = || [prefix, &[u16::from(b' ')], suffix].concat();
                    if self.in_dict(prefix)
                        || (is_upper(prefix[0]) && self.in_dict(&self.to_lower(prefix)))
                    {
                        let word =
                            apply_replacements(&joined(), &self.meta.speller.output_conversion);
                        let data = self.candidate_data(word, 1);
                        out.push(public(&data));
                    }
                }
            }
        }
        out
    }

    /// Words similar to `word`, even when `word` itself is in the dictionary (`findSimilarWords`).
    pub fn find_similar_words(&mut self, word: &str) -> Vec<String> {
        self.find_similar_word_candidates(word)
            .into_iter()
            .map(|c| c.word)
            .collect()
    }

    /// [`Self::find_similar_words`] with distances (`findSimilarWordCandidates`).
    pub fn find_similar_word_candidates(&mut self, word: &str) -> Vec<Candidate> {
        self.find_candidates(word, true)
    }

    /// Suggestions for `word`, none when it is in the dictionary (`findReplacements`).
    pub fn find_replacements(&mut self, word: &str) -> Vec<String> {
        self.find_replacement_candidates(word)
            .into_iter()
            .map(|c| c.word)
            .collect()
    }

    /// [`Self::find_replacements`] with distances (`findReplacementCandidates`).
    pub fn find_replacement_candidates(&mut self, word: &str) -> Vec<Candidate> {
        self.find_candidates(word, false)
    }

    /// Every spelling of `word` the multi-character replacement pairs give, the word itself first
    /// (`getAllReplacements(word, 0, 0)`).
    #[must_use]
    pub fn all_replacements(&self, word: &str) -> Vec<String> {
        let mut budget = VARIANT_BUDGET;
        self.get_all_replacements(&utf16(word), 0, 0, &mut budget)
            .iter()
            .map(|w| String::from_utf16_lossy(w))
            .collect()
    }

    /// `findReplacementCandidates(word, evenIfWordInDictionary)`, `Speller.java:429-503`.
    fn find_candidates(&mut self, word: &str, even_if_in_dictionary: bool) -> Vec<Candidate> {
        let mut word = utf16(word);
        if !self.meta.speller.input_conversion.is_empty() {
            word = apply_replacements(&word, &self.meta.speller.input_conversion);
        }
        let mut candidates: Vec<CandidateData> = Vec::new();
        self.work = 0;
        if !word.is_empty()
            && word.len() < MAX_WORD_LENGTH
            && (!self.in_dict(&word) || even_if_in_dictionary)
        {
            let words_to_check = self.variants(&word, &mut candidates);
            let mut i = 1;
            for checked in words_to_check {
                i += 1;
                if i > UPPER_SEARCH_LIMIT {
                    break;
                }
                self.word_len = i32::try_from(checked.len()).unwrap_or(i32::MAX);
                self.word_processed = checked;
                if self.word_len < MIN_WORD_LENGTH && i > 2 {
                    break;
                }
                self.candidate = vec![0; MAX_WORD_LENGTH];
                self.effect_edit_distance = if self.word_len <= self.edit_distance {
                    self.word_len - 1
                } else {
                    self.edit_distance
                };
                let root = self.fsa.root();
                self.find_repl(&mut candidates, 0, root, &[], 0, 0);
            }
        }
        candidates.sort_by_key(|c| c.distance);
        let mut seen: HashSet<Vec<u16>> = HashSet::new();
        let mut result = Vec::with_capacity(candidates.len());
        for cd in candidates {
            let replaced = apply_replacements(&cd.word, &self.meta.speller.output_conversion);
            if seen.insert(replaced.clone()) && replaced != word {
                result.push(public(&self.candidate_data(replaced, cd.orig_distance)));
            }
        }
        result
    }

    /// The spellings of `word` to search (`Speller.java:438-464`), adding the ones that are words
    /// already, in any of their case forms, as candidates at distance 0.
    fn variants(&mut self, word: &[u16], candidates: &mut Vec<CandidateData>) -> Vec<Vec<u16>> {
        if word.len() <= 1 {
            return vec![word.to_vec()];
        }
        let mut budget = VARIANT_BUDGET;
        let all = self.get_all_replacements(word, 0, 0, &mut budget);
        for checked in &all {
            if self.in_dict(checked) {
                candidates.push(self.candidate_data(checked.clone(), 0));
                continue;
            }
            let lower = self.to_lower(checked);
            let upper = self.to_upper(checked);
            if self.in_dict(&lower) {
                candidates.push(self.candidate_data(lower.clone(), 0));
            }
            if self.in_dict(&upper) {
                candidates.push(self.candidate_data(upper, 0));
            }
            if lower.len() > 1 {
                let mut first_upper = lower.clone();
                first_upper[0] = simple_upper(lower[0]);
                if self.in_dict(&first_upper) {
                    candidates.push(self.candidate_data(first_upper, 0));
                }
            }
        }
        all
    }

    /// `new CandidateData(word, distance)`: the sort key folds in the word's frequency.
    fn candidate_data(&self, word: Vec<u16>, distance: i32) -> CandidateData {
        let frequency = self.frequency_of(&word);
        CandidateData {
            word,
            orig_distance: distance,
            distance: distance * FREQ_RANGES + FREQ_RANGES - frequency - 1,
        }
    }

    fn word_at(&self, i: i32) -> u16 {
        unit(&self.word_processed, i)
    }

    fn cand_at(&self, i: i32) -> u16 {
        unit(&self.candidate, i)
    }

    fn push_candidate(&self, candidates: &mut Vec<CandidateData>, cand_index: i32, dist: i32) {
        let end = usize::try_from(cand_index + 1).unwrap_or(0);
        let word = self.candidate[..end.min(self.candidate.len())].to_vec();
        candidates.push(self.candidate_data(word, dist));
    }

    /// The recursive walk of `findRepl`, `Speller.java:505-583`.
    ///
    /// Every recursive call follows an arc, so the recursion is no deeper than the automaton's
    /// longest path ([`super::MAX_DEPTH`], checked when the dictionary was loaded).
    fn find_repl(
        &mut self,
        candidates: &mut Vec<CandidateData>,
        depth: i32,
        node: usize,
        prev_bytes: &[u8],
        word_index: i32,
        cand_index: i32,
    ) {
        let mut arc = node;
        loop {
            if self.work >= SEARCH_BUDGET {
                return;
            }
            self.work += 1;
            let mut bytes = prev_bytes.to_vec();
            bytes.push(self.fsa.label(arc));
            match self.decode(&bytes) {
                Decoded::Malformed => {
                    if let Some(next) = self.fsa.target(arc) {
                        // Note: depth is not incremented (line 525).
                        self.find_repl(candidates, depth, next, &bytes, word_index, cand_index);
                    }
                }
                Decoded::Unmappable => {}
                Decoded::Char(c) => {
                    // Java would throw `ArrayIndexOutOfBoundsException` past the candidate array.
                    let Some(slot) = usize::try_from(cand_index)
                        .ok()
                        .and_then(|i| self.candidate.get_mut(i))
                    else {
                        return;
                    };
                    *slot = c;
                    self.after_char(candidates, arc, depth, word_index, cand_index);
                }
            }
            if self.fsa.is_last(arc) {
                return;
            }
            arc = self.fsa.next_arc(arc);
        }
    }

    /// The three ways to continue once the arc's character is in the candidate
    /// (`Speller.java:534-580`): a replacement pair whose target is the last two characters, one
    /// whose target is the last character, and the plain edit-distance step.
    fn after_char(
        &mut self,
        candidates: &mut Vec<CandidateData>,
        arc: usize,
        depth: i32,
        word_index: i32,
        cand_index: i32,
    ) {
        let eff = self.effect_edit_distance;
        let tail = self.word_len - 1;
        // Replacement "any to two".
        let length = self.match_any_to_two(word_index, cand_index);
        if length > 0 {
            if self.is_end_of_candidate(arc, word_index) {
                let mut dist = self.h_matrix.get(depth - 1, depth - 1);
                if dist <= eff {
                    // Extra letters in the word after the replacement.
                    dist += (tail - (word_index + length - 2)).abs();
                    if dist <= eff {
                        self.push_candidate(candidates, cand_index, dist);
                    }
                }
            }
            if let Some(next) =
                (self.fsa.target(arc)).filter(|_| self.is_arc_not_terminal(arc, cand_index))
            {
                let x = self.h_matrix.get(depth, depth);
                let diagonal = self.h_matrix.get(depth - 1, depth - 1);
                self.h_matrix.set(depth, depth, diagonal);
                self.find_repl(
                    candidates,
                    depth.max(0),
                    next,
                    &[],
                    word_index + length - 1,
                    cand_index + 1,
                );
                self.h_matrix.set(depth, depth, x);
            }
        }
        // Replacement "any to one".
        let length = self.match_any_to_one(word_index, cand_index);
        if length > 0 {
            if self.is_end_of_candidate(arc, word_index) {
                let mut dist = self.h_matrix.get(depth, depth);
                if dist <= eff {
                    dist += (tail - (word_index + length - 1)).abs();
                    if dist <= eff {
                        self.push_candidate(candidates, cand_index, dist);
                    }
                }
            }
            if let Some(next) =
                (self.fsa.target(arc)).filter(|_| self.is_arc_not_terminal(arc, cand_index))
            {
                self.find_repl(
                    candidates,
                    depth,
                    next,
                    &[],
                    word_index + length,
                    cand_index + 1,
                );
            }
        }
        // General case.
        if self.cuted(depth, word_index, cand_index) <= eff {
            if self.is_end_of_candidate(arc, word_index) {
                let dist = self.ed(tail - (word_index - depth), depth, tail, cand_index);
                if dist <= eff {
                    self.push_candidate(candidates, cand_index, dist);
                }
            }
            if let Some(next) =
                (self.fsa.target(arc)).filter(|_| self.is_arc_not_terminal(arc, cand_index))
            {
                self.find_repl(
                    candidates,
                    depth + 1,
                    next,
                    &[],
                    word_index + 1,
                    cand_index + 1,
                );
            }
        }
    }

    /// `isArcNotTerminal`, `Speller.java:585-588`.
    fn is_arc_not_terminal(&self, arc: usize, cand_index: i32) -> bool {
        self.fsa.target(arc).is_some()
            && !(self.contains_separators && self.cand_at(cand_index) == self.separator_unit())
    }

    /// `isEndOfCandidate`, `Speller.java:590-594`.
    fn is_end_of_candidate(&self, arc: usize, word_index: i32) -> bool {
        (self.fsa.is_final(arc) || self.is_before_separator(arc))
            && (self.word_len - 1 - word_index).abs() <= self.effect_edit_distance
    }

    /// `isBeforeSeparator`, `Speller.java:596-602`.
    fn is_before_separator(&self, arc: usize) -> bool {
        self.contains_separators
            && self
                .fsa
                .target(arc)
                .and_then(|node| find_arc(&self.fsa, node, self.meta.separator))
                .is_some_and(|sep| self.fsa.target(sep).is_some())
    }

    /// One cell of the edit-distance matrix (`ed`, `Speller.java:613-637`).
    ///
    /// `i` and `j` are the lengths less one of the word and candidate prefixes, `word_index` and
    /// `cand_index` the positions of their last characters. With $H$ the matrix and $a$, $b$ those
    /// characters:
    /// $$H(i+1, j+1) = \begin{cases} H(i, j) & a = b \\ 1 + \min(H(i-1, j-1), H(i+1, j), H(i, j+1))
    /// & \text{transposed} \\ 1 + \min(H(i, j), H(i+1, j), H(i, j+1)) & \text{otherwise}
    /// \end{cases}$$
    fn ed(&mut self, i: i32, j: i32, word_index: i32, cand_index: i32) -> i32 {
        let h = &self.h_matrix;
        let result = if self.are_equal(self.word_at(word_index), self.cand_at(cand_index)) {
            h.get(i, j)
        } else if word_index > 0
            && cand_index > 0
            && self.word_at(word_index) == self.cand_at(cand_index - 1)
            && self.word_at(word_index - 1) == self.cand_at(cand_index)
        {
            1 + h
                .get(i - 1, j - 1)
                .min(h.get(i + 1, j))
                .min(h.get(i, j + 1))
        } else {
            1 + h.get(i, j).min(h.get(i + 1, j)).min(h.get(i, j + 1))
        };
        self.h_matrix.set(i + 1, j + 1, result);
        result
    }

    /// Whether two characters count as equal (`areEqual`, `Speller.java:640-670`).
    fn are_equal(&self, x: u16, y: u16) -> bool {
        if x == y {
            return true;
        }
        let sm = &self.meta.speller;
        if sm
            .equivalent_chars
            .iter()
            .find(|(k, _)| *k == x)
            .is_some_and(|(_, list)| list.contains(&y))
        {
            return true;
        }
        if sm.ignore_diacritics {
            let (xn, yn) = (nfd_first(x), nfd_first(y));
            if xn == yn {
                return true;
            }
            if sm.convert_case && is_letter(xn) && is_lower(xn) != is_lower(yn) {
                return simple_lower(xn) == simple_lower(yn);
            }
            return false;
        }
        false
    }

    /// The cut-off edit distance (`cuted`, `Speller.java:680-694`).
    ///
    /// $\min_{l \le i \le u} H(i, \text{depth})$ over the word prefixes within the edit distance
    /// $e$ of the candidate's length: $l = \max(0, \text{depth} - e)$,
    /// $u = \min(\text{wordLen} - 1 - (\text{wordIndex} - \text{depth}), \text{depth} + e)$.
    fn cuted(&mut self, depth: i32, word_index: i32, cand_index: i32) -> i32 {
        let eff = self.effect_edit_distance;
        let l = (depth - eff).max(0);
        let u = (self.word_len - 1 - (word_index - depth)).min(depth + eff);
        let mut min_ed = eff + 1;
        for (i, wi) in (l..=u).zip(word_index + l - depth..) {
            min_ed = min_ed.min(self.ed(i, depth, wi, cand_index));
        }
        min_ed
    }

    /// Match the candidate's last character against a replacement source in the word
    /// (`matchAnyToOne`, `Speller.java:697-710`); returns the source's length, or 0.
    fn match_any_to_one(&self, word_index: i32, cand_index: i32) -> i32 {
        let Some(sources) = self.any_to_one.get(&self.cand_at(cand_index)) else {
            return 0;
        };
        for rep in sources {
            let len = i32::try_from(rep.len()).unwrap_or(i32::MAX);
            let mut i = 0;
            while i < len
                && word_index + i < self.word_len
                && unit(rep, i) == self.word_at(word_index + i)
            {
                i += 1;
            }
            if i == len {
                return i;
            }
        }
        0
    }

    /// Match the candidate's last two characters against a replacement source in the word
    /// (`matchAnyToTwo`, `Speller.java:712-733`); returns the source's length, or 0.
    fn match_any_to_two(&self, word_index: i32, cand_index: i32) -> i32 {
        if cand_index <= 0 || cand_index >= MAX_WORD_LEN || word_index <= 0 {
            return 0;
        }
        let key = [self.cand_at(cand_index - 1), self.cand_at(cand_index)];
        let Some(sources) = self.any_to_two.get(&key) else {
            return 0;
        };
        for rep in sources {
            if rep.len() == 2
                && word_index < self.word_len
                && key[0] == self.word_at(word_index - 1)
                && key[1] == self.word_at(word_index)
            {
                return 0; // An unnecessary replacement.
            }
            let len = i32::try_from(rep.len()).unwrap_or(i32::MAX);
            let mut i = 0;
            while i < len
                && word_index - 1 + i < self.word_len
                && unit(rep, i) == self.word_at(word_index - 1 + i)
            {
                i += 1;
            }
            if i == len {
                return i;
            }
        }
        0
    }

    /// `getAllReplacements`, `Speller.java:868-912`: the word with every combination of the
    /// longer replacement pairs applied, from left to right, the unchanged branch first.
    ///
    /// `budget` caps the variants (not in Java, see [`VARIANT_BUDGET`]).
    fn get_all_replacements(
        &self,
        s: &[u16],
        from_index: i32,
        level: i32,
        budget: &mut usize,
    ) -> Vec<Vec<u16>> {
        if level > MAX_RECURSION_LEVEL || *budget <= 1 {
            *budget = budget.saturating_sub(1);
            return vec![s.to_vec()];
        }
        let mut replaced = Vec::new();
        let mut index = MAX_WORD_LEN;
        let mut key: &[u16] = &[];
        let mut key_length = 0;
        let mut found = false;
        // The first replacement source after `from_index`, the longest where several start there.
        for (aux_key, _) in &self.the_rest {
            let aux_index = index_of(s, aux_key, from_index);
            let aux_len = i32::try_from(aux_key.len()).unwrap_or(i32::MAX);
            if aux_index > -1
                && (aux_index < index || (aux_index == index && aux_len >= key_length))
            {
                index = aux_index;
                key = aux_key;
                key_length = aux_len;
            }
        }
        let reps = if index < MAX_WORD_LEN {
            self.the_rest.iter().find(|(k, _)| k[..] == *key)
        } else {
            None
        };
        if let Some((_, reps)) = reps {
            let start = usize::try_from(index).unwrap_or(0);
            for rep in reps {
                if !found {
                    replaced.extend(self.get_all_replacements(
                        s,
                        index + key_length,
                        level + 1,
                        budget,
                    ));
                    found = true;
                }
                // Skip a replacement already there (do not replace L by L·L in L·L).
                let rep_len = i32::try_from(rep.len()).unwrap_or(i32::MAX);
                let ind = index_of(s, rep, from_index - rep_len + 1);
                if rep_len > key_length && ind > -1 && (ind == index || ind == index - rep_len + 1)
                {
                    continue;
                }
                let mut sb = s.to_vec();
                sb.splice(start..start + key.len(), rep.iter().copied());
                replaced.extend(self.get_all_replacements(&sb, index + rep_len, level + 1, budget));
            }
        }
        if !found {
            *budget = budget.saturating_sub(1);
            replaced.push(s.to_vec());
        }
        replaced
    }

    /// Arcs the last suggestion search visited.
    #[cfg(test)]
    pub(crate) fn last_search_work(&self) -> usize {
        self.work
    }

    /// Set the word and candidate directly (`setWordAndCandidate`, a Java test hook).
    #[cfg(test)]
    fn set_word_and_candidate(&mut self, word: &str, candidate: &str) {
        self.word_processed = utf16(word);
        self.word_len = i32::try_from(self.word_processed.len()).unwrap_or(i32::MAX);
        self.candidate = utf16(candidate);
        self.effect_edit_distance = if self.word_len <= self.edit_distance {
            self.word_len - 1
        } else {
            self.edit_distance
        };
    }
}

/// The public form of a candidate.
fn public(cd: &CandidateData) -> Candidate {
    Candidate {
        word: String::from_utf16_lossy(&cd.word),
        distance: cd.distance,
        edit_distance: cd.orig_distance,
    }
}

fn utf16(s: &str) -> Vec<u16> {
    s.encode_utf16().collect()
}

/// `v[i]`, or 0 where Java would throw `ArrayIndexOutOfBoundsException` (the search keeps its
/// indices inside the word and candidate, so this is a guard, not a code path).
fn unit(v: &[u16], i: i32) -> u16 {
    usize::try_from(i)
        .ok()
        .and_then(|i| v.get(i))
        .copied()
        .unwrap_or(0)
}

/// The label of the first final arc, in pre-order, at or below `node`: what the first sequence
/// of `ByteSequenceIterator.restartFrom(node)` ends with (`ByteSequenceIterator.java`, `advance`).
fn first_final_label(fsa: &impl Fsa, node: usize) -> Option<u8> {
    let mut stack = vec![node];
    let mut budget = FREQUENCY_BUDGET;
    while let Some(arc) = stack.pop() {
        budget = budget.checked_sub(1)?;
        if !fsa.is_last(arc) {
            stack.push(fsa.next_arc(arc));
        }
        if fsa.is_final(arc) {
            return Some(fsa.label(arc));
        }
        if let Some(child) = fsa.target(arc) {
            stack.push(child);
        }
    }
    None
}

/// `String.indexOf(needle, from)` on code units; -1 when absent.
fn index_of(haystack: &[u16], needle: &[u16], from: i32) -> i32 {
    let from = usize::try_from(from.max(0)).unwrap_or(0);
    if needle.is_empty() || from > haystack.len() {
        return -1;
    }
    haystack[from..]
        .windows(needle.len())
        .position(|w| w == needle)
        .and_then(|p| i32::try_from(p + from).ok())
        .unwrap_or(-1)
}

/// Longest string [`apply_replacements`] builds before it stops.
///
/// Java loops for good when a pair's target contains its source after the source's end
/// (`a` → `ba` keeps finding the `a` it just wrote); this stops it instead.
const MAX_REPLACED_LENGTH: usize = 1 << 14;

/// `DictionaryLookup.applyReplacements` (`DictionaryLookup.java:259-271`): each pair in order,
/// every occurrence from left to right, the search resuming `source.len()` after the last match.
fn apply_replacements(word: &[u16], pairs: &[(Vec<u16>, Vec<u16>)]) -> Vec<u16> {
    let mut sb = word.to_vec();
    for (key, value) in pairs {
        let key_len = i32::try_from(key.len()).unwrap_or(i32::MAX);
        let mut index = index_of(&sb, key, 0);
        while index != -1 && sb.len() <= MAX_REPLACED_LENGTH {
            let start = usize::try_from(index).unwrap_or(0);
            sb.splice(start..start + key.len(), value.iter().copied());
            index = index_of(&sb, key, index + key_len);
        }
    }
    sb
}

/// Returns distinct dictionary entries matching `word` ignoring single-character ASCII/Unicode
/// case (e.g. `Youtube` -> `YouTube`, `ipod` -> `iPod`),
/// walking only matching case arcs in the FSA without allocating an edit-distance matrix.
#[must_use]
pub fn exact_case_variants(dictionary: &Dictionary, word: &str) -> Vec<String> {
    if word.is_empty() || word.chars().count() > MAX_WORD_LENGTH {
        return Vec::new();
    }
    let fsa = if dictionary.bytes[4] == CFSA2_VERSION {
        let Ok(c) = Cfsa2::parse(&dictionary.bytes) else {
            return Vec::new();
        };
        AnyFsa::Cfsa2(c)
    } else {
        let Ok(f) = Fsa5::parse(&dictionary.bytes) else {
            return Vec::new();
        };
        AnyFsa::Fsa5(f)
    };
    let meta = &dictionary.meta;
    let encode_char = |ch: char| -> Option<Vec<u8>> {
        let mut buf = [0u8; 4];
        let s = ch.encode_utf8(&mut buf);
        match meta.encoding {
            None => Some(s.as_bytes().to_vec()),
            Some(enc) => {
                let (bytes, _, had_errors) = enc.encode(s);
                (!had_errors).then(|| bytes.into_owned())
            }
        }
    };
    let mut steps: Vec<Vec<(char, Vec<u8>)>> = Vec::with_capacity(word.chars().count());
    for ch in word.chars() {
        let mut opts = Vec::with_capacity(2);
        let cu = u16::try_from(ch as u32).ok();
        let mut pushed = false;
        if let Some(u) = cu {
            if let Some(lc) = char::from_u32(u32::from(simple_lower(u)))
                && let Some(bytes) = encode_char(lc)
            {
                opts.push((lc, bytes));
                pushed = true;
            }
            if let Some(uc) = char::from_u32(u32::from(simple_upper(u)))
                && !opts.iter().any(|(existing, _)| *existing == uc)
                && let Some(bytes) = encode_char(uc)
            {
                opts.push((uc, bytes));
                pushed = true;
            }
        }
        if !pushed && let Some(bytes) = encode_char(ch) {
            opts.push((ch, bytes));
        }
        if opts.is_empty() {
            return Vec::new();
        }
        steps.push(opts);
    }
    let sep = meta.separator;
    let mut out = Vec::new();
    let mut cur = String::with_capacity(word.len());
    let mut visits = 0usize;
    let root = fsa.root();
    walk_case_variants(
        &fsa,
        root,
        &steps,
        0,
        sep,
        word,
        &mut cur,
        &mut out,
        &mut visits,
    );
    out
}

#[allow(clippy::too_many_arguments)]
fn walk_case_variants(
    fsa: &AnyFsa<'_>,
    node: usize,
    steps: &[Vec<(char, Vec<u8>)>],
    idx: usize,
    sep: u8,
    orig: &str,
    cur: &mut String,
    out: &mut Vec<String>,
    visits: &mut usize,
) {
    const MAX_RESULTS: usize = 8;
    const MAX_VISITS: usize = 256;
    if out.len() >= MAX_RESULTS || *visits >= MAX_VISITS {
        return;
    }
    *visits += 1;
    let is_last_step = idx + 1 == steps.len();
    for (ch, bytes) in &steps[idx] {
        let mut cur_node = node;
        let mut matched = true;
        let mut last_arc = 0usize;
        for (bi, &b) in bytes.iter().enumerate() {
            let Some(arc) = find_arc(fsa, cur_node, b) else {
                matched = false;
                break;
            };
            last_arc = arc;
            if bi + 1 < bytes.len() {
                let Some(next) = fsa.target(arc) else {
                    matched = false;
                    break;
                };
                cur_node = next;
            }
        }
        if !matched {
            continue;
        }
        cur.push(*ch);
        if is_last_step {
            let accepted = if fsa.is_final(last_arc) {
                true
            } else {
                fsa.target(last_arc)
                    .is_some_and(|next| find_arc(fsa, next, sep).is_some())
            };
            if accepted && cur.as_str() != orig && !out.contains(cur) {
                out.push(cur.clone());
            }
        } else if let Some(next) = fsa.target(last_arc) {
            walk_case_variants(fsa, next, steps, idx + 1, sep, orig, cur, out, visits);
        }
        cur.pop();
        if out.len() >= MAX_RESULTS || *visits >= MAX_VISITS {
            return;
        }
    }
}

#[derive(Clone, Copy)]
enum CaseDirection {
    Lower,
    Upper,
}

/// `String.toLowerCase(locale)` / `toUpperCase(locale)` on UTF-16 code units.
///
/// Full case mapping (`ß` → `SS`), with the Turkish and Azeri dotted and dotless `i` when
/// `turkic`; lone surrogates stay as they are, as in Java.
fn convert_case(w: &[u16], turkic: bool, direction: CaseDirection) -> Vec<u16> {
    let convert = |s: &str| -> String {
        match (direction, turkic) {
            (CaseDirection::Lower, false) => s.to_lowercase(),
            (CaseDirection::Upper, false) => s.to_uppercase(),
            (CaseDirection::Lower, true) => s
                .replace("I\u{307}", "i")
                .replace('I', "\u{131}")
                .replace('\u{130}', "i")
                .to_lowercase(),
            (CaseDirection::Upper, true) => s.replace('i', "\u{130}").to_uppercase(),
        }
    };
    if let Ok(s) = String::from_utf16(w) {
        return convert(&s).encode_utf16().collect();
    }
    let mut out = Vec::with_capacity(w.len());
    for item in char::decode_utf16(w.iter().copied()) {
        match item {
            Ok(c) => out.extend(convert(c.encode_utf8(&mut [0; 4])).encode_utf16()),
            Err(e) => out.push(e.unpaired_surrogate()),
        }
    }
    out
}

fn general_category(c: u16) -> GeneralCategory {
    CodePointMapData::<GeneralCategory>::new().get32(u32::from(c))
}

/// `Character.isLetter(char)`.
fn is_letter(c: u16) -> bool {
    matches!(
        general_category(c),
        GeneralCategory::UppercaseLetter
            | GeneralCategory::LowercaseLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
    )
}

/// `Speller.isAlphabetic` (`Speller.java:746-750`): a letter or a letter number.
fn is_alphabetic(c: u16) -> bool {
    is_letter(c) || general_category(c) == GeneralCategory::LetterNumber
}

/// `Character.isDigit(char)`.
fn is_digit(c: u16) -> bool {
    general_category(c) == GeneralCategory::DecimalNumber
}

/// `Character.isUpperCase(char)`: `Lu` or `Other_Uppercase`.
fn is_upper(c: u16) -> bool {
    char::from_u32(u32::from(c)).is_some_and(char::is_uppercase)
}

/// `Character.isLowerCase(char)`: `Ll` or `Other_Lowercase`.
fn is_lower(c: u16) -> bool {
    char::from_u32(u32::from(c)).is_some_and(char::is_lowercase)
}

/// `Character.toUpperCase(char)`: the simple mapping, unchanged where it leaves the BMP.
fn simple_upper(c: u16) -> u16 {
    simple_case(c, icu_casemap::CaseMapperBorrowed::simple_uppercase)
}

/// `Character.toLowerCase(char)`.
fn simple_lower(c: u16) -> u16 {
    simple_case(c, icu_casemap::CaseMapperBorrowed::simple_lowercase)
}

fn simple_case(
    c: u16,
    map: impl Fn(icu_casemap::CaseMapperBorrowed<'static>, char) -> char,
) -> u16 {
    char::from_u32(u32::from(c))
        .map(|ch| map(CaseMapper::new(), ch))
        .and_then(|ch| u16::try_from(u32::from(ch)).ok())
        .unwrap_or(c)
}

/// `Normalizer.normalize(String.valueOf(c), NFD).charAt(0)`.
fn nfd_first(c: u16) -> u16 {
    let Some(ch) = char::from_u32(u32::from(c)) else {
        return c; // A lone surrogate normalises to itself.
    };
    DecomposingNormalizerBorrowed::new_nfd()
        .normalize_iter(std::iter::once(ch))
        .next()
        .and_then(|d| d.encode_utf16(&mut [0; 2]).first().copied())
        .unwrap_or(c)
}

/// `isAllUppercase`, `Speller.java:773-781`: no lower-case letter.
fn is_all_uppercase(s: &[u16]) -> bool {
    !s.iter().any(|&c| is_letter(c) && is_lower(c))
}

/// `isNotAllLowercase`, `Speller.java:787-795`: some letter is not lower case.
fn is_not_all_lowercase(s: &[u16]) -> bool {
    s.iter().any(|&c| is_letter(c) && !is_lower(c))
}

/// `isNotCapitalizedWord`, `Speller.java:801-812`.
fn is_not_capitalized_word(s: &[u16]) -> bool {
    match s.split_first() {
        Some((&first, rest)) if is_upper(first) => {
            rest.iter().any(|&c| is_letter(c) && !is_lower(c))
        }
        _ => true,
    }
}

/// `isMixedCase`, `Speller.java:830-832`.
fn is_mixed_case(s: &[u16]) -> bool {
    !is_all_uppercase(s) && is_not_capitalized_word(s) && is_not_all_lowercase(s)
}

/// `isCamelCase`, `Speller.java:839-846`.
fn is_camel_case_units(s: &[u16]) -> bool {
    !s.is_empty()
        && !is_all_uppercase(s)
        && is_not_capitalized_word(s)
        && is_upper(s[0])
        && (s.len() <= 1 || is_lower(s[1]))
        && is_not_all_lowercase(s)
}

#[cfg(test)]
mod tests;
