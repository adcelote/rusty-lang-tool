//! LanguageTool 6.8's spelling verdicts for en-US, de-DE and es, ported from Java.
//!
//! [`LtSpelling::is_misspelled`] answers as `Language.getDefaultSpellingRule().isMisspelled(word)`
//! does for LT's `AmericanEnglish` (`MorfologikAmericanSpellerRule`), `GermanyGerman`
//! (`GermanSpellerRule`) and `Spanish` (`MorfologikSpanishSpellerRule`): the call LT's rule
//! filters make (`AbstractSuppressMisspelledSuggestionsFilter`, `RemoveUnknownCompoundsFilter`,
//! `GermanNumberInWordFilter`, `MultitokenSpellerFilter`).
//! [`LtSpelling::multitoken_suggestions`] answers as `MultitokenSpeller.getSuggestions(phrase,
//! accepted)` of `EnglishMultitokenSpeller`, `GermanMultitokenSpeller` and
//! `SpanishMultitokenSpeller`.
//!
//! The data comes from one artifact, `resources/<lang>/spell.rkyv`, which `cargo xtask build-spell`
//! extracts from LT's jars; the library only takes its bytes, so it runs on wasm32 too.
//!
//! Two differences from Java are deliberate:
//!
//! - `MultitokenSpeller` caches results by phrase alone, ignoring the `accepted` flag
//!   (`MultitokenSpeller.java:70-84`), so in Java a phrase asked again with the other flag gets the
//!   first answer. This port has no cache and always answers for the flag given.
//! - Where Java would throw (`computeSuggestions` on a phrase that normalises to nothing), the port
//!   returns no suggestions.

mod artifact;
mod english;
mod fsa;
mod german;
mod hunspell;
mod java;
mod lines;
mod multitoken;
mod spanish;

pub use artifact::{ResourceFile, SPELL_FORMAT_VERSION, SpellData, VerbForms, to_bytes};

use english::English;
use german::German;
use multitoken::{Flavour, MultitokenSpeller};
use spanish::Spanish;

/// Why an artifact could not be loaded.
#[derive(Debug, thiserror::Error)]
pub enum SpellError {
    /// The bytes are not a valid `spell.rkyv`.
    #[error("invalid spell artifact: {0}")]
    Artifact(String),
    /// The artifact was built for another format version.
    #[error("spell artifact has format version {found}, this build reads {expected}")]
    Version {
        /// The artifact's version.
        found: u32,
        /// [`SPELL_FORMAT_VERSION`].
        expected: u32,
    },
    /// The artifact's language has no port (`en`, `de`, `es`).
    #[error("no spelling port for language {0:?} (supported: en, de, es)")]
    Language(String),
    /// A resource the language needs is missing from the artifact.
    #[error("spell artifact lacks {0}")]
    MissingFile(String),
    /// A dictionary in the artifact is malformed.
    #[error("bad dictionary: {0}")]
    Dictionary(String),
}

/// The resource paths (under `org/languagetool/resource/`) a language's artifact must hold, or
/// `None` if the language has no port.
#[must_use]
pub fn resource_paths(lang: &str) -> Option<Vec<&'static str>> {
    let (own, flavour): (Vec<&'static str>, Flavour) = match lang {
        "en" => (
            [english::DICT, english::INFO]
                .into_iter()
                .chain(english::PLAIN)
                .chain([english::VARIANT])
                .collect(),
            Flavour::English,
        ),
        "de" => (
            [german::AFF, german::DIC, german::IGNORE]
                .into_iter()
                .chain(german::SPELLING)
                .chain(german::PROHIBIT)
                .collect(),
            Flavour::German,
        ),
        "es" => (
            [spanish::DICT, spanish::INFO]
                .into_iter()
                .chain(spanish::PLAIN)
                .collect(),
            Flavour::Spanish,
        ),
        _ => return None,
    };
    let mut paths = own;
    for p in multitoken::files(flavour) {
        if !paths.contains(p) {
            paths.push(p);
        }
    }
    Some(paths)
}

/// Optional resource paths that enhance ranking when present in the runtime jars (without
/// breaking older `spell.rkyv` artifacts that omit them).
#[must_use]
pub fn optional_resource_paths(lang: &str) -> Vec<&'static str> {
    match lang {
        "de" => vec![german::FREQ_DICT, german::FREQ_INFO],
        _ => Vec::new(),
    }
}

/// The verbs whose forms German's `LineExpander` needs (`ab_reisen` lines name `reisen`), read
/// from `data`'s word lists; `cargo xtask build-spell` stores their forms in
/// [`SpellData::verb_forms`].
///
/// # Errors
/// Returns [`SpellError::MissingFile`] if a word list is missing.
pub fn german_prefixed_verbs(data: &SpellData) -> Result<Vec<String>, SpellError> {
    german::prefixed_verbs(&|path: &str| {
        data.file(path)
            .map(<[u8]>::to_vec)
            .ok_or_else(|| SpellError::MissingFile(path.to_owned()))
    })
}

/// The language-specific verdict.
enum Checker {
    English(Box<English>),
    German(Box<German>),
    Spanish(Box<Spanish>),
}

/// One language's spelling verdicts, loaded from a `spell.rkyv` artifact.
pub struct LtSpelling {
    lang: String,
    checker: Checker,
    multitoken: MultitokenSpeller,
}

impl std::fmt::Debug for LtSpelling {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LtSpelling")
            .field("lang", &self.lang)
            .finish_non_exhaustive()
    }
}

impl LtSpelling {
    /// Load from the bytes of a `spell.rkyv` artifact (any alignment).
    ///
    /// # Errors
    /// Returns [`SpellError`] if the bytes are not a valid artifact of this format version, its
    /// language has no port, or a resource it needs is missing or malformed.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SpellError> {
        let data = artifact::from_bytes(bytes).map_err(|e| SpellError::Artifact(e.to_string()))?;
        Self::from_data(&data)
    }

    /// Load from an already deserialized artifact.
    ///
    /// # Errors
    /// As [`LtSpelling::from_bytes`], less the decoding.
    pub fn from_data(data: &SpellData) -> Result<Self, SpellError> {
        if data.version != SPELL_FORMAT_VERSION {
            return Err(SpellError::Version {
                found: data.version,
                expected: SPELL_FORMAT_VERSION,
            });
        }
        let file = |path: &str| {
            data.file(path)
                .map(<[u8]>::to_vec)
                .ok_or_else(|| SpellError::MissingFile(path.to_owned()))
        };
        let (checker, flavour) = match data.lang.as_str() {
            "en" => (
                Checker::English(Box::new(English::new(&file)?)),
                Flavour::English,
            ),
            "de" => (
                Checker::German(Box::new(German::new(&file, &data.verb_forms)?)),
                Flavour::German,
            ),
            "es" => (
                Checker::Spanish(Box::new(Spanish::new(&file)?)),
                Flavour::Spanish,
            ),
            other => return Err(SpellError::Language(other.to_owned())),
        };
        let contents = multitoken::files(flavour)
            .iter()
            .map(|p| file(p))
            .collect::<Result<Vec<_>, _>>()?;
        let multitoken = MultitokenSpeller::new(flavour, &contents);
        Ok(Self {
            lang: data.lang.clone(),
            checker,
            multitoken,
        })
    }

    /// The language code the artifact was built for (`en`, `de`, or `es`).
    #[must_use]
    pub fn lang(&self) -> &str {
        &self.lang
    }

    /// Whether LT's default spelling rule for the language calls `word` misspelled
    /// (`SpellingCheckRule.isMisspelled(String)` as the rule overrides it).
    #[must_use]
    pub fn is_misspelled(&self, word: &str) -> bool {
        match &self.checker {
            Checker::English(e) => e.is_misspelled(word),
            Checker::German(g) => g.is_misspelled(word),
            Checker::Spanish(s) => s.is_misspelled(word),
        }
    }

    /// Whether `phrase` is an exact entry in the language's plain-text spelling/ignore lists
    /// (such as multi-word proper names in `spelling_global.txt`), bypassing single-token
    /// heuristics like `ignore_numbers`, `ignore_camel_case`, and `ignore_all_uppercase`.
    #[must_use]
    pub fn is_known_multiword(&self, phrase: &str) -> bool {
        match &self.checker {
            Checker::English(e) => e.is_known_multiword(phrase),
            Checker::German(g) => g.is_known_multiword(phrase),
            Checker::Spanish(s) => s.is_known_multiword(phrase),
        }
    }

    /// Frequency class 0..=25 from the language's binary Morfologik dictionary (`getFrequency`),
    /// or `0` when unavailable (e.g. older German `spell.rkyv` artifacts without `de_DE.dict`).
    #[must_use]
    pub fn word_frequency(&self, word: &str) -> i32 {
        match &self.checker {
            Checker::English(e) => e.frequency(word),
            Checker::German(g) => g.frequency(word),
            Checker::Spanish(s) => s.frequency(word),
        }
    }

    /// Distinct dictionary entries matching `word` ignoring single-character case (e.g.
    /// `Youtube` -> `YouTube`, `ipod` -> `iPod`).
    #[must_use]
    pub fn exact_case_variants(&self, word: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut collect = |dict: &rlt_morfologik::Dictionary| {
            for cand in rlt_morfologik::speller::exact_case_variants(dict, word) {
                if cand != word && !self.is_misspelled(&cand) && !out.contains(&cand) {
                    out.push(cand);
                }
            }
        };
        match &self.checker {
            Checker::English(e) => {
                collect(e.binary_dict());
                if let Some(plain) = e.plain_dict() {
                    collect(plain);
                }
            }
            Checker::German(g) => {
                if let Some(freq) = g.freq_dict() {
                    collect(freq);
                }
            }
            Checker::Spanish(s) => {
                collect(s.binary_dict());
                if let Some(plain) = s.plain_dict() {
                    collect(plain);
                }
            }
        }
        out
    }

    /// Fallback suggestions from the language's binary Morfologik dictionary (using LT's
    /// `replacement-pairs`, `equivalent-chars`, and frequency classes) filtered through
    /// [`Self::is_misspelled`]. Intended for words where the primary edit-1/edit-2 search yields
    /// zero candidates (e.g. words absent from `tagger.rkyv` or needing LT replacement pairs).
    #[must_use]
    pub fn fallback_suggestions(&self, word: &str) -> Vec<String> {
        let dict = match &self.checker {
            Checker::English(e) => Some(e.binary_dict()),
            Checker::German(g) => g.freq_dict(),
            Checker::Spanish(s) => Some(s.binary_dict()),
        };
        let Some(dict) = dict else {
            return Vec::new();
        };
        let mut out = Vec::new();
        let word_starts_hyphen = word.starts_with('-');
        let word_ends_hyphen = word.ends_with('-');
        let ok_cand = |cand: &str, word: &str| {
            cand != word
                && (word_starts_hyphen || !cand.starts_with('-'))
                && (word_ends_hyphen || !cand.ends_with('-'))
                && !self.is_misspelled(cand)
        };
        if let Ok(mut s1) = rlt_morfologik::speller::Speller::new(dict, 1) {
            for cand in s1.find_replacements(word) {
                if ok_cand(&cand, word) && !out.contains(&cand) {
                    out.push(cand);
                    if out.len() >= 5 {
                        return out;
                    }
                }
            }
        }
        let word_len = word.chars().count();
        if out.is_empty() && word_len >= 3 {
            if let Ok(mut s2) = rlt_morfologik::speller::Speller::new(dict, 2) {
                let first_lc = word.chars().next().map(char::to_lowercase);
                let same_first = |cand: &str| {
                    first_lc
                        .clone()
                        .zip(cand.chars().next().map(char::to_lowercase))
                        .is_some_and(|(a, b)| a.eq(b))
                };
                for cand in s2.find_replacements(word) {
                    if ok_cand(&cand, word) && !out.contains(&cand) {
                        out.push(cand);
                        if out.len() >= 20 {
                            break;
                        }
                    }
                }
                // On distance-2 fallbacks, prefer candidates keeping the initial letter (e.g.
                // `kriminale` -> `kriminelle` ahead of higher-frequency `originale`).
                out.sort_by_key(|c| !same_first(c));
                out.truncate(5);
            }
        }
        // Mirror LT 6.8 `MorfologikSpellerRule.getSuggestions`: fall back to edit distance 3 when
        // distances 1 and 2 find nothing for words of length >= 5 (e.g. `Unforturntly` ->
        // `Unfortunately`, `errounuosly` -> `erroneously`, `chracterictcs` -> `characteristics`).
        // Guard the upper length so pathological compounds don't blow up `SEARCH_BUDGET`.
        if out.is_empty() && (5..=24).contains(&word_len) {
            if let Ok(mut s3) = rlt_morfologik::speller::Speller::new(dict, 3) {
                for cand in s3.find_replacements(word) {
                    if ok_cand(&cand, word) && !out.contains(&cand) {
                        out.push(cand);
                        if out.len() >= 5 {
                            break;
                        }
                    }
                }
            }
        }
        out
    }

    /// `MultitokenSpeller.getSuggestions(original, accepted_by_speller)`: suggestions for a phrase,
    /// where `accepted_by_speller` says whether the speller accepts all of its tokens.
    #[must_use]
    pub fn multitoken_suggestions(&self, original: &str, accepted_by_speller: bool) -> Vec<String> {
        self.multitoken
            .suggestions(original, accepted_by_speller, &|w| self.is_misspelled(w))
            .unwrap_or_default()
    }
}
