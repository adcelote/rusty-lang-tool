//! `MorfologikAmericanSpellerRule.isMisspelled`: LT 6.8's en-US verdict.
//!
//! The rule (`AbstractEnglishSpellerRule` over `MorfologikSpellerRule`) does not override
//! `isMisspelled(String)`, so the verdict is `MorfologikSpellerRule.isMisspelled`
//! (`MorfologikSpellerRule.java:284-319`) over `speller1`, a `MorfologikMultiSpeller` with edit
//! distance 1 (`MorfologikSpellerRule.java:248-266`), and `checkCompound` is on
//! (`AbstractEnglishSpellerRule.java:415`). Unlike the suggestion path, this verdict consults
//! neither the ignore list nor the prohibit list.

use rlt_morfologik::Dictionary;
use rlt_morfologik::speller::Speller;

use crate::lines::{prepare_line_en, read_lines};
use crate::{SpellError, fsa, java};

/// The binary dictionary (`MorfologikAmericanSpellerRule.java:35`).
pub(crate) const DICT: &str = "en/hunspell/en_US.dict";
/// Its metadata, also used for the plain-text dictionary (`MorfologikMultiSpeller.java:274`).
pub(crate) const INFO: &str = "en/hunspell/en_US.info";
/// The plain-text dictionaries, in the order `initSpeller` lists them
/// (`MorfologikSpellerRule.java:249-258`): `getSpellingFileName()`, then
/// `getAdditionalSpellingFileNames()` (`AbstractEnglishSpellerRule.java:54-58`).
pub(crate) const PLAIN: [&str; 4] = [
    "en/hunspell/spelling.txt",
    "en/hunspell/spelling_custom.txt",
    "spelling_global.txt",
    "en/multiwords.txt",
];
/// `getLanguageVariantSpellingFileName()` (`MorfologikAmericanSpellerRule.java:36`).
pub(crate) const VARIANT: &str = "en/hunspell/spelling_en-US.txt";

/// `SpellingCheckRule.LANGUAGETOOL` and `LANGUAGETOOLER`, which `MorfologikSpeller.isMisspelled`
/// always accepts (`MorfologikSpeller.java:99`).
const ALWAYS_CORRECT: [&str; 2] = ["LanguageTool", "LanguageTooler"];

pub(crate) struct English {
    binary: Dictionary,
    /// The automaton built from the plain-text lists; `None` if they hold no word.
    plain: Option<Dictionary>,
}

impl English {
    pub(crate) fn new(
        file: &dyn Fn(&str) -> Result<Vec<u8>, SpellError>,
    ) -> Result<Self, SpellError> {
        let info = String::from_utf8_lossy(&file(INFO)?).into_owned();
        let meta =
            || rlt_morfologik::parse_info(&info).map_err(|e| SpellError::Dictionary(e.to_string()));
        let binary = Dictionary::new(file(DICT)?, meta()?)
            .map_err(|e| SpellError::Dictionary(e.to_string()))?;
        let words = plain_words(file)?;
        let refs: Vec<&[u8]> = words.iter().map(String::as_bytes).collect();
        let plain = match fsa::build_fsa5(&refs) {
            Some(bytes) => Some(
                Dictionary::new(bytes, meta()?)
                    .map_err(|e| SpellError::Dictionary(e.to_string()))?,
            ),
            None => None,
        };
        // Both dictionaries must take a speller; checking here keeps `is_misspelled` infallible.
        speller(&binary)?;
        if let Some(p) = &plain {
            speller(p)?;
        }
        tracing::debug!(plain_words = words.len(), "loaded the en-US speller");
        Ok(Self { binary, plain })
    }

    /// `MorfologikSpellerRule.isMisspelled(speller1, word)` (lines 293-319) with `checkCompound`
    /// on and the default `compoundRegex` `-`.
    pub(crate) fn is_misspelled(&self, word: &str) -> bool {
        if !self.multi_is_misspelled(word) {
            return false;
        }
        if word.contains('-') {
            // `compoundRegex.split(word)` is `String.split("-")`.
            return java::split(word, '-')
                .into_iter()
                .any(|part| self.multi_is_misspelled(part));
        }
        true
    }

    /// `MorfologikMultiSpeller.isMisspelled` (lines 339-346): misspelled unless some dictionary
    /// accepts the word.
    fn multi_is_misspelled(&self, word: &str) -> bool {
        std::iter::once(&self.binary)
            .chain(self.plain.as_ref())
            .all(|d| speller_is_misspelled(d, word))
    }

    /// Exact membership check against the plain-text word lists (`spelling_global.txt`,
    /// `en/multiwords.txt`, etc.), bypassing Morfologik's `ignore_numbers`, `ignore_camel_case`,
    /// and `ignore_all_uppercase` shortcuts.
    pub(crate) fn is_known_multiword(&self, phrase: &str) -> bool {
        self.plain
            .as_ref()
            .and_then(|d| speller(d).ok())
            .is_some_and(|mut s| s.is_in_dictionary(phrase))
    }

    /// Frequency class 0..=25 from `en_US.dict`, falling back to lowercase if the exact form has
    /// no entry (e.g. sentence-initial capitalization).
    pub(crate) fn frequency(&self, word: &str) -> i32 {
        speller(&self.binary).map_or(0, |s| {
            let exact = s.frequency(word);
            if exact > 0 {
                exact
            } else {
                let lower = word.to_lowercase();
                if lower == word {
                    0
                } else {
                    s.frequency(&lower)
                }
            }
        })
    }

    pub(crate) fn binary_dict(&self) -> &Dictionary {
        &self.binary
    }

    pub(crate) fn plain_dict(&self) -> Option<&Dictionary> {
        self.plain.as_ref()
    }
}

/// `MorfologikSpeller.isMisspelled` (lines 98-105).
///
/// LanguageTool keeps one `Speller` per dictionary, and morfologik's `Speller` clears its
/// `containsSeparators` flag for good once a word without the separator matches a whole entry
/// (`Speller.java:262-270`). A fresh speller per word answers the same: in the plain-text
/// automaton no word contains the separator `+` (`English.prepareLineForSpeller` drops such
/// lines), so with the flag set a word is accepted exactly when it matches an entry, as with the
/// flag clear; in the binary dictionary every entry is `word+base+tag`, so no separator-free word
/// matches a whole entry and the flag never clears. The agreement test (118,779 words in one
/// process, so with LT's shared spellers) found no difference.
fn speller_is_misspelled(dict: &Dictionary, word: &str) -> bool {
    if word.is_empty() || ALWAYS_CORRECT.contains(&word) {
        return false;
    }
    speller(dict).map_or(true, |mut s| s.is_misspelled(word))
}

fn speller(dict: &Dictionary) -> Result<Speller<'_>, SpellError> {
    Speller::new(dict, 1).map_err(|e| SpellError::Dictionary(e.to_string()))
}

/// The plain-text dictionary's words: `MorfologikMultiSpeller`'s `dictCache` loader
/// (lines 55-87) over the files concatenated into one stream (`getBufferedReader`, lines 190-196,
/// so a file without a final newline runs into the next one), then the language-variant file and
/// `LanguageTool`.
///
/// The loader is called once per plain-text path with the same, already exhausted reader
/// (lines 263-267): only the first call reads the files; every call adds the variant file's lines
/// (empty after the first) and `LanguageTool` again, which repeats a word and changes nothing.
fn plain_words(
    file: &dyn Fn(&str) -> Result<Vec<u8>, SpellError>,
) -> Result<Vec<String>, SpellError> {
    let mut joined = Vec::new();
    for path in PLAIN {
        joined.extend(file(path)?);
    }
    let mut words = speller_lines(&joined);
    words.extend(speller_lines(&file(VARIANT)?));
    words.push("LanguageTool".to_owned());
    Ok(words)
}

/// `getLines` (lines 66-87): each line through `prepareLineForSpeller`, skipping comments and
/// empty results, cut at `#` and trimmed.
fn speller_lines(bytes: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    for original in read_lines(bytes) {
        for line in prepare_line_en(&original) {
            if line.starts_with('#') || line.is_empty() {
                continue;
            }
            let line = java::trim(java::split(&line, '#').first().copied().unwrap_or_default());
            if !line.is_empty() {
                out.push(line.to_owned());
            }
        }
    }
    out
}
