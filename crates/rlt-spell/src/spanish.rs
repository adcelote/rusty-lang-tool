//! `MorfologikSpanishSpellerRule.isMisspelled`: LT 6.8's es verdict.
//!
//! `MorfologikSpanishSpellerRule` inherits `MorfologikSpellerRule.isMisspelled`
//! (`MorfologikSpellerRule.java:284-319`) over `speller1` (`MorfologikMultiSpeller` with edit
//! distance 1). Unlike `AbstractEnglishSpellerRule`, `checkCompound` stays `false`, so hyphenated
//! words are checked as whole tokens rather than split on `-`.

use rlt_morfologik::Dictionary;
use rlt_morfologik::speller::Speller;

use crate::lines::{prepare_line_es, read_lines};
use crate::{SpellError, fsa, java};

/// The binary dictionary (`MorfologikSpanishSpellerRule.java`).
pub(crate) const DICT: &str = "es/es-ES.dict";
/// Its metadata, also used for the plain-text dictionary.
pub(crate) const INFO: &str = "es/es-ES.info";
/// The plain-text dictionaries, in the order `initSpeller` lists them
/// (`getSpellingFileName()`, then `getAdditionalSpellingFileNames()` excluding absent files).
pub(crate) const PLAIN: [&str; 3] = [
    "es/hunspell/spelling.txt",
    "spelling_global.txt",
    "es/multiwords.txt",
];

/// `SpellingCheckRule.LANGUAGETOOL` and `LANGUAGETOOLER`, which `MorfologikSpeller.isMisspelled`
/// always accepts (`MorfologikSpeller.java:99`).
const ALWAYS_CORRECT: [&str; 2] = ["LanguageTool", "LanguageTooler"];

pub(crate) struct Spanish {
    binary: Dictionary,
    /// The automaton built from the plain-text lists; `None` if they hold no word.
    plain: Option<Dictionary>,
}

impl Spanish {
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
        speller(&binary)?;
        if let Some(p) = &plain {
            speller(p)?;
        }
        tracing::debug!(plain_words = words.len(), "loaded the es speller");
        Ok(Self { binary, plain })
    }

    /// `MorfologikSpellerRule.isMisspelled(speller1, word)` with `checkCompound = false`.
    pub(crate) fn is_misspelled(&self, word: &str) -> bool {
        self.multi_is_misspelled(word)
    }

    /// `MorfologikMultiSpeller.isMisspelled`: misspelled unless some dictionary accepts the word.
    fn multi_is_misspelled(&self, word: &str) -> bool {
        std::iter::once(&self.binary)
            .chain(self.plain.as_ref())
            .all(|d| speller_is_misspelled(d, word))
    }

    /// Exact membership check against the plain-text word lists (`spelling_global.txt`,
    /// `es/multiwords.txt`, etc.), bypassing Morfologik's `ignore_numbers`, `ignore_camel_case`,
    /// and `ignore_all_uppercase` shortcuts.
    pub(crate) fn is_known_multiword(&self, phrase: &str) -> bool {
        self.plain
            .as_ref()
            .and_then(|d| speller(d).ok())
            .is_some_and(|mut s| s.is_in_dictionary(phrase))
    }

    /// Frequency class 0..=25 from `es-ES.dict`, falling back to lowercase if the exact form has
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

fn speller_is_misspelled(dict: &Dictionary, word: &str) -> bool {
    if word.is_empty() || ALWAYS_CORRECT.contains(&word) {
        return false;
    }
    speller(dict).map_or(true, |mut s| s.is_misspelled(word))
}

fn speller(dict: &Dictionary) -> Result<Speller<'_>, SpellError> {
    Speller::new(dict, 1).map_err(|e| SpellError::Dictionary(e.to_string()))
}

fn plain_words(
    file: &dyn Fn(&str) -> Result<Vec<u8>, SpellError>,
) -> Result<Vec<String>, SpellError> {
    let mut joined = Vec::new();
    for path in PLAIN {
        joined.extend(file(path)?);
    }
    let mut words = speller_lines(&joined);
    words.push("LanguageTool".to_owned());
    Ok(words)
}

fn speller_lines(bytes: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    for original in read_lines(bytes) {
        for line in prepare_line_es(&original) {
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
