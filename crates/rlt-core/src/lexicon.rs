//! The word lookups LanguageTool's Java rule filters make outside the sentence being checked.
//!
//! Filters such as `FindSuggestionsFilter` tag a word on its own (`getTagger().tag(List.of(word))`)
//! and ask a speller for similar words; others ask the language's spelling rule whether a word is
//! misspelled, or its multi-word speller for suggestions. [`Lexicon`] is the seam to the data that
//! answers them, loaded by the engine; a matcher without one skips the rules whose filter needs it.

/// Word lookups for one language, as LT's rule filters make them.
///
/// Implementations are read-only after construction, so one value can serve every matcher thread.
pub trait Lexicon: Send + Sync {
    /// The POS tags the language's tagger gives `word` on its own, without sentence context (LT
    /// `language.getTagger().tag(Collections.singletonList(word))`).
    ///
    /// Empty if the tagger does not know the word.
    fn word_tags(&self, word: &str) -> Vec<String>;

    /// The words of the POS dictionary one edit from `word`, in morfologik's order (LT
    /// `new MorfologikSpeller(posDict).findSimilarWords(word)`, as `FindSuggestionsFilter` calls it).
    ///
    /// `None` if this lexicon has no speller over the POS dictionary.
    fn similar_words(&self, word: &str) -> Option<Vec<String>>;

    /// Whether the language's spelling rule calls `word` misspelled (LT
    /// `language.getDefaultSpellingRule().isMisspelled(word)`).
    ///
    /// `None` if this lexicon has no spelling data.
    fn is_misspelled(&self, word: &str) -> Option<bool> {
        let _ = word;
        None
    }

    /// Whether any token of `text`, split by the language's word tokenizer (whitespace tokens
    /// included), is misspelled: the `isMisspelled(String, Language)` of LT's
    /// `MultitokenSpellerFilter` and `AbstractSuppressMisspelledSuggestionsFilter`.
    ///
    /// `None` if this lexicon has no spelling data.
    fn is_phrase_misspelled(&self, text: &str) -> Option<bool> {
        let _ = text;
        None
    }

    /// The language's multi-word speller's suggestions for `text` (LT
    /// `language.getMultitokenSpeller().getSuggestions(text, accepted)`), where `accepted` says the
    /// spelling rule accepts every token of `text`.
    ///
    /// `None` if this lexicon has no multi-word speller.
    fn multitoken_suggestions(&self, text: &str, accepted: bool) -> Option<Vec<String>> {
        let _ = (text, accepted);
        None
    }

    /// Whether a single word is known in the lexicon (including morphology/compounds).
    fn is_known(&self, word: &str) -> bool {
        !self.word_tags(word).is_empty()
    }

    /// Whether every word-like token in `phrase` is known (multi-word suggestions).
    fn is_known_phrase(&self, phrase: &str) -> bool {
        phrase
            .split(|c: char| !c.is_alphanumeric() && c != '\'' && c != '’' && c != '-')
            .filter(|w| w.chars().any(char::is_alphabetic))
            .all(|w| self.is_known(w))
    }

    /// `(lemma, tag)` readings assigned to a single `word` by the language's tagger.
    fn readings(&self, word: &str) -> Vec<(String, String)> {
        let _ = word;
        Vec::new()
    }

    /// Lower-case spell alphabet for edit-distance candidate generation.
    fn spell_alphabet(&self) -> &'static str {
        crate::spell::ASCII_ALPHABET
    }
}
