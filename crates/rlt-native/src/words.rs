//! Tagging one word as the language's LanguageTool tagger does, shared by the engine (for each
//! token of a sentence) and by [`NativeLexicon`] (for a word on its own, as LT's rule filters tag
//! one).

use std::borrow::Cow;
use std::sync::{Arc, LazyLock};

use regex::Regex;

use rlt_core::{Lexicon, Span, Token, capitalize_first, push_unique};
use rlt_lang::{Compounding, Normalization, WordTagger, WordTokenizer};
use rlt_morfologik::Dictionary;
use rlt_morfologik::speller::Speller;
use rlt_spell::LtSpelling;

use crate::tagger::{Tagger, WordData};
use crate::{case, compound, is_combining_mark};

/// Sentence-position context for German token tagging (`GermanTagger.tag`, LT 6.8).
#[allow(
    clippy::struct_excessive_bools,
    reason = "mirrors GermanTagger position and punctuation context flags"
)]
pub(crate) struct DeTagContext<'a> {
    pub(crate) at_first_pos: bool,
    pub(crate) de_is_first: &'a mut bool,
    pub(crate) prev_colon: bool,
    pub(crate) prev_colon_quote: bool,
    pub(crate) ignore_case: bool,
    pub(crate) next_text: Option<&'a str>,
}

/// The lexical half of the engine: the dictionary and how a word is looked up in it.
#[derive(Clone)]
pub(crate) struct WordAnalyzer {
    pub(crate) tagger: Arc<Tagger>,
    pub(crate) word_tagger: WordTagger,
    /// Compound-word splitting rules, if the language compounds (German); `None` otherwise.
    pub(crate) compounds: Option<&'static Compounding>,
    /// How surface forms are normalized to their dictionary-lookup key (Arabic strips tashkeel; the
    /// default `None` is a no-op, so en/de/ru stay byte-identical).
    pub(crate) normalization: Normalization,
}

impl WordAnalyzer {
    /// Add `token`'s readings: the dictionary's, as the language's tagger looks the word up; with
    /// `add_lowercase` (German at sentence start), its lower-case form's too; and, for an unknown
    /// word in a compounding language, those of its compound split.
    pub(crate) fn tag(&self, token: &mut Token, add_lowercase: bool) {
        if self.word_tagger == WordTagger::German {
            self.tag_german_standalone(token, add_lowercase);
            return;
        }
        // Tag by the normalized lookup key (Arabic: tashkeel stripped) while preserving the
        // token's surface text/span. en/de/ru + unvocalized input take the existing zero-alloc
        // `tag_token` path; only marked input allocates a stripped key.
        match (self.word_tagger, self.lookup_key(&token.text)) {
            (WordTagger::English, _) => self.en_tag_token(token),
            (WordTagger::German, _) => unreachable!(),
            (WordTagger::Spanish, _) => self.es_tag_token(token),
            (WordTagger::Lookup, Cow::Borrowed(_)) => {
                self.tagger.tag_token(token);
                if add_lowercase {
                    self.add_lowercase_analyses(token);
                }
            }
            (WordTagger::Lookup, Cow::Owned(key)) => {
                self.tagger.tag_token_as(token, &key);
                if add_lowercase {
                    self.add_lowercase_analyses(token);
                }
            }
        }
        // Out-of-lexicon word + a compounding language → try a compound split, taking the head
        // constituent's analyses (so e.g. German `Haustür` is tagged, not flagged unknown).
        self.try_compound_tag(token, add_lowercase);
    }

    fn tag_german_standalone(&self, token: &mut Token, add_lowercase: bool) {
        let word = token.text.clone();
        self.tagger.tag_token_exact(token, &word);
        let lower = word.to_lowercase();
        if add_lowercase && lower != word {
            self.tagger.tag_token_exact(token, &lower);
        }
        self.de_all_uppercase_fallback(token, &word, &lower);
        if token.tags.is_empty() {
            push_word_data(token, &self.de_substantivated_readings(&word, &lower, None));
        }
        self.try_compound_tag(token, add_lowercase);
        if token.tags.is_empty() {
            push_word_data(
                token,
                &self.de_prefixed_verb_readings(&word, &lower, add_lowercase),
            );
        }
    }

    /// Tag a token in a German sentence, mirroring LT's `GermanTagger.tag`: exact lookup,
    /// `isFirst`/colon lowercase fallback, all-uppercase capitalized/lowercase fallback,
    /// `getSubstantivatedForms`, compound/hyphenated splitting, and prefixed-verb fallback.
    pub(crate) fn tag_german(&self, token: &mut Token, ctx: &mut DeTagContext<'_>) {
        let word = token.text.clone();
        self.tagger.tag_token_exact(token, &word);
        let lower = word.to_lowercase();
        if (*ctx.de_is_first || ctx.prev_colon) && token.tags.is_empty() && ctx.ignore_case {
            if lower != word {
                self.tagger.tag_token_exact(token, &lower);
            }
            *ctx.de_is_first = word.is_empty() || !word.chars().all(char::is_alphanumeric);
        } else if ctx.at_first_pos && ctx.ignore_case {
            if lower != word {
                self.tagger.tag_token_exact(token, &lower);
            }
        } else if ctx.prev_colon_quote && token.tags.is_empty() && ctx.ignore_case && lower != word
        {
            self.tagger.tag_token_exact(token, &lower);
        }
        self.de_all_uppercase_fallback(token, &word, &lower);
        if token.tags.is_empty() {
            push_word_data(
                token,
                &self.de_substantivated_readings(&word, &lower, ctx.next_text),
            );
        }
        self.try_compound_tag(token, ctx.at_first_pos);
        if token.tags.is_empty() {
            push_word_data(
                token,
                &self.de_prefixed_verb_readings(&word, &lower, ctx.at_first_pos),
            );
        }
    }

    fn de_all_uppercase_fallback(&self, token: &mut Token, word: &str, lower: &str) {
        if token.tags.is_empty()
            && case::is_all_uppercase(word)
            && word.chars().any(char::is_alphabetic)
        {
            self.tagger.tag_token_exact(token, &capitalize_first(lower));
            if token.tags.is_empty() {
                self.tagger.tag_token_exact(token, lower);
            }
        }
    }

    fn try_compound_tag(&self, token: &mut Token, at_first_pos: bool) {
        if token.tags.is_empty() {
            if let Some(rules) = self.compounds {
                // LT's GermanTagger tries a compound split first and only then a
                // dash-linked word's last part.
                if let Some(analyses) =
                    compound::analyze_compound(&token.text, &self.tagger, rules, at_first_pos)
                        .or_else(|| compound::analyze_hyphenated(&token.text, &self.tagger, rules))
                {
                    push_word_data(token, &analyses);
                }
            }
        }
    }

    /// Whether `word` is in the lexicon, directly or as a compound.
    pub(crate) fn is_known(&self, word: &str) -> bool {
        let key = self.lookup_key(word);
        self.tagger.is_known(&key)
            || self
                .compounds
                .is_some_and(|rules| compound::is_compound(&key, &self.tagger, rules))
    }

    /// Whether LT's `EnglishTagger.tag` gives `word` a reading (v6.8, `EnglishTagger.java` lines
    /// 58-100): the word itself; its lower-case form unless it is lower-case or mixed-case; for an
    /// all-upper-case word, its capitalised form; for a word ending in `in'`, the `ing` form.
    pub(crate) fn en_is_tagged(&self, word: &str) -> bool {
        en_tagger_lookups(word, |key| self.tagger.is_known_exact(key))
    }

    /// Tag `token` as LT's `EnglishTagger.tag` does (see [`en_tagger_lookups`]).
    fn en_tag_token(&self, token: &mut Token) {
        let word = token.text.clone();
        en_tagger_lookups(&word, |key| self.tagger.tag_token_exact(token, key));
    }

    /// Whether LT's `SpanishTagger.tag` gives `word` a reading (v6.8): exact, lower-case (when
    /// neither lower-case nor mixed-case), capitalised (when all upper-case), or `additionalTags`.
    pub(crate) fn es_is_tagged(&self, word: &str) -> bool {
        if self.tagger.is_known_exact(word) {
            return true;
        }
        let lower = word.to_lowercase();
        let is_mixed = case::is_mixed_case(word);
        if lower != word && !is_mixed && self.tagger.is_known_exact(&lower) {
            return true;
        }
        if case::is_all_uppercase(word) && self.tagger.is_known_exact(&capitalize_first(&lower)) {
            return true;
        }
        !is_mixed && !self.es_additional_tags(word).is_empty()
    }

    /// Tag `token` as LT's `SpanishTagger.tag` does (v6.8): the exact readings, plus the
    /// lower-case form's for a word neither lower- nor mixed-case, plus the capitalised form's for
    /// an all-upper-case word; failing all, `additionalTags`.
    fn es_tag_token(&self, token: &mut Token) {
        let key = self.lookup_key(&token.text).into_owned();
        self.tagger.tag_token_exact(token, &key);
        let lower = key.to_lowercase();
        let is_mixed = case::is_mixed_case(&key);
        if lower != key && !is_mixed {
            self.tagger.tag_token_exact(token, &lower);
        }
        if case::is_all_uppercase(&key) {
            self.tagger
                .tag_token_exact(token, &capitalize_first(&lower));
        }
        if token.tags.is_empty() && !is_mixed {
            for (tag, lemma) in self.es_additional_tags(&key) {
                push_unique(&mut token.tags, &tag);
                push_unique(&mut token.lemmas, &lemma);
            }
        }
    }

    /// The exact-case readings of `word`, `None` if it has none.
    fn exact(&self, word: &str) -> Option<Vec<WordData>> {
        Some(self.tagger.analyses_exact(word)).filter(|ws| !ws.is_empty())
    }

    /// LT `SpanishTagger.additionalTags` (v6.8): `-mente`, `auto-`/`autor-`, `super-`, and
    /// hyphenated adjectives.
    fn es_additional_tags(&self, word: &str) -> Vec<(String, String)> {
        let mut out = Vec::new();
        let lower = word.to_lowercase();
        if let Some(stem) = lower.strip_suffix("mente") {
            if !stem.is_empty()
                && self
                    .exact(stem)
                    .is_some_and(|ws| ws.iter().any(|w| ES_ADJ_PART_FS.is_match(&w.tag)))
            {
                out.push(("RG".to_owned(), lower));
                return out;
            }
        }
        for (prefix, wants_r) in [("auto", false), ("autor", true)] {
            let Some(rest) = lower.strip_prefix(prefix) else {
                continue;
            };
            if rest.chars().nth(3).is_some() && rest.starts_with('r') == wants_r {
                if let Some(analyses) = self.exact(rest) {
                    for wd in analyses {
                        if wd.tag.starts_with('V') && wd.tag.len() >= 2 {
                            out.push((wd.tag, format!("{prefix}{}", wd.lemma)));
                        }
                    }
                    if !out.is_empty() {
                        return out;
                    }
                }
            }
        }
        if let Some(caps) = ES_SUPER_VOWELS.captures(word) {
            if let Some(analyses) = self.exact(&caps[1].to_lowercase()) {
                for wd in analyses {
                    if wd.tag.starts_with("AQ")
                        || (wd.tag.starts_with('V') && wd.tag.as_bytes().get(2) == Some(&b'P'))
                    {
                        out.push((wd.tag, format!("super{}", wd.lemma)));
                    }
                }
                if !out.is_empty() {
                    return out;
                }
            }
        }
        if let Some((left, right)) = word.rsplit_once('-') {
            if !left.is_empty() && !right.is_empty() {
                let left_lower = left.to_lowercase();
                if !ES_NO_ADJ_PREFIX.is_match(&left_lower)
                    && self
                        .exact(&left_lower)
                        .is_some_and(|ws| ws.iter().any(|w| ES_ADJ_MS.is_match(&w.tag)))
                {
                    if let Some(wd) = self.exact(&right.to_lowercase()).and_then(|ws| {
                        ws.into_iter()
                            .find(|w| w.tag.starts_with("AQ") && w.tag.len() >= 3)
                    }) {
                        out.push((wd.tag, format!("{left_lower}-{}", wd.lemma)));
                    }
                }
            }
        }
        out
    }

    /// Add the analyses of `token`'s lower-case form when it differs ("Ich" also gets "ich").
    fn add_lowercase_analyses(&self, token: &mut Token) {
        let lower = token.text.to_lowercase();
        if lower == token.text {
            return;
        }
        if let Some(analyses) = self.tagger.analyses(&lower) {
            for wd in &analyses {
                push_unique(&mut token.tags, &wd.tag);
                push_unique(&mut token.lemmas, &wd.lemma);
            }
        }
    }

    /// The dictionary-lookup key for a surface form under this engine's normalization. For
    /// `StripCombiningMarks`, drop every nonspacing mark; otherwise borrow the surface unchanged
    /// (zero-cost for en/de/ru, and for Arabic input that carries no tashkeel).
    fn lookup_key<'a>(&self, surface: &'a str) -> Cow<'a, str> {
        if self.normalization == Normalization::StripCombiningMarks
            && surface.chars().any(is_combining_mark)
        {
            Cow::Owned(surface.chars().filter(|c| !is_combining_mark(*c)).collect())
        } else {
            Cow::Borrowed(surface)
        }
    }

    /// All `(lemma, tag)` pairs assigned to `word` by this analyzer's word tagger.
    pub(crate) fn readings(&self, word: &str, add_lowercase: bool) -> Vec<(String, String)> {
        let mut out = Vec::new();
        match self.word_tagger {
            WordTagger::English => {
                let key = self.lookup_key(word).into_owned();
                en_tagger_lookups(&key, |k| push_exact_readings(&self.tagger, k, &mut out));
            }
            WordTagger::German => {
                let mut any = push_exact_readings(&self.tagger, word, &mut out);
                let lower = word.to_lowercase();
                if add_lowercase && lower != word {
                    any |= push_exact_readings(&self.tagger, &lower, &mut out);
                }
                if !any && case::is_all_uppercase(word) && word.chars().any(char::is_alphabetic) {
                    any = push_exact_readings(&self.tagger, &capitalize_first(&lower), &mut out);
                    if !any {
                        push_exact_readings(&self.tagger, &lower, &mut out);
                    }
                }
                if out.is_empty() {
                    for wd in self.de_substantivated_readings(word, &lower, None) {
                        push_reading(&mut out, wd.lemma, wd.tag);
                    }
                }
            }
            WordTagger::Spanish => {
                let key = self.lookup_key(word).into_owned();
                let mut any = push_exact_readings(&self.tagger, &key, &mut out);
                let lower = key.to_lowercase();
                let is_mixed = case::is_mixed_case(&key);
                if lower != key && !is_mixed {
                    any |= push_exact_readings(&self.tagger, &lower, &mut out);
                }
                if case::is_all_uppercase(&key) {
                    any |= push_exact_readings(&self.tagger, &capitalize_first(&lower), &mut out);
                }
                if !any && !is_mixed {
                    for (tag, lemma) in self.es_additional_tags(&key) {
                        push_reading(&mut out, lemma, tag);
                    }
                }
            }
            WordTagger::Lookup => {
                let key = self.lookup_key(word);
                if let Some(analyses) = self.tagger.analyses(&key) {
                    for wd in analyses {
                        push_reading(&mut out, wd.lemma, wd.tag);
                    }
                }
                if add_lowercase {
                    let lower = key.to_lowercase();
                    if lower != *key {
                        if let Some(analyses) = self.tagger.analyses(&lower) {
                            for wd in analyses {
                                push_reading(&mut out, wd.lemma, wd.tag);
                            }
                        }
                    }
                }
            }
        }
        if out.is_empty() {
            if let Some(rules) = self.compounds {
                if let Some(analyses) =
                    compound::analyze_compound(word, &self.tagger, rules, add_lowercase)
                        .or_else(|| compound::analyze_hyphenated(word, &self.tagger, rules))
                {
                    for wd in analyses {
                        push_reading(&mut out, wd.lemma, wd.tag);
                    }
                }
            }
        }
        if out.is_empty() && self.word_tagger == WordTagger::German {
            let lower = word.to_lowercase();
            for wd in self.de_prefixed_verb_readings(word, &lower, add_lowercase) {
                push_reading(&mut out, wd.lemma, wd.tag);
            }
        }
        out
    }
}

fn push_word_data(token: &mut Token, analyses: &[WordData]) {
    for wd in analyses {
        push_unique(&mut token.tags, &wd.tag);
        push_unique(&mut token.lemmas, &wd.lemma);
    }
}

fn push_reading(out: &mut Vec<(String, String)>, lemma: String, tag: String) {
    if !out.iter().any(|(l, t)| l == &lemma && t == &tag) {
        out.push((lemma, tag));
    }
}

fn push_exact_readings(tagger: &Tagger, key: &str, out: &mut Vec<(String, String)>) -> bool {
    let analyses = tagger.analyses_exact(key);
    let any = !analyses.is_empty();
    for wd in analyses {
        push_reading(out, wd.lemma, wd.tag);
    }
    any
}

/// The dictionary lookups of LT's `EnglishTagger.tag` (v6.8, `EnglishTagger.java` lines 58-89), in
/// order: `word`; its lower-case form when `word` is capitalised or all upper-case (not lower-case,
/// not mixed-case), *in addition to* the word's own readings; if neither had any, the capitalised form
/// of an all-upper-case word (`FRANCE` → `France`); if still none, for a word ending in `in'`, the
/// form ending in `ing` (and its lower-case form, under the same condition as above). `lookup(key)`
/// looks `key` up exactly, adding its readings if it is tagging, and says whether it had any; the
/// return value is whether any lookup did.
fn en_tagger_lookups(word: &str, mut lookup: impl FnMut(&str) -> bool) -> bool {
    let lower = word.to_lowercase();
    let all_upper = case::is_all_uppercase(word);
    let add_lower = lower != word && !case::is_mixed_case(word);
    let mut tagged = lookup(word);
    if add_lower {
        tagged |= lookup(&lower);
    }
    if !tagged && all_upper {
        let mut chars = lower.chars();
        let first_upper: String = chars
            .next()
            .into_iter()
            .flat_map(char::to_uppercase)
            .chain(chars)
            .collect();
        tagged = lookup(&first_upper);
    }
    if !tagged && lower.ends_with("in'") {
        let g = if all_upper { "G" } else { "g" };
        let corrected = format!("{}{g}", &word[..word.len() - 1]);
        tagged = lookup(&corrected);
        if add_lower {
            tagged |= lookup(&corrected.to_lowercase());
        }
    }
    tagged
}

/// The word lookups LT's rule filters make, over the engine's dictionary and, when it has one, the
/// language's speller (see [`rlt_core::Lexicon`]).
pub struct NativeLexicon {
    words: WordAnalyzer,
    /// The engine's word tokenizer and elision clitics, for splitting a phrase as LT's
    /// `language.getWordTokenizer()` does.
    word_tokenizer: WordTokenizer,
    elision: &'static [&'static str],
    /// Add the lower-case form's readings, as the engine does for a sentence's first word: a word
    /// tagged alone is its list's first (German: `GermanTagger.java:295-299`, `pos == 0`).
    first_word_lowercase: bool,
    /// The POS dictionary as a morfologik automaton, for `findSimilarWords`.
    pos_dict: Option<Dictionary>,
    /// The language's spelling rule and multi-word speller.
    spelling: Option<Arc<LtSpelling>>,
    /// Lower-case spell alphabet for edit-distance candidate generation.
    spell_alphabet: &'static str,
}

/// What [`NativeLexicon`] holds besides the engine's own word analysis.
pub(crate) struct LexiconParts {
    pub(crate) word_tokenizer: WordTokenizer,
    pub(crate) elision: &'static [&'static str],
    pub(crate) first_word_lowercase: bool,
    pub(crate) pos_dict: Option<Dictionary>,
    pub(crate) spelling: Option<Arc<LtSpelling>>,
    pub(crate) spell_alphabet: &'static str,
}

impl NativeLexicon {
    pub(crate) fn new(words: WordAnalyzer, parts: LexiconParts) -> Self {
        Self {
            words,
            word_tokenizer: parts.word_tokenizer,
            elision: parts.elision,
            first_word_lowercase: parts.first_word_lowercase,
            pos_dict: parts.pos_dict,
            spelling: parts.spelling,
            spell_alphabet: parts.spell_alphabet,
        }
    }
}

impl Lexicon for NativeLexicon {
    fn word_tags(&self, word: &str) -> Vec<String> {
        let mut token = Token {
            text: word.to_owned(),
            span: Span {
                start: 0,
                end: word.len(),
            },
            tags: Vec::new(),
            lemmas: Vec::new(),
            chunks: None,
            immunized: false,
            ignore_spelling: false,
        };
        self.words.tag(&mut token, self.first_word_lowercase);
        token.tags
    }

    fn is_known(&self, word: &str) -> bool {
        self.words.is_known(word)
            || (self.words.word_tagger == WordTagger::English && self.words.en_is_tagged(word))
            || (self.words.word_tagger == WordTagger::Spanish && self.words.es_is_tagged(word))
    }

    fn is_known_phrase(&self, phrase: &str) -> bool {
        let mut tokens = Vec::new();
        crate::tokenize_words(
            self.word_tokenizer,
            self.elision,
            &self.words,
            phrase,
            0,
            &mut tokens,
        );
        tokens
            .into_iter()
            .filter(|tok| tok.text.chars().any(char::is_alphabetic))
            .all(|tok| {
                Lexicon::is_known(self, &tok.text)
                    || (tok.text.contains('-')
                        && tok
                            .text
                            .split('-')
                            .filter(|part| {
                                !part.is_empty() && part.chars().any(char::is_alphabetic)
                            })
                            .all(|part| Lexicon::is_known(self, part)))
            })
    }

    fn readings(&self, word: &str) -> Vec<(String, String)> {
        self.words.readings(word, self.first_word_lowercase)
    }

    fn spell_alphabet(&self) -> &'static str {
        self.spell_alphabet
    }

    /// LT's `FindSuggestionsFilter` keeps one `MorfologikSpeller` with edit distance 1 (its
    /// default, `MorfologikSpeller.java` constructor with one argument) over the POS dictionary,
    /// for the whole process. This builds a new [`Speller`] per call instead. morfologik never
    /// resets the speller's `hMatrix` between searches (`Speller.java:118`, morfologik 2.1.9), and
    /// LT notes that reusing a speller can change its output (`MorfologikSpeller.getSuggestions`),
    /// so LT's words may depend on what the process looked up before; a fresh speller gives the
    /// words of a first lookup. Not measured.
    fn similar_words(&self, word: &str) -> Option<Vec<String>> {
        let mut speller = Speller::new(self.pos_dict.as_ref()?, 1).ok()?;
        Some(speller.find_similar_words(word))
    }

    fn is_misspelled(&self, word: &str) -> Option<bool> {
        Some(self.spelling.as_ref()?.is_misspelled(word))
    }

    /// LT's word tokenizers return each whitespace character as a token of its own, and the
    /// filters check those too; ours make no whitespace tokens, so the text between tokens is
    /// checked one character at a time.
    fn is_phrase_misspelled(&self, text: &str) -> Option<bool> {
        let spelling = self.spelling.as_ref()?;
        let mut tokens = Vec::new();
        crate::tokenize_words(
            self.word_tokenizer,
            self.elision,
            &self.words,
            text,
            0,
            &mut tokens,
        );
        let mut pos = 0;
        let mut pieces: Vec<&str> = Vec::with_capacity(2 * tokens.len() + 1);
        for token in &tokens {
            chars_of(text, pos, token.span.start, &mut pieces);
            pieces.push(&token.text);
            pos = pos.max(token.span.end);
        }
        chars_of(text, pos, text.len(), &mut pieces);
        Some(pieces.iter().any(|p| spelling.is_misspelled(p)))
    }

    fn multitoken_suggestions(&self, text: &str, accepted: bool) -> Option<Vec<String>> {
        Some(
            self.spelling
                .as_ref()?
                .multitoken_suggestions(text, accepted),
        )
    }
}

impl WordAnalyzer {
    /// `GermanTagger.getSubstantivatedForms` (LT 6.8): an out-of-lexicon capitalized word ending
    /// in `-er` whose `-r`-less base has `SUB:NOM:SIN:FEM:ADJ` gets masculine singular / genitive
    /// plural substantivated adjective readings, unless its lowercase form is an adverb or the next
    /// token is capitalized or `"als"`.
    fn de_substantivated_readings(
        &self,
        word: &str,
        lower: &str,
        next_text: Option<&str>,
    ) -> Vec<WordData> {
        if !word.ends_with("er")
            || !word.starts_with(char::is_uppercase)
            || self
                .tagger
                .analyses_exact(lower)
                .iter()
                .any(|wd| wd.tag.starts_with("ADV"))
            || next_text.is_some_and(|n| n.starts_with(char::is_uppercase) || n == "als")
        {
            return Vec::new();
        }
        let stem = &word[..word.len() - 1];
        if !self
            .tagger
            .analyses_exact(stem)
            .iter()
            .any(|wd| wd.tag == "SUB:NOM:SIN:FEM:ADJ")
        {
            return Vec::new();
        }
        vec![
            WordData {
                lemma: word.to_owned(),
                tag: "SUB:NOM:SIN:MAS:ADJ".to_owned(),
            },
            WordData {
                lemma: word.to_owned(),
                tag: "SUB:GEN:PLU:MAS:ADJ".to_owned(),
            },
        ]
    }

    /// `GermanTagger.tag` prefixed-verb fallback (LT 6.8, offsets 2935–4373): strips the first
    /// matching prefix from `DE_VERB_PREFIXES`, handles `-zu-` infinitives (`EIZ`) and finite /
    /// infinitive / participle readings of the remainder.
    fn de_prefixed_verb_readings(
        &self,
        word: &str,
        lower: &str,
        at_first_pos: bool,
    ) -> Vec<WordData> {
        let is_lower = word == lower;
        let is_cap_first = !is_lower && word == capitalize_first(lower);
        if (!is_lower && !is_cap_first) || DE_NOT_A_VERB.iter().any(|n| lower.contains(n)) {
            return Vec::new();
        }
        let Some(prefix) = DE_VERB_PREFIXES
            .iter()
            .copied()
            .find(|p| lower.starts_with(p))
        else {
            return Vec::new();
        };
        let rest = &lower[prefix.len()..];
        if rest.chars().count() <= 2 {
            return Vec::new();
        }

        let mut out = Vec::new();
        if let Some(inf) = rest.strip_prefix("zu") {
            let eiz_prefix = if is_lower {
                Cow::Borrowed(prefix)
            } else {
                Cow::Owned(capitalize_first(prefix))
            };
            for wd in self.tagger.analyses_exact(inf) {
                if wd.tag.starts_with("VER:INF") {
                    let base_lemma = &wd.lemma;
                    out.push(WordData {
                        lemma: format!("{eiz_prefix}{base_lemma}"),
                        tag: wd.tag.replacen("INF", "EIZ", 1),
                    });
                }
            }
        }
        let is_sep = compound::DE_SEPARABLE_VERB_PREFIXES.contains(&prefix);
        let is_non_sep = DE_NON_SEPARABLE_VERB_PREFIXES.contains(&prefix);
        for wd in self.tagger.analyses_exact(rest) {
            push_de_prefixed_verb_entry(
                &mut out,
                word,
                prefix,
                &wd,
                is_lower,
                is_cap_first,
                at_first_pos,
                is_sep,
                is_non_sep,
            );
        }
        out
    }
}

#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
fn push_de_prefixed_verb_entry(
    out: &mut Vec<WordData>,
    word: &str,
    prefix: &str,
    wd: &WordData,
    is_lower: bool,
    is_cap_first: bool,
    at_first_pos: bool,
    is_sep: bool,
    is_non_sep: bool,
) {
    let base_lemma = &wd.lemma;
    let combined_lemma = || format!("{prefix}{base_lemma}");
    if wd.tag.starts_with("VER")
        && !wd.tag.starts_with("VER:PA")
        && !wd.tag.starts_with("VER:AUX")
        && !wd.tag.starts_with("VER:MOD")
        && prefix != "un"
    {
        if wd.tag.starts_with("VER:INF") {
            if is_cap_first {
                for tag in [
                    "SUB:NOM:SIN:NEU:INF",
                    "SUB:DAT:SIN:NEU:INF",
                    "SUB:AKK:SIN:NEU:INF",
                ] {
                    out.push(WordData {
                        lemma: word.to_owned(),
                        tag: tag.to_owned(),
                    });
                }
                if at_first_pos {
                    out.push(WordData {
                        lemma: combined_lemma(),
                        tag: wd.tag.clone(),
                    });
                }
            } else {
                out.push(WordData {
                    lemma: combined_lemma(),
                    tag: wd.tag.clone(),
                });
            }
        } else if wd.tag.starts_with("VER:IMP") {
            if (is_lower || at_first_pos) && !is_sep {
                out.push(WordData {
                    lemma: combined_lemma(),
                    tag: wd.tag.clone(),
                });
            }
        } else if is_sep {
            if is_lower || at_first_pos {
                let tag = if wd.tag.ends_with(":NEB") {
                    wd.tag.clone()
                } else {
                    format!("{}:NEB", wd.tag)
                };
                out.push(WordData {
                    lemma: combined_lemma(),
                    tag,
                });
                if wd.tag.starts_with("VER:3:SIN:PRÄ") && (prefix == "durch" || prefix == "um") {
                    out.push(WordData {
                        lemma: combined_lemma(),
                        tag: "VER:PA2:SFT".to_owned(),
                    });
                    out.push(WordData {
                        lemma: word.to_owned(),
                        tag: "PA2:PRD:GRU:VER".to_owned(),
                    });
                }
            }
        } else if is_non_sep && (is_lower || at_first_pos) {
            out.push(WordData {
                lemma: combined_lemma(),
                tag: wd.tag.clone(),
            });
            let emit_pa2 = wd.tag.starts_with("VER:3:SIN:PRÄ:SFT")
                || (wd.tag.starts_with("VER:1:PLU:PRÄ:NON")
                    && DE_PA2_1PLU_PRA.iter().any(|v| base_lemma.contains(v)))
                || (wd.tag.starts_with("VER:1:PLU:PRT:NON")
                    && DE_PA2_1PLU_PRT.iter().any(|v| base_lemma.contains(v)));
            if emit_pa2 {
                if let Some(suffix) = wd.tag.get(wd.tag.len().saturating_sub(3)..) {
                    out.push(WordData {
                        lemma: combined_lemma(),
                        tag: format!("VER:PA2:{suffix}"),
                    });
                }
                out.push(WordData {
                    lemma: word.to_owned(),
                    tag: "PA2:PRD:GRU:VER".to_owned(),
                });
            }
        }
    } else if (wd.tag.starts_with("PA") || wd.tag.starts_with("VER:PA"))
        && (is_lower || at_first_pos)
        && !(prefix == "un" && wd.tag.starts_with("VER:PA"))
    {
        out.push(WordData {
            lemma: combined_lemma(),
            tag: wd.tag.clone(),
        });
    }
}

/// Each character of `text[from..to]`, as its own piece.
fn chars_of<'t>(text: &'t str, from: usize, to: usize, pieces: &mut Vec<&'t str>) {
    if let Some(g) = text.get(from..to) {
        pieces.extend(g.char_indices().map(|(i, c)| &g[i..i + c.len_utf8()]));
    }
}

/// German non-separable verb prefixes (`GermanTagger.prefixesNonSeparableVerbs`, LT 6.8).
const DE_NON_SEPARABLE_VERB_PREFIXES: &[&str] = &[
    "be", "emp", "ent", "er", "hinter", "miss", "un", "ver", "zer",
];

/// Combined German verb prefixes in longest-first order (`GermanTagger.prefixesVerbs`, LT 6.8).
const DE_VERB_PREFIXES: &[&str] = &[
    "gegeneinander",
    "durcheinander",
    "nebeneinander",
    "übereinander",
    "aufeinander",
    "auseinander",
    "beieinander",
    "aneinander",
    "ineinander",
    "zueinander",
    "gegenüber",
    "beisammen",
    "hernieder",
    "rückwärts",
    "wiederauf",
    "wiederein",
    "wiederher",
    "zufrieden",
    "zwangsvor",
    "entgegen",
    "hinunter",
    "abhanden",
    "aufrecht",
    "aufwärts",
    "auswärts",
    "beiseite",
    "danieder",
    "drauflos",
    "einwärts",
    "herunter",
    "hindurch",
    "verrückt",
    "vorwärts",
    "zunichte",
    "zusammen",
    "zwangsum",
    "zwischen",
    "abseits",
    "abwärts",
    "entlang",
    "hinfort",
    "ähnlich",
    "daneben",
    "general",
    "herüber",
    "hierher",
    "hierhin",
    "hinüber",
    "schwarz",
    "trocken",
    "überein",
    "vorlieb",
    "vorüber",
    "wichtig",
    "zurecht",
    "zuwider",
    "hinweg",
    "hinter",
    "allein",
    "besser",
    "daheim",
    "doppel",
    "feinst",
    "fertig",
    "herauf",
    "heraus",
    "herbei",
    "hinauf",
    "hinaus",
    "hinein",
    "kaputt",
    "kennen",
    "kürzer",
    "mittag",
    "nieder",
    "runter",
    "sicher",
    "sitzen",
    "voraus",
    "vorbei",
    "vorweg",
    "weiter",
    "wieder",
    "zugute",
    "zurück",
    "zwangs",
    "abend",
    "blank",
    "brust",
    "dahin",
    "davon",
    "drauf",
    "drein",
    "durch",
    "einig",
    "empor",
    "grund",
    "herum",
    "höher",
    "klein",
    "knapp",
    "krank",
    "krumm",
    "kugel",
    "näher",
    "neben",
    "offen",
    "preis",
    "rüber",
    "ruhig",
    "statt",
    "still",
    "übrig",
    "umher",
    "unter",
    "voran",
    "zweck",
    "miss",
    "acht",
    "drei",
    "fehl",
    "feil",
    "fort",
    "frei",
    "groß",
    "hand",
    "hart",
    "heim",
    "hier",
    "hoch",
    "klar",
    "lahm",
    "nach",
    "nahe",
    "quer",
    "rauf",
    "raus",
    "rein",
    "rück",
    "satt",
    "stoß",
    "teil",
    "über",
    "voll",
    "wach",
    "wahr",
    "warm",
    "wert",
    "wohl",
    "emp",
    "ent",
    "ver",
    "zer",
    "auf",
    "aus",
    "bei",
    "ehe",
    "ein",
    "eis",
    "end",
    "her",
    "hin",
    "los",
    "maß",
    "mit",
    "out",
    "ran",
    "rum",
    "tot",
    "vor",
    "weg",
    "weh",
    "be",
    "er",
    "un",
    "ab",
    "an",
    "da",
    "um",
    "zu",
];

/// Substrings excluded from German prefixed-verb fallback (`GermanTagger.notAVerb`, LT 6.8).
const DE_NOT_A_VERB: &[&str] = &[
    "angebot",
    "anteil",
    "aufenthalt",
    "ausdruck",
    "auswärtsspiel",
    "beispiel",
    "bereich",
    "besondere",
    "daring",
    "einfach",
    "einfachst",
    "endkasten",
    "freibetrag",
    "grautöne",
    "grüntöne",
    "großherzöge",
    "großteil",
    "hochhaus",
    "klarerweise",
    "maßnahme",
    "mitglieder",
    "nachricht",
    "nebenfach",
    "niederlage",
    "nothing",
    "notscheid",
    "preisver",
    "reinweiß",
    "schwarzweiß",
    "schwarzgrau",
    "schwarzgrün",
    "schwarztöne",
    "unbesiegt",
    "unmenge",
    "unrat",
    "unver",
    "verrückterweise",
    "versonnen",
    "vorlieb",
    "vorteil",
    "warmweiß",
    "wohldefiniert",
    "wohlergehen",
    "wohlgemerkt",
    "zuende",
    "zuhause",
    "zumal",
    "zuver",
    "darauf",
    "einmal",
    "kleinkram",
    "hochsicher",
    "ehering",
    "freitag",
    "großmeister",
    "handwerk",
    "herpes",
    "nachfolger",
];

const DE_PA2_1PLU_PRA: &[&str] = &[
    "blasen", "fahren", "fallen", "fangen", "fressen", "geben", "halten", "kommen", "laden",
    "lassen", "laufen", "lesen", "messen", "raten", "schlafen", "schlagen", "sehen", "tragen",
    "treten",
];

const DE_PA2_1PLU_PRT: &[&str] = &[
    "bieten",
    "bleiben",
    "fliegen",
    "fließen",
    "heben",
    "leiden",
    "meiden",
    "scheiden",
    "schließen",
    "schreiben",
    "stehen",
    "steigen",
    "streiten",
    "treiben",
    "weisen",
    "ziehen",
];

/// `SpanishTagger.ADJ_PART_FS` (v6.8): a feminine singular adjective or participle, the stem of a
/// `-mente` adverb.
static ES_ADJ_PART_FS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:VMP00SF|A[QO].[FC]S.)$").expect("valid ES regex"));
/// `SpanishTagger`'s `super-` prefix pattern (v6.8).
static ES_SUPER_VOWELS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^super(.*[aeiouàéèíòóïü].+[aeiouàéèíòóïü].*)$").expect("valid ES super regex")
});
/// `SpanishTagger.ADJ_MS` (v6.8): a masculine singular adjective, the left part of a hyphenated
/// adjective.
static ES_ADJ_MS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:AQ.MS.|AQ.CS.|AQ.MN.)$").expect("valid ES adj regex"));
/// Prefixes `SpanishTagger` never reads as the left part of a hyphenated adjective (v6.8).
static ES_NO_ADJ_PREFIX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(?:anti|pre|ex|pro|afro|ultra|super|súper)$").expect("valid ES prefix regex")
});

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::tagger::build_artifact;

    fn analyzer(
        entries: &[(&str, &str, &str)],
        compounds: Option<&'static Compounding>,
    ) -> WordAnalyzer {
        let mut map: BTreeMap<String, Vec<WordData>> = BTreeMap::new();
        for (w, lemma, tag) in entries {
            map.entry((*w).to_owned()).or_default().push(WordData {
                lemma: (*lemma).to_owned(),
                tag: (*tag).to_owned(),
            });
        }
        WordAnalyzer {
            tagger: Arc::new(Tagger::from_bytes(&build_artifact(&map).unwrap()).unwrap()),
            word_tagger: WordTagger::German,
            compounds,
            normalization: Normalization::None,
        }
    }

    #[test]
    fn substantivated_and_prefixed_verb_fallbacks_match_german_tagger() {
        let a = analyzer(
            &[
                ("Obdachlose", "Obdachlose", "SUB:NOM:SIN:FEM:ADJ"),
                ("klicken", "klicken", "VER:INF:SFT"),
                ("klickt", "klicken", "VER:3:SIN:PRÄ:SFT"),
                ("fahren", "fahren", "VER:INF:NON"),
                ("unfug", "Unfug", "SUB:NOM:SIN:MAS"),
                ("klarer", "klar", "ADV:TMP"),
                ("Klare", "Klare", "SUB:NOM:SIN:FEM:ADJ"),
            ],
            rlt_lang::DE.compounds.as_ref(),
        );
        // Standalone readings include substantivated and prefixed verbs.
        let ob = a.readings("Obdachloser", true);
        assert!(ob.contains(&("Obdachloser".into(), "SUB:NOM:SIN:MAS:ADJ".into())));
        assert!(ob.contains(&("Obdachloser".into(), "SUB:GEN:PLU:MAS:ADJ".into())));
        // Lowercase ADV blocks substantivated readings (`Klarer` -> `klarer`).
        let empty: [(String, String); 0] = [];
        assert_eq!(a.readings("Klarer", false), empty);

        let ak = a.readings("anklicken", true);
        assert!(ak.contains(&("anklicken".into(), "VER:INF:SFT".into())));
        let akt = a.readings("anklickt", true);
        assert!(akt.contains(&("anklicken".into(), "VER:3:SIN:PRÄ:SFT:NEB".into())));
        let rz = a.readings("runterzufahren", true);
        assert!(rz.contains(&("runterfahren".into(), "VER:EIZ:NON".into())));
        let ak_cap = a.readings("Anklicken", false);
        assert!(ak_cap.contains(&("Anklicken".into(), "SUB:NOM:SIN:NEU:INF".into())));
        assert!(!ak_cap.iter().any(|(_, t)| t == "VER:INF:SFT"));
    }
}
