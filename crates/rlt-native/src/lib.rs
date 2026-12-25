//! Native analysis engine — the on-thesis replacement for the vendored nlprule engine.
//!
//! Pipeline (pure Rust, wasm-capable): `text → srx sentence segmentation → word tokenization → FST
//! POS tagging → chunking (English) → disambiguation → Analysis`. It implements
//! [`rlt_core::Engine`], so it drops in behind the same seam nlprule sits behind, but produces
//! **current-LT** tags/lemmas (the lever on the L2 oracle) instead of nlprule's LT-v5.2 ones.

#![forbid(unsafe_code)]

mod compound;
pub use compound::CompoundSplitter;
mod en_tokenize;
mod es_tokenize;
mod lt_tokenize;
mod srx_subset;
mod synth;
mod tagger;
mod url_join;
mod words;
pub use words::NativeLexicon;

pub use synth::{
    DictSynthesizer, ManualEntry, SynthError, SynthSources, build_artifact as build_synth_artifact,
    parse_manual_entries,
};
pub use tagger::{Tagger, TaggerError, WordData, build_artifact, build_from_triples};

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rlt_chunk::{EnglishChunker, LtToken};
use rlt_core::string_tools as case;
use rlt_core::{Analysis, Disambiguator, Engine, Span, Token, push_unique};
use rlt_lang::{LangConfig, Normalization, TagSet, WordTagger, WordTokenizer};
use unicode_properties::{GeneralCategory, UnicodeGeneralCategory};
use words::WordAnalyzer;

/// Errors constructing the engine from its artifacts.
#[derive(Debug, thiserror::Error)]
pub enum NativeError {
    /// `segment.srx` could not be parsed.
    #[error("parsing segment.srx: {0}")]
    Srx(String),
    /// The tagger artifact could not be loaded.
    #[error(transparent)]
    Tagger(#[from] TaggerError),
    /// The disambiguation artifact could not be loaded.
    #[error("loading disambiguation rules: {0}")]
    Disambig(String),
    /// The chunker artifact (`chunker.rkyv`) is malformed.
    #[error("chunker: {0}")]
    Chunker(#[from] rlt_chunk::ChunkError),
    /// The POS dictionary could not be read as a morfologik automaton.
    #[error("loading the POS dictionary: {0}")]
    PosDict(String),
    /// The compound rule's lists or anti-patterns are malformed.
    #[error("loading the compound rule: {0}")]
    CompoundRule(String),
    /// The spelling artifact (`spell.rkyv`) is malformed.
    #[error("loading spelling artifact: {0}")]
    Spelling(#[from] rlt_spell::SpellError),
    /// An artifact file could not be read.
    #[error("reading artifact: {0}")]
    Io(#[from] std::io::Error),
}

/// Load LT's compiled spelling oracle (`spell.rkyv`) from raw bytes.
///
/// # Errors
/// Returns [`NativeError::Spelling`] if the bytes are invalid or unsupported.
pub fn load_spelling(bytes: &[u8]) -> Result<Arc<rlt_spell::LtSpelling>, NativeError> {
    Ok(Arc::new(rlt_spell::LtSpelling::from_bytes(bytes)?))
}

/// The native analysis engine: sentence segmentation + tokenization + FST POS tagging + (optional)
/// disambiguation behind [`rlt_core::Engine`]. A drop-in replacement for the vendored nlprule engine.
pub struct NativeEngine {
    segmenter: Segmenter,
    /// The dictionary and how words are looked up in it, shared with the synthesizer's compound
    /// splitter ([`compound_splitter`](Self::compound_splitter)) and the [`lexicon`](Self::lexicon).
    words: WordAnalyzer,
    disambiguator: Option<Disambiguator>,
    /// LanguageTool's chunker (English), run after tagging and before disambiguation.
    chunker: Option<Arc<EnglishChunker>>,
    /// LanguageTool's optional spelling oracle (`spell.rkyv`) for L1 spellchecking.
    spelling: Option<Arc<rlt_spell::LtSpelling>>,
    /// The structural tagset this language's grammar anchors on (Penn vs STTS).
    tagset: &'static TagSet,
    /// Elision clitics that split off a leading apostrophe-word (French/Italian); empty otherwise.
    elision: &'static [&'static str],
    /// Add the lower-case form's analyses to the sentence-initial word (German).
    sentence_start_lowercase: bool,
    word_tokenizer: WordTokenizer,
    spell_alphabet: &'static str,
}

impl NativeEngine {
    /// Assemble from a loaded segmenter + tagger, using the English tagset (no disambiguation). Use
    /// [`with_tagset`](Self::with_tagset) for another language and [`with_disambiguator`](Self::with_disambiguator)
    /// to add disambiguation.
    #[must_use]
    pub fn new(segmenter: Segmenter, tagger: Tagger) -> Self {
        Self {
            segmenter,
            words: WordAnalyzer {
                tagger: Arc::new(tagger),
                word_tagger: WordTagger::Lookup,
                compounds: None,
                normalization: Normalization::None,
            },
            disambiguator: None,
            chunker: None,
            spelling: None,
            tagset: &rlt_lang::EN.tagset,
            elision: &[],
            sentence_start_lowercase: false,
            word_tokenizer: WordTokenizer::Generic,
            spell_alphabet: rlt_lang::EN.spell.alphabet,
        }
    }

    /// Use a specific language's structural tagset.
    #[must_use]
    pub fn with_tagset(mut self, tagset: &'static TagSet) -> Self {
        self.tagset = tagset;
        self
    }

    /// Attach a disambiguation pass (run after tagging, before the result is returned). Its rules'
    /// filters tag single words with this engine's tagger.
    #[must_use]
    pub fn with_disambiguator(mut self, mut disambiguator: Disambiguator) -> Self {
        disambiguator.set_lexicon(Arc::new(self.lexicon(None, None)));
        self.disambiguator = Some(disambiguator);
        self
    }

    /// Give the disambiguation rules' `IsEnglishWordFilter` LT's en-US tagger (see
    /// [`english_lexicon`]); without it those rules (de, fr, es) never apply. Does nothing without
    /// a disambiguator.
    #[must_use]
    pub fn with_english_lexicon(mut self, english: Arc<dyn rlt_core::Lexicon>) -> Self {
        if let Some(d) = &mut self.disambiguator {
            d.set_english_lexicon(english);
        }
        self
    }

    /// Whether the attached disambiguation rules need LT's en-US tagger
    /// ([`with_english_lexicon`](Self::with_english_lexicon)).
    #[must_use]
    pub fn needs_english(&self) -> bool {
        self.disambiguator
            .as_ref()
            .is_some_and(Disambiguator::needs_english)
    }

    /// Attach LanguageTool's chunker, which gives tokens the chunk tags `chunk`/`chunk_re`
    /// constraints read. Without one, tokens carry no chunk tags and those constraints go unchecked.
    #[must_use]
    pub fn with_chunker(mut self, chunker: Arc<EnglishChunker>) -> Self {
        self.chunker = Some(chunker);
        self
    }

    /// Attach LanguageTool's spelling artifact (`spell.rkyv`) to answer L1 spellchecking directly.
    #[must_use]
    pub fn with_spelling(mut self, spelling: Arc<rlt_spell::LtSpelling>) -> Self {
        self.spelling = Some(spelling);
        self
    }

    /// Detach any loaded `spell.rkyv` so L1 falls back to the tagger lexicon (`is_known`).
    #[must_use]
    pub fn without_spelling(mut self) -> Self {
        self.spelling = None;
        self
    }

    /// The attached L1 spelling oracle, if `spell.rkyv` was loaded.
    #[must_use]
    pub fn spelling(&self) -> Option<&Arc<rlt_spell::LtSpelling>> {
        self.spelling.as_ref()
    }

    /// `cfg`'s chunker artifact (`resources/<code>/chunker.rkyv`, built by `cargo xtask
    /// build-chunker`) when it exists; only English has one.
    #[must_use]
    pub fn default_chunker_path(cfg: &LangConfig) -> Option<PathBuf> {
        Some(PathBuf::from(format!(
            "{}/chunker.rkyv",
            cfg.resource_dir()
        )))
        .filter(|p| p.exists())
    }

    /// `cfg`'s optional spelling artifact (`resources/<code>/spell.rkyv`, built by
    /// `cargo xtask build-spell --lang <code>`) when it exists.
    #[must_use]
    pub fn default_spelling_path(cfg: &LangConfig) -> Option<PathBuf> {
        Some(PathBuf::from(cfg.spell_path())).filter(|p| p.exists())
    }

    /// The language's compound splitter over this engine's dictionary, for the synthesizer's compound
    /// fallback ([`DictSynthesizer::with_compounds`]); `None` if the language does not compound.
    #[must_use]
    pub fn compound_splitter(&self) -> Option<CompoundSplitter> {
        self.words
            .compounds
            .map(|rules| CompoundSplitter::new(Arc::clone(&self.words.tagger), rules))
    }

    /// The word lookups LT's rule filters make, over this engine's dictionary, with `pos_dict` (the
    /// POS dictionary as a morfologik automaton, see [`pos_dictionary`]) for the speller of
    /// `FindSuggestionsFilter`, and `spelling` (`rlt_spell`) for the filters that ask the spelling
    /// rule.
    #[must_use]
    pub fn lexicon(
        &self,
        pos_dict: Option<rlt_morfologik::Dictionary>,
        spelling: Option<Arc<rlt_spell::LtSpelling>>,
    ) -> NativeLexicon {
        NativeLexicon::new(
            self.words.clone(),
            words::LexiconParts {
                word_tokenizer: self.word_tokenizer,
                elision: self.elision,
                first_word_lowercase: self.sentence_start_lowercase,
                pos_dict,
                spelling,
                spell_alphabet: self.spell_alphabet,
            },
        )
    }

    /// The distinct POS tags the lexicon assigns to `word` (deduplicated) — used at build time to
    /// derive the L3 confusion model's POS-context statistics. Empty for unknown words.
    #[must_use]
    pub fn pos_tags(&self, word: &str) -> Vec<String> {
        let mut tags = Vec::new();
        if let Some(analyses) = self.words.tagger.analyses(word) {
            for wd in analyses {
                push_unique(&mut tags, &wd.tag);
            }
        }
        tags
    }

    /// Load from in-memory bytes — the wasm path. `segment_srx` is the SRX XML; `tagger` is the rkyv
    /// tagger artifact; `cfg` selects the SRX language + the structural tagset. Disambiguation is
    /// attached via [`with_disambiguator`](Self::with_disambiguator).
    ///
    /// # Errors
    /// Returns [`NativeError`] if either artifact is malformed.
    pub fn from_bytes(
        cfg: &'static LangConfig,
        segment_srx: &str,
        tagger: &[u8],
    ) -> Result<Self, NativeError> {
        Ok(Self {
            segmenter: Segmenter::from_srx(segment_srx, cfg.code)?,
            words: WordAnalyzer {
                tagger: Arc::new(Tagger::from_bytes(tagger)?),
                word_tagger: cfg.word_tagger,
                compounds: cfg.compounds.as_ref(),
                normalization: cfg.normalization,
            },
            disambiguator: None,
            chunker: None,
            spelling: None,
            tagset: &cfg.tagset,
            elision: cfg.elision,
            sentence_start_lowercase: cfg.sentence_start_lowercase,
            word_tokenizer: cfg.word_tokenizer,
            spell_alphabet: cfg.spell.alphabet,
        })
    }

    /// Load from files on disk — the native path. `disambig` (the `disambig.rkyv` artifact) is
    /// optional; without it the engine emits raw, un-disambiguated lexicon tags. So is `chunker`
    /// (`chunker.rkyv`, see [`default_chunker_path`](Self::default_chunker_path)) and `spelling`
    /// (`spell.rkyv`, see [`default_spelling_path`](Self::default_spelling_path)); without
    /// `spelling`, L1 falls back to the tagger lexicon.
    ///
    /// # Errors
    /// Returns [`NativeError`] if a file is missing or an artifact is malformed.
    pub fn from_paths(
        cfg: &'static LangConfig,
        segment_srx: &Path,
        tagger: &Path,
        disambig: Option<&Path>,
        chunker: Option<&Path>,
        spelling: Option<&Path>,
    ) -> Result<Self, NativeError> {
        let mut engine = Self::from_bytes(
            cfg,
            &std::fs::read_to_string(segment_srx)?,
            &std::fs::read(tagger)?,
        )?;
        if let Some(path) = disambig {
            engine = engine.with_disambiguator(
                Disambiguator::from_rkyv_bytes(&std::fs::read(path)?)
                    .map_err(|e| NativeError::Disambig(e.to_string()))?,
            );
            if engine.needs_english() {
                let en = rlt_lang::config("en").ok_or_else(|| {
                    NativeError::Disambig("no English language config".to_owned())
                })?;
                let path = en.tagger_path();
                // Without the English tagger the rules that need it stay inert, as in LT without
                // English (`IsEnglishWordFilter.java:55`).
                match std::fs::read(&path) {
                    Ok(bytes) => {
                        engine = engine.with_english_lexicon(Arc::new(english_lexicon(&bytes)?));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e.into()),
                }
            }
        }
        if let Some(path) = chunker {
            engine.chunker = Some(Arc::new(EnglishChunker::from_bytes(&std::fs::read(path)?)?));
        }
        if let Some(path) = spelling {
            engine = engine.with_spelling(load_spelling(&std::fs::read(path)?)?);
        }
        Ok(engine)
    }

    /// Load `cfg`'s artifacts from their default paths (`segment.srx`, `resources/<code>/tagger.rkyv`,
    /// and `disambig.rkyv`, `chunker.rkyv`, and `spell.rkyv` when they exist) — the engine the CLI
    /// and the oracle tasks check with.
    ///
    /// # Errors
    /// Returns [`NativeError`] if a file is missing or an artifact is malformed.
    pub fn for_lang(cfg: &'static LangConfig) -> Result<Self, NativeError> {
        let disambig = std::path::PathBuf::from(cfg.disambig_path());
        Self::from_paths(
            cfg,
            Path::new(cfg.segment_srx_path()),
            Path::new(&cfg.tagger_path()),
            disambig.exists().then_some(disambig.as_path()),
            Self::default_chunker_path(cfg).as_deref(),
            Self::default_spelling_path(cfg).as_deref(),
        )
    }
}

impl Engine for NativeEngine {
    fn analyze(&self, text: &str) -> Analysis {
        let mut tokens = Vec::new();
        for range in self.segmenter.sentence_ranges(text) {
            // A zero-width SENT_START sentinel opens each sentence — LanguageTool authors its rules
            // (979 reference SENT_START) assuming this boundary token exists at position 0; without
            // it, every position-anchored pattern mis-aligns.
            let mut sentence = vec![Token {
                text: String::new(),
                span: Span {
                    start: range.start,
                    end: range.start,
                },
                tags: vec![self.tagset.sent_start.to_owned()],
                lemmas: Vec::new(),
                chunks: None,
                immunized: false,
                ignore_spelling: false,
            }];
            tokenize_words(
                self.word_tokenizer,
                self.elision,
                &self.words,
                &text[range.clone()],
                range.start,
                &mut sentence,
            );
            if self.words.word_tagger == WordTagger::German {
                let mut de_is_first = true;
                for idx in 1..sentence.len() {
                    let prev_colon = sentence.get(idx - 1).is_some_and(|t| t.text == ":");
                    let prev_colon_quote =
                        idx >= 3 && sentence[idx - 1].text == "„" && sentence[idx - 2].text == ":";
                    let at_first_pos = idx == 1 && self.sentence_start_lowercase;
                    let next_text = sentence.get(idx + 1).map(|t| t.text.clone());
                    self.words.tag_german(
                        &mut sentence[idx],
                        &mut words::DeTagContext {
                            at_first_pos,
                            de_is_first: &mut de_is_first,
                            prev_colon,
                            prev_colon_quote,
                            ignore_case: self.sentence_start_lowercase,
                            next_text: next_text.as_deref(),
                        },
                    );
                    push_structural_tags(&mut sentence[idx], self.tagset);
                }
            } else {
                for token in &mut sentence {
                    let sentence_initial = token.span.start == range.start;
                    self.words
                        .tag(token, self.sentence_start_lowercase && sentence_initial);
                    push_structural_tags(token, self.tagset);
                }
            }
            if let Some(chunker) = &self.chunker {
                add_chunk_tags(chunker, text, range.clone(), &mut sentence);
            }
            // SENT_END marks the sentence's final token — 331 grammar rules anchor on it.
            // In LT, `JLanguageTool` sets `SENT_END` before disambiguation adds the language's
            // punctuation class tag (`PKT`, `PCT`, `_PUNCT`), so on a sentence-final punctuation
            // token `SENT_END` precedes `punctuation_tag` (`[SENT_END, PKT]` in de, `[., SENT_END,
            // PCT]` in en). Reading 0 matters for LT's `scope="next"` exception check at
            // `prevSkipNext == 0` (e.g. DE `KONJUNKTION_DASS_DAS[1]`).
            if let Some(last) = sentence.last_mut() {
                if !self.tagset.punctuation_tag.is_empty()
                    && !last.tags.iter().any(|t| t == self.tagset.sent_end)
                    && let Some(pos) = last
                        .tags
                        .iter()
                        .position(|t| t == self.tagset.punctuation_tag)
                {
                    last.tags.insert(pos, self.tagset.sent_end.to_owned());
                } else {
                    push_unique(&mut last.tags, self.tagset.sent_end);
                }
            }
            // Disambiguation runs per sentence (LT's rules don't cross boundaries; the sentinels
            // bound them), narrowing/fixing tags before the L2 matcher sees them.
            if let Some(disambiguator) = &self.disambiguator {
                disambiguator.disambiguate(&mut sentence);
            }
            if let Some(spelling) = &self.spelling {
                mark_known_multiwords(spelling, &mut sentence);
            }
            tokens.append(&mut sentence);
        }
        Analysis { tokens }
    }

    fn is_known(&self, word: &str) -> bool {
        self.words.is_known(word)
    }

    fn is_spelled_correctly(&self, word: &str) -> bool {
        match &self.spelling {
            Some(spelling) => !spelling.is_misspelled(word),
            None => self.words.is_known(word),
        }
    }

    fn is_valid_suggestion(&self, candidate: &str) -> bool {
        match &self.spelling {
            // Fast FST pre-filter avoids running Hunspell/Morfologik on hundreds of garbage edit-1
            // candidates while guaranteeing every offered suggestion passes LT's speller.
            Some(spelling) => self.words.is_known(candidate) && !spelling.is_misspelled(candidate),
            None => self.words.is_known(candidate),
        }
    }

    fn suggestion_frequency(&self, candidate: &str) -> i32 {
        self.spelling
            .as_ref()
            .map_or(0, |spelling| spelling.word_frequency(candidate))
    }

    fn checks_two_letter_words(&self) -> bool {
        self.spelling.is_some()
    }

    fn fallback_suggestions(&self, word: &str) -> Vec<String> {
        self.spelling
            .as_ref()
            .map_or_else(Vec::new, |spelling| spelling.fallback_suggestions(word))
    }

    fn exact_case_variants(&self, word: &str) -> Vec<String> {
        self.spelling
            .as_ref()
            .map_or_else(Vec::new, |spelling| spelling.exact_case_variants(word))
    }

    fn is_known_multiword(&self, phrase: &str) -> bool {
        self.spelling
            .as_ref()
            .is_some_and(|spelling| spelling.is_known_multiword(phrase))
    }
}

/// Marks tokens participating in a 2- or 3-word single-spaced phrase present verbatim in the
/// language's plain-text spelling/ignore lists (`spelling_global.txt`, `multiwords.txt`), so both
/// L1 spelling and L2 `SimpleReplaceRule` (`isIgnoredBySpeller`) skip proper names such as
/// `"Jennifer Lopez"` or `"Selena Gomez"`.
fn mark_known_multiwords(spelling: &rlt_spell::LtSpelling, tokens: &mut [Token]) {
    let n = tokens.len();
    let is_word = |t: &Token| t.span.start < t.span.end && !t.text.is_empty();
    let mut phrase = String::new();
    for len in 2..=3usize {
        if n < len {
            break;
        }
        for start in 0..=n - len {
            let end = start + len;
            let window = &tokens[start..end];
            if !window.iter().all(is_word)
                || !window
                    .windows(2)
                    .all(|w| w[0].span.end.saturating_add(1) == w[1].span.start)
            {
                continue;
            }
            phrase.clear();
            for (k, tok) in window.iter().enumerate() {
                if k > 0 {
                    phrase.push(' ');
                }
                phrase.push_str(&tok.text);
            }
            if spelling.is_known_multiword(&phrase) {
                for tok in &mut tokens[start..end] {
                    tok.ignore_spelling = true;
                }
            }
        }
    }
}

/// The POS dictionary as a morfologik automaton, from its `.dict` bytes and `.info` text.
///
/// # Errors
/// Returns [`NativeError::PosDict`] if the `.info` or the automaton is malformed.
pub fn pos_dictionary(
    dict: Vec<u8>,
    info: &str,
) -> Result<rlt_morfologik::Dictionary, NativeError> {
    let meta = rlt_morfologik::parse_info(info).map_err(|e| NativeError::PosDict(e.to_string()))?;
    rlt_morfologik::Dictionary::new(dict, meta).map_err(|e| NativeError::PosDict(e.to_string()))
}

/// Sentence segmenter driven by LanguageTool's `segment.srx` (via the `srx` crate), specialized to
/// one language's rules.
pub struct Segmenter {
    rules: srx::Rules,
}

impl Segmenter {
    /// Build from the contents of `segment.srx`, selecting the rules for `lang` (e.g. `"en"`).
    ///
    /// Only the rule sets `lang` selects are compiled (see `srx_subset`).
    ///
    /// # Errors
    /// Returns [`NativeError::Srx`] if the SRX XML does not parse.
    pub fn from_srx(srx_xml: &str, lang: &str) -> Result<Self, NativeError> {
        let srx: srx::SRX =
            srx_subset::non_capturing_beforebreaks(&srx_subset::subset(srx_xml, lang)?)
                .parse()
                .map_err(|e| NativeError::Srx(format!("{e:?}")))?;
        Ok(Self {
            rules: srx.language_rules(lang),
        })
    }

    /// Byte ranges of the sentences in `text`.
    #[must_use]
    pub fn sentence_ranges(&self, text: &str) -> Vec<Range<usize>> {
        self.rules.split_ranges(text)
    }
}

/// The language's rule for compounds written apart (LT's `DE_COMPOUNDS`, `EN_COMPOUNDS`,
/// `ES_COMPOUNDS`) over its compound lists `lists` (the `compound-rule.txt` artifact), or
/// `None` for a language without one.
///
/// # Errors
/// Returns [`NativeError::CompoundRule`] if a list line or an anti-pattern is malformed.
pub fn compound_rule(
    cfg: &rlt_lang::LangConfig,
    lists: &str,
) -> Result<Option<rlt_core::CompoundRule>, NativeError> {
    let Some(rule) = cfg.compound_rule else {
        return Ok(None);
    };
    let lang = cfg.code;
    let spec = rlt_core::CompoundRuleSpec {
        id: rule.id.to_owned(),
        lang: lang.to_owned(),
        with_hyphen: rule.with_hyphen.to_owned(),
        without_hyphen: rule.without_hyphen.to_owned(),
        with_or_without_hyphen: rule.with_or_without_hyphen.to_owned(),
        sub_rule_specific_ids: rule.sub_rule_specific_ids,
        anti_patterns: rule
            .anti_patterns
            .iter()
            .map(|ap| {
                ap.iter()
                    .map(|t| rlt_core::AntiToken {
                        text: t.text.map(str::to_owned),
                        postag: t.postag.map(str::to_owned),
                        skip: t.skip,
                    })
                    .collect()
            })
            .collect(),
        priority: Arc::new(move |id| rlt_lang::rule_priority(lang, id, rule.category)),
    };
    rlt_core::CompoundRule::new(spec, lists)
        .map(Some)
        .map_err(NativeError::CompoundRule)
}

/// Build the language's ported LanguageTool 6.8 Java rules (`UPPERCASE_SENTENCE_START`,
/// `WordRepeat`, `CommaWhitespace`, `DoublePunctuation`, `UnpairedBrackets`/`Quotes`,
/// `SimpleReplaceRule`, `EN_A_VS_AN`, `ES_QUESTION_MARK`, and German `DE_AGREEMENT` /
/// `DE_VERBAGREEMENT` / `DE_CASE`) using LT's rule priority table.
#[must_use]
pub fn java_rules(
    cfg: &rlt_lang::LangConfig,
    data: &rlt_core::JavaRulesData,
) -> rlt_core::JavaRules {
    let lang = cfg.code;
    rlt_core::JavaRules::new(
        lang,
        data,
        Arc::new(move |id, category| rlt_lang::rule_priority(lang, id, category)),
    )
}

/// LT's en-US tagger as single-word lookups, from the English tagger artifact (`tagger.rkyv`), for
/// the disambiguation filter `IsEnglishWordFilter` of other languages.
///
/// # Errors
/// Returns [`NativeError`] if the artifact is malformed.
pub fn english_lexicon(tagger: &[u8]) -> Result<NativeLexicon, NativeError> {
    let en = rlt_lang::config("en")
        .ok_or_else(|| NativeError::Disambig("no English language config".to_owned()))?;
    Ok(NativeLexicon::new(
        WordAnalyzer {
            tagger: Arc::new(Tagger::from_bytes(tagger)?),
            word_tagger: en.word_tagger,
            compounds: en.compounds.as_ref(),
            normalization: en.normalization,
        },
        words::LexiconParts {
            word_tokenizer: en.word_tokenizer,
            elision: en.elision,
            first_word_lowercase: en.sentence_start_lowercase,
            pos_dict: None,
            spelling: None,
            spell_alphabet: en.spell.alphabet,
        },
    ))
}

/// Add the tokenizer-level **structural** tags LanguageTool's tagger assigns by token *shape* — the
/// ones grammar rules anchor on heavily but the morphological lexicon doesn't carry. The tag *strings*
/// come from the language's [`TagSet`] (English Penn `CD`/`PCT` vs German STTS `ZAL`/…):
/// - all-digit token → `digit_tag` (a replacement, per `<token regexp>\d+</token>`);
/// - punctuation → `punctuation_tag`, plus the per-character literal class;
/// - an out-of-lexicon word → `oov_tag`, capitalised or not, as LT's taggers leave it without
///   readings (an earlier proper-noun guess for capitalised words hid them from
///   `postag="UNKNOWN"`, which the multi-word spelling rules match).
fn push_structural_tags(token: &mut Token, tagset: &TagSet) {
    let text = token.text.as_str();
    if !tagset.digit_tag.is_empty() && !text.is_empty() && text.chars().all(is_decimal_digit) {
        token.tags.clear();
        token.lemmas.clear();
        token.tags.push(tagset.digit_tag.to_owned());
        return;
    }
    if !text.is_empty() && text.chars().all(|c| tagset.punctuation_chars.contains(&c)) {
        if let Some((_, class)) = tagset
            .punctuation_classes
            .iter()
            .find(|(ch, _)| *ch == text)
        {
            push_unique(&mut token.tags, class);
        }
        push_unique(&mut token.tags, tagset.punctuation_tag);
        return;
    }
    if token.tags.is_empty() {
        push_unique(&mut token.tags, tagset.oov_tag);
    }
}

/// Append the word tokens of `text` (which starts at byte `base` of the document) to `out`, split
/// by the language's word tokenizer, then by its elision clitics (`l'homme` → `l'` + `homme`, so
/// each part is tagged from the dictionary). Whitespace makes no tokens.
fn tokenize_words(
    tokenizer: WordTokenizer,
    elision: &'static [&'static str],
    words: &WordAnalyzer,
    text: &str,
    base: usize,
    out: &mut Vec<Token>,
) {
    match tokenizer {
        WordTokenizer::Generic => tokenize_into(text, base, out),
        WordTokenizer::LanguageTool { extra } => lt_tokenize::tokenize(text, base, extra, out),
        WordTokenizer::English => {
            en_tokenize::tokenize(text, base, &|w| words.en_is_tagged(w), out);
        }
        WordTokenizer::Spanish => {
            es_tokenize::tokenize(text, base, &|w| words.es_is_tagged(w), out);
        }
    }
    if !elision.is_empty() {
        *out = apply_elision(std::mem::take(out), elision);
    }
}

/// Give each token of `sentence` (`range` of `text`, SENT_START first) LanguageTool's chunk tags.
///
/// `getRawAnalyzedSentence` runs the chunker on the tagger's tokens, whitespace included, before it
/// adds SENT_START and before disambiguation (JLanguageTool.java:1801-1808, v6.8). The text between
/// our tokens stands in for LT's whitespace tokens; SENT_START gets no chunk tags, as in LT.
fn add_chunk_tags(
    chunker: &EnglishChunker,
    text: &str,
    range: Range<usize>,
    sentence: &mut [Token],
) {
    let gap = |from: usize, to: usize| text.get(from..to).filter(|g| !g.is_empty());
    let mut lt_tokens = Vec::with_capacity(2 * sentence.len());
    // For each token of `sentence[1..]`, its index in `lt_tokens`.
    let mut index = Vec::with_capacity(sentence.len());
    let mut pos = range.start;
    for token in &sentence[1..] {
        if let Some(g) = gap(pos, token.span.start) {
            lt_tokens.push(LtToken {
                text: g,
                has_nns: false,
            });
        }
        index.push(lt_tokens.len());
        lt_tokens.push(LtToken {
            text: &token.text,
            // `EnglishChunkFilter.hasNounWithPluralReading` (EnglishChunkFilter.java:120-129).
            has_nns: token.tags.iter().any(|t| t == "NNS"),
        });
        pos = pos.max(token.span.end);
    }
    if let Some(g) = gap(pos, range.end) {
        lt_tokens.push(LtToken {
            text: g,
            has_nns: false,
        });
    }
    let chunks: Vec<Vec<String>> = chunker
        .chunk(&lt_tokens)
        .into_iter()
        .map(|tags| tags.into_iter().map(str::to_owned).collect())
        .collect();
    sentence[0].chunks = Some(Vec::new());
    for (token, &i) in sentence[1..].iter_mut().zip(&index) {
        token.chunks = Some(chunks[i].clone());
    }
}

/// Whether `c` belongs to a word token in the generic tokenizer (vs. a standalone punctuation or
/// symbol token). Apostrophe is included, so contractions stay one token; English has its own
/// tokenizer (`en_tokenize`), which splits them as LT does.
fn is_word_char(c: char) -> bool {
    // Nonspacing marks (Mn) are combining by definition — never a token of their own — so they fold
    // into the adjacent word (Arabic tashkeel, Hebrew niqqud, combining diacritics on decomposed
    // Latin). NFC en/de/ru text has no standalone Mn, so this clause never fires for them.
    c.is_alphanumeric() || c == '\'' || is_combining_mark(c)
}

/// Whether `c` is a Unicode nonspacing mark (general category `Mn`) — a combining diacritic.
fn is_combining_mark(c: char) -> bool {
    c.general_category() == GeneralCategory::NonspacingMark
}

/// Whether `c` is a Unicode decimal digit (general category `Nd`) — ASCII `0–9`, Arabic-Indic `٠–٩`,
/// Persian/Extended `۰–۹`, Devanagari, etc. Excludes `Nl`/`No` (Roman numerals, fractions like ½) so
/// en/de/ru stay byte-identical: their digit tokens are ASCII ⊂ Nd, so the truth value is unchanged.
fn is_decimal_digit(c: char) -> bool {
    c.general_category() == GeneralCategory::DecimalNumber
}

/// Tokenize `sentence` into word + punctuation tokens (whitespace is a boundary, not a token),
/// appending to `out` with byte spans **absolute** into the source text (offset by `base`). Tags and
/// lemmas are left empty here — the tagger fills them.
pub fn tokenize_into(sentence: &str, base: usize, out: &mut Vec<Token>) {
    let mut word_start: Option<usize> = None;
    for (i, c) in sentence.char_indices() {
        if is_word_char(c) {
            word_start.get_or_insert(i);
            continue;
        }
        if let Some(s) = word_start.take() {
            out.push(make_token(sentence, s, i, base));
        }
        if !c.is_whitespace() {
            out.push(make_token(sentence, i, i + c.len_utf8(), base));
        }
    }
    if let Some(s) = word_start {
        out.push(make_token(sentence, s, sentence.len(), base));
    }
}

/// Expand each token through [`split_elision`], so an elided clitic (`l'`, `dell'`) becomes its own
/// token. Tokens are still untagged here, so the new fragments inherit empty tags/lemmas.
fn apply_elision(tokens: Vec<Token>, clitics: &[&str]) -> Vec<Token> {
    let mut out = Vec::with_capacity(tokens.len());
    for token in tokens {
        split_elision(token, clitics, &mut out);
    }
    out
}

/// If `token` begins with an elision clitic followed (no space) by more letters — an **internal**
/// apostrophe whose prefix is in `clitics` — emit the clitic (with its apostrophe) and recurse on the
/// remainder; otherwise emit the token unchanged. Span arithmetic is exact (the apostrophe is one
/// ASCII byte), so `token.text == source[span]` still holds for every fragment.
fn split_elision(token: Token, clitics: &[&str], out: &mut Vec<Token>) {
    if let Some(p) = token.text.find('\'') {
        let after = p + 1; // ' is one byte
        if p > 0 && after < token.text.len() {
            let prefix = &token.text[..after];
            if clitics
                .iter()
                .any(|c| rlt_core::fold_case(c).eq(rlt_core::fold_case(prefix)))
            {
                let start = token.span.start;
                out.push(Token {
                    text: prefix.to_owned(),
                    span: Span {
                        start,
                        end: start + after,
                    },
                    tags: Vec::new(),
                    lemmas: Vec::new(),
                    chunks: None,
                    immunized: false,
                    ignore_spelling: false,
                });
                split_elision(
                    Token {
                        text: token.text[after..].to_owned(),
                        span: Span {
                            start: start + after,
                            end: token.span.end,
                        },
                        tags: Vec::new(),
                        lemmas: Vec::new(),
                        chunks: None,
                        immunized: false,
                        ignore_spelling: false,
                    },
                    clitics,
                    out,
                );
                return;
            }
        }
    }
    out.push(token);
}

fn make_token(sentence: &str, start: usize, end: usize, base: usize) -> Token {
    Token {
        text: sentence[start..end].to_owned(),
        span: Span {
            start: base + start,
            end: base + end,
        },
        tags: Vec::new(),
        lemmas: Vec::new(),
        chunks: None,
        immunized: false,
        ignore_spelling: false,
    }
}

/// Segment `text` into sentences and tokenize each, returning all tokens (untagged) in source order.
#[must_use]
pub fn segment_tokenize(segmenter: &Segmenter, text: &str) -> Vec<Token> {
    let mut out = Vec::new();
    for range in segmenter.sentence_ranges(text) {
        tokenize_into(&text[range.clone()], range.start, &mut out);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn surfaces(text: &str) -> Vec<(usize, usize, String)> {
        let mut out = Vec::new();
        tokenize_into(text, 0, &mut out);
        out.into_iter()
            .map(|t| (t.span.start, t.span.end, t.text))
            .collect()
    }

    #[test]
    fn tokenizes_words_and_punctuation_with_spans() {
        let toks = surfaces("Hello, world!");
        assert_eq!(
            toks,
            vec![
                (0, 5, "Hello".to_owned()),
                (5, 6, ",".to_owned()),
                (7, 12, "world".to_owned()),
                (12, 13, "!".to_owned()),
            ]
        );
    }

    #[test]
    fn keeps_contraction_as_one_token() {
        let toks = surfaces("don't");
        assert_eq!(toks, vec![(0, 5, "don't".to_owned())]);
    }

    #[test]
    fn spans_are_absolute_with_base_offset() {
        let mut out = Vec::new();
        tokenize_into("cat.", 10, &mut out);
        assert_eq!(out[0].span, Span { start: 10, end: 13 });
        assert_eq!(out[1].span, Span { start: 13, end: 14 });
    }

    #[test]
    fn handles_unicode_spans() {
        // "café." — é is 2 bytes, so the word span is 0..5 and the period 5..6.
        let toks = surfaces("café.");
        assert_eq!(
            toks,
            vec![(0, 5, "café".to_owned()), (5, 6, ".".to_owned()),]
        );
    }

    #[test]
    fn combining_marks_fold_into_one_token() {
        // مَكْتَبَة (library, fully vocalized) — tashkeel are combining marks (Mn); the whole vocalized
        // word must stay ONE token whose span covers every marked byte (not shatter into 6).
        let toks = surfaces("مَكْتَبَة");
        assert_eq!(toks.len(), 1, "vocalized word must be one token: {toks:?}");
        assert_eq!(toks[0].2, "مَكْتَبَة");
        assert_eq!(toks[0].0, 0);
        assert_eq!(toks[0].1, "مَكْتَبَة".len(), "span must cover the marked bytes");
    }

    #[test]
    fn elision_splits_clitics_but_not_truncations() {
        // Build the tokens for `text`, run the elision split, return (start, end, surface) tuples.
        let split = |text: &str, clitics: &[&str]| -> Vec<(usize, usize, String)> {
            let mut toks = Vec::new();
            tokenize_into(text, 0, &mut toks);
            apply_elision(toks, clitics)
                .into_iter()
                .map(|t| (t.span.start, t.span.end, t.text))
                .collect()
        };
        // French: l'homme → l' + homme (spans exact); qu'il → qu' + il; jusqu'à → jusqu' + à.
        assert_eq!(
            split("l'homme", rlt_lang::FR.elision),
            vec![(0, 2, "l'".into()), (2, 7, "homme".into())],
        );
        assert_eq!(split("qu'il", rlt_lang::FR.elision).len(), 2);
        assert_eq!(split("jusqu'à", rlt_lang::FR.elision)[0].2, "jusqu'");
        // Case folds for every letter: a sentence-initial `Ç'a` matches the clitic `ç'`.
        assert_eq!(split("Ç'a", rlt_lang::FR.elision)[0].2, "Ç'");
        // `aujourd'hui` is a whole word (prefix `aujourd'` is not a clitic) — must NOT split.
        assert_eq!(split("aujourd'hui", rlt_lang::FR.elision).len(), 1);
        // Italian: dell'arte splits; the truncation `po'` (terminal apostrophe) stays whole.
        assert_eq!(split("dell'arte", rlt_lang::IT.elision)[0].2, "dell'");
        assert_eq!(
            split("po'", rlt_lang::IT.elision),
            vec![(0, 3, "po'".into())]
        );
        // No elision configured → tokens pass through unchanged (en/de/ru/ar/es byte-identical).
        assert_eq!(split("don't", &[]), vec![(0, 5, "don't".into())]);
    }

    #[test]
    fn unicode_decimal_digits_get_digit_tag() {
        let tagset = &rlt_lang::EN.tagset; // digit_tag = "CD" (language-agnostic generalization)
        let digit_tags = |text: &str| {
            let mut t = Token {
                text: text.to_owned(),
                span: Span {
                    start: 0,
                    end: text.len(),
                },
                tags: Vec::new(),
                lemmas: Vec::new(),
                chunks: None,
                immunized: false,
                ignore_spelling: false,
            };
            push_structural_tags(&mut t, tagset);
            t.tags
        };
        // Arabic-Indic ٠–٩ and Extended/Persian ۰–۹ are Nd → digit_tag, like ASCII.
        assert_eq!(digit_tags("٢٠٢٤"), vec!["CD".to_owned()]);
        assert_eq!(digit_tags("۱۲۳"), vec!["CD".to_owned()]);
        assert_eq!(digit_tags("2024"), vec!["CD".to_owned()]);
        // Nl/No (Roman numerals, fractions) are NOT decimal digits → must stay out of digit_tag, so
        // en/de/ru never reclassify "½"/"Ⅻ" — proves the Nd (not is_numeric) choice.
        assert_ne!(digit_tags("½"), vec!["CD".to_owned()]);
        assert_ne!(digit_tags("Ⅻ"), vec!["CD".to_owned()]);

        // German (`DE`) leaves digit sequences untagged (`UNKNOWN`), matching LT 6.8 GermanTagger.
        let mut de_digit = Token {
            text: "128".to_owned(),
            span: Span { start: 0, end: 3 },
            tags: Vec::new(),
            lemmas: Vec::new(),
            chunks: None,
            immunized: false,
            ignore_spelling: false,
        };
        push_structural_tags(&mut de_digit, &rlt_lang::DE.tagset);
        assert_eq!(de_digit.tags, vec!["UNKNOWN".to_owned()]);
    }

    #[test]
    fn segmenter_splits_with_real_lt_srx() {
        // Exercise the actual LanguageTool segment.srx (fetched to resources/); skip if absent.
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../resources/segment.srx");
        let Ok(xml) = std::fs::read_to_string(path) else {
            eprintln!("skip: {path} not fetched");
            return;
        };
        let seg = Segmenter::from_srx(&xml, "en").expect("parse segment.srx");
        let text = "He went home. She stayed.";
        let sents: Vec<String> = seg
            .sentence_ranges(text)
            .iter()
            .map(|r| text[r.clone()].to_owned())
            .collect();
        assert_eq!(sents.len(), 2, "{sents:?}");
        assert!(
            sents[0].contains("home") && sents[1].contains("stayed"),
            "{sents:?}"
        );
        // Spans must tile the text exactly.
        assert_eq!(sents.concat(), text);
    }

    #[test]
    fn german_sentence_start_adds_lower_case_readings() {
        use std::collections::BTreeMap;

        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../resources/segment.srx");
        let Ok(xml) = std::fs::read_to_string(path) else {
            eprintln!("skip: {path} not fetched");
            return;
        };
        let word = |lemma: &str, tag: &str| WordData {
            lemma: lemma.to_owned(),
            tag: tag.to_owned(),
        };
        let mut words = BTreeMap::new();
        words.insert("Ich".to_owned(), vec![word("Ich", "SUB:NOM:SIN:NEU")]);
        words.insert("ich".to_owned(), vec![word("ich", "PRO:PER:NOM:SIN:ALG")]);
        let artifact = build_artifact(&words).unwrap();
        let engine = |cfg: &'static LangConfig| {
            let tagger = Tagger::from_bytes(&artifact).unwrap();
            let mut e = NativeEngine::new(Segmenter::from_srx(&xml, "de").unwrap(), tagger);
            e.sentence_start_lowercase = cfg.sentence_start_lowercase;
            e.word_tokenizer = cfg.word_tokenizer;
            e.words.word_tagger = cfg.word_tagger;
            e
        };
        let tags = |e: &NativeEngine, text: &str| -> Vec<Vec<String>> {
            e.analyze(text)
                .tokens
                .into_iter()
                .filter(|t| t.text == "Ich")
                .map(|t| t.tags)
                .collect()
        };
        let de = engine(&rlt_lang::DE);
        // At the sentence start: the noun and the pronoun; elsewhere: the noun only.
        assert_eq!(
            tags(&de, "Ich sagte Ich laut"),
            [
                vec![
                    "SUB:NOM:SIN:NEU".to_owned(),
                    "PRO:PER:NOM:SIN:ALG".to_owned()
                ],
                vec!["SUB:NOM:SIN:NEU".to_owned()],
            ]
        );
        // Languages without the flag keep the plain lookup.
        assert_eq!(
            tags(&engine(&rlt_lang::RU), "Ich sagte"),
            [vec!["SUB:NOM:SIN:NEU".to_owned()]]
        );
    }

    #[test]
    fn english_casing_policy_tags_titlecase_mixed_and_all_upper() {
        use std::collections::BTreeMap;

        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../resources/segment.srx");
        let Ok(xml) = std::fs::read_to_string(path) else {
            eprintln!("skip: {path} not fetched");
            return;
        };
        let w = |lemma: &str, tag: &str| WordData {
            lemma: lemma.to_owned(),
            tag: tag.to_owned(),
        };
        let mut words = BTreeMap::new();
        words.insert("Can".to_owned(), vec![w("Can", "NNP")]);
        words.insert(
            "can".to_owned(),
            vec![w("can", "MD"), w("can", "NN"), w("can", "VB")],
        );
        words.insert("iPhone".to_owned(), vec![w("iPhone", "NNP")]);
        words.insert("iphone".to_owned(), vec![w("iphone", "NN")]);
        words.insert("John".to_owned(), vec![w("John", "NNP")]);
        words.insert("Going".to_owned(), vec![w("go", "VBG")]);
        words.insert("going".to_owned(), vec![w("go", "VBG")]);
        let artifact = build_artifact(&words).unwrap();
        let engine = NativeEngine::from_bytes(&rlt_lang::EN, &xml, &artifact).unwrap();

        let analyzed = engine.analyze("Can CAN JOHN iPhone goin'.");
        let by_tok = |surf: &str| -> Vec<String> {
            analyzed
                .tokens
                .iter()
                .find(|t| t.text == surf)
                .unwrap()
                .tags
                .clone()
        };
        assert_eq!(by_tok("Can"), vec!["NNP", "MD", "NN", "VB"]);
        assert_eq!(by_tok("CAN"), vec!["MD", "NN", "VB"]);
        assert_eq!(by_tok("JOHN"), vec!["NNP"]);
        assert_eq!(by_tok("iPhone"), vec!["NNP"]);
        assert_eq!(by_tok("goin'"), vec!["VBG"]);
    }

    #[test]
    fn spanish_additional_tags_and_hyphen_policy() {
        use std::collections::BTreeMap;

        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../resources/segment.srx");
        let Ok(xml) = std::fs::read_to_string(path) else {
            eprintln!("skip: {path} not fetched");
            return;
        };
        let w = |lemma: &str, tag: &str| WordData {
            lemma: lemma.to_owned(),
            tag: tag.to_owned(),
        };
        let mut words = BTreeMap::new();
        words.insert("rápida".to_owned(), vec![w("rápido", "AQ0FS0")]);
        words.insert("financiar".to_owned(), vec![w("financiar", "VMN0000")]);
        words.insert("regular".to_owned(), vec![w("regular", "VMN0000")]);
        words.insert("grande".to_owned(), vec![w("grande", "AQ0CS0")]);
        words.insert("físico".to_owned(), vec![w("físico", "AQ0MS0")]);
        words.insert("químico".to_owned(), vec![w("químico", "AQ0MS0")]);
        let artifact = build_artifact(&words).unwrap();
        let engine = NativeEngine::from_bytes(&rlt_lang::ES, &xml, &artifact).unwrap();

        let analyzed =
            engine.analyze("rápidamente autofinanciar autorregular supergrande físico-químico.");
        let find = |surf: &str| -> (&[String], &[String]) {
            let t = analyzed.tokens.iter().find(|t| t.text == surf).unwrap();
            (&t.tags, &t.lemmas)
        };
        assert_eq!(
            find("rápidamente"),
            (&["RG".to_owned()][..], &["rápidamente".to_owned()][..])
        );
        assert_eq!(
            find("autofinanciar"),
            (
                &["VMN0000".to_owned()][..],
                &["autofinanciar".to_owned()][..]
            )
        );
        assert_eq!(
            find("autorregular"),
            (
                &["VMN0000".to_owned()][..],
                &["autorregular".to_owned()][..]
            )
        );
        assert_eq!(
            find("supergrande"),
            (&["AQ0CS0".to_owned()][..], &["supergrande".to_owned()][..])
        );
        assert_eq!(
            find("físico-químico"),
            (
                &["AQ0MS0".to_owned()][..],
                &["físico-químico".to_owned()][..]
            )
        );
    }

    #[test]
    fn german_colon_quote_and_hyphen_tail_tagging() {
        use std::collections::BTreeMap;

        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../resources/segment.srx");
        let Ok(xml) = std::fs::read_to_string(path) else {
            eprintln!("skip: {path} not fetched");
            return;
        };
        let w = |lemma: &str, tag: &str| WordData {
            lemma: lemma.to_owned(),
            tag: tag.to_owned(),
        };
        let mut words = BTreeMap::new();
        words.insert("Ich".to_owned(), vec![w("Ich", "SUB:NOM:SIN:NEU")]);
        words.insert("ich".to_owned(), vec![w("ich", "PRO:PER:NOM:SIN:ALG")]);
        words.insert("kommt".to_owned(), vec![w("kommen", "VER:3:SIN:PRÄ:IND")]);
        words.insert("Haus".to_owned(), vec![w("Haus", "SUB:NOM:SIN:NEU")]);
        let artifact = build_artifact(&words).unwrap();
        let engine = NativeEngine::from_bytes(&rlt_lang::DE, &xml, &artifact).unwrap();

        let analyzed = engine.analyze("Er sagt: Kommt bald. Sie: „Kommt“. Bundes-Haus.");
        let kommt: Vec<Vec<String>> = analyzed
            .tokens
            .iter()
            .filter(|t| t.text == "Kommt")
            .map(|t| t.tags.clone())
            .collect();
        assert_eq!(
            kommt,
            vec![
                vec!["VER:3:SIN:PRÄ:IND".to_owned()],
                vec!["VER:3:SIN:PRÄ:IND".to_owned()],
            ]
        );
        let bh = analyzed
            .tokens
            .iter()
            .find(|t| t.text == "Bundes-Haus")
            .unwrap();
        assert_eq!(bh.tags, vec!["SUB:NOM:SIN:NEU"]);
        assert_eq!(bh.lemmas, vec!["Bundes-Haus"]);
    }

    #[test]
    fn german_is_first_substantivated_and_prefixed_verbs() {
        use std::collections::BTreeMap;

        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../resources/segment.srx");
        let Ok(xml) = std::fs::read_to_string(path) else {
            eprintln!("skip: {path} not fetched");
            return;
        };
        let w = |lemma: &str, tag: &str| WordData {
            lemma: lemma.to_owned(),
            tag: tag.to_owned(),
        };
        let mut words = BTreeMap::new();
        words.insert("Bitte".to_owned(), vec![w("Bitte", "SUB:NOM:SIN:FEM")]);
        words.insert("bitte".to_owned(), vec![w("bitte", "ADV:MOD")]);
        words.insert("melde".to_owned(), vec![w("melden", "VER:IMP:SIN:SFT")]);
        words.insert("klicken".to_owned(), vec![w("klicken", "VER:INF:SFT")]);
        words.insert("klickt".to_owned(), vec![w("klicken", "VER:3:SIN:PRÄ:SFT")]);
        words.insert("fahren".to_owned(), vec![w("fahren", "VER:INF:NON")]);
        words.insert(
            "Abgeordnete".to_owned(),
            vec![w("Abgeordnete", "SUB:NOM:SIN:FEM:ADJ")],
        );
        words.insert(
            "Obdachlose".to_owned(),
            vec![w("Obdachlose", "SUB:NOM:SIN:FEM:ADJ")],
        );
        words.insert("Obdach".to_owned(), vec![w("Obdach", "SUB:NOM:SIN:NEU")]);
        words.insert("Loser".to_owned(), vec![w("Loser", "SUB:NOM:SIN:MAS")]);
        words.insert("der".to_owned(), vec![w("der", "ART:DEF:NOM:SIN:MAS")]);
        words.insert("ging".to_owned(), vec![w("gehen", "VER:3:SIN:PRT:NON")]);
        words.insert("weg".to_owned(), vec![w("weg", "ADV:TMP")]);
        words.insert("dich".to_owned(), vec![w("du", "PRO:PER:AKK:SIN:2")]);
        let artifact = build_artifact(&words).unwrap();
        let engine = NativeEngine::from_bytes(&rlt_lang::DE, &xml, &artifact).unwrap();

        let tags_of = |sent: &str, surf: &str| -> (Vec<String>, Vec<String>) {
            let a = engine.analyze(sent);
            let t = a.tokens.iter().find(|t| t.text == surf).unwrap();
            (t.tags.clone(), t.lemmas.clone())
        };

        // isFirst stays true across known capitalized/lowercase tokens, resolves unknown `Melde`,
        // then turns false so a second unknown capitalized word stays UNKNOWN.
        let (melde_tags, _) = tags_of("Bitte Melde dich.", "Melde");
        assert_eq!(melde_tags, vec!["VER:IMP:SIN:SFT"]);
        let (unbekannt_tags, _) = tags_of("Bitte Melde Klicken dich.", "Klicken");
        assert_eq!(unbekannt_tags, vec!["UNKNOWN"]);

        // getSubstantivatedForms runs before compound splitting (`Obdachloser` != Obdach + Loser).
        let (ob_tags, _) = tags_of("der Obdachloser ging", "Obdachloser");
        assert_eq!(ob_tags, vec!["SUB:NOM:SIN:MAS:ADJ", "SUB:GEN:PLU:MAS:ADJ"]);
        // Skipped before `als` or uppercase next token.
        let (ab_als, _) = tags_of("der Abgeordneter als", "Abgeordneter");
        assert_eq!(ab_als, vec!["UNKNOWN"]);
        let (ab_upper, _) = tags_of("der Abgeordneter Weg", "Abgeordneter");
        assert_eq!(ab_upper, vec!["UNKNOWN"]);

        // Prefixed-verb fallback: anklicken, anklickt (:NEB), runterzufahren (VER:EIZ), Anklicken (SUB).
        let (inf_tags, inf_lemmas) = tags_of("das anklicken.", "anklicken");
        assert_eq!(inf_tags, vec!["VER:INF:SFT"]);
        assert_eq!(inf_lemmas, vec!["anklicken"]);

        let (fin_tags, fin_lemmas) = tags_of("er anklickt.", "anklickt");
        assert_eq!(fin_tags, vec!["VER:3:SIN:PRÄ:SFT:NEB"]);
        assert_eq!(fin_lemmas, vec!["anklicken"]);

        let (rz_tags, rz_lemmas) = tags_of("hoch und runterzufahren.", "runterzufahren");
        assert_eq!(rz_tags, vec!["VER:EIZ:NON"]);
        assert_eq!(rz_lemmas, vec!["runterfahren"]);

        let (ak_cap_tags, _) = tags_of("das Anklicken.", "Anklicken");
        assert_eq!(
            ak_cap_tags,
            vec![
                "SUB:NOM:SIN:NEU:INF",
                "SUB:DAT:SIN:NEU:INF",
                "SUB:AKK:SIN:NEU:INF",
            ]
        );
    }

    /// English tags as LT's `EnglishTagger.tag` does (v6.8 lines 58-89): a capitalised or
    /// all-upper-case word gets its lower-case form's readings on top of its own, anywhere in the
    /// sentence; a mixed-case word does not; an all-upper-case word unknown in both forms falls back
    /// to its capitalised form; `-in'` falls back to `-ing`.
    #[test]
    fn english_merges_lower_case_readings_like_english_tagger() {
        use std::collections::BTreeMap;

        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../resources/segment.srx");
        let Ok(xml) = std::fs::read_to_string(path) else {
            eprintln!("skip: {path} not fetched");
            return;
        };
        let word = |lemma: &str, tag: &str| WordData {
            lemma: lemma.to_owned(),
            tag: tag.to_owned(),
        };
        let mut words = BTreeMap::new();
        words.insert("Bill".to_owned(), vec![word("Bill", "NNP")]);
        words.insert("bill".to_owned(), vec![word("bill", "NN")]);
        words.insert("France".to_owned(), vec![word("France", "NNP")]);
        words.insert("going".to_owned(), vec![word("go", "VBG")]);
        let artifact = build_artifact(&words).unwrap();
        let tagger = Tagger::from_bytes(&artifact).unwrap();
        let mut e = NativeEngine::new(Segmenter::from_srx(&xml, "en").unwrap(), tagger);
        e.word_tokenizer = rlt_lang::EN.word_tokenizer;
        e.words.word_tagger = rlt_lang::EN.word_tagger;
        let tags = |text: &str, surface: &str| -> Vec<String> {
            let token = e
                .analyze(text)
                .tokens
                .into_iter()
                .find(|t| t.text == surface);
            let mut tags = token.unwrap().tags;
            tags.retain(|t| t.chars().all(|c| c.is_ascii_uppercase()));
            tags
        };
        assert_eq!(tags("I paid Bill today", "Bill"), ["NNP", "NN"]);
        assert_eq!(tags("I paid BILL today", "BILL"), ["NN"]);
        // A mixed-case word is looked up as written only, so it stays unknown.
        assert_eq!(tags("I paid bILL today", "bILL"), ["UNKNOWN"]);
        assert_eq!(tags("I love FRANCE today", "FRANCE"), ["NNP"]);
        assert_eq!(tags("I am goin' home", "goin'"), ["VBG"]);
    }

    #[test]
    fn analyze_segments_tokenizes_and_tags() {
        use std::collections::BTreeMap;

        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../resources/segment.srx");
        let Ok(xml) = std::fs::read_to_string(path) else {
            eprintln!("skip: {path} not fetched");
            return;
        };
        let segmenter = Segmenter::from_srx(&xml, "en").expect("parse segment.srx");

        let mut words = BTreeMap::new();
        words.insert(
            "the".to_owned(),
            vec![WordData {
                lemma: "the".to_owned(),
                tag: "DT".to_owned(),
            }],
        );
        words.insert(
            "cat".to_owned(),
            vec![WordData {
                lemma: "cat".to_owned(),
                tag: "NN".to_owned(),
            }],
        );
        let tagger_bytes = build_artifact(&words).unwrap();
        let tagger = Tagger::from_bytes(&tagger_bytes).unwrap();

        let engine = NativeEngine::new(segmenter, tagger);
        let analysis = engine.analyze("The cat.");
        let toks: Vec<(&str, Vec<&str>)> = analysis
            .tokens
            .iter()
            .map(|t| (t.text.as_str(), t.tags.iter().map(String::as_str).collect()))
            .collect();
        assert_eq!(
            toks,
            vec![
                ("", vec!["SENT_START"]), // zero-width sentence-start sentinel
                ("The", vec!["DT"]),      // lower-case fallback resolves the sentence-initial cap
                ("cat", vec!["NN"]),
                (".", vec![".", "SENT_END", "PCT"]), // structural: literal class, sentence-final, PCT
            ]
        );
        assert!(engine.is_known("The") && !engine.is_known("zzz"));

        let de_engine = NativeEngine::from_bytes(&rlt_lang::DE, &xml, &tagger_bytes).unwrap();
        let de_analysis = de_engine.analyze("cat.");
        assert_eq!(de_analysis.tokens.last().unwrap().tags, ["SENT_END", "PKT"]);
    }
}
