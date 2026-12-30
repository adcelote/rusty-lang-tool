//! Per-language configuration — the single place a language is defined.
//!
//! Adding a language should be *data, not code*: a new [`LangConfig`] constant plus one arm in
//! [`config`]. Everything language-specific lives here — the LanguageTool module name, the POS-dict
//! Maven coordinates (which differ per language: English is `org.languagetool:english-pos-dict`,
//! German is `de.danielnaber:german-pos-dict`), the structural [`TagSet`] (Penn vs STTS tag names),
//! which optional sources apply (AGID/closed-class/L3/L4), and the compound-splitting rules.
//!
//! Built artifacts live under `resources/<code>/` (`tagger.rkyv`, `disambig.rkyv`, `grammar.rkyv`,
//! the fetched POS dict). `segment.srx` is shared (it is one multilingual file), selected per language
//! by [`LangConfig::code`].

#![forbid(unsafe_code)]

mod priority;
mod priority_tables;

pub use priority::{PICKY_OFFSET, priority_for_id, rule_priority};

/// Everything that distinguishes one language from another.
#[derive(Debug, Clone, Copy)]
pub struct LangConfig {
    /// ISO code — the SRX language selector and the `resources/<code>/` artifact directory.
    pub code: &'static str,
    /// The `languagetool-language-modules/<lt_module>` segment in the LT repo (usually == `code`).
    pub lt_module: &'static str,
    /// The language's English name, lower-cased (`english`, `german`, …). The human-readable label and
    /// the stem of the per-language fixtures keyed by name rather than code — e.g. the morfologik test
    /// `reads_real_languagetool_<name>_dict`. Drives the coherence checker's name-derived site lookups.
    pub name: &'static str,
    /// Where the morfologik POS dictionary is published (coordinates differ per language).
    pub pos_dict: PosDict,
    /// The structural tags the engine assigns by token shape (tagset differs per language).
    pub tagset: TagSet,
    /// Which optional dictionary sources / cascade layers apply.
    pub sources: Sources,
    /// L1 spell-checking parameters (the script's alphabet).
    pub spell: SpellConfig,
    /// How surface forms are normalized to their dictionary-lookup key (en/de/ru: `None`).
    pub normalization: Normalization,
    /// Elision clitics that split off a leading word when followed (no space) by another, keeping the
    /// apostrophe — French `l'homme` → `l'` + `homme`, Italian `dell'arte` → `dell'` + `arte`. Each
    /// entry is the lower-case clitic *including* its trailing apostrophe; the split only fires on an
    /// **internal** apostrophe, so terminal-apostrophe truncations (Italian `po'`, `va'`) are untouched.
    /// Empty for languages without apostrophe elision (en/de/ru/ar/es; English contractions are split by
    /// its [`WordTokenizer::English`]).
    pub elision: &'static [&'static str],
    /// Compound-word splitting rules, if the language compounds (German does; English doesn't).
    pub compounds: Option<Compounding>,
    /// LT's rule for compounds written as separate words (`DE_COMPOUNDS`, `EN_COMPOUNDS`,
    /// `ES_COMPOUNDS`), if the language has one ported.
    pub compound_rule: Option<CompoundRuleConfig>,
    /// Whether a capitalised word at the very start of a sentence also gets the analyses of its
    /// lower-case form, as LT's `GermanTagger.tag` does for the token at offset 0 (v6.8), so that
    /// "Ich" is a pronoun as well as the noun "das Ich". Languages without it keep the tagger's
    /// plain exact-then-lower-case lookup.
    pub sentence_start_lowercase: bool,
    /// How words are split into tokens.
    pub word_tokenizer: WordTokenizer,
    /// How a token is looked up in the POS dictionary.
    pub word_tagger: WordTagger,
    /// Word-form synthesis for suggestions (`<match postag=…>`), for languages whose synthesis
    /// dictionary is wired in; `None` leaves such suggestions as the matcher renders them without one.
    pub synth: Option<SynthConfig>,
}

/// A language's word tokenizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WordTokenizer {
    /// Runs of letters, digits and apostrophes are words; every other non-space character is a
    /// token of its own.
    Generic,
    /// LT's `EnglishWordTokenizer` (v6.8): contractions split (`it` + `'s`, `do` + `n't`),
    /// hyphenated words whole, typographic apostrophes read as straight ones.
    English,
    /// LT's base `WordTokenizer` (v6.8): a token ends only at one of its listed characters, so
    /// hyphenated words and numbers stay whole and apostrophes split; e-mail addresses and URLs are
    /// joined back. `extra` holds a subclass's additional splitting characters (German `_‚`).
    LanguageTool {
        /// Characters split at on top of the base list.
        extra: &'static str,
    },
    /// LT's `SpanishWordTokenizer` (v6.8): keeps decimals/ordinals, normalizes curly
    /// apostrophes, splits unknown hyphenated tokens, and joins emails and URLs.
    Spanish,
}

/// How a word's surface form is looked up in the POS dictionary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WordTagger {
    /// The word itself, and its lower-case form only when the word itself is unknown.
    Lookup,
    /// LT's `EnglishTagger.tag` (v6.8): the word's readings plus, for a capitalised or all-upper-case
    /// word, its lower-case form's readings; failing both, an all-upper-case word's capitalised form,
    /// then the `ing` form of a word ending in `in'`.
    English,
    /// LT's `GermanTagger.tag` (v6.8): exact lookup first, sentence-start or after-colon lowercase
    /// fallback when `sentence_start_lowercase` holds, all-uppercase capitalized/lowercase fallback,
    /// then compound and hyphenated splitting.
    German,
    /// LT's `SpanishTagger.tag` (v6.8): the word's readings plus its lower-case form's for a
    /// non-lower-case, non-mixed-case word, the capitalised form of an all-upper-case word, and
    /// `additionalTags` (`-mente` adverbs, `auto-`/`autor-`/`super-` prefixes, hyphenated
    /// adjectives) for a word still untagged.
    Spanish,
}

/// Where a language's synthesis dictionary comes from and how its lookups are filtered.
///
/// The dictionary is a morfologik automaton keyed `lemma|POS-tag` (LT's `german_synth.dict`),
/// shipped next to the POS dictionary in the same Maven jar ([`PosDict::Maven`]), together with the
/// list of POS tags a tag regex is matched against. The supplements `added.txt`, `removed.txt` and
/// `do-not-synthesize.txt` come from the LT checkout's resource directory, when it has them.
#[derive(Debug, Clone, Copy)]
pub struct SynthConfig {
    /// Path of the synthesis `.dict` inside the POS-dict jar.
    pub jar_dict_path: &'static str,
    /// Path of its `.info` inside the jar.
    pub jar_info_path: &'static str,
    /// Path of the list of possible POS tags (one per line) inside the jar.
    pub jar_tags_path: &'static str,
    /// The language synthesizer's own filters on top of the dictionary.
    pub policy: SynthPolicy,
}

/// Filters a language's `Synthesizer` subclass applies to dictionary lookups.
#[derive(Debug, Clone, Copy)]
pub struct SynthPolicy {
    /// Keep a form only if it starts in the same case as the lemma (German: "don't inflect a
    /// lowercase lemma to an uppercase word and vice versa").
    pub keep_case_class: bool,
    /// Lemmas exempt from `keep_case_class` (German `mein`, `ich`, because of `Ihr`/`Sie`).
    pub case_exempt_lemmas: &'static [&'static str],
    /// Forms never offered (old spellings and `unsre`-style contractions still in the dictionary).
    pub forbidden_forms: &'static [&'static str],
    /// Never offer a form starting with an apostrophe (English `'ve`, `'s`, `'re`:
    /// `EnglishSynthesizer.isException`, LT v6.8 lines 143-146).
    pub drop_apostrophe_initial: bool,
    /// When a lemma has no form with the tag, inflect its last compound part instead and rejoin it
    /// (`GermanSynthesizer.getCompoundForms`, LT v6.8 lines 92-122: "Bastelaktion" plural
    /// "Bastelaktionen" through "Aktion").
    pub compound_forms: bool,
}

/// Where a language's morfologik POS dictionary comes from. Most languages publish a standalone
/// `*-pos-dict` jar on Maven Central; some (e.g. Russian) ship the `.dict`/`.info` inside the
/// LanguageTool repo itself, so they need no separate download.
#[derive(Debug, Clone, Copy)]
pub enum PosDict {
    /// A `*-pos-dict` jar on Maven Central (English `org.languagetool:english-pos-dict`, German
    /// `de.danielnaber:german-pos-dict`).
    Maven {
        /// Maven groupId.
        group_id: &'static str,
        /// Maven artifactId.
        artifact_id: &'static str,
        /// Maven version.
        version: &'static str,
        /// Path of the `.dict` inside the jar.
        jar_dict_path: &'static str,
        /// Path of the `.info` inside the jar.
        jar_info_path: &'static str,
    },
    /// Dict + info ship inside the LT repo checkout, as filenames under [`LangConfig::lt_resource_dir`]
    /// (Russian `russian.dict`/`russian.info`) — already present after `fetch-lt`, no download.
    Repo {
        /// `.dict` filename under `lt_resource_dir()`.
        dict_file: &'static str,
        /// `.info` filename under `lt_resource_dir()`.
        info_file: &'static str,
    },
}

impl PosDict {
    /// The Maven Central jar URL, or `None` for a repo-shipped dict.
    #[must_use]
    pub fn jar_url(&self) -> Option<String> {
        match *self {
            PosDict::Maven {
                group_id,
                artifact_id,
                version,
                ..
            } => Some(format!(
                "https://repo1.maven.org/maven2/{group}/{artifact_id}/{version}/{artifact_id}-{version}.jar",
                group = group_id.replace('.', "/"),
            )),
            PosDict::Repo { .. } => None,
        }
    }
}

/// How a surface form is normalized to its dictionary-lookup key. Stripping is applied by the engine
/// before every tagger lookup; the token's own `text`/`span` are never altered (diagnostics stay on
/// the original bytes). en/de/ru use `None` (a no-op); Arabic strips tashkeel so vocalized input
/// matches the unvocalized dict keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Normalization {
    /// The lookup key is the surface form unchanged (byte-identical; the default).
    None,
    /// Strip Unicode nonspacing marks (`Mn`) before lookup — Arabic tashkeel, Hebrew niqqud, etc.
    StripCombiningMarks,
}

/// L1 spell-checking parameters that vary by script.
#[derive(Debug, Clone, Copy)]
pub struct SpellConfig {
    /// The script's lower-case alphabet: the membership set a token must fall within to be
    /// spell-checked, and the pool edit-distance-1 suggestions are drawn from. ASCII `a–z` for
    /// en/de; Cyrillic `а–я` + `ё` for ru.
    pub alphabet: &'static str,
    /// The L1 spelling-diagnostic message, in the language itself — LanguageTool's `spelling` string
    /// from `MessagesBundle_<code>.properties` (so a German hit reads German, not English).
    pub message: &'static str,
}

/// The structural tags a language's grammar anchors on, assigned by the engine from token shape.
/// `SENT_START`/`SENT_END`/`oov_tag` are LanguageTool-universal; the rest are tagset-specific
/// (English Penn `CD`/`PCT`/`NNP` vs German STTS-style `ZAL`/punct/`EIG`).
#[derive(Debug, Clone, Copy)]
pub struct TagSet {
    /// Tag for an all-digit token (Penn `CD`, German `ZAL`).
    pub digit_tag: &'static str,
    /// The punctuation class tag (Penn `PCT`).
    pub punctuation_tag: &'static str,
    /// Extra literal tags per punctuation character, e.g. `[(",", ","), (".", ".")]`.
    pub punctuation_classes: &'static [(&'static str, &'static str)],
    /// The characters treated as `punctuation_tag` punctuation.
    pub punctuation_chars: &'static [char],
    /// Tag for an out-of-lexicon word (`UNKNOWN`, universal: LT's taggers leave such a word without
    /// readings, which `postag="UNKNOWN"` matches).
    pub oov_tag: &'static str,
    /// Sentence-start sentinel tag (`SENT_START`, universal).
    pub sent_start: &'static str,
    /// Sentence-end tag on the final token (`SENT_END`, universal).
    pub sent_end: &'static str,
}

/// Which optional dictionary sources and cascade layers a language uses.
#[derive(Debug, Clone, Copy)]
pub struct Sources {
    /// Reconstruct the tagger from AGID when no morfologik dict is available (English fallback only).
    pub uses_agid: bool,
    /// A hand-authored closed-class supplement path (English AGID fallback only).
    pub closed_class: Option<&'static str>,
    /// L3 confusion-pair detection (needs a per-language n-gram corpus; English only for now).
    pub confusion: bool,
    /// L4 neural tagger (GECToR; English only for now).
    pub neural_l4: bool,
}

/// The settings of a port of LT's `AbstractCompoundRule` (v6.8,
/// `languagetool-core/src/main/java/org/languagetool/rules/AbstractCompoundRule.java`), which
/// reports compounds from a list written as separate words.
#[derive(Debug, Clone, Copy)]
pub struct CompoundRuleConfig {
    /// The rule id (`getId()`).
    pub id: &'static str,
    /// The rule's category id, for its priority.
    pub category: &'static str,
    /// The compound lists, in [`LangConfig::lt_resource_dir`], in the order LT loads them
    /// (`/de/compounds.txt` and so on, given to `CompoundRuleData`).
    pub files: &'static [&'static str],
    /// The message for a hyphenated suggestion.
    pub with_hyphen: &'static str,
    /// The message for a joined suggestion.
    pub without_hyphen: &'static str,
    /// The message when both, or neither, are suggested.
    pub with_or_without_hyphen: &'static str,
    /// `useSubRuleSpecificIds()`: each compound reports its own id, `<id>_<COMPOUND>`.
    pub sub_rule_specific_ids: bool,
    /// The rule's anti-patterns (`getAntiPatterns`): the tokens a match of one is immunized,
    /// so no compound ends on them.
    pub anti_patterns: &'static [&'static [AntiToken]],
}

/// One token of a compound rule's anti-pattern, as LT's `PatternRuleBuilderHelper` builds it:
/// case-insensitive, its text matched as a whole.
#[derive(Debug, Clone, Copy)]
pub struct AntiToken {
    /// A regex the token's text must match (`token`/`tokenRegex`), if any.
    pub text: Option<&'static str>,
    /// A regex one of the token's tags must match (`pos`/`posRegex`), if any.
    pub postag: Option<&'static str>,
    /// `setSkip(n)`: up to `n` tokens may come between this one and the next.
    pub skip: i32,
}

const fn word(text: &'static str) -> AntiToken {
    AntiToken {
        text: Some(text),
        postag: None,
        skip: 0,
    }
}

const fn tag(postag: &'static str) -> AntiToken {
    AntiToken {
        text: None,
        postag: Some(postag),
        skip: 0,
    }
}

/// `GermanCompoundRule` (`languagetool-language-modules/de/src/main/java/org/languagetool/rules/de/
/// GermanCompoundRule.java:47-87`, messages 92-95). Its category is `Categories.COMPOUNDING`
/// (line 97).
static GERMAN_COMPOUND_RULE: CompoundRuleConfig = CompoundRuleConfig {
    id: "DE_COMPOUNDS",
    category: "COMPOUNDING",
    files: &["compounds.txt", "compound-cities.txt"],
    with_hyphen: "Dieses Wort wird mit Bindestrich geschrieben.",
    without_hyphen: "Dieses Wort wird zusammengeschrieben.",
    with_or_without_hyphen: "Diese Wörter werden zusammengeschrieben oder mit Bindestrich getrennt.",
    sub_rule_specific_ids: false,
    anti_patterns: &[
        &[word("an|um"), word("die"), word(r"\d+")],
        &[
            AntiToken {
                text: Some("von|vom"),
                postag: None,
                skip: 5,
            },
            word("aus"),
            word("gedacht"),
        ],
        &[
            word("rund|etwa|zirka|cirka|ungefähr|annähernd|grob|wohl|gegen|schätzungsweise"),
            word(r"\d+"),
        ],
        &[word("ca"), word(r"\."), word(r"\d+")],
        &[word("Kung"), word("Fu"), word("Panda|Fighting")],
        &[word("Harlem"), word("Gospel"), word("Singers")],
        &[word("Always"), word("on"), word("my|your|the|an?|their")],
        &[
            word("sich|uns|ihm|ihr|mir|euch"),
            word("selbst"),
            word("gerecht.*"),
        ],
    ],
};

/// English's `CompoundRule` (`languagetool-language-modules/en/src/main/java/org/languagetool/rules/
/// en/CompoundRule.java`): anti-patterns lines 48-128, messages 133-135, sub-rule ids line 138. Its
/// category is `AbstractCompoundRule`'s `Categories.MISC` (`AbstractCompoundRule.java:91`).
static ENGLISH_COMPOUND_RULE: CompoundRuleConfig = CompoundRuleConfig {
    id: "EN_COMPOUNDS",
    category: "MISC",
    files: &["compounds.txt"],
    with_hyphen: "This word is normally spelled with a hyphen.",
    without_hyphen: "This word is normally spelled as one.",
    with_or_without_hyphen: "This expression is normally spelled as one or with a hyphen.",
    sub_rule_specific_ids: true,
    anti_patterns: &[
        &[word("['’`´‘]"), word("re")],
        &[
            tag("SENT_START|CC|PCT"),
            word("we|you|they|I|s?he|it"),
            word("well"),
            tag("VB.*"),
        ],
        &[word("how"), word("well"), tag("VB.*")],
        &[word("and|&"), word("co")],
        &[word("power"), word("off"), word("key")],
        &[word("see"), word("saw"), word("seen")],
        &[word("forward"), word("looking"), tag("IN|TO")],
        &[word("store"), word("front"), word("doors?")],
        &[word("from"), word("surface"), word("to"), word("surface")],
        &[word("senior|junior"), word("year"), word("end")],
        &[word("under"), word("investment"), word("banking")],
        &[
            word("spring"),
            word("cleans?|cleaned|cleaning"),
            word("up|the|my|our|his|her"),
        ],
        &[word("series?"), word("a")],
        &[word("hard"), word("time"), tag("VBG")],
        &[word("first"), word("ever"), word("green")],
        &[
            word(".+"),
            word(r"\."),
            word("(com|io|de|nl|co|net|org|es)"),
        ],
    ],
};

/// LT's `org.languagetool.rules.es.CompoundRule` (`ES_COMPOUNDS`, v6.8, lines 44-57).
static SPANISH_COMPOUND_RULE: CompoundRuleConfig = CompoundRuleConfig {
    id: "ES_COMPOUNDS",
    category: "MISC",
    files: &["compounds.txt"],
    with_hyphen: "Se escribe con un guion.",
    without_hyphen: "Se escribe junto sin espacio ni guion.",
    with_or_without_hyphen: "Se escribe junto o con un guion.",
    sub_rule_specific_ids: true,
    anti_patterns: &[],
};

/// Compound-word splitting parameters (e.g. German `Haus|tür`, with linking morphemes).
#[derive(Debug, Clone, Copy)]
pub struct Compounding {
    /// Linking morphemes that may join constituents (`-s-`, `-es-`, `-n-`, `-en-`, …).
    pub linking: &'static [&'static str],
    /// Whether the head (which determines the compound's POS) is the last constituent.
    pub head_is_last: bool,
    /// Minimum byte length of a constituent (avoids splitting into fragments).
    pub min_part_len: usize,
}

/// LT repo `…/resource/<module>` path, as a compile-time `&'static str`.
///
/// The macro exists because the [`lt_resource_dir`] function cannot serve every caller: clap's
/// `default_value` and the `DEFAULT_*` consts in `rlt-convert` need a `const`, and a `String`
/// returned at runtime is not one. `concat!` over literals gives the same string in const position,
/// so the LT checkout layout still appears exactly once in this crate rather than being re-spelled
/// at each const.
///
/// ```
/// const DISAMBIG: &str = rlt_lang::lt_resource_path!("en", "disambiguation.xml");
/// assert!(DISAMBIG.ends_with("/resource/en/disambiguation.xml"));
/// ```
#[macro_export]
macro_rules! lt_resource_path {
    ($module:literal) => {
        concat!(
            "resources/lt/_repo/languagetool-language-modules/",
            $module,
            "/src/main/resources/org/languagetool/resource/",
            $module
        )
    };
    ($module:literal, $file:literal) => {
        concat!(
            "resources/lt/_repo/languagetool-language-modules/",
            $module,
            "/src/main/resources/org/languagetool/resource/",
            $module,
            "/",
            $file
        )
    };
}

/// LT repo `…/rules/<module>` path, as a compile-time `&'static str`.
/// The const-position counterpart of [`lt_rules_dir`]; see [`lt_resource_path`] for why.
///
/// ```
/// const GRAMMAR: &str = rlt_lang::lt_rules_path!("en", "grammar.xml");
/// assert!(GRAMMAR.ends_with("/rules/en/grammar.xml"));
/// ```
#[macro_export]
macro_rules! lt_rules_path {
    ($module:literal) => {
        concat!(
            "resources/lt/_repo/languagetool-language-modules/",
            $module,
            "/src/main/resources/org/languagetool/rules/",
            $module
        )
    };
    ($module:literal, $file:literal) => {
        concat!(
            "resources/lt/_repo/languagetool-language-modules/",
            $module,
            "/src/main/resources/org/languagetool/rules/",
            $module,
            "/",
            $file
        )
    };
}

/// A built artifact under `resources/<code>/`, as a compile-time `&'static str` — the const-position
/// counterpart of [`LangConfig::tagger_path`] and friends.
///
/// ```
/// const BLOB: &str = rlt_lang::artifact_path!("en", "grammar.rkyv");
/// assert_eq!(BLOB, "resources/en/grammar.rkyv");
/// ```
#[macro_export]
macro_rules! artifact_path {
    ($code:literal, $file:literal) => {
        concat!("resources/", $code, "/", $file)
    };
}

/// LT repo `…/resource/<module>` directory, keyed by the raw `lt_module` segment.
///
/// Free-standing rather than only a [`LangConfig`] method because `cargo xtask lang-inspect` needs
/// this path *before* the language has a `LangConfig` — deriving the config is what it is for. Both
/// this and [`lt_rules_dir`] point into the vendored LT checkout, whose layout moves between
/// releases, so the string lives here once and every caller follows it.
#[must_use]
pub fn lt_resource_dir(lt_module: &str) -> String {
    format!(
        "resources/lt/_repo/languagetool-language-modules/{lt_module}/src/main/resources/org/languagetool/resource/{lt_module}"
    )
}

/// LT repo `…/rules/<module>` directory (grammar.xml), keyed by the raw `lt_module` segment.
/// See [`lt_resource_dir`] for why this is free-standing.
#[must_use]
pub fn lt_rules_dir(lt_module: &str) -> String {
    format!(
        "resources/lt/_repo/languagetool-language-modules/{lt_module}/src/main/resources/org/languagetool/rules/{lt_module}"
    )
}

impl LangConfig {
    /// `resources/<code>/` — the built-artifact directory for this language.
    #[must_use]
    pub fn resource_dir(&self) -> String {
        format!("resources/{}", self.code)
    }
    /// The FST POS-tagger artifact.
    #[must_use]
    pub fn tagger_path(&self) -> String {
        format!("resources/{}/tagger.rkyv", self.code)
    }
    /// The disambiguation tag-action artifact.
    #[must_use]
    pub fn disambig_path(&self) -> String {
        format!("resources/{}/disambig.rkyv", self.code)
    }
    /// The spelling artifact of `rlt-spell` (`cargo xtask build-spell`; en, de, and es).
    #[must_use]
    pub fn spell_path(&self) -> String {
        format!("resources/{}/spell.rkyv", self.code)
    }
    /// Priority of LanguageTool's default spelling rule for this language, used by
    /// `CleanOverlappingFilter` when an L1 spelling diagnostic overlaps an L2 grammar hit
    /// (`GERMAN_SPELLER_RULE`: -3, `MORFOLOGIK_RULE_EN_US`: -10, `MORFOLOGIK_RULE_ES`: -100, else 0).
    #[must_use]
    pub fn spell_priority(&self) -> i32 {
        match self.code {
            "de" => priority_for_id("de", "GERMAN_SPELLER_RULE"),
            "en" => priority_for_id("en", "MORFOLOGIK_RULE_EN_US"),
            "es" => priority_for_id("es", "MORFOLOGIK_RULE_ES"),
            _ => 0,
        }
    }
    /// The word-form synthesis artifact (languages with a [`SynthConfig`]).
    #[must_use]
    pub fn synth_path(&self) -> String {
        format!("resources/{}/synth.rkyv", self.code)
    }
    /// Local path of the synthesis `.dict` extracted from the POS-dict jar.
    #[must_use]
    pub fn synth_dict_local(&self) -> String {
        format!("resources/{}/synth.dict", self.code)
    }
    /// Local path of the synthesis `.info` extracted from the POS-dict jar.
    #[must_use]
    pub fn synth_info_local(&self) -> String {
        format!("resources/{}/synth.info", self.code)
    }
    /// Local path of the possible-POS-tag list extracted from the POS-dict jar.
    #[must_use]
    pub fn synth_tags_local(&self) -> String {
        format!("resources/{}/synth-tags.txt", self.code)
    }
    /// The compound lists of the language's [`CompoundRuleConfig`], joined in order.
    #[must_use]
    pub fn compound_rule_path(&self) -> String {
        format!("resources/{}/compound-rule.txt", self.code)
    }
    /// The compiled grammar-rules (IR) artifact.
    #[must_use]
    pub fn grammar_blob_path(&self) -> String {
        format!("resources/{}/grammar.rkyv", self.code)
    }
    /// The L3 confusion-model artifact (English only).
    #[must_use]
    pub fn confusion_path(&self) -> String {
        format!("resources/{}/confusion.rkyv", self.code)
    }
    /// Optional compact bigram language model path for contextual L1 spelling reranking.
    #[must_use]
    pub fn spell_lm_path(&self) -> String {
        format!("resources/{}/spell-lm.rkyv", self.code)
    }
    /// The L4 neural-tagger artifact directory (English only).
    #[must_use]
    pub fn l4_dir(&self) -> String {
        format!("resources/{}/l4", self.code)
    }
    /// The shared multilingual SRX segmentation file (one file for all languages).
    #[must_use]
    pub fn segment_srx_path(&self) -> &'static str {
        "resources/segment.srx"
    }
    /// The POS `.dict`: under the language dir for a Maven dict (where `fetch_pos_dict` extracts it),
    /// or directly in the LT repo checkout for a [`PosDict::Repo`] dict.
    #[must_use]
    pub fn pos_dict_local(&self) -> String {
        match self.pos_dict {
            PosDict::Maven { .. } => format!("resources/{}/pos.dict", self.code),
            PosDict::Repo { dict_file, .. } => format!("{}/{dict_file}", self.lt_resource_dir()),
        }
    }
    #[must_use]
    /// Local path of the POS `.info` (alongside the `.dict`).
    pub fn pos_info_local(&self) -> String {
        match self.pos_dict {
            PosDict::Maven { .. } => format!("resources/{}/pos.info", self.code),
            PosDict::Repo { info_file, .. } => format!("{}/{info_file}", self.lt_resource_dir()),
        }
    }
    #[must_use]
    /// Local path of the downloaded POS-dict jar.
    pub fn pos_jar_local(&self) -> String {
        format!("resources/{}/pos-dict.jar", self.code)
    }

    /// LT repo `…/resource/<lt_module>` directory (added/removed/multiwords/tagset/disambiguation).
    #[must_use]
    pub fn lt_resource_dir(&self) -> String {
        lt_resource_dir(self.lt_module)
    }
    /// LT repo `…/rules/<lt_module>` directory (grammar.xml).
    #[must_use]
    pub fn lt_rules_dir(&self) -> String {
        lt_rules_dir(self.lt_module)
    }
    /// Path of this language's `grammar.xml` in the LT checkout.
    #[must_use]
    pub fn grammar_xml_path(&self) -> String {
        format!("{}/grammar.xml", self.lt_rules_dir())
    }
    /// Additional LT XML rule files loaded after `grammar.xml` (`style.xml`, plus default-variant
    /// `en-US/{grammar,style}.xml` for English and `de-DE-AT/grammar.xml` for German). Appended in
    /// order so `grammar.xml` rule indices used by the oracle stay unchanged.
    #[must_use]
    pub fn extra_grammar_xml_paths(&self) -> Vec<String> {
        let dir = self.lt_rules_dir();
        let mut paths = vec![format!("{dir}/style.xml")];
        if self.code == "en" {
            paths.push(format!("{dir}/en-US/grammar.xml"));
            paths.push(format!("{dir}/en-US/style.xml"));
        } else if self.code == "de" {
            paths.push(format!("{dir}/de-DE-AT/grammar.xml"));
        }
        paths
    }
    /// Path of this language's `disambiguation.xml` in the LT checkout.
    #[must_use]
    pub fn disambiguation_xml_path(&self) -> String {
        format!("{}/disambiguation.xml", self.lt_resource_dir())
    }
    /// Path of this language's `multiwords.txt` in the LT checkout.
    #[must_use]
    pub fn multiwords_txt_path(&self) -> String {
        format!("{}/multiwords.txt", self.lt_resource_dir())
    }
    /// The `languagetool-language-modules/<lt_module>/…/org/languagetool` sparse-checkout path.
    #[must_use]
    pub fn lt_sparse_path(&self) -> String {
        format!(
            "languagetool-language-modules/{}/src/main/resources/org/languagetool",
            self.lt_module,
        )
    }
}

/// The canonical, ordered list of configured languages — the single source of truth every other site
/// must agree with. Adding a language is appending its `LangConfig` here (plus its `static` above);
/// [`config`], [`known`], the CLI/xtask error strings, the fuzz `CODES`, and the `lang-coherence`
/// checker all derive from this, so there is no second place to update and nothing to drift out of sync.
pub static LANGUAGES: &[&LangConfig] = &[&EN, &DE, &RU, &AR, &FR, &ES, &IT];

/// Look up a language by ISO code.
#[must_use]
pub fn config(code: &str) -> Option<&'static LangConfig> {
    LANGUAGES.iter().copied().find(|c| c.code == code)
}

/// The configured ISO codes as a comma-separated list (`"en, de, ru, …"`) for "unknown language" error
/// messages — derived from [`LANGUAGES`] so the help text can never list a stale set.
#[must_use]
pub fn known() -> String {
    LANGUAGES
        .iter()
        .map(|c| c.code)
        .collect::<Vec<_>>()
        .join(", ")
}

/// The `SENT_END`/`SENT_START` punctuation characters LanguageTool tags `PCT`. Shared default.
const PCT_CHARS: &[char] = &['.', ',', ';', ':', '…', '!', '?'];

/// English — the reference language. `tagset` reproduces today's hardcoded Penn literals exactly.
pub static EN: LangConfig = LangConfig {
    code: "en",
    lt_module: "en",
    name: "english",
    pos_dict: PosDict::Maven {
        group_id: "org.languagetool",
        artifact_id: "english-pos-dict",
        version: "0.6",
        jar_dict_path: "org/languagetool/resource/en/english.dict",
        jar_info_path: "org/languagetool/resource/en/english.info",
    },
    tagset: TagSet {
        digit_tag: "CD",
        punctuation_tag: "PCT",
        punctuation_classes: &[
            (",", ","),
            (".", "."),
            ("!", "."),
            ("?", "."),
            ("…", "."),
            (":", ":"),
            (";", ":"),
        ],
        punctuation_chars: PCT_CHARS,
        oov_tag: "UNKNOWN",
        sent_start: "SENT_START",
        sent_end: "SENT_END",
    },
    sources: Sources {
        uses_agid: true,
        closed_class: Some("data/en-closed-class.tsv"),
        confusion: true,
        neural_l4: true,
    },
    spell: SpellConfig {
        alphabet: "abcdefghijklmnopqrstuvwxyz",
        message: "Possible spelling mistake found.",
    },
    normalization: Normalization::None,
    elision: &[],
    compounds: None,
    compound_rule: Some(ENGLISH_COMPOUND_RULE),
    sentence_start_lowercase: false,
    word_tokenizer: WordTokenizer::English,
    word_tagger: WordTagger::English,
    // `EnglishSynthesizer` (LT v6.8, `languagetool-language-modules/en/.../synthesis/en/
    // EnglishSynthesizer.java`): `BaseSynthesizer` over `english_synth.dict` and `english_tags.txt`
    // from the POS-dict jar, minus the forms its `isException` drops (lines 53 and 143-146). No case
    // guard: it does not override `lookup`. Its `+DT`/`+INDT` article tags are handled by the matcher.
    synth: Some(SynthConfig {
        jar_dict_path: "org/languagetool/resource/en/english_synth.dict",
        jar_info_path: "org/languagetool/resource/en/english_synth.info",
        jar_tags_path: "org/languagetool/resource/en/english_tags.txt",
        policy: SynthPolicy {
            keep_case_class: false,
            case_exempt_lemmas: &[],
            forbidden_forms: &[
                "ne'er",
                "e'er",
                "o'er",
                "ol'",
                "ma'am",
                "n't",
                "informations",
            ],
            drop_apostrophe_initial: true,
            compound_forms: false,
        },
    }),
};

/// German. The morfologik dict is complete (no AGID/closed-class); STTS-style tagset; compounds split.
/// The exact STTS structural-tag strings are refined against the dict vocabulary + de tagset.txt (P4);
/// the values here are the initial best-guess, validated by the German oracle.
pub static DE: LangConfig = LangConfig {
    code: "de",
    lt_module: "de",
    name: "german",
    pos_dict: PosDict::Maven {
        group_id: "de.danielnaber",
        artifact_id: "german-pos-dict",
        version: "1.2.4",
        jar_dict_path: "org/languagetool/resource/de/german.dict",
        jar_info_path: "org/languagetool/resource/de/german.info",
    },
    // STTS-derived structural tags, verified against de/tagset.txt + grammar.xml + disambiguation.xml:
    // LT 6.8's `GermanTagger` leaves digit sequences untagged (`UNKNOWN`, never `ZAN`);
    // PKT = the `[.,;:…!?]` class (88 literal + many regex rule refs); German grammar uses no
    // literal punctuation postags.
    tagset: TagSet {
        digit_tag: "",
        punctuation_tag: "PKT",
        punctuation_classes: &[],
        punctuation_chars: PCT_CHARS,
        oov_tag: "UNKNOWN",
        sent_start: "SENT_START",
        sent_end: "SENT_END",
    },
    sources: Sources {
        uses_agid: false,
        closed_class: None,
        confusion: true,
        neural_l4: false,
    },
    spell: SpellConfig {
        alphabet: "abcdefghijklmnopqrstuvwxyzäöüß",
        message: "Möglicher Tippfehler gefunden.",
    },
    normalization: Normalization::None,
    elision: &[],
    compounds: Some(Compounding {
        linking: &["s", "es", "n", "en", "er", "e", "ens", "ns"],
        head_is_last: true,
        min_part_len: 3,
    }),
    compound_rule: Some(GERMAN_COMPOUND_RULE),
    sentence_start_lowercase: true,
    // `GermanWordTokenizer` (v6.8): the base tokenizer plus `_` and the single low quotation mark.
    word_tokenizer: WordTokenizer::LanguageTool { extra: "_‚" },
    word_tagger: WordTagger::German,
    // `GermanSynthesizer` (LT v6.8): its `REMOVE` list and `lookup` case guard, reading
    // `german_synth.dict` and `german_tags.txt` from the same jar as the POS dictionary.
    synth: Some(SynthConfig {
        jar_dict_path: "org/languagetool/resource/de/german_synth.dict",
        jar_info_path: "org/languagetool/resource/de/german_synth.info",
        jar_tags_path: "org/languagetool/resource/de/german_tags.txt",
        policy: SynthPolicy {
            keep_case_class: true,
            case_exempt_lemmas: &["mein", "ich"],
            forbidden_forms: &[
                "unsren",
                "unsrem",
                "unsres",
                "unsre",
                "unsern",
                "unserm",
                "unsrer",
                "angepaßt",
                "beschloß",
                "biß",
                "entschloß",
                "ergoß",
                "faßt",
                "genoß",
                "paßt",
                "paßte",
                "preßt",
                "preßte",
                "riß",
                "schloß",
                "streßtest",
                "vergißt",
                "verlaß",
                "verläßt",
                "vermiß",
                "vermißt",
                "wißt",
                "wußtest",
                "wüßtest",
            ],
            drop_apostrophe_initial: false,
            compound_forms: true,
        },
    }),
};

/// Russian — the first far-from-Latin language. The morfologik dict ships inside the LT repo as
/// `russian.dict`/`russian.info` (KOI8-R encoded — handled by the morfologik reader's `encoding`
/// support), so it needs no Maven download. Cyrillic alphabet for L1; no compounding; L3 confusion
/// uses the repo's `confusion_sets.txt` (n-grams come from a Leipzig corpus, no prebuilt set exists).
/// Structural tags are derived from `tags_russian.txt` + the ru rules and validated by the oracle (P4).
pub static RU: LangConfig = LangConfig {
    code: "ru",
    lt_module: "ru",
    name: "russian",
    pos_dict: PosDict::Repo {
        dict_file: "russian.dict",
        info_file: "russian.info",
    },
    // NN:Name:Masc:Sin:Nom = a masculine-nominative-singular proper name (the dict's general
    // proper-noun form); the ru rules reference SENT_START/SENT_END but no punctuation postag, so
    // that value is low-stakes; digit/number tagging (NumC:Nom) is the initial guess refined in P4.
    tagset: TagSet {
        digit_tag: "NumC:Nom",
        punctuation_tag: "PNCT",
        punctuation_classes: &[],
        punctuation_chars: PCT_CHARS,
        oov_tag: "UNKNOWN",
        sent_start: "SENT_START",
        sent_end: "SENT_END",
    },
    sources: Sources {
        uses_agid: false,
        closed_class: None,
        confusion: true,
        neural_l4: false,
    },
    spell: SpellConfig {
        alphabet: "абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
        message: "Возможно найдена орфографическая ошибка.",
    },
    normalization: Normalization::None,
    elision: &[],
    compounds: None,
    compound_rule: None,
    sentence_start_lowercase: false,
    word_tokenizer: WordTokenizer::Generic,
    word_tagger: WordTagger::Lookup,
    synth: None,
};

/// The Arabic `[.,;:…!?]` punctuation class plus the Arabic comma `،`, semicolon `؛`, and question
/// mark `؟` (so they're tagged `PCT` like their Latin counterparts).
const AR_PCT_CHARS: &[char] = &['.', ',', ';', ':', '…', '!', '?', '،', '؛', '؟'];

/// Arabic — the first RTL / combining-mark language. Dict ships in the LT repo (`arabic.dict`, CFSA2,
/// UTF-8); input is vocalized but the dict keys are not, so `StripCombiningMarks` removes tashkeel
/// before lookup. L3 skipped (upstream `confusion_sets.txt` is empty). Tagset/alphabet derived via
/// `cargo xtask lang-inspect --code ar`; `PCT` is the punctuation postag the ar rules reference; the
/// proper-noun/digit tags are structurally near-dead (Arabic is caseless; no rule references digits).
pub static AR: LangConfig = LangConfig {
    code: "ar",
    lt_module: "ar",
    name: "arabic",
    pos_dict: PosDict::Repo {
        dict_file: "arabic.dict",
        info_file: "arabic.info",
    },
    tagset: TagSet {
        digit_tag: "CD",
        punctuation_tag: "PCT",
        punctuation_classes: &[],
        punctuation_chars: AR_PCT_CHARS,
        oov_tag: "UNKNOWN",
        sent_start: "SENT_START",
        sent_end: "SENT_END",
    },
    sources: Sources {
        uses_agid: false,
        closed_class: None,
        confusion: false,
        neural_l4: false,
    },
    // 37 base letters (incl. hamza/alef variants, ta marbuta, alef maqsura, tatweel) — tashkeel is
    // handled generically by the spell layer, so marks are not in the alphabet. Derived by lang-inspect.
    spell: SpellConfig {
        alphabet: "ءآأؤإئابةتثجحخدذرزسشصضطظعغـفقكلمنهوىي",
        message: "وُجد خطأ إملائي محتمل",
    },
    normalization: Normalization::StripCombiningMarks,
    elision: &[],
    compounds: None,
    compound_rule: None,
    sentence_start_lowercase: false,
    word_tokenizer: WordTokenizer::Generic,
    word_tagger: WordTagger::Lookup,
    synth: None,
};

/// French — Romance. Maven dict (`org.languagetool:french-pos-dict`, CFSA2/UTF-8/SUFFIX, `_` sep).
/// Latin + accented base letters `àâçéèêëîïôûùüÿœæ` (ligatures œ/æ are single dict letters); accents
/// are precomposed (NFC), so `Normalization::None`. Tagset via `lang-inspect --code fr` + tagset.txt:
/// `Y` = cardinal digit, `Z` = proper name, `M` = punctuation marker class. L3 deferred (`confusion:false`).
pub static FR: LangConfig = LangConfig {
    code: "fr",
    lt_module: "fr",
    name: "french",
    pos_dict: PosDict::Maven {
        group_id: "org.languagetool",
        artifact_id: "french-pos-dict",
        version: "0.7",
        jar_dict_path: "org/languagetool/resource/fr/french.dict",
        jar_info_path: "org/languagetool/resource/fr/french.info",
    },
    tagset: TagSet {
        digit_tag: "Y",
        punctuation_tag: "M",
        punctuation_classes: &[],
        punctuation_chars: PCT_CHARS,
        oov_tag: "UNKNOWN",
        sent_start: "SENT_START",
        sent_end: "SENT_END",
    },
    sources: Sources {
        uses_agid: false,
        closed_class: None,
        confusion: true,
        neural_l4: false,
    },
    spell: SpellConfig {
        alphabet: "abcdefghijklmnopqrstuvwxyzàâçéèêëîïôûùüÿœæ",
        message: "Faute de frappe possible trouvée.",
    },
    normalization: Normalization::None,
    // French elision clitics (the apostrophe-final dict keys): articles/pronouns/conjunctions that
    // elide before a vowel — `l'eau`, `qu'il`, `jusqu'à`.
    elision: &[
        "l'", "d'", "j'", "m'", "t'", "s'", "n'", "c'", "ç'", "qu'", "jusqu'", "lorsqu'",
        "puisqu'", "quoiqu'", "quelqu'",
    ],
    compounds: None,
    compound_rule: None,
    sentence_start_lowercase: false,
    word_tokenizer: WordTokenizer::Generic,
    word_tagger: WordTagger::Lookup,
    synth: None,
};

/// Spanish — Romance. Maven dict shipped by Softcatalà (`org.softcatala:spanish-pos-dict`, jar entries
/// `…/resource/es/es-ES.dict`+`es-ES.info`, CFSA2/UTF-8/SUFFIX). EAGLES/Freeling tagset: `Z` = cifra
/// (digit), `NP00000` = underspecified proper noun (grammar anchors on `NP.*`); punctuation is the
/// disambiguation-added `_PUNCT` class (referenced `_PUNCT.*` 44× in grammar.xml) — assigned by token
/// shape. Inverted `¿¡` are SRX/disambiguation-level (`_QM_OPEN`), not structural, so not in
/// `punctuation_chars`. Accents `áéíóúüñ` are full dict letters → `Normalization::None`. L3 deferred.
pub static ES: LangConfig = LangConfig {
    code: "es",
    lt_module: "es",
    name: "spanish",
    pos_dict: PosDict::Maven {
        group_id: "org.softcatala",
        artifact_id: "spanish-pos-dict",
        version: "2.5",
        jar_dict_path: "org/languagetool/resource/es/es-ES.dict",
        jar_info_path: "org/languagetool/resource/es/es-ES.info",
    },
    tagset: TagSet {
        digit_tag: "Z",
        punctuation_tag: "_PUNCT",
        punctuation_classes: &[],
        punctuation_chars: PCT_CHARS,
        oov_tag: "UNKNOWN",
        sent_start: "SENT_START",
        sent_end: "SENT_END",
    },
    sources: Sources {
        uses_agid: false,
        closed_class: None,
        confusion: true,
        neural_l4: false,
    },
    spell: SpellConfig {
        alphabet: "abcdefghijklmnopqrstuvwxyzáéíóúüñ",
        message: "Se ha encontrado un posible error ortográfico.",
    },
    normalization: Normalization::None,
    elision: &[],
    compounds: None,
    compound_rule: Some(SPANISH_COMPOUND_RULE),
    sentence_start_lowercase: false,
    word_tokenizer: WordTokenizer::Spanish,
    word_tagger: WordTagger::Spanish,
    // `SpanishSynthesizer` (LT v6.8, `languagetool-language-modules/es/.../synthesis/es/
    // SpanishSynthesizer.java`): `BaseSynthesizer` over `es-ES_synth.dict` and `es-ES_tags.txt`
    // from the POS-dict jar. No case guard and no forbidden forms: it does not override `lookup`.
    synth: Some(SynthConfig {
        jar_dict_path: "org/languagetool/resource/es/es-ES_synth.dict",
        jar_info_path: "org/languagetool/resource/es/es-ES_synth.info",
        jar_tags_path: "org/languagetool/resource/es/es-ES_tags.txt",
        policy: SynthPolicy {
            keep_case_class: false,
            case_exempt_lemmas: &[],
            forbidden_forms: &[],
            drop_apostrophe_initial: false,
            compound_forms: false,
        },
    }),
};

/// Italian — Romance, but the **first FSA5** language: `italian.dict` ships in the LT repo in the older
/// uncompressed morfologik FSA5 format (version `0x05`, read by the FSA5 sibling reader) rather than
/// CFSA2, and is **ISO-8859-15** encoded (handled by the `encoding_rs` seam, like Russian's KOI8-R).
/// Tagset via `lang-inspect --code it`: `PON` = punctuation, `NPR` = proper noun, `DET-NUM-CARD` =
/// cardinal. Accents `àèéìíîïòóùú` are precomposed dict letters → `Normalization::None`. L3 deferred.
pub static IT: LangConfig = LangConfig {
    code: "it",
    lt_module: "it",
    name: "italian",
    pos_dict: PosDict::Repo {
        dict_file: "italian.dict",
        info_file: "italian.info",
    },
    tagset: TagSet {
        digit_tag: "DET-NUM-CARD",
        punctuation_tag: "PON",
        punctuation_classes: &[],
        punctuation_chars: PCT_CHARS,
        oov_tag: "UNKNOWN",
        sent_start: "SENT_START",
        sent_end: "SENT_END",
    },
    sources: Sources {
        uses_agid: false,
        closed_class: None,
        confusion: false,
        neural_l4: false,
    },
    spell: SpellConfig {
        alphabet: "abcdefghijklmnopqrstuvwxyzàèéìîïòóùú",
        message: "Trovato un probabile errore di battitura.",
    },
    normalization: Normalization::None,
    // Italian elision clitics: articles, articulated prepositions, and a few pronouns/adjectives that
    // elide before a vowel — `l'arte`, `dell'uomo`, `quest'anno`. Only internal apostrophes split, so
    // truncations (`po'`, `va'`, `fa'`) and accent-substitutes (`città'`) are left whole.
    elision: &[
        "l'", "un'", "dell'", "all'", "nell'", "sull'", "dall'", "coll'", "quest'", "quell'", "c'",
        "d'", "n'", "v'", "m'", "t'", "s'", "anch'", "gliel'", "sant'", "bell'", "grand'",
    ],
    compounds: None,
    compound_rule: None,
    sentence_start_lowercase: false,
    word_tokenizer: WordTokenizer::Generic,
    word_tagger: WordTagger::Lookup,
    synth: None,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_lookup_and_paths() {
        assert!(config("xx").is_none());
        let fr = config("fr").unwrap();
        assert!(
            fr.pos_dict
                .jar_url()
                .as_deref()
                .is_some_and(|u| u.ends_with("french-pos-dict-0.7.jar"))
        );
        assert_eq!(fr.tagset.digit_tag, "Y");
        let en = config("en").unwrap();
        assert_eq!(en.tagger_path(), "resources/en/tagger.rkyv");
        assert_eq!(en.grammar_blob_path(), "resources/en/grammar.rkyv");
        assert_eq!(en.segment_srx_path(), "resources/segment.srx");
        assert_eq!(
            en.pos_dict.jar_url().as_deref(),
            Some(
                "https://repo1.maven.org/maven2/org/languagetool/english-pos-dict/0.6/english-pos-dict-0.6.jar"
            )
        );
        let de = config("de").unwrap();
        assert_eq!(
            de.pos_dict.jar_url().as_deref(),
            Some(
                "https://repo1.maven.org/maven2/de/danielnaber/german-pos-dict/1.2.4/german-pos-dict-1.2.4.jar"
            )
        );
        assert!(de.compounds.is_some() && en.compounds.is_none());

        // Russian: repo-shipped dict (no Maven URL); the .dict/.info resolve into the LT checkout.
        let ru = config("ru").unwrap();
        assert!(ru.pos_dict.jar_url().is_none());
        assert!(ru.pos_dict_local().ends_with("/resource/ru/russian.dict"));
        assert!(ru.pos_info_local().ends_with("/resource/ru/russian.info"));
        assert_eq!(ru.spell.alphabet.chars().count(), 33);

        assert!(de.spell.alphabet.contains('ä'));
        assert!(de.spell.alphabet.contains('ö'));
        assert!(de.spell.alphabet.contains('ü'));
        assert!(de.spell.alphabet.contains('ß'));
        assert_eq!(de.spell_priority(), -3);
        assert_eq!(en.spell_priority(), -10);
        let es = config("es").unwrap();
        assert_eq!(es.spell_priority(), -100);
        assert_eq!(es.compound_rule.map(|c| c.id), Some("ES_COMPOUNDS"));
        assert_eq!(ru.spell_priority(), 0);
    }
}
