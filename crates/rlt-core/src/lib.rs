//! Runtime checker core.
//!
//! This crate owns the **abstractions** every surface (CLI, WASM) and every cascade layer agree
//! on, but it does *not* depend on any concrete engine — the engine is injected. That dependency
//! inversion is the seam described in the plan: [`Engine`] is implemented by `rlt-engine` (a
//! vendored nlprule) today and can be swapped for a custom implementation later without touching
//! callers.
//!
//! ## Layout
//! - [`Engine`] — linguistic analysis seam (tokenize/tag/chunk → [`Analysis`]).
//! - [`Diagnostic`] & friends — the uniform output every layer emits.
//! - [`Checker`] — wires an [`Engine`] + L1 spelling + L2 rule matching and runs the cascade.
//!
//! M0 establishes these shapes; L1/L2 bodies arrive in M3/M4.

#![forbid(unsafe_code)]

mod clock;
mod date_filter;
mod disambig;
mod disambig_filter;
mod find_suggestions;
mod insert_comma;
mod java_regex;
mod java_rules;
mod lexicon;
mod lookaround;
mod matcher;
pub mod overlap;
mod regex_cache;
mod rule_filters;
pub mod sci_glossary;
pub use sci_glossary::scientific_glossary;
mod spell;
pub mod spell_lm;
mod spelling_filters;
pub use spell_lm::SpellLm;
pub mod string_tools;
mod suggestion_filter;
mod synth;
#[doc(hidden)]
pub use spell::fuzz_edits1;

#[cfg(not(target_arch = "wasm32"))]
pub use clock::SystemClock;
pub use clock::{Clock, Date, FixedClock, Weekday};
pub use disambig::ConfusionChecker;
pub use java_rules::{JavaRules, JavaRulesData, PriorityFn};
pub use lexicon::Lexicon;
pub use matcher::compound_rule::{AntiToken, CompoundRule, CompoundRuleSpec};
pub use matcher::{Disambiguator, IrMatcher};
pub use synth::Synthesizer;

/// Run `f` inside a shared compiled-regex cache so `Disambiguator`, `IrMatcher`, and
/// `DictSynthesizer` share identical `Arc<Regex>` programs during loading.
pub fn with_shared_regex_cache<T>(f: impl FnOnce() -> T) -> T {
    regex_cache::scoped(f)
}

use serde::{Deserialize, Serialize};

/// Upper-case the first character of `s`, leaving the rest unchanged (`receive` → `Receive`).
pub fn capitalize_first(s: &str) -> String {
    let mut chars = s.chars();
    chars.next().map_or_else(String::new, |c| {
        c.to_uppercase().collect::<String>() + chars.as_str()
    })
}

/// `s` lower-cased character by character, the key for case-insensitive comparison of text in any
/// script (ASCII-only folding leaves "Ü", "Ç" or Cyrillic capitals alone).
pub fn fold_case(s: &str) -> impl Iterator<Item = char> + '_ {
    s.chars().flat_map(char::to_lowercase)
}

/// `s` with its first character lower-cased.
#[must_use]
pub fn lowercase_first(s: &str) -> String {
    let mut chars = s.chars();
    chars.next().map_or_else(String::new, |c| {
        c.to_lowercase().collect::<String>() + chars.as_str()
    })
}

/// Append `value` to `out` iff it is non-empty and not already present (order-preserving unique) —
/// taggers yield the same POS/lemma across a word's analyses, and downstream wants each once.
pub fn push_unique(out: &mut Vec<String>, value: &str) {
    if !value.is_empty() && !out.iter().any(|v| v == value) {
        out.push(value.to_owned());
    }
}

/// Re-case `candidate` to match `source`'s leading capitalization (so `Recieve` → `Receive`, not
/// `receive`); leaves it untouched when `source` starts lower-case.
pub(crate) fn recase(source: &str, candidate: &str) -> String {
    if source.chars().next().is_some_and(char::is_uppercase) {
        capitalize_first(candidate)
    } else {
        candidate.to_owned()
    }
}

/// Largest char-boundary offset `<= i` in `text` (`i` clamped to `text.len()` first).
///
/// `str::floor_char_boundary` is still unstable, so this is the stable stand-in.
#[must_use]
pub fn floor_char_boundary(text: &str, i: usize) -> usize {
    let mut i = i.min(text.len());
    while i > 0 && !text.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Smallest char-boundary offset `>= i` in `text` (`i` clamped to `text.len()` first).
///
/// `str::ceil_char_boundary` is still unstable, so this is the stable stand-in.
#[must_use]
pub fn ceil_char_boundary(text: &str, i: usize) -> usize {
    let mut i = i.min(text.len());
    while i < text.len() && !text.is_char_boundary(i) {
        i += 1;
    }
    i
}

/// Whether `[start, end)` addresses `text` exactly: both ends in bounds, on char boundaries, and
/// ordered. Use this where a bad span must be **rejected** rather than repaired — the example
/// oracle, which would silently corrupt its own corpus if it spliced at a mid-character offset.
#[must_use]
pub fn is_valid_span(text: &str, start: usize, end: usize) -> bool {
    start <= end && end <= text.len() && text.is_char_boundary(start) && text.is_char_boundary(end)
}

/// `&text[start..end]`, with both ends snapped **inward** to char boundaries and clamped to
/// `text.len()` — never panics, whatever offsets it is handed.
///
/// Byte offsets that reach this crate are ENGINE-REPORTED (an [`Engine`] tokenizer, an L4 tagger's
/// word spans, a `Diagnostic` deserialized from wasm) and so are not trusted to land on a UTF-8 char
/// boundary. Raw indexing panics on the first multi-byte document; since every non-English language
/// this tool ships is full of those, that is a crash on ordinary input rather than an edge case.
/// Use this where a bad span should be **tolerated**; use [`is_valid_span`] where it must be caught.
#[must_use]
pub fn safe_slice(text: &str, start: usize, end: usize) -> &str {
    let end = floor_char_boundary(text, end);
    let start = floor_char_boundary(text, start.min(end));
    &text[start..end]
}

/// A half-open byte range `[start, end)` into the checked text.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "arbitrary", derive(arbitrary::Arbitrary))]
pub struct Span {
    /// Byte offset of the first byte in the span.
    pub start: usize,
    /// Byte offset one past the last byte in the span.
    pub end: usize,
}

/// A proposed replacement for the text under a diagnostic's span.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Suggestion {
    /// The text to substitute for the span.
    pub replacement: String,
}

/// Which cascade layer produced a diagnostic. Lets the UI and tests attribute findings, and lets
/// later layers compose with (rather than override) earlier ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Source {
    /// L1 — FSA dictionary spell check.
    Spelling,
    /// L2 — LanguageTool rule grammar.
    Grammar,
    /// L3 — statistical confusion-pair disambiguation (real-word errors, e.g. their/there).
    Statistical,
    /// L4 — neural edit-tagger (GECToR-style; the long-tail grammatical errors L1–L3 miss).
    Neural,
}

/// One finding: a span, the rule/source that flagged it, a human message, and ordered fixes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diagnostic {
    /// The text region the finding applies to.
    pub span: Span,
    /// Machine-readable code: an LT rule id for [`Source::Grammar`], or `"SPELL"` for spelling.
    pub code: String,
    /// Human-readable explanation of the issue.
    pub message: String,
    /// Ordered candidate fixes (best first); may be empty.
    pub suggestions: Vec<Suggestion>,
    /// Which cascade layer produced this finding.
    pub source: Source,
    /// LanguageTool's priority for the rule behind it (`rlt_lang::rule_priority`): of two
    /// overlapping diagnostics the one with the higher priority is kept (see [`overlap`]). Internal
    /// to the checker: not serialized.
    #[serde(skip)]
    pub priority: i32,
}

/// A single analysed token: surface text, its span, POS tags and lemmas.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[cfg_attr(feature = "arbitrary", derive(arbitrary::Arbitrary))]
pub struct Token {
    /// The token's surface form as it appears in the source text.
    pub text: String,
    /// Where the token sits in the source text.
    pub span: Span,
    /// Part-of-speech tags from the engine's tagger (LT tagset).
    pub tags: Vec<String>,
    /// Lemmas (base forms) the tagger assigned — used by L2 `inflected` token matching.
    pub lemmas: Vec<String>,
    /// Chunk tags (`B-NP-singular`, `I-VP`, …), or `None` when no chunker ran, in which case a
    /// pattern's `chunk`/`chunk_re` constraint is not checked.
    pub chunks: Option<Vec<String>>,
    /// Set by a disambiguation rule with `action="immunize"` (LT's
    /// `AnalyzedTokenReadings.immunize`): no grammar-rule pattern token matches it, and the spelling
    /// check and the compound rule pass over it.
    pub immunized: bool,
    /// Whether a disambiguation `ignore_spelling` rule or multiword entry shielded this token from
    /// L1 spell checking.
    pub ignore_spelling: bool,
}

/// The result of running an [`Engine`] over a piece of text: the token graph downstream layers walk.
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "arbitrary", derive(arbitrary::Arbitrary))]
pub struct Analysis {
    /// Tokens in source order.
    pub tokens: Vec<Token>,
}

/// Linguistic analysis seam: tokenization, POS tagging, chunking and disambiguation.
///
/// The vendored nlprule lives behind this trait (`rlt-engine`); a future custom engine implements
/// the same trait and drops in unchanged. Nothing in `rlt-core` names a concrete engine type.
pub trait Engine {
    /// Tokenize, tag, chunk and disambiguate `text` into the token graph the cascade walks.
    fn analyze(&self, text: &str) -> Analysis;

    /// Whether `word` is in the engine's lexicon (any inflected form / casing). This is the L1
    /// spelling membership oracle and the validity filter for correction candidates when no separate
    /// spelling artifact is loaded.
    fn is_known(&self, word: &str) -> bool;

    /// Whether `word` passes L1 spell checking. Defaults to [`Self::is_known`]; engines with a
    /// dedicated spelling artifact (`spell.rkyv`) answer from it instead.
    fn is_spelled_correctly(&self, word: &str) -> bool {
        self.is_known(word)
    }

    /// Whether `candidate` is an acceptable L1 spelling suggestion. Defaults to
    /// [`Self::is_spelled_correctly`].
    fn is_valid_suggestion(&self, candidate: &str) -> bool {
        self.is_spelled_correctly(candidate)
    }

    /// Relative word frequency (higher is more common) used to rank L1 spelling suggestions.
    /// Defaults to `0` when the engine has no frequency dictionary.
    fn suggestion_frequency(&self, _candidate: &str) -> i32 {
        0
    }

    /// Whether L1 spell checking should also inspect 2-letter tokens (safe when backed by a
    /// dedicated `spell.rkyv` dictionary that accepts valid short words and abbreviations).
    fn checks_two_letter_words(&self) -> bool {
        false
    }

    /// Fallback suggestions from a dedicated spelling dictionary when the primary edit search
    /// yields zero candidates. Defaults to empty.
    fn fallback_suggestions(&self, _word: &str) -> Vec<String> {
        Vec::new()
    }

    /// Distinct dictionary entries matching `word` ignoring single-character case (e.g.
    /// `Youtube` -> `YouTube`, `ipod` -> `iPod`). Defaults to empty.
    fn exact_case_variants(&self, _word: &str) -> Vec<String> {
        Vec::new()
    }

    /// Exact membership check against plain-text spelling/ignore lists for multi-word phrases
    /// (e.g. `spelling_global.txt` proper names like `"Google Maps"` or `"Britney Spears"`),
    /// bypassing single-token heuristics (`ignore_numbers`, `ignore_camel_case`,
    /// `ignore_all_uppercase`). Defaults to `false`.
    fn is_known_multiword(&self, _phrase: &str) -> bool {
        false
    }
}

/// L2 — rule-based grammar/style checking seam.
///
/// The baseline (`rlt-engine`) wraps nlprule's rule engine; the on-thesis swap walks `rlt-ir`
/// rules (compiled from current LT) over the token graph. Either way it emits [`Source::Grammar`]
/// diagnostics, so the cascade and the example oracle are agnostic to which backs it.
pub trait GrammarChecker {
    /// Produce grammar/style diagnostics for `text`, given its already-computed [`Analysis`] (the
    /// IR matcher walks the token graph; the nlprule baseline uses `text` directly).
    fn grammar_diagnostics(&self, text: &str, analysis: &Analysis) -> Vec<Diagnostic>;
}

/// Wires the L1 spelling and L2 grammar layers and runs the cascade over text.
///
/// Generic over a backend providing both seams so the concrete type is a compile-time choice at
/// the binary, with no dynamic dispatch on the hot path.
pub struct Checker<B: Engine + GrammarChecker> {
    backend: B,
    /// The script's lower-case alphabet, driving L1 spell-check membership + edit generation.
    /// Defaults to [`spell::ASCII_ALPHABET`] (en/de); the CLI/wasm pass the language's alphabet.
    alphabet: &'static str,
    /// The L1 spelling-diagnostic message, in the checked language (LanguageTool's localized
    /// `spelling` string). Defaults to English; the CLI/wasm pass the language's variant.
    spell_message: &'static str,
    /// Priority of L1 spelling diagnostics during overlap resolution (`0` by default; callers
    /// pass [`rlt_lang::LangConfig::spell_priority`]).
    spell_priority: i32,
    /// Optional contextual bigram reranker for L1 spelling candidates `(lm, alpha)`.
    spell_lm: Option<(SpellLm, f32)>,
    /// Optional custom/domain dictionary (e.g. scientific terms, units, author names) suppressed
    /// from L1 spelling alerts (exact match, or lowercase match for sentence-initial/capitalized forms).
    ignored_words: std::collections::HashSet<String>,
}

/// English default for the L1 spelling message when no language-specific one is supplied (the nlprule
/// baseline path); the native path passes the localized [`rlt_lang::SpellConfig::message`].
const DEFAULT_SPELL_MESSAGE: &str = "Possible spelling mistake found.";

impl<B: Engine + GrammarChecker> Checker<B> {
    /// Construct a checker over the given analysis + grammar backend, spell-checking against the
    /// ASCII alphabet (the historical English/German default).
    pub fn new(backend: B) -> Self {
        Self {
            backend,
            alphabet: spell::ASCII_ALPHABET,
            spell_message: DEFAULT_SPELL_MESSAGE,
            spell_priority: 0,
            spell_lm: None,
            ignored_words: std::collections::HashSet::new(),
        }
    }

    /// Construct a checker whose L1 spell-checker uses the active language's `alphabet` (e.g. Cyrillic
    /// for Russian) and localized `spell_message` — both from `rlt_lang::SpellConfig`.
    pub fn with_spell(backend: B, alphabet: &'static str, spell_message: &'static str) -> Self {
        Self {
            backend,
            alphabet,
            spell_message,
            spell_priority: 0,
            spell_lm: None,
            ignored_words: std::collections::HashSet::new(),
        }
    }

    /// Set the priority attached to L1 spelling diagnostics (e.g., `cfg.spell_priority()`).
    #[must_use]
    pub fn with_spell_priority(mut self, priority: i32) -> Self {
        self.spell_priority = priority;
        self
    }

    /// Attach a compact bigram language model to rerank L1 spelling candidates in context.
    #[must_use]
    pub fn with_spell_lm(mut self, lm: SpellLm, alpha: f32) -> Self {
        self.spell_lm = (!lm.is_empty()).then_some((lm, alpha));
        self
    }

    /// Attach custom/domain words (e.g. scientific terms, units, acronyms, BibTeX author names)
    /// that L1 spelling will ignore. Matches exact tokens, and also accepts capitalized forms when
    /// the lowercase entry is present (so `qubit` ignores both `qubit` and sentence-initial `Qubit`).
    #[must_use]
    pub fn with_ignored_words<I, S>(mut self, words: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        for w in words {
            let trimmed = w.as_ref().trim();
            if !trimmed.is_empty() {
                self.ignored_words.insert(trimmed.to_owned());
            }
        }
        self
    }

    fn is_ignored_word(&self, word: &str) -> bool {
        if self.ignored_words.contains(word) {
            return true;
        }
        // Only fall back to lowercase for non-all-caps forms (e.g. sentence-initial `Qubit` matching
        // `qubit`) so lowercase entries do not accidentally silence unrelated uppercase acronyms.
        if word.chars().next().is_some_and(char::is_uppercase)
            && !string_tools::is_all_uppercase(word)
        {
            let lower: String = word.chars().flat_map(char::to_lowercase).collect();
            return self.ignored_words.contains(&lower);
        }
        false
    }

    /// Run the full cascade (L1 spelling + L2 grammar) over `text` and return its diagnostics,
    /// ordered by start position, with the overlapping ones LanguageTool would drop removed
    /// ([`overlap::clean_overlapping`]). L1 spelling diagnostics take part with `self.spell_priority`
    /// (`0` by default, or LT's per-language speller priority via [`Self::with_spell_priority`]).
    #[must_use]
    pub fn check(&self, text: &str) -> Vec<Diagnostic> {
        let analysis = self.backend.analyze(text);
        let mut diagnostics = spell::spelling_diagnostics(
            &self.backend,
            &analysis,
            self.alphabet,
            self.spell_message,
            self.spell_priority,
        );
        if !self.ignored_words.is_empty() {
            diagnostics.retain(|d| {
                d.source != Source::Spelling
                    || !text
                        .get(d.span.start..d.span.end)
                        .is_some_and(|w| self.is_ignored_word(w))
            });
        }
        if let Some((lm, alpha)) = &self.spell_lm {
            lm.rerank_diagnostics(text, &mut diagnostics, *alpha);
        }
        diagnostics.extend(self.backend.grammar_diagnostics(text, &analysis));
        strip_noop_suggestions(text, &mut diagnostics);
        suppress_statistical_next_to_errors(text, &mut diagnostics);
        suppress_de_case_on_spelling(&mut diagnostics);
        diagnostics.sort_by_key(|d| d.span.start);
        overlap::clean_overlapping(text, diagnostics)
    }
}

/// Drop "fixes" that would replace a span with the text it already contains. Such **no-op suggestions**
/// are the formal signature of a *cyclic correction*: the user applies the fix, the text is unchanged,
/// the same diagnostic re-fires, and the editor offers the identical no-op again. They arise from
/// false-positive matches (e.g. a spacing rule firing on already-correct text and reconstructing it) or
/// a suggestion template that rebuilds its own input.
///
/// Enforcing "every surfaced suggestion strictly changes its span" makes the cyclic state
/// *unrepresentable* at this single chokepoint (every concrete checker funnels through here): applying
/// any offered fix is guaranteed to change the text, so it always makes progress. A diagnostic whose
/// suggestions were *all* no-ops has no real change to offer and is itself spurious, so it is removed;
/// a diagnostic that never carried a suggestion is informational (nothing to apply, cannot cycle) and
/// is kept.
fn strip_noop_suggestions(text: &str, diagnostics: &mut Vec<Diagnostic>) {
    diagnostics.retain_mut(|d| {
        if d.suggestions.is_empty() {
            return true;
        }
        let spanned = text.get(d.span.start..d.span.end).unwrap_or_default();
        d.suggestions.retain(|s| s.replacement != spanned);
        !d.suggestions.is_empty()
    });
}

/// Drop L3 bigram-based [`Source::Statistical`] alerts immediately adjacent (only whitespace
/// between spans) to a non-picky L1/L2 diagnostic: when a neighbour is itself flagged as an error
/// (e.g. German `Mit dieses Probleme`, `mit meine Familie`, `wir habe`, or English
/// `the do's and don'ts`), L3 is conditioning on corrupted context and produces false positives.
fn suppress_statistical_next_to_errors(text: &str, diagnostics: &mut Vec<Diagnostic>) {
    if !diagnostics.iter().any(|d| d.source == Source::Statistical) {
        return;
    }
    let det_spans: Vec<Span> = diagnostics
        .iter()
        .filter(|d| d.source != Source::Statistical && d.priority >= i32::MIN / 2)
        .map(|d| d.span)
        .collect();
    if det_spans.is_empty() {
        return;
    }
    let ws_between = |a: usize, b: usize| {
        a <= b
            && text
                .get(a..b)
                .is_some_and(|s| s.chars().all(char::is_whitespace))
    };
    diagnostics.retain(|d| {
        if d.source != Source::Statistical {
            return true;
        }
        !det_spans
            .iter()
            .any(|o| ws_between(o.end, d.span.start) || ws_between(d.span.end, o.start))
    });
}

/// Drop `DE_CASE` diagnostics sharing an exact span with an L1 [`Source::Spelling`] finding:
/// lowercasing a word the speller flags as misspelled (e.g. `Gestallt -> gestallt`,
/// `Nebenkostet -> nebenkostet`, `Kriminal -> kriminal`) never fixes the typo and would otherwise
/// mask `SPELL` because `DE_CASE` has higher priority (`0 > -3`).
fn suppress_de_case_on_spelling(diagnostics: &mut Vec<Diagnostic>) {
    if !diagnostics.iter().any(|d| d.code == "DE_CASE") {
        return;
    }
    let spell_spans: Vec<Span> = diagnostics
        .iter()
        .filter(|d| d.source == Source::Spelling)
        .map(|d| d.span)
        .collect();
    if spell_spans.is_empty() {
        return;
    }
    diagnostics.retain(|d| d.code != "DE_CASE" || !spell_spans.contains(&d.span));
}

/// Composes a separate [`Engine`] and [`GrammarChecker`] into one backend — e.g. nlprule for
/// analysis (L0/L1) plus the IR matcher for L2 — so [`Checker`] can drive both.
pub struct Composite<E: Engine, G: GrammarChecker> {
    engine: E,
    grammar: G,
}

impl<E: Engine, G: GrammarChecker> Composite<E, G> {
    /// Combine an analysis engine with a grammar checker.
    pub fn new(engine: E, grammar: G) -> Self {
        Self { engine, grammar }
    }
}

impl<E: Engine, G: GrammarChecker> Engine for Composite<E, G> {
    fn analyze(&self, text: &str) -> Analysis {
        self.engine.analyze(text)
    }
    fn is_known(&self, word: &str) -> bool {
        self.engine.is_known(word)
    }
    fn is_spelled_correctly(&self, word: &str) -> bool {
        self.engine.is_spelled_correctly(word)
    }
    fn is_valid_suggestion(&self, candidate: &str) -> bool {
        self.engine.is_valid_suggestion(candidate)
    }
    fn suggestion_frequency(&self, candidate: &str) -> i32 {
        self.engine.suggestion_frequency(candidate)
    }
    fn checks_two_letter_words(&self) -> bool {
        self.engine.checks_two_letter_words()
    }
    fn fallback_suggestions(&self, word: &str) -> Vec<String> {
        self.engine.fallback_suggestions(word)
    }
    fn exact_case_variants(&self, word: &str) -> Vec<String> {
        self.engine.exact_case_variants(word)
    }
    fn is_known_multiword(&self, phrase: &str) -> bool {
        self.engine.is_known_multiword(phrase)
    }
}

impl<E: Engine, G: GrammarChecker> GrammarChecker for Composite<E, G> {
    fn grammar_diagnostics(&self, text: &str, analysis: &Analysis) -> Vec<Diagnostic> {
        self.grammar.grammar_diagnostics(text, analysis)
    }
}

/// A [`GrammarChecker`] that contributes nothing — the L2 seam left deliberately empty. Composing it
/// with an [`Engine`] (via [`Composite`]) yields an L1-spelling-only backend, which the web demo's
/// progressive load uses to light up spelling the instant the tagger arrives, before the grammar IR
/// has finished downloading. Replacing it with a real [`IrMatcher`] later is a drop-in upgrade.
pub struct NoGrammar;

impl GrammarChecker for NoGrammar {
    fn grammar_diagnostics(&self, _text: &str, _analysis: &Analysis) -> Vec<Diagnostic> {
        Vec::new()
    }
}

/// Stacks an additional [`GrammarChecker`] `G` onto an [`Engine`] + [`GrammarChecker`] backend `B`,
/// **concatenating** both layers' diagnostics — additive composition where `G` never overrides `B`.
/// This is the seam every new cascade layer slots onto: analysis (`Engine`) is delegated to `B`,
/// and `grammar_diagnostics` runs `B` first, then appends `G`'s findings. L3 confusion ([`WithConfusion`])
/// and the L4 neural tagger are both just specialisations of this.
pub struct WithGrammar<B: Engine + GrammarChecker, G: GrammarChecker> {
    inner: B,
    extra: G,
}

impl<B: Engine + GrammarChecker, G: GrammarChecker> WithGrammar<B, G> {
    /// Wrap `inner`, appending `extra`'s diagnostics to the cascade.
    pub fn new(inner: B, extra: G) -> Self {
        Self { inner, extra }
    }
}

impl<B: Engine + GrammarChecker, G: GrammarChecker> Engine for WithGrammar<B, G> {
    fn analyze(&self, text: &str) -> Analysis {
        self.inner.analyze(text)
    }
    fn is_known(&self, word: &str) -> bool {
        self.inner.is_known(word)
    }
    fn is_spelled_correctly(&self, word: &str) -> bool {
        self.inner.is_spelled_correctly(word)
    }
    fn is_valid_suggestion(&self, candidate: &str) -> bool {
        self.inner.is_valid_suggestion(candidate)
    }
    fn suggestion_frequency(&self, candidate: &str) -> i32 {
        self.inner.suggestion_frequency(candidate)
    }
    fn checks_two_letter_words(&self) -> bool {
        self.inner.checks_two_letter_words()
    }
    fn fallback_suggestions(&self, word: &str) -> Vec<String> {
        self.inner.fallback_suggestions(word)
    }
    fn exact_case_variants(&self, word: &str) -> Vec<String> {
        self.inner.exact_case_variants(word)
    }
    fn is_known_multiword(&self, phrase: &str) -> bool {
        self.inner.is_known_multiword(phrase)
    }
}

impl<B: Engine + GrammarChecker, G: GrammarChecker> GrammarChecker for WithGrammar<B, G> {
    fn grammar_diagnostics(&self, text: &str, analysis: &Analysis) -> Vec<Diagnostic> {
        let mut diagnostics = self.inner.grammar_diagnostics(text, analysis);
        diagnostics.extend(self.extra.grammar_diagnostics(text, analysis));
        diagnostics
    }
}

/// L3 real-word-error detection stacked onto any backend — the [`WithGrammar`] specialisation for
/// [`ConfusionChecker`]. With an empty model it is a no-op. Construct via `WithConfusion::new`.
pub type WithConfusion<B> = WithGrammar<B, ConfusionChecker>;

#[cfg(test)]
mod noop_guard_tests {
    use super::*;

    fn diag(start: usize, end: usize, reps: &[&str]) -> Diagnostic {
        Diagnostic {
            span: Span { start, end },
            code: "TEST".to_owned(),
            message: String::new(),
            suggestions: reps
                .iter()
                .map(|r| Suggestion {
                    replacement: (*r).to_owned(),
                })
                .collect(),
            source: Source::Grammar,
            priority: 0,
        }
    }

    #[test]
    fn drops_diagnostic_whose_only_suggestion_is_identity() {
        // ESPACIO firing on correctly-spaced text: span ". No" suggested as ". No".
        let text = "pan. No se";
        let mut d = vec![diag(3, 7, &[". No"])];
        strip_noop_suggestions(text, &mut d);
        assert!(
            d.is_empty(),
            "a sole no-op suggestion → drop the spurious diagnostic"
        );
    }

    #[test]
    fn keeps_real_fix_that_changes_the_span() {
        // ESPACIO firing on genuinely-missing space: span ".No" suggested as ". No".
        let text = "pan.No se";
        let mut d = vec![diag(3, 6, &[". No"])];
        strip_noop_suggestions(text, &mut d);
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].suggestions.len(), 1);
    }

    #[test]
    fn strips_only_the_noop_when_mixed() {
        let text = "teh cat";
        let mut d = vec![diag(0, 3, &["teh", "the"])]; // identity + real
        strip_noop_suggestions(text, &mut d);
        assert_eq!(d.len(), 1);
        assert_eq!(
            d[0].suggestions,
            vec![Suggestion {
                replacement: "the".to_owned()
            }]
        );
    }

    #[test]
    fn keeps_informational_diagnostic_with_no_suggestions() {
        // A spell flag with no candidate (e.g. an OOV with no edit-1 hit) cannot cycle → keep it.
        let text = "xyzzy";
        let mut d = vec![diag(0, 5, &[])];
        strip_noop_suggestions(text, &mut d);
        assert_eq!(d.len(), 1);
    }

    #[test]
    fn suppresses_l3_adjacent_to_l1_or_l2_error() {
        let text = "mit meine Familie, und form it";
        let mut l3_adj = diag(0, 3, &["mir"]);
        l3_adj.source = Source::Statistical;
        l3_adj.priority = -100;
        let l2_right = diag(4, 9, &["meiner"]);
        let mut l3_far = diag(23, 27, &["from"]);
        l3_far.source = Source::Statistical;
        l3_far.priority = -100;
        let mut picky_adj = diag(28, 30, &["it"]);
        picky_adj.priority = i32::MIN + 10;

        let mut d = vec![l3_adj, l2_right, l3_far, picky_adj];
        suppress_statistical_next_to_errors(text, &mut d);
        let kept: Vec<(usize, usize)> = d.iter().map(|x| (x.span.start, x.span.end)).collect();
        // Adjacent L3 ("mit") dropped; distant L3 ("form") kept even next to a picky rule.
        assert_eq!(kept, vec![(4, 9), (23, 27), (28, 30)]);
    }

    #[test]
    fn suppresses_de_case_on_exact_spelling_span() {
        let mut spell = diag(0, 8, &["Gestalt"]);
        spell.source = Source::Spelling;
        spell.code = "SPELL".into();
        let mut de_case_same = diag(0, 8, &["gestallt"]);
        de_case_same.code = "DE_CASE".into();
        let mut de_case_other = diag(10, 15, &["schön"]);
        de_case_other.code = "DE_CASE".into();

        let mut d = vec![spell, de_case_same, de_case_other];
        suppress_de_case_on_spelling(&mut d);
        let kept: Vec<(&str, usize, usize)> = d
            .iter()
            .map(|x| (x.code.as_str(), x.span.start, x.span.end))
            .collect();
        assert_eq!(kept, vec![("SPELL", 0, 8), ("DE_CASE", 10, 15)]);
    }
}

#[cfg(test)]
mod boundary_tests {
    use super::*;

    // "naïve" — the 'ï' occupies bytes 2..4, so 3 is a mid-character offset.
    const S: &str = "naïve";

    #[test]
    fn floor_and_ceil_snap_off_a_mid_char_offset() {
        assert!(!S.is_char_boundary(3));
        assert_eq!(floor_char_boundary(S, 3), 2);
        assert_eq!(ceil_char_boundary(S, 3), 4);
    }

    #[test]
    fn boundaries_clamp_past_the_end() {
        assert_eq!(floor_char_boundary(S, 999), S.len());
        assert_eq!(ceil_char_boundary(S, 999), S.len());
    }

    #[test]
    fn safe_slice_does_not_panic_on_a_mid_char_span() {
        assert_eq!(safe_slice(S, 0, 3), "na");
        assert_eq!(safe_slice(S, 3, 999), "ïve");
        assert_eq!(safe_slice(S, 0, S.len()), S);
    }

    #[test]
    fn safe_slice_tolerates_inverted_and_out_of_range_spans() {
        assert_eq!(safe_slice(S, 4, 2), "");
        assert_eq!(safe_slice(S, 900, 999), "");
    }

    #[test]
    fn is_valid_span_rejects_what_safe_slice_repairs() {
        assert!(is_valid_span(S, 0, 2));
        assert!(!is_valid_span(S, 0, 3), "3 is mid-character");
        assert!(!is_valid_span(S, 0, 999), "past the end");
        assert!(!is_valid_span(S, 4, 2), "inverted");
    }
}

#[cfg(test)]
mod ignored_words_tests {
    use super::*;

    struct DummyBackend;

    impl Engine for DummyBackend {
        fn analyze(&self, text: &str) -> Analysis {
            let mut tokens = Vec::new();
            let mut at = 0usize;
            for part in text.split(' ') {
                tokens.push(Token {
                    text: part.to_owned(),
                    span: Span {
                        start: at,
                        end: at + part.len(),
                    },
                    ..Token::default()
                });
                at += part.len() + 1;
            }
            Analysis { tokens }
        }

        fn is_known(&self, word: &str) -> bool {
            word == "and"
        }
    }

    impl GrammarChecker for DummyBackend {
        fn grammar_diagnostics(&self, _text: &str, _analysis: &Analysis) -> Vec<Diagnostic> {
            vec![]
        }
    }

    #[test]
    fn ignored_words_suppress_exact_and_capitalized_but_not_all_caps() {
        let checker = Checker::new(DummyBackend).with_ignored_words(["qubit", "keV", "EQ"]);
        let diags = checker.check("Qubit qubit keV KEV QUBIT EQ");
        let flagged: Vec<&str> = diags
            .iter()
            .map(|d| &("Qubit qubit keV KEV QUBIT EQ")[d.span.start..d.span.end])
            .collect();
        // `qubit` ignores `Qubit` and `qubit`, NOT `QUBIT`; `keV` is exact-case so `KEV` stays flagged.
        assert_eq!(flagged, vec!["KEV", "QUBIT"]);
    }
}
