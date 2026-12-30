//! L2 — matching `rlt-ir` rules (compiled from *current* LanguageTool) over the token graph.
//!
//! This is the on-thesis differentiator: instead of nlprule's bundled v5.2 rules, it runs the
//! rules our converter compiled from LT v6.7. It is scored by the same example oracle as the
//! nlprule baseline, so the two are directly comparable.
//!
//! Scope: literal/regex/POS token matching with `inflected`, `negate`, `case_sensitive`,
//! `<exception>`s, `min`/`max`/`skip` quantifiers, `<or>`/`<and>` groups, `<marker>` spans,
//! `<antipattern>` suppression, rule-level `<regexp>` rules (matched over text), and suggestion
//! rendering — literal text + `<match no>`/`\N` token copies with case conversion and
//! `regexp_replace` transforms. `<phraseref>`s are inlined at convert time. Suggestions needing
//! morphological synthesis (`<match postag=…>`) are filled by a [`Synthesizer`] when the matcher is
//! given one; without it a `postag_replace` drops the suggestion and a plain `postag` copies the
//! matched surface. Rules left with an unsupported construct (`<unify>` — unused in English — or
//! `<filter>`) are skipped rather than matched wrong.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use regex::{Regex, RegexSet, RegexSetBuilder};
use rlt_ir::{
    BackRef, Case, Construct, DisambigBundle, DisambigRule, ExceptionPat, ExceptionScope,
    MultiwordEntry, RefToken, Rule, SugPart, Suggestion as IrSuggestion, TagAction, TokenPat,
    WdReading,
};

use crate::clock::Clock;
use crate::date_filter::{CompiledFilter, Matched, Rewrite, Verdict};
use crate::disambig_filter::{DisambigFilter, FilterLexicons};
use crate::lookaround::{Groups, TextRegex};
use crate::rule_filters::{PostFilterCtx, PostVerdict};
use crate::synth::CompiledSynth;
use crate::{
    Analysis, Diagnostic, GrammarChecker, Lexicon, Source, Span, Suggestion, Synthesizer, Token,
};

const FX_K: u64 = 0x517c_c1b7_2722_0a95;

#[derive(Clone, Copy, Default)]
struct FxBuildHasher;

struct FxHasher(u64);

impl std::hash::BuildHasher for FxBuildHasher {
    type Hasher = FxHasher;

    fn build_hasher(&self) -> Self::Hasher {
        FxHasher(0)
    }
}

impl FxHasher {
    #[inline]
    fn add(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(FX_K);
    }
}

impl std::hash::Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            if let Ok(arr) = <[u8; 8]>::try_from(c) {
                self.add(u64::from_le_bytes(arr));
            }
        }
        let mut rem = chunks.remainder();
        if rem.len() >= 4 {
            if let Ok(arr) = <[u8; 4]>::try_from(&rem[..4]) {
                self.add(u64::from(u32::from_le_bytes(arr)));
            }
            rem = &rem[4..];
        }
        if rem.len() >= 2 {
            if let Ok(arr) = <[u8; 2]>::try_from(&rem[..2]) {
                self.add(u64::from(u16::from_le_bytes(arr)));
            }
            rem = &rem[2..];
        }
        if let Some(&b) = rem.first() {
            self.add(u64::from(b));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(u64::from(i));
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(u64::try_from(i).unwrap_or(0));
    }
}

type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;
type FxHashSet<T> = HashSet<T, FxBuildHasher>;

/// Cap for unbounded (`skip="-1"` / `max="-1"`) quantifiers and antipattern reach.
const UNBOUNDED_CAP: usize = 64;

pub mod compound_rule;

/// The IR-rule grammar checker: compiles a rule set once, then matches it over each analysis.
pub struct IrMatcher {
    rules: Vec<CompiledRule>,
    /// Rules anchored on surface words at a fixed token offset (`(rule_idx, offset)`).
    by_word_at_offset: FxHashMap<Box<str>, Vec<(usize, u8)>>,
    /// Rules anchored on lemmas (or surface fallback) at a fixed token offset (`(rule_idx, offset)`).
    by_lemma_at_offset: FxHashMap<Box<str>, Vec<(usize, u8)>>,
    /// Maximum offset stored in `by_word_at_offset` or `by_lemma_at_offset`.
    max_anchor_offset: usize,
    /// Rules whose first element requires one of at most 32 exact POS tags.
    by_first_tag: FxHashMap<Box<str>, Vec<usize>>,
    /// Rules whose first element requires a POS tag starting with one of at most 8 ASCII bytes.
    by_first_tag_byte: Box<[Vec<usize>; 128]>,
    /// Rules whose first element requires one of at most 32 exact chunk tags.
    by_first_chunk: FxHashMap<Box<str>, Vec<usize>>,
    /// All rules in `by_first_chunk`, checked when a token has `chunks == None` (as LT treats
    /// missing chunk info as matching).
    by_first_chunk_all: Vec<usize>,
    /// Residual rules (not offset-indexed) keyed by one clause of `required` surface words.
    general_by_word: FxHashMap<Box<str>, Vec<usize>>,
    /// Residual rules keyed by one clause of `required_lemmas`.
    general_by_lemma: FxHashMap<Box<str>, Vec<usize>>,
    /// Residual rules keyed by one clause of `required_tags`.
    general_by_tag: FxHashMap<Box<str>, Vec<usize>>,
    /// Residual rules without any required word, lemma, or exact tag clause.
    general: Vec<usize>,
    /// Per compiled rule, the group of its first-element test (see [`first_test_key`]): rules
    /// whose first token test is the same share one evaluation per start position.
    first_group: Vec<Option<usize>>,
    /// For each first-element group, a rule whose first element is that test.
    first_reps: Vec<usize>,
    /// Rule-level `<regexp>` rules, matched as a regex over the sentence text.
    regexp_rules: Vec<CompiledRegexpRule>,
    /// Combined linear regex prefilter for `TextRegex::Linear` and look-around-stripped rules.
    regexp_set: Option<RegexSet>,
    /// Maps each index in `regexp_set` to its index in `regexp_rules`.
    regexp_set_indices: Vec<usize>,
    /// Indices in `regexp_rules` run directly (backreferences, or all rules if set fails).
    regexp_fallback_indices: Vec<usize>,
    /// The language's word-form generator, if its artifact is present.
    synthesizer: Option<Arc<dyn Synthesizer>>,
    /// Today's date, for the rules whose filter compares with it (see [`crate::clock`]).
    clock: Option<Arc<dyn Clock>>,
    /// Word lookups for the rules whose filter tags or spells words outside the sentence (see
    /// [`crate::lexicon`]).
    lexicon: Option<Arc<dyn Lexicon>>,
    /// The language's rule for compounds written apart (`DE_COMPOUNDS`, `EN_COMPOUNDS`,
    /// `ES_COMPOUNDS`), if attached.
    compound_rule: Option<Arc<compound_rule::CompoundRule>>,
    /// LanguageTool Java rules (`UPPERCASE_SENTENCE_START`, `WordRepeat`, `CommaWhitespace`,
    /// `DoublePunctuation`, `UnpairedBrackets`/`Quotes`, `SimpleReplaceRule`, `EN_A_VS_AN`,
    /// `ES_QUESTION_MARK`, and German core rules), if attached.
    java_rules: Option<Arc<crate::JavaRules>>,
}

#[derive(Default)]
struct ScanBuffers {
    scratch: MatchScratch,
    anti_scratch: MatchScratch,
    first_ok_stamp: Vec<u32>,
    first_ok_val: Vec<bool>,
    rule_seen_stamp: Vec<u32>,
    pos_stamp: u32,
    sent_allow_stamp: Vec<u32>,
    sent_allow_val: Vec<bool>,
    sent_stamp: u32,
    offset_cands: Vec<(usize, usize)>,
    tok_tag_bytes: Vec<u128>,
    tok_is_sent_start: Vec<bool>,
    cand_general: Vec<usize>,
    cand_sent_start: Vec<usize>,
}

impl ScanBuffers {
    fn new(first_groups: usize, rule_count: usize) -> Self {
        Self {
            scratch: MatchScratch {
                skip_immunized: true,
                ..MatchScratch::default()
            },
            anti_scratch: MatchScratch::default(),
            first_ok_stamp: vec![0; first_groups],
            first_ok_val: vec![false; first_groups],
            rule_seen_stamp: vec![0; rule_count],
            pos_stamp: 0,
            sent_allow_stamp: vec![0; rule_count],
            sent_allow_val: vec![false; rule_count],
            sent_stamp: 0,
            offset_cands: Vec::new(),
            tok_tag_bytes: Vec::new(),
            tok_is_sent_start: Vec::new(),
            cand_general: Vec::new(),
            cand_sent_start: Vec::new(),
        }
    }

    #[inline]
    fn next_pos(&mut self) {
        self.pos_stamp = self.pos_stamp.wrapping_add(1);
        if self.pos_stamp == 0 {
            self.first_ok_stamp.fill(0);
            self.rule_seen_stamp.fill(0);
            self.pos_stamp = 1;
        }
    }

    #[inline]
    fn next_sentence(&mut self) {
        self.sent_stamp = self.sent_stamp.wrapping_add(1);
        if self.sent_stamp == 0 {
            self.sent_allow_stamp.fill(0);
            self.sent_stamp = 1;
        }
    }

    #[inline]
    fn sent_allows(
        &mut self,
        ri: usize,
        sent_idx: &SentenceIndex<'_>,
        rule: &CompiledRule,
    ) -> bool {
        if self.sent_allow_stamp[ri] != self.sent_stamp {
            self.sent_allow_val[ri] = sent_idx.allows(rule);
            self.sent_allow_stamp[ri] = self.sent_stamp;
        }
        self.sent_allow_val[ri]
    }
}

struct SentenceCtx<'a, 't> {
    text: &'a str,
    tokens: &'t [Token],
    sentence: std::ops::Range<usize>,
    sent_idx: &'a SentenceIndex<'t>,
}

struct RuleBuckets {
    by_word_at_offset: FxHashMap<Box<str>, Vec<(usize, u8)>>,
    by_lemma_at_offset: FxHashMap<Box<str>, Vec<(usize, u8)>>,
    max_anchor_offset: usize,
    by_first_tag: FxHashMap<Box<str>, Vec<usize>>,
    by_first_tag_byte: Box<[Vec<usize>; 128]>,
    by_first_chunk: FxHashMap<Box<str>, Vec<usize>>,
    by_first_chunk_all: Vec<usize>,
    general_by_word: FxHashMap<Box<str>, Vec<usize>>,
    general_by_lemma: FxHashMap<Box<str>, Vec<usize>>,
    general_by_tag: FxHashMap<Box<str>, Vec<usize>>,
    general: Vec<usize>,
}

impl RuleBuckets {
    fn new() -> Self {
        Self {
            by_word_at_offset: FxHashMap::default(),
            by_lemma_at_offset: FxHashMap::default(),
            max_anchor_offset: 0,
            by_first_tag: FxHashMap::default(),
            by_first_tag_byte: vec![Vec::new(); 128]
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!()),
            by_first_chunk: FxHashMap::default(),
            by_first_chunk_all: Vec::new(),
            general_by_word: FxHashMap::default(),
            general_by_lemma: FxHashMap::default(),
            general_by_tag: FxHashMap::default(),
            general: Vec::new(),
        }
    }

    fn from_rules(compiled: &[CompiledRule]) -> Self {
        let mut buckets = Self::new();
        let mut word_freq: FxHashMap<&str, u32> = FxHashMap::default();
        let mut lemma_freq: FxHashMap<&str, u32> = FxHashMap::default();
        for rule in compiled {
            for clause in &rule.required {
                for w in clause {
                    *word_freq.entry(w.as_str()).or_insert(0) += 1;
                }
            }
            for clause in &rule.required_lemmas {
                for l in clause {
                    *lemma_freq.entry(l.as_str()).or_insert(0) += 1;
                }
            }
        }
        for (idx, rule) in compiled.iter().enumerate() {
            buckets.insert(rule, idx, &word_freq, &lemma_freq);
        }
        buckets
    }

    fn push_key(map: &mut FxHashMap<Box<str>, Vec<usize>>, key: &str, idx: usize) {
        if let Some(list) = map.get_mut(key) {
            list.push(idx);
        } else {
            map.insert(key.into(), vec![idx]);
        }
    }

    fn push_offset_key(
        map: &mut FxHashMap<Box<str>, Vec<(usize, u8)>>,
        key: &str,
        entry: (usize, u8),
    ) {
        if let Some(list) = map.get_mut(key) {
            list.push(entry);
        } else {
            map.insert(key.into(), vec![entry]);
        }
    }

    fn best_offset_anchor(
        rule: &CompiledRule,
        word_freq: &FxHashMap<&str, u32>,
        lemma_freq: &FxHashMap<&str, u32>,
    ) -> Option<(bool, usize, Vec<Box<str>>)> {
        struct OffsetAnchorCandidate {
            score: (bool, u64, usize),
            is_lemma: bool,
            off: usize,
            keys: Vec<Box<str>>,
        }
        let prefix_len = fixed_offset_prefix_len(&rule.elements);
        let mut best: Option<OffsetAnchorCandidate> = None;
        for (k, elem) in rule.elements.iter().enumerate().take(prefix_len) {
            if let Some(words) =
                first_surface_words(elem).filter(|ws| !ws.is_empty() && ws.len() <= 64)
            {
                let score = clause_score(&words, word_freq);
                if best.as_ref().is_none_or(|b| score < b.score) {
                    best = Some(OffsetAnchorCandidate {
                        score,
                        is_lemma: false,
                        off: k,
                        keys: words,
                    });
                }
            }
            if let Some(lemmas) =
                first_lemma_words(elem).filter(|ls| !ls.is_empty() && ls.len() <= 64)
            {
                let score = clause_score(&lemmas, lemma_freq);
                if best.as_ref().is_none_or(|b| score < b.score) {
                    best = Some(OffsetAnchorCandidate {
                        score,
                        is_lemma: true,
                        off: k,
                        keys: lemmas,
                    });
                }
            }
        }
        best.map(|b| (b.is_lemma, b.off, b.keys))
    }

    fn insert(
        &mut self,
        rule: &CompiledRule,
        idx: usize,
        word_freq: &FxHashMap<&str, u32>,
        lemma_freq: &FxHashMap<&str, u32>,
    ) {
        if let Some((is_lemma, off, keys)) = Self::best_offset_anchor(rule, word_freq, lemma_freq) {
            let off_u8 = u8::try_from(off).unwrap_or(0);
            self.max_anchor_offset = self.max_anchor_offset.max(off);
            let target = if is_lemma {
                &mut self.by_lemma_at_offset
            } else {
                &mut self.by_word_at_offset
            };
            for key in &keys {
                Self::push_offset_key(target, key, (idx, off_u8));
            }
            return;
        }
        if let Some(words) =
            smallest_clause_by_freq(&rule.required, word_freq).filter(|ws| ws.len() <= 64)
        {
            for w in words {
                Self::push_key(&mut self.general_by_word, w, idx);
            }
        } else if let Some(lemmas) =
            smallest_clause_by_freq(&rule.required_lemmas, lemma_freq).filter(|ls| ls.len() <= 64)
        {
            for l in lemmas {
                Self::push_key(&mut self.general_by_lemma, l, idx);
            }
        } else {
            let first = &rule.elements[0];
            if let Some(tags) = first_exact_tags(first).filter(|ts| ts.len() <= 32) {
                for t in &tags {
                    Self::push_key(&mut self.by_first_tag, t, idx);
                }
            } else if let Some(mask) = first_tag_bytes(first).filter(|m| m.count_ones() <= 8) {
                let mut m = mask;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    m &= m - 1;
                    self.by_first_tag_byte[b].push(idx);
                }
            } else if let Some(chunks) = first_exact_chunks(first).filter(|cs| cs.len() <= 32) {
                self.by_first_chunk_all.push(idx);
                for c in &chunks {
                    Self::push_key(&mut self.by_first_chunk, c, idx);
                }
            } else if let Some(tags) = smallest_clause(&rule.required_tags) {
                for t in tags {
                    Self::push_key(&mut self.general_by_tag, t, idx);
                }
            } else {
                self.general.push(idx);
            }
        }
    }
}

impl IrMatcher {
    /// Compile a rule set (skipping rules that cannot be matched faithfully), without synthesis.
    #[must_use]
    pub fn new(rules: &[Rule]) -> Self {
        Self::with_synthesizer(rules, None)
    }

    /// Compile a rule set; with a `synthesizer`, suggestions that ask for inflected forms
    /// (`<match postag=…>`) are rendered with them, otherwise they behave as in [`IrMatcher::new`].
    #[must_use]
    pub fn with_synthesizer(rules: &[Rule], synthesizer: Option<Arc<dyn Synthesizer>>) -> Self {
        crate::regex_cache::scoped(|| Self::build(rules, synthesizer))
    }

    /// [`with_synthesizer`](Self::with_synthesizer), inside its regex cache scope.
    fn build(rules: &[Rule], synthesizer: Option<Arc<dyn Synthesizer>>) -> Self {
        let synthesis = synthesizer.is_some();
        let mut compiled = Vec::with_capacity(rules.len());
        let mut first_group = Vec::new();
        let mut first_reps = Vec::new();
        let mut first_keys: FxHashMap<String, usize> = FxHashMap::default();
        let mut regexp_rules = Vec::new();
        let mut linear_srcs = Vec::new();
        let mut linear_indices = Vec::new();
        let mut fallback_indices = Vec::new();

        for (order, r) in rules.iter().enumerate() {
            if r.pattern
                .iter()
                .any(|c| matches!(c, Construct::Regexp { .. }))
            {
                if let Some((compiled_rr, linear_src)) = compile_regexp_rule(r) {
                    let r_idx = regexp_rules.len();
                    regexp_rules.push(CompiledRegexpRule {
                        order: order + 1,
                        ..compiled_rr
                    });
                    if let Some(src) = linear_src {
                        linear_indices.push(r_idx);
                        linear_srcs.push(src);
                    } else {
                        fallback_indices.push(r_idx);
                    }
                }
                continue;
            }
            let Some(rule) = compile_rule(r, synthesis).map(|cr| CompiledRule {
                order: order + 1,
                ..cr
            }) else {
                continue;
            };
            let idx = compiled.len();
            first_group.push(first_test_key(r, &rule).map(|key| {
                let next = first_reps.len();
                let g = *first_keys.entry(key).or_insert(next);
                if g == next {
                    first_reps.push(idx);
                }
                g
            }));
            compiled.push(rule);
        }

        let buckets = RuleBuckets::from_rules(&compiled);

        let (regexp_set, regexp_set_indices, regexp_fallback_indices) = if linear_srcs.is_empty() {
            (None, Vec::new(), fallback_indices)
        } else if let Ok(set) = RegexSetBuilder::new(&linear_srcs)
            .size_limit(32 * (1 << 20))
            .build()
        {
            (Some(set), linear_indices, fallback_indices)
        } else {
            let all = (0..regexp_rules.len()).collect();
            (None, Vec::new(), all)
        };

        Self {
            rules: compiled,
            by_word_at_offset: buckets.by_word_at_offset,
            by_lemma_at_offset: buckets.by_lemma_at_offset,
            max_anchor_offset: buckets.max_anchor_offset,
            by_first_tag: buckets.by_first_tag,
            by_first_tag_byte: buckets.by_first_tag_byte,
            by_first_chunk: buckets.by_first_chunk,
            by_first_chunk_all: buckets.by_first_chunk_all,
            general_by_word: buckets.general_by_word,
            general_by_lemma: buckets.general_by_lemma,
            general_by_tag: buckets.general_by_tag,
            general: buckets.general,
            first_group,
            first_reps,
            regexp_rules,
            regexp_set,
            regexp_set_indices,
            regexp_fallback_indices,
            synthesizer,
            // The operating system's clock where it can be read; wasm has none until the caller
            // supplies one (`SystemTime::now()` panics there).
            #[cfg(not(target_arch = "wasm32"))]
            clock: Some(Arc::new(crate::clock::SystemClock)),
            #[cfg(target_arch = "wasm32")]
            clock: None,
            lexicon: None,
            compound_rule: None,
            java_rules: None,
        }
    }

    /// Use `lexicon` for the filters that look words up outside the sentence; without one, a rule
    /// whose filter needs it is skipped.
    #[must_use]
    pub fn with_lexicon(mut self, lexicon: Arc<dyn Lexicon>) -> Self {
        self.lexicon = Some(lexicon);
        self
    }

    /// Also run the language's compound rule, a port of one of LT's Java rules. Its spelling
    /// check of a suggestion uses the lexicon given to [`IrMatcher::with_lexicon`].
    #[must_use]
    pub fn with_compound_rule(mut self, rule: Arc<compound_rule::CompoundRule>) -> Self {
        self.compound_rule = Some(rule);
        self
    }

    /// Also run the language's ported LanguageTool 6.8 Java rules (order 0, before XML rules).
    #[must_use]
    pub fn with_java_rules(mut self, rules: Arc<crate::JavaRules>) -> Self {
        self.java_rules = Some(rules);
        self
    }

    /// Run without a date: rules whose filter needs it are skipped (what a wasm build does until it
    /// is given a clock).
    #[must_use]
    pub fn without_clock(mut self) -> Self {
        self.clock = None;
        self
    }

    /// Use `clock` for today's date instead of the default (the system clock on native targets, none
    /// on wasm). A rule whose filter needs the date is skipped while there is no date to read.
    #[must_use]
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = Some(clock);
        self
    }

    /// Compile a rule set from the converter's rkyv artifact bytes.
    ///
    /// # Errors
    /// Returns an error if `bytes` is not a valid archived `Vec<Rule>`.
    pub fn from_rkyv_bytes(bytes: &[u8]) -> Result<Self, rkyv::rancor::Error> {
        Self::from_rkyv_bytes_with(bytes, None)
    }

    /// [`IrMatcher::from_rkyv_bytes`] with a [`Synthesizer`] (see [`IrMatcher::with_synthesizer`]).
    ///
    /// # Errors
    /// Returns an error if `bytes` is not a valid archived `Vec<Rule>`.
    pub fn from_rkyv_bytes_with(
        bytes: &[u8],
        synthesizer: Option<Arc<dyn Synthesizer>>,
    ) -> Result<Self, rkyv::rancor::Error> {
        Ok(Self::with_synthesizer(
            &rlt_ir::deserialize_rules(bytes)?,
            synthesizer,
        ))
    }

    /// Number of rules successfully compiled (the matchable subset, including regexp rules).
    #[must_use]
    pub fn rule_count(&self) -> usize {
        self.rules.len() + self.regexp_rules.len()
    }

    fn diagnostics(&self, text: &str, tokens: &[Token]) -> Vec<Diagnostic> {
        let mut out: Vec<(usize, Diagnostic)> = Vec::new();
        let lower: Vec<String> = tokens
            .iter()
            .map(|t| crate::fold_case(&t.text).collect())
            .collect();
        // Reused across every sentence and (start, rule) pair so scratch, failure marks, and
        // candidate buffers are not reallocated for each attempt.
        let mut bufs = ScanBuffers::new(self.first_reps.len(), self.rules.len());
        let mut sent_idx = SentenceIndex::default();
        let sentences = sentence_ranges(tokens);
        // A rule can only match a sentence that contains every word it requires, so it is tried
        // only at positions in such sentences: LT skips rules per sentence the same way
        // (`PatternRule.canBeIgnoredFor`), as it matches one sentence at a time. A match starting
        // in one sentence and needing a word of the next is one LT never makes.
        for sentence in &sentences {
            sent_idx.fill(tokens, &lower, sentence.clone());
            self.sentence_diagnostics(
                text,
                tokens,
                &lower,
                sentence.clone(),
                &sent_idx,
                &mut bufs,
                &mut out,
            );
        }
        if self.regexp_set.is_some() || !self.regexp_fallback_indices.is_empty() {
            let mut sent_starts: Vec<usize> = if tokens.is_empty() {
                vec![0]
            } else {
                sentences
                    .iter()
                    .filter_map(|r| tokens.get(r.start).map(|t| t.span.start))
                    .collect()
            };
            sent_starts.sort_unstable();
            sent_starts.dedup();
            if let Some(set) = &self.regexp_set {
                for set_idx in set.matches(text) {
                    self.regexp_rules[self.regexp_set_indices[set_idx]].diagnostics(
                        text,
                        &sent_starts,
                        self.lexicon.as_deref(),
                        &mut out,
                    );
                }
            }
            for &rr_idx in &self.regexp_fallback_indices {
                self.regexp_rules[rr_idx].diagnostics(
                    text,
                    &sent_starts,
                    self.lexicon.as_deref(),
                    &mut out,
                );
            }
        }
        // LT runs its Java rules before the XML ones (order 0; XML rules count from 1).
        if let Some(cr) = &self.compound_rule {
            out.extend(
                cr.diagnostics(text, tokens, self.lexicon.as_ref())
                    .into_iter()
                    .map(|d| (0, d)),
            );
        }
        if let Some(jr) = &self.java_rules {
            out.extend(
                jr.diagnostics(
                    text,
                    tokens,
                    self.lexicon.as_ref(),
                    self.synthesizer.as_ref(),
                )
                .into_iter()
                .map(|d| (0, d)),
            );
        }
        // LT runs one rule after another and then sorts the matches by start position only
        // (`Collections.sort` is stable), so of two matches starting together the earlier rule's
        // comes first; that decides which one `SameRuleGroupFilter` keeps. Identical (span, rule)
        // hits, produced at overlapping start positions, are reported once.
        out.sort_by_key(|(order, d)| (d.span.start, *order));
        let mut seen = FxHashSet::default();
        out.into_iter()
            .map(|(_, d)| d)
            .filter(|d| seen.insert((d.span, d.code.clone())))
            .collect()
    }

    fn try_candidate(
        &self,
        ctx: &SentenceCtx<'_, '_>,
        start: usize,
        ri: usize,
        check_sent_idx: bool,
        bufs: &mut ScanBuffers,
        out: &mut Vec<(usize, Diagnostic)>,
    ) {
        if bufs.rule_seen_stamp[ri] == bufs.pos_stamp {
            return;
        }
        bufs.rule_seen_stamp[ri] = bufs.pos_stamp;
        let rule = &self.rules[ri];
        if check_sent_idx && !bufs.sent_allows(ri, ctx.sent_idx, rule) {
            return;
        }
        let synth = self.synthesizer.as_deref();
        // A rule whose first element must match here cannot start where its test fails;
        // the test is run once per start for all rules that share it.
        if let Some(g) = self.first_group[ri] {
            if bufs.first_ok_stamp[g] != bufs.pos_stamp {
                let rep = &self.rules[self.first_reps[g]].elements[0];
                let ref_ctx = RefCtx { first: None, synth };
                bufs.first_ok_val[g] = !ctx.tokens[start].immunized
                    && rep.matcher.matches(ctx.tokens, start, &ref_ctx);
                bufs.first_ok_stamp[g] = bufs.pos_stamp;
            }
            if !bufs.first_ok_val[g] {
                return;
            }
        }
        let skip_first = self.first_group[ri].is_some();
        let sent_tokens = &ctx.tokens[..ctx.sentence.end];
        let Some(end) = (if rule.is_fixed_linear {
            match_fixed_linear(
                &rule.elements,
                sent_tokens,
                start,
                skip_first,
                true,
                synth,
                &mut bufs.scratch.captures,
            )
        } else {
            bufs.scratch.reset(rule.elements.len());
            bufs.scratch.skip_immunized = true;
            match_elements_inner(
                &rule.elements,
                sent_tokens,
                start,
                &mut bufs.scratch,
                synth,
                skip_first,
            )
        }) else {
            return;
        };
        if !unifications_hold(
            &rule.unifications,
            &rule.elements,
            ctx.tokens,
            &bufs.scratch.captures,
            synth,
        ) {
            return;
        }
        if suppressed(
            rule,
            ctx.tokens,
            start,
            end,
            &bufs.scratch.captures,
            synth,
            &mut bufs.anti_scratch,
        ) {
            return;
        }
        let verdict = self.pre_filter_verdict(rule, ctx, start, end, &bufs.scratch.captures);
        if matches!(verdict, Verdict::Reject) {
            return;
        }
        if let Some(d) = render(
            rule,
            ctx.text,
            ctx.tokens,
            ctx.sentence.clone(),
            start,
            end,
            &bufs.scratch.captures,
            synth,
            self.lexicon.as_deref(),
            verdict,
        ) {
            out.push((rule.order, d));
        }
    }

    fn pre_filter_verdict(
        &self,
        rule: &CompiledRule,
        ctx: &SentenceCtx<'_, '_>,
        start: usize,
        end: usize,
        captures: &[Option<(usize, usize)>],
    ) -> Verdict {
        let Some(f) = &rule.filter else {
            return Verdict::Keep(Vec::new());
        };
        if f.is_post_render() {
            return Verdict::Keep(Vec::new());
        }
        let marker = marker_token_range(rule.marker, captures, start, end);
        f.evaluate(&Matched {
            tokens: ctx.tokens,
            lasts: last_tokens(captures),
            today: self.clock.as_ref().and_then(|c| c.today()),
            lexicon: self.lexicon.as_ref(),
            range: start..end,
            marker_start: marker.map_or(start, |(s, _)| s),
            underlined: marker
                .and_then(|(s, e)| {
                    ctx.text
                        .get(ctx.tokens[s].span.start..ctx.tokens[e - 1].span.end)
                })
                .unwrap_or_default(),
        })
    }

    fn push_general_list(
        &self,
        list: &[usize],
        sent_idx: &SentenceIndex<'_>,
        bufs: &mut ScanBuffers,
    ) {
        for &ri in list {
            let rule = &self.rules[ri];
            if bufs.sent_allows(ri, sent_idx, rule) {
                if rule.first_sent_start {
                    bufs.cand_sent_start.push(ri);
                } else {
                    bufs.cand_general.push(ri);
                }
            }
        }
    }

    fn fill_general_candidates(&self, sent_idx: &SentenceIndex<'_>, bufs: &mut ScanBuffers) {
        bufs.cand_general.clear();
        bufs.cand_sent_start.clear();
        self.push_general_list(&self.general, sent_idx, bufs);
        for w in &sent_idx.words {
            if let Some(list) = self.general_by_word.get(w.as_ref()) {
                self.push_general_list(list, sent_idx, bufs);
            }
        }
        for l in &sent_idx.lemmas {
            if let Some(list) = self.general_by_lemma.get(l.as_ref()) {
                self.push_general_list(list, sent_idx, bufs);
            }
        }
        for &t in &sent_idx.tags {
            if let Some(list) = self.general_by_tag.get(t) {
                self.push_general_list(list, sent_idx, bufs);
            }
        }
        bufs.cand_general.sort_unstable();
        bufs.cand_general.dedup();
        bufs.cand_sent_start.sort_unstable();
        bufs.cand_sent_start.dedup();
    }

    fn maybe_push_offset_cands(
        &self,
        ctx: &SentenceCtx<'_, '_>,
        list: &[(usize, u8)],
        pos: usize,
        bufs: &mut ScanBuffers,
    ) {
        for &(ri, off) in list {
            let Some(start) = pos.checked_sub(usize::from(off)) else {
                continue;
            };
            if start < ctx.sentence.start || start >= ctx.sentence.end {
                continue;
            }
            let rel = start - ctx.sentence.start;
            let rule = &self.rules[ri];
            if rule.first_sent_start && !bufs.tok_is_sent_start[rel] {
                continue;
            }
            if rule.first_tag_mask != 0 && (bufs.tok_tag_bytes[rel] & rule.first_tag_mask) == 0 {
                continue;
            }
            if bufs.sent_allows(ri, ctx.sent_idx, rule) {
                bufs.offset_cands.push((start, ri));
            }
        }
    }

    fn collect_lemma_offset_cands(
        &self,
        ctx: &SentenceCtx<'_, '_>,
        pos: usize,
        low: &str,
        bufs: &mut ScanBuffers,
    ) {
        let lemmas = &ctx.tokens[pos].lemmas;
        if lemmas.is_empty() {
            if let Some(list) = self.by_lemma_at_offset.get(low) {
                self.maybe_push_offset_cands(ctx, list, pos, bufs);
            }
            if low.contains('ſ') {
                let replaced = low.replace('ſ', "s");
                if let Some(list) = self.by_lemma_at_offset.get(replaced.as_str()) {
                    self.maybe_push_offset_cands(ctx, list, pos, bufs);
                }
            }
            return;
        }
        for lemma in lemmas {
            if lemma.is_ascii() {
                if lemma.bytes().all(|b| !b.is_ascii_uppercase()) {
                    if let Some(list) = self.by_lemma_at_offset.get(lemma.as_str()) {
                        self.maybe_push_offset_cands(ctx, list, pos, bufs);
                    }
                } else {
                    // nosemgrep: ascii-case-fold-on-text
                    let folded = lemma.to_ascii_lowercase();
                    if let Some(list) = self.by_lemma_at_offset.get(folded.as_str()) {
                        self.maybe_push_offset_cands(ctx, list, pos, bufs);
                    }
                }
            } else {
                let folded: String = crate::fold_case(lemma).collect();
                if let Some(list) = self.by_lemma_at_offset.get(folded.as_str()) {
                    self.maybe_push_offset_cands(ctx, list, pos, bufs);
                }
                if folded.contains('ſ') {
                    let replaced = folded.replace('ſ', "s");
                    if let Some(list) = self.by_lemma_at_offset.get(replaced.as_str()) {
                        self.maybe_push_offset_cands(ctx, list, pos, bufs);
                    }
                }
            }
        }
    }

    fn collect_offset_candidates(
        &self,
        ctx: &SentenceCtx<'_, '_>,
        lower: &[String],
        bufs: &mut ScanBuffers,
    ) {
        bufs.offset_cands.clear();
        if self.by_word_at_offset.is_empty() && self.by_lemma_at_offset.is_empty() {
            return;
        }
        let scan_end = (ctx.sentence.end + self.max_anchor_offset).min(ctx.tokens.len());
        for (rel, low) in lower[ctx.sentence.start..scan_end].iter().enumerate() {
            let pos = ctx.sentence.start + rel;
            if let Some(list) = self.by_word_at_offset.get(low.as_str()) {
                self.maybe_push_offset_cands(ctx, list, pos, bufs);
            }
            if low.contains('ſ') {
                let replaced = low.replace('ſ', "s");
                if let Some(list) = self.by_word_at_offset.get(replaced.as_str()) {
                    self.maybe_push_offset_cands(ctx, list, pos, bufs);
                }
            }
            if !self.by_lemma_at_offset.is_empty() {
                self.collect_lemma_offset_cands(ctx, pos, low, bufs);
            }
        }
        bufs.offset_cands.sort_unstable();
        bufs.offset_cands.dedup();
    }

    /// The pattern rules' matches starting in the tokens `sentence` of `tokens`, appended to
    /// `out`; `sent_idx` summarizes that sentence's words/lemmas/tags.
    ///
    /// A match may still run on past the sentence's end. Bounding it there (as LT, matching one
    /// sentence at a time, does) made 3 correct German examples fire on 2026-11-24: our segmenter
    /// splits after abbreviations LT does not split after ("v. u. Z."), and the antipatterns that
    /// spanned that false boundary stopped suppressing. It waits for segmentation parity.
    #[allow(clippy::too_many_arguments)] // the per-text state, reused across sentences
    fn sentence_diagnostics(
        &self,
        text: &str,
        tokens: &[Token],
        lower: &[String],
        sentence: std::ops::Range<usize>,
        sent_idx: &SentenceIndex<'_>,
        bufs: &mut ScanBuffers,
        out: &mut Vec<(usize, Diagnostic)>,
    ) {
        bufs.next_sentence();
        bufs.tok_tag_bytes.clear();
        bufs.tok_is_sent_start.clear();
        for tok in &tokens[sentence.clone()] {
            let mut mask = 0u128;
            let mut is_ss = false;
            for tag in &tok.tags {
                if tag == "SENT_START" {
                    is_ss = true;
                }
                if let Some(&b) = tag.as_bytes().first() {
                    if b < 128 {
                        mask |= 1u128 << b;
                    }
                }
            }
            bufs.tok_tag_bytes.push(mask);
            bufs.tok_is_sent_start.push(is_ss);
        }
        self.fill_general_candidates(sent_idx, bufs);
        let ctx = SentenceCtx {
            text,
            tokens,
            sentence: sentence.clone(),
            sent_idx,
        };
        self.collect_offset_candidates(&ctx, lower, bufs);
        let mut off_i = 0usize;
        for start in sentence.clone() {
            bufs.next_pos();
            let rel = start - sentence.start;
            let is_ss = bufs.tok_is_sent_start[rel];
            let tok_mask = bufs.tok_tag_bytes[rel];
            while off_i < bufs.offset_cands.len() && bufs.offset_cands[off_i].0 == start {
                let ri = bufs.offset_cands[off_i].1;
                off_i += 1;
                self.try_candidate(&ctx, start, ri, false, bufs, out);
            }
            if is_ss {
                for si in 0..bufs.cand_sent_start.len() {
                    let ri = bufs.cand_sent_start[si];
                    let mask = self.rules[ri].first_tag_mask;
                    if mask == 0 || (tok_mask & mask) != 0 {
                        self.try_candidate(&ctx, start, ri, false, bufs, out);
                    }
                }
            }
            for gi in 0..bufs.cand_general.len() {
                let ri = bufs.cand_general[gi];
                let mask = self.rules[ri].first_tag_mask;
                if mask == 0 || (tok_mask & mask) != 0 {
                    self.try_candidate(&ctx, start, ri, false, bufs, out);
                }
            }
            let tok = &tokens[start];
            for tag in &tok.tags {
                if let Some(list) = self.by_first_tag.get(tag.as_str()) {
                    for &ri in list {
                        self.try_candidate(&ctx, start, ri, true, bufs, out);
                    }
                }
            }
            let mut m = tok_mask;
            while m != 0 {
                let b = m.trailing_zeros() as usize;
                m &= m - 1;
                for &ri in &self.by_first_tag_byte[b] {
                    self.try_candidate(&ctx, start, ri, true, bufs, out);
                }
            }
            match &tok.chunks {
                Some(chunks) => {
                    for chunk in chunks {
                        if let Some(list) = self.by_first_chunk.get(chunk.as_str()) {
                            for &ri in list {
                                self.try_candidate(&ctx, start, ri, true, bufs, out);
                            }
                        }
                    }
                }
                None => {
                    for &ri in &self.by_first_chunk_all {
                        self.try_candidate(&ctx, start, ri, true, bufs, out);
                    }
                }
            }
        }
    }
}

impl GrammarChecker for IrMatcher {
    fn grammar_diagnostics(&self, text: &str, analysis: &Analysis) -> Vec<Diagnostic> {
        self.diagnostics(text, &analysis.tokens)
    }
}

/// A compiled `<unify>` block: the element range, any `<unify-ignore>` elements inside it,
/// negation flag, and per-feature equivalence token matchers.
struct CompiledUnifyBlock {
    elem_start: usize,
    elem_end: usize,
    ignored: Vec<usize>,
    negate: bool,
    features: Vec<Vec<TokenMatcher>>,
}

/// A compiled rule: pattern elements, the marker element-range, correction templates, and the
/// antipatterns that suppress it.
struct CompiledRule {
    id: String,
    /// [`rlt_ir::Rule::priority`].
    priority: i32,
    /// One more than the rule's index in the rule list: LT runs its rules in this order, after
    /// its Java rules (order 0).
    order: usize,
    /// Case-folded words a text needs for the rule to match: each clause needs one of its words
    /// among the text's tokens. See [`CompiledRule::required_words`].
    required: Vec<Vec<String>>,
    /// Case-folded lemmas (or surface fallback) required when `inflected="yes"` tokens appear.
    required_lemmas: Vec<Vec<String>>,
    /// Exact POS tag clauses required in the sentence.
    required_tags: Vec<Vec<Box<str>>>,
    /// Leading POS tag byte masks required in the sentence.
    required_tag_bytes: Vec<u128>,
    /// Fixed-width (`min == 1`, `max == 1`, `skip == 0`, no back-ref) fast path eligible.
    is_fixed_linear: bool,
    /// First element requires `SENT_START`.
    first_sent_start: bool,
    /// Leading POS tag byte mask required on element 0 (0 if unconstrained).
    first_tag_mask: u128,
    message: String,
    elements: Vec<Elem>,
    marker: Option<(usize, usize)>,
    unifications: Vec<CompiledUnifyBlock>,
    /// Indexed like the IR rule's suggestions; `None` where a template cannot render.
    suggestions: Vec<Option<CompiledSuggestion>>,
    /// Antipattern element sequences; if any matches overlapping the rule's match, suppress it.
    antipatterns: Vec<CompiledAntiPattern>,
    /// Whether suggestions follow the matched text's case (see [`CaseAdjust`]).
    adjust_case: bool,
    /// The rule's `<filter>`, run on each match after the antipatterns.
    filter: Option<CompiledFilter>,
}

/// The case-folded surfaces of a text's tokens, used by the disambiguator's required-word
/// prefilter.
struct TextWords {
    /// Every folded surface, plus a spelling with `s` for each that has `ſ` (long s): a
    /// case-insensitive regex matches `ſ` where its word has `s`, which lower-casing does not give.
    present: FxHashSet<String>,
}

impl TextWords {
    /// From token surfaces already case-folded ([`crate::fold_case`]).
    fn from_lower(lower: &[String]) -> Self {
        let mut present = FxHashSet::with_capacity_and_hasher(lower.len(), FxBuildHasher);
        for w in lower {
            if w.contains('ſ') {
                present.insert(w.replace('ſ', "s"));
            }
            present.insert(w.clone());
        }
        Self { present }
    }

    /// Whether a rule with these required clauses ([`CompiledRule::required_words`]) can match:
    /// each clause has a word among the text's tokens.
    fn allows(&self, required: &[Vec<String>]) -> bool {
        required
            .iter()
            .all(|clause| clause.iter().any(|w| self.present.contains(w)))
    }
}

#[derive(Default)]
struct SentenceIndex<'t> {
    words: FxHashSet<Cow<'t, str>>,
    lemmas: FxHashSet<Cow<'t, str>>,
    tags: FxHashSet<&'t str>,
    tag_first_bytes: u128,
}

impl<'t> SentenceIndex<'t> {
    fn clear(&mut self) {
        self.words.clear();
        self.lemmas.clear();
        self.tags.clear();
        self.tag_first_bytes = 0;
    }

    fn fill(&mut self, tokens: &'t [Token], lower: &'t [String], range: std::ops::Range<usize>) {
        self.clear();
        for (tok, low) in tokens[range.clone()].iter().zip(&lower[range]) {
            self.words.insert(Cow::Borrowed(low.as_str()));
            if low.contains('ſ') {
                self.words.insert(Cow::Owned(low.replace('ſ', "s")));
            }
            if tok.lemmas.is_empty() {
                self.lemmas.insert(Cow::Borrowed(low.as_str()));
                if low.contains('ſ') {
                    self.lemmas.insert(Cow::Owned(low.replace('ſ', "s")));
                }
            } else {
                for lemma in &tok.lemmas {
                    if lemma.is_ascii() {
                        if lemma.bytes().all(|b| !b.is_ascii_uppercase()) {
                            self.lemmas.insert(Cow::Borrowed(lemma.as_str()));
                        } else {
                            // nosemgrep: ascii-case-fold-on-text
                            self.lemmas.insert(Cow::Owned(lemma.to_ascii_lowercase()));
                        }
                    } else {
                        let folded: String = crate::fold_case(lemma).collect();
                        if folded.contains('ſ') {
                            self.lemmas.insert(Cow::Owned(folded.replace('ſ', "s")));
                        }
                        self.lemmas.insert(Cow::Owned(folded));
                    }
                }
            }
            for tag in &tok.tags {
                self.tags.insert(tag.as_str());
                if let Some(&b) = tag.as_bytes().first() {
                    if b < 128 {
                        self.tag_first_bytes |= 1u128 << b;
                    }
                }
            }
        }
    }

    fn allows(&self, rule: &CompiledRule) -> bool {
        if !rule
            .required_tag_bytes
            .iter()
            .all(|&mask| (self.tag_first_bytes & mask) != 0)
        {
            return false;
        }
        if !rule
            .required
            .iter()
            .all(|clause| clause.iter().any(|w| self.words.contains(w.as_str())))
        {
            return false;
        }
        if !rule
            .required_tags
            .iter()
            .all(|clause| clause.iter().any(|t| self.tags.contains(t.as_ref())))
        {
            return false;
        }
        rule.required_lemmas
            .iter()
            .all(|clause| clause.iter().any(|l| self.lemmas.contains(l.as_str())))
    }
}

/// The token ranges of `tokens`' sentences: each starts at a zero-width token (the engine's
/// sentence-start sentinel, which opens every sentence) and runs to the next one. Without such
/// tokens the whole text is one range.
pub(crate) fn sentence_ranges(tokens: &[Token]) -> Vec<std::ops::Range<usize>> {
    let mut starts: Vec<usize> = tokens
        .iter()
        .enumerate()
        .filter(|(i, t)| *i > 0 && t.text.is_empty() && t.span.start == t.span.end)
        .map(|(i, _)| i)
        .collect();
    starts.insert(0, 0);
    starts.push(tokens.len());
    starts.windows(2).map(|w| w[0]..w[1]).collect()
}

/// A key equal for rules whose first element is the same token test, if that test decides whether
/// the rule can start at a position: the element must match at least once (`min >= 1`), so a
/// match starting at `k` needs `tokens[k]` to pass it, and it holds no back-reference, so the
/// outcome depends on the token alone. The key is the IR construct the element was compiled from
/// (elements map one to one onto the pattern's `Token`/`RefToken`/`Or`/`And` constructs), which
/// includes its quantifiers and exceptions.
fn first_test_key(ir: &Rule, rule: &CompiledRule) -> Option<String> {
    let first = rule.elements.first()?;
    if first.min == 0 || first.has_ref {
        return None;
    }
    let construct = ir.pattern.iter().find(|c| {
        matches!(
            c,
            Construct::Token(_) | Construct::RefToken(_) | Construct::Or(_) | Construct::And(_)
        )
    })?;
    match construct {
        Construct::RefToken(_) => None,
        c => Some(format!("{c:?}")),
    }
}

/// A correction template with any `regexp_replace` transforms pre-compiled.
struct CompiledSuggestion {
    parts: Vec<CompiledPart>,
}

impl CompiledSuggestion {
    /// Whether the template is empty on purpose (`<suggestion></suggestion>`): it deletes the
    /// marked text.
    fn deletes(&self) -> bool {
        self.parts.is_empty()
    }
}

enum CompiledPart {
    Text(String),
    /// Copy the Nth matched token's surface (or fixed `text`), apply the optional regex substitution,
    /// then `case`.
    Token {
        no: usize,
        case: Case,
        regex: Option<(TextRegex, String)>,
        text: Option<String>,
        suppress_misspelled: bool,
    },
    /// The inflected forms of the Nth matched token (see [`CompiledSynth`]); every form is cased
    /// like the matched surface and yields its own suggestion.
    Synth {
        no: usize,
        case: Case,
        synth: CompiledSynth,
    },
    /// The tokens the Nth element skipped past (see [`SugPart::Skipped`]).
    Skipped {
        no: usize,
        following: bool,
    },
}

fn smallest_clause<S: AsRef<str>>(clauses: &[Vec<S>]) -> Option<&[S]> {
    clauses
        .iter()
        .min_by_key(|c| {
            (
                c.len(),
                std::cmp::Reverse(c.iter().map(|s| s.as_ref().len()).min()),
            )
        })
        .map(Vec::as_slice)
}

fn clause_score<S: AsRef<str>>(clause: &[S], freq: &FxHashMap<&str, u32>) -> (bool, u64, usize) {
    let sum: u64 = clause
        .iter()
        .map(|w| u64::from(freq.get(w.as_ref()).copied().unwrap_or(0)))
        .sum();
    (clause.len() > 1, sum, clause.len())
}

fn smallest_clause_by_freq<'a, S: AsRef<str>>(
    clauses: &'a [Vec<S>],
    freq: &FxHashMap<&str, u32>,
) -> Option<&'a [S]> {
    clauses
        .iter()
        .filter(|c| !c.is_empty())
        .min_by_key(|c| clause_score(c, freq))
        .map(Vec::as_slice)
}

fn fixed_offset_prefix_len(elements: &[Elem]) -> usize {
    let mut len = 0usize;
    for k in 0..elements.len().min(16) {
        if k > 0 {
            let prev = &elements[k - 1];
            if prev.min != 1 || prev.max != 1 || prev.skip != 0 {
                break;
            }
        }
        len = k + 1;
    }
    len
}

fn elements_fixed_linear(elements: &[Elem]) -> bool {
    !elements.is_empty()
        && elements
            .iter()
            .all(|e| e.min == 1 && e.max == 1 && e.skip == 0 && !e.has_ref)
}

fn matcher_has_next_exc(matcher: &Matcher) -> bool {
    let has_next = |tm: &TokenMatcher| {
        tm.exceptions
            .iter()
            .any(|e| e.scope == ExceptionScope::Next)
    };
    match matcher {
        Matcher::One(m) => has_next(m),
        Matcher::Or(ms) | Matcher::And(ms) => ms.iter().any(has_next),
    }
}

fn elem_requires_sent_start(elem: &Elem) -> bool {
    if elem.min == 0 || elem.has_ref {
        return false;
    }
    first_exact_tags(elem).is_some_and(|tags| tags.len() == 1 && &*tags[0] == "SENT_START")
}

fn first_surface_words(elem: &Elem) -> Option<Vec<Box<str>>> {
    fn tok_words(m: &TokenMatcher) -> Option<&[String]> {
        (!m.negate && !m.inflected)
            .then_some(m.words.as_deref())
            .flatten()
    }
    if elem.min == 0 || elem.has_ref {
        return None;
    }
    match &elem.matcher {
        Matcher::One(m) => tok_words(m).map(|ws| ws.iter().map(|s| s.as_str().into()).collect()),
        Matcher::And(ms) => ms
            .iter()
            .filter_map(tok_words)
            .min_by_key(|ws| ws.len())
            .map(|ws| ws.iter().map(|s| s.as_str().into()).collect()),
        Matcher::Or(ms) => {
            if ms.is_empty() {
                return None;
            }
            let mut all: Vec<Box<str>> = Vec::new();
            for m in ms {
                for w in tok_words(m)? {
                    all.push(w.as_str().into());
                }
            }
            all.sort_unstable();
            all.dedup();
            Some(all)
        }
    }
}

fn first_lemma_words(elem: &Elem) -> Option<Vec<Box<str>>> {
    fn tok_lemmas(m: &TokenMatcher) -> Option<&[String]> {
        (!m.negate && m.inflected)
            .then_some(m.words.as_deref())
            .flatten()
    }
    if elem.min == 0 || elem.has_ref {
        return None;
    }
    match &elem.matcher {
        Matcher::One(m) => tok_lemmas(m).map(|ws| ws.iter().map(|s| s.as_str().into()).collect()),
        Matcher::And(ms) => ms
            .iter()
            .filter_map(tok_lemmas)
            .min_by_key(|ws| ws.len())
            .map(|ws| ws.iter().map(|s| s.as_str().into()).collect()),
        Matcher::Or(ms) => {
            if ms.is_empty() {
                return None;
            }
            let mut all: Vec<Box<str>> = Vec::new();
            for m in ms {
                for w in tok_lemmas(m)? {
                    all.push(w.as_str().into());
                }
            }
            all.sort_unstable();
            all.dedup();
            Some(all)
        }
    }
}

fn first_exact_tags(elem: &Elem) -> Option<Vec<Box<str>>> {
    fn tok_tags(m: &TokenMatcher) -> Option<Vec<&str>> {
        (!m.negate_pos)
            .then(|| m.postag.as_ref().and_then(TagMatch::exact_tags))
            .flatten()
    }
    if elem.min == 0 || elem.has_ref {
        return None;
    }
    match &elem.matcher {
        Matcher::One(m) => tok_tags(m).map(|ts| ts.into_iter().map(Into::into).collect()),
        Matcher::And(ms) => ms
            .iter()
            .filter_map(tok_tags)
            .min_by_key(Vec::len)
            .map(|ts| ts.into_iter().map(Into::into).collect()),
        Matcher::Or(ms) => {
            if ms.is_empty() {
                return None;
            }
            let mut all: Vec<Box<str>> = Vec::new();
            for m in ms {
                for t in tok_tags(m)? {
                    all.push(t.into());
                }
            }
            all.sort_unstable();
            all.dedup();
            Some(all)
        }
    }
}

fn first_tag_bytes(elem: &Elem) -> Option<u128> {
    if elem.min == 0 || elem.has_ref {
        return None;
    }
    let tok_bytes = |m: &TokenMatcher| -> Option<u128> {
        (!m.negate_pos)
            .then(|| m.postag.as_ref().and_then(TagMatch::first_bytes))
            .flatten()
    };
    match &elem.matcher {
        Matcher::One(m) => tok_bytes(m),
        Matcher::And(ms) => ms
            .iter()
            .filter_map(tok_bytes)
            .min_by_key(|mask| mask.count_ones()),
        Matcher::Or(ms) => {
            if ms.is_empty() {
                return None;
            }
            let mut mask = 0u128;
            for m in ms {
                mask |= tok_bytes(m)?;
            }
            (mask != 0).then_some(mask)
        }
    }
}

fn first_exact_chunks(elem: &Elem) -> Option<Vec<Box<str>>> {
    fn tok_chunks(m: &TokenMatcher) -> Option<Vec<&str>> {
        (!m.negate)
            .then(|| m.chunk.as_ref().and_then(|c| c.test.exact_tags()))
            .flatten()
    }
    if elem.min == 0 || elem.has_ref {
        return None;
    }
    match &elem.matcher {
        Matcher::One(m) => tok_chunks(m).map(|cs| cs.into_iter().map(Into::into).collect()),
        Matcher::And(ms) => {
            tok_chunks(ms.first()?).map(|cs| cs.into_iter().map(Into::into).collect())
        }
        Matcher::Or(ms) => {
            if ms.is_empty() {
                return None;
            }
            let mut all: Vec<Box<str>> = Vec::new();
            for m in ms {
                for c in tok_chunks(m)? {
                    if !all.iter().any(|existing| &**existing == c) {
                        all.push(c.into());
                    }
                }
            }
            Some(all)
        }
    }
}

impl CompiledRule {
    /// What a text must contain for this rule to match anywhere in it, as clauses that each
    /// need one of their words: for every element that must match at least once, the words its
    /// un-negated, non-`inflected` constraints accept ([`TokenMatcher::words`]; each constraint
    /// of an `<and>`, the union over an `<or>` whose alternatives all have words).
    fn required_words(elements: &[Elem]) -> Vec<Vec<String>> {
        let words = |m: &TokenMatcher| {
            (!m.negate && !m.inflected)
                .then(|| m.words.clone())
                .flatten()
        };
        let mut clauses: Vec<Vec<String>> = elements
            .iter()
            .filter(|e| e.min >= 1)
            .flat_map(|e| match &e.matcher {
                Matcher::One(m) => words(m).into_iter().collect::<Vec<_>>(),
                Matcher::And(ms) => ms.iter().filter_map(words).collect(),
                Matcher::Or(ms) => (!ms.is_empty())
                    .then(|| ms.iter().map(words).collect::<Option<Vec<_>>>())
                    .flatten()
                    .map(|alts| {
                        let mut all: Vec<String> = alts.into_iter().flatten().collect();
                        all.sort_unstable();
                        all.dedup();
                        all
                    })
                    .into_iter()
                    .collect(),
            })
            .collect();
        clauses.sort_unstable();
        clauses.dedup();
        clauses
    }

    fn required_lemmas(elements: &[Elem]) -> Vec<Vec<String>> {
        let lemmas = |m: &TokenMatcher| {
            (!m.negate && m.inflected)
                .then(|| m.words.clone())
                .flatten()
        };
        let mut clauses: Vec<Vec<String>> = elements
            .iter()
            .filter(|e| e.min >= 1)
            .flat_map(|e| match &e.matcher {
                Matcher::One(m) => lemmas(m).into_iter().collect::<Vec<_>>(),
                Matcher::And(ms) => ms.iter().filter_map(lemmas).collect(),
                Matcher::Or(ms) => (!ms.is_empty())
                    .then(|| ms.iter().map(lemmas).collect::<Option<Vec<_>>>())
                    .flatten()
                    .map(|alts| {
                        let mut all: Vec<String> = alts.into_iter().flatten().collect();
                        all.sort_unstable();
                        all.dedup();
                        all
                    })
                    .into_iter()
                    .collect(),
            })
            .collect();
        clauses.sort_unstable();
        clauses.dedup();
        clauses
    }

    fn required_tags(elements: &[Elem]) -> Vec<Vec<Box<str>>> {
        let tags = |m: &TokenMatcher| -> Option<Vec<Box<str>>> {
            (!m.negate_pos)
                .then(|| m.postag.as_ref().and_then(TagMatch::exact_tags))
                .flatten()
                .map(|ts| ts.into_iter().map(Into::into).collect())
        };
        let mut clauses: Vec<Vec<Box<str>>> = elements
            .iter()
            .filter(|e| e.min >= 1)
            .flat_map(|e| match &e.matcher {
                Matcher::One(m) => tags(m).into_iter().collect::<Vec<_>>(),
                Matcher::And(ms) => ms.iter().filter_map(tags).collect(),
                Matcher::Or(ms) => (!ms.is_empty())
                    .then(|| ms.iter().map(tags).collect::<Option<Vec<_>>>())
                    .flatten()
                    .map(|alts| {
                        let mut all: Vec<Box<str>> = alts.into_iter().flatten().collect();
                        all.sort_unstable();
                        all.dedup();
                        all
                    })
                    .into_iter()
                    .collect(),
            })
            .filter(|cl| !(cl.len() == 1 && &*cl[0] == "SENT_START"))
            .collect();
        clauses.sort_unstable();
        clauses.dedup();
        clauses
    }

    fn required_tag_bytes(elements: &[Elem]) -> Vec<u128> {
        let bytes = |m: &TokenMatcher| -> Option<u128> {
            (!m.negate_pos)
                .then(|| m.postag.as_ref().and_then(TagMatch::first_bytes))
                .flatten()
        };
        let mut masks: Vec<u128> = elements
            .iter()
            .filter(|e| e.min >= 1)
            .flat_map(|e| match &e.matcher {
                Matcher::One(m) => bytes(m).into_iter().collect::<Vec<_>>(),
                Matcher::And(ms) => ms.iter().filter_map(bytes).collect(),
                Matcher::Or(ms) => (!ms.is_empty())
                    .then(|| {
                        let mut msum = 0u128;
                        for m in ms {
                            msum |= bytes(m)?;
                        }
                        (msum != 0).then_some(msum)
                    })
                    .flatten()
                    .into_iter()
                    .collect(),
            })
            .collect();
        masks.sort_unstable();
        masks.dedup();
        masks
    }
}

/// One pattern element: a token matcher plus its `min`/`max`/`skip` quantifiers.
struct Elem {
    matcher: Matcher,
    min: usize,
    max: usize,
    skip: usize,
    /// The matcher holds a back-reference, so its outcome depends on the first matched token.
    has_ref: bool,
    /// Whether any constraint in this element has a `scope="next"` exception.
    has_next_exc: bool,
}

/// How a single token position is matched.
enum Matcher {
    /// A single `<token>` constraint.
    One(TokenMatcher),
    /// `<or>`: the position matches if **any** alternative matches.
    Or(Vec<TokenMatcher>),
    /// `<and>`: the position matches if **all** constraints hold on the token.
    And(Vec<TokenMatcher>),
}

/// A single token constraint: text and/or POS, with `inflected`/`negate`/exceptions.
struct TokenMatcher {
    text: Option<TextMatch>,
    postag: Option<TagMatch>,
    inflected: bool,
    negate: bool,
    /// `negate_pos`: invert the POS test.
    negate_pos: bool,
    /// `spacebefore`: `Some(true)` requires whitespace before the token, `Some(false)` forbids it,
    /// `None` ignores it (the default). Checked against the gap between adjacent token spans.
    space_before: Option<bool>,
    exceptions: Vec<TokenMatcher>,
    /// The case-folded words the text test accepts, when it accepts only a known list: a literal,
    /// or a regex that is a plain alternation of words (see [`word_list`]). `None` otherwise, and
    /// for exceptions, which never make a word required.
    words: Option<Vec<String>>,
    /// Which token this matcher is checked against when it is an exception (`scope` attribute).
    scope: ExceptionScope,
    /// `chunk`/`chunk_re`; checked per position by [`Matcher::matches`], as LT does.
    chunk: Option<ChunkTest>,
}

/// A compiled `chunk` (exact) or `chunk_re` (a regex matching a whole chunk tag).
struct ChunkTest {
    test: TagMatch,
    /// The attribute as written: later members of an `<and>` compare it as a literal.
    tag: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TextPred {
    AllAsciiDigits,
    AsciiDigits1To2,
    HasAsciiAlnumCi,
    HasAsciiAlphaCi,
    StartsWithAsciiUpper { min_chars: usize },
    StartsWithDeUpper { min_chars: usize },
    StartsWithDeLower,
    AsciiTitleCase { min_lower: usize },
    AllAsciiLower,
    AllAsciiUpper,
}

enum TextMatch {
    Literal {
        value: Box<str>,
        folded: Box<str>,
        case_sensitive: bool,
        ascii_only: bool,
    },
    WordSet {
        words: Box<[Box<str>]>,
        set: Option<FxHashSet<Box<str>>>,
        case_sensitive: bool,
        ascii_only: bool,
    },
    Pred(TextPred),
    Regex(TextRegex),
    /// The text of another matched token (`<match no>` in a token), known only while matching.
    BackRef(Box<CompiledBackRef>),
}

/// A token whose text is built from another matched token's (see [`BackRef`]).
struct CompiledBackRef {
    /// LT's token string with the `\N` placeholder still in it.
    template: String,
    /// The placeholder: `\` and the referenced offset.
    placeholder: String,
    /// The referenced token's offset from the first matched one.
    no: usize,
    /// `regexp="yes"`: the substituted string is a regex.
    regexp: bool,
    case_sensitive: bool,
    case: Case,
    transform: Option<(TextRegex, String)>,
    synth: Option<CompiledSynth>,
}

/// What a back-reference needs besides the token it is tested on: where the match began, and the
/// synthesizer for `postag`.
#[derive(Clone, Copy)]
struct RefCtx<'a> {
    /// Index of the first token the match has captured so far (LT `firstMatchToken`).
    first: Option<usize>,
    synth: Option<&'a dyn Synthesizer>,
}

impl RefCtx<'_> {
    /// For matchers that cannot hold a back-reference (exceptions, disambiguation).
    const NONE: RefCtx<'static> = RefCtx {
        first: None,
        synth: None,
    };
}

impl CompiledBackRef {
    /// The token's text for this match: LT's `PatternToken.doCompile` (v6.8) replaces the
    /// placeholder with `MatchState.toTokenString` of the token `first + no`; where that token does
    /// not exist (`PatternTokenMatcher.resolveReference`, `refPos < tokens.length`) the
    /// placeholder stays in the text and so matches nothing, but is not a wildcard.
    fn resolve(&self, tokens: &[Token], ctx: &RefCtx<'_>) -> String {
        let Some(token) = ctx
            .first
            .and_then(|first| tokens.get(first.checked_add(self.no)?))
        else {
            return self.template.clone();
        };
        let surface = token.text.as_str();
        // `MatchState.toFinalString(null)`: a `postag` replaces the text by the synthesized forms
        // (or the surface where there is no synthesizer); else `regexp_replace` runs on the surface.
        let forms: Vec<String> = match (&self.synth, ctx.synth) {
            (Some(_), None) => vec![apply_case(surface, self.case, surface)],
            (Some(synth), Some(sy)) => synth
                .forms(sy, token)
                .unwrap_or_default()
                .iter()
                .map(|f| apply_case(f, self.case, surface))
                .collect(),
            (None, _) => {
                let replaced = match &self.transform {
                    Some((re, rep)) => re.replace_all(surface, rep),
                    None => surface.to_owned(),
                };
                vec![apply_case(&replaced, self.case, surface)]
            }
        };
        // `PatternToken.normalizeTextPattern` trims the result.
        self.template
            .replace(&self.placeholder, &forms.join("|"))
            .trim()
            .to_owned()
    }

    /// Whether the token text `subject` matches the resolved `text`. An empty text sets no text
    /// test in LT (`PatternToken.setTextMatcher`), so the caller treats it like a missing one.
    fn accepts(&self, text: &str, subject: &str, negate: bool) -> bool {
        if self.regexp {
            let prefix = if self.case_sensitive { "" } else { "(?i)" };
            let translated = crate::java_regex::translate(text);
            // A surface that is not a valid regex makes LT throw; here the token matches nothing.
            crate::regex_cache::compile(&format!("{prefix}^(?:{translated})$"))
                .is_some_and(|re| re.is_match(subject) != negate)
        } else {
            eq(subject, text, self.case_sensitive) != negate
        }
    }
}

enum TagMatch {
    Literal(Box<str>),
    Prefix(Box<str>),
    PrefixNonEmpty(Box<str>),
    Contains(Box<str>),
    OneOf(Box<[Box<str>]>),
    PrefixOneOf(Box<[Box<str>]>),
    Mixed {
        exact: Box<[Box<str>]>,
        prefixes: Box<[Box<str>]>,
    },
    Regex {
        re: Arc<Regex>,
        leading_byte: Option<u8>,
    },
}

fn tag_first_byte_mask(tags: &[Box<str>]) -> Option<u128> {
    let mut mask = 0u128;
    for t in tags {
        let &b = t.as_bytes().first()?;
        if b >= 128 {
            return None;
        }
        mask |= 1u128 << b;
    }
    (mask != 0).then_some(mask)
}

impl TagMatch {
    /// Whether this matcher accepts the POS `tag`.
    #[inline]
    fn matches(&self, tag: &str) -> bool {
        match self {
            Self::Literal(p) => tag == &**p,
            Self::Prefix(p) => tag.starts_with(&**p),
            Self::PrefixNonEmpty(p) => tag.len() > p.len() && tag.starts_with(&**p),
            Self::Contains(p) => tag.contains(&**p),
            Self::OneOf(ps) => ps.iter().any(|p| tag == &**p),
            Self::PrefixOneOf(ps) => ps.iter().any(|p| tag.starts_with(&**p)),
            Self::Mixed { exact, prefixes } => {
                exact.iter().any(|p| tag == &**p) || prefixes.iter().any(|p| tag.starts_with(&**p))
            }
            Self::Regex { re, leading_byte } => {
                if let Some(b) = leading_byte {
                    if tag.as_bytes().first() != Some(b) {
                        return false;
                    }
                }
                re.is_match(tag)
            }
        }
    }

    #[inline]
    fn is_cheap(&self) -> bool {
        !matches!(self, Self::Regex { .. })
    }

    fn exact_tags(&self) -> Option<Vec<&str>> {
        match self {
            Self::Literal(p) => Some(vec![p.as_ref()]),
            Self::OneOf(ps) => Some(ps.iter().map(AsRef::as_ref).collect()),
            _ => None,
        }
    }

    fn first_bytes(&self) -> Option<u128> {
        match self {
            Self::Literal(p) | Self::Prefix(p) | Self::PrefixNonEmpty(p) => p
                .as_bytes()
                .first()
                .copied()
                .filter(|&b| b < 128)
                .map(|b| 1u128 << b),
            Self::OneOf(ps) | Self::PrefixOneOf(ps) => tag_first_byte_mask(ps),
            Self::Mixed { exact, prefixes } => {
                Some(tag_first_byte_mask(exact)? | tag_first_byte_mask(prefixes)?)
            }
            Self::Contains(_) => None,
            Self::Regex { leading_byte, .. } => {
                leading_byte.filter(|&b| b < 128).map(|b| 1u128 << b)
            }
        }
    }
}

/// Compile a rule, or `None` if it cannot be matched faithfully (unsupported construct, no
/// suggestions, empty pattern, or an uncompilable main regex).
fn compile_rule(r: &Rule, synthesis: bool) -> Option<CompiledRule> {
    // A `<filter>` we implement runs on the match; any other one makes the rule unmatchable.
    let mut filter = None;
    for c in &r.pattern {
        if let Construct::Opaque { class, args } = c {
            if CompiledFilter::requires_synthesizer(class) && !synthesis {
                return None;
            }
            filter = Some(CompiledFilter::compile(class, args, synthesis)?);
        }
    }
    // Compile suggestions up front (pre-compiling regex transforms); a rule with no renderable
    // suggestion cannot produce a correction, so skip it, unless its filter makes the suggestions.
    let suggestions = if r.suggestions.is_empty()
        && filter
            .as_ref()
            .is_some_and(CompiledFilter::supplies_suggestions)
    {
        Vec::new()
    } else {
        compile_suggestions(&r.suggestions, synthesis)?
    };
    let (elements, marker, unifications) = compile_pattern_constructs(&r.pattern, true)?;
    // Compile antipatterns; drop (rather than skip the rule for) any that cannot be matched —
    // a missing antipattern only costs precision, whereas dropping the rule costs recall.
    let antipatterns = r
        .antipatterns
        .iter()
        .filter_map(|ap| compile_antipattern(ap))
        .collect();
    Some(CompiledRule {
        id: r.id.clone(),
        priority: r.priority,
        order: 0,
        required: CompiledRule::required_words(&elements),
        required_lemmas: CompiledRule::required_lemmas(&elements),
        required_tags: CompiledRule::required_tags(&elements),
        required_tag_bytes: CompiledRule::required_tag_bytes(&elements),
        is_fixed_linear: elements_fixed_linear(&elements),
        first_sent_start: elem_requires_sent_start(&elements[0]),
        first_tag_mask: first_tag_bytes(&elements[0]).unwrap_or(0),
        message: r.message.clone(),
        elements,
        marker,
        unifications,
        suggestions,
        antipatterns,
        adjust_case: preserves_case(&r.suggestions),
        filter,
    })
}

/// Pre-compile a rule's suggestion templates, or `None` if none render — a rule with no renderable
/// correction cannot produce a fix, so the caller skips it.
///
/// The result keeps the IR's indices (`None` where a template cannot render), since a message names
/// its inline suggestions by index.
fn compile_suggestions(
    suggestions: &[IrSuggestion],
    synthesis: bool,
) -> Option<Vec<Option<CompiledSuggestion>>> {
    if suggestions.is_empty() {
        return Some(Vec::new());
    }
    let compiled: Vec<Option<CompiledSuggestion>> = suggestions
        .iter()
        .map(|s| compile_suggestion(s, synthesis))
        .collect();
    compiled.iter().any(Option::is_some).then_some(compiled)
}

/// Pre-compile a suggestion's parts (compiling any `regexp_replace`); `None` if a transform regex
/// or an unknown part makes it unrenderable.
/// `synthesis` says whether the matcher has a synthesizer for `<match postag=…>` parts.
fn compile_suggestion(s: &IrSuggestion, synthesis: bool) -> Option<CompiledSuggestion> {
    let mut parts = Vec::new();
    for p in &s.parts {
        match p {
            SugPart::Text(t) => parts.push(CompiledPart::Text(t.clone())),
            SugPart::Token {
                no,
                case,
                transform,
                text,
                suppress_misspelled,
            } => {
                parts.push(compile_token_part(
                    *no,
                    *case,
                    transform.as_ref(),
                    text.as_deref(),
                    *suppress_misspelled,
                )?);
            }
            SugPart::Synth {
                no,
                case,
                transform,
                postag,
                postag_regexp,
                postag_replace,
                lemma,
                suppress_misspelled,
            } => {
                if synthesis {
                    parts.push(CompiledPart::Synth {
                        no: *no,
                        case: *case,
                        synth: CompiledSynth::new(
                            postag,
                            *postag_regexp,
                            postag_replace.as_deref(),
                            lemma.as_deref(),
                            *suppress_misspelled,
                        )?,
                    });
                } else if postag_replace.is_some() {
                    // Without a synthesizer LT copies the matched token (`MatchState.toFinalString`,
                    // line 232); this matcher always dropped a suggestion that needed `postag_replace`.
                    return None;
                } else {
                    parts.push(compile_token_part(
                        *no,
                        *case,
                        transform.as_ref(),
                        None,
                        *suppress_misspelled,
                    )?);
                }
            }
            SugPart::Skipped { no, following } => parts.push(CompiledPart::Skipped {
                no: *no,
                following: *following,
            }),
            _ => return None,
        }
    }
    Some(CompiledSuggestion { parts })
}

/// A copy of the Nth matched token's surface (or fixed `text`), with its `regexp_replace` compiled.
fn compile_token_part(
    no: usize,
    case: Case,
    transform: Option<&(String, String)>,
    text: Option<&str>,
    suppress_misspelled: bool,
) -> Option<CompiledPart> {
    let regex = match transform {
        Some((m, r)) => {
            let re = crate::lookaround::compile(&crate::java_regex::translate(m))?;
            let rep = crate::java_regex::translate_replacement(r, re.group_count());
            Some((re, rep))
        }
        None => None,
    };
    Some(CompiledPart::Token {
        no,
        case,
        regex,
        text: text.map(str::to_owned),
        suppress_misspelled,
    })
}

/// A compiled rule-level `<regexp>` rule, matched as a regex over the sentence text.
struct CompiledRegexpRule {
    id: String,
    /// [`rlt_ir::Rule::priority`].
    priority: i32,
    /// One more than the rule's index in the rule list: LT runs its rules in this order, after
    /// its Java rules (order 0).
    order: usize,
    message: String,
    regex: TextRegex,
    /// `RegexAntiPatternFilter`: matches here that overlap a match of one of these are dropped.
    anti: Vec<TextRegex>,
    mark: Option<usize>,
    /// Indexed like the IR rule's suggestions; `None` where a template cannot render.
    suggestions: Vec<Option<CompiledSuggestion>>,
}

impl CompiledRegexpRule {
    /// Append a diagnostic for each regex match over `text`.
    /// Each is paired with the rule's [`CompiledRegexpRule::order`].
    fn diagnostics(
        &self,
        text: &str,
        sent_starts: &[usize],
        lexicon: Option<&dyn Lexicon>,
        out: &mut Vec<(usize, Diagnostic)>,
    ) {
        let caps_list = self.regex.all_captures(text);
        if caps_list.is_empty() {
            return;
        }
        // LT's filter drops a match that touches (even at one end) a match of an antipattern.
        let anti: Vec<(usize, usize)> = if self.anti.is_empty() {
            Vec::new()
        } else {
            self.anti
                .iter()
                .flat_map(|re| re.all_captures(text))
                .filter_map(|g| g.span(0))
                .collect()
        };
        for caps in caps_list {
            let Some((m_start, m_end)) = self
                .mark
                .and_then(|g| caps.span(g))
                .or_else(|| caps.span(0))
            else {
                continue;
            };
            let touches = |at: usize| anti.iter().any(|&(s, e)| s <= at && e >= at);
            if touches(m_end) || touches(m_start) {
                continue;
            }
            let start_upper = caps.span(0).is_some_and(|(s, _)| {
                sent_starts.binary_search(&s).is_ok()
                    && text
                        .get(s..)
                        .and_then(|rest| rest.chars().next())
                        .is_some_and(char::is_uppercase)
            });
            let rendered: Vec<Vec<String>> = self
                .suggestions
                .iter()
                .map(|s| {
                    s.as_ref()
                        .and_then(|s| render_regexp_suggestion(s, &caps, lexicon))
                        .map(|r| {
                            if start_upper {
                                crate::capitalize_first(&r)
                            } else {
                                r
                            }
                        })
                        .into_iter()
                        .collect()
                })
                .collect();
            let suggestions =
                dedup_suggestions(rendered.iter().zip(&self.suggestions).map(|(r, t)| {
                    (
                        r.as_slice(),
                        t.as_ref().is_some_and(CompiledSuggestion::deletes),
                    )
                }));
            if suggestions.is_empty() && !self.suggestions.is_empty() {
                continue;
            }
            out.push((
                self.order,
                Diagnostic {
                    span: Span {
                        start: m_start,
                        end: m_end,
                    },
                    code: self.id.clone(),
                    message: render_message(&self.message, &rendered, |n| {
                        caps.get(n).map(str::to_owned)
                    }),
                    suggestions,
                    source: Source::Grammar,
                    priority: self.priority,
                },
            ));
        }
    }
}

/// Strip `(?=...)`, `(?!...)`, `(?<=...)`, `(?<!...)` assertions from a translated regex so a
/// backtracking pattern can participate in a fast `RegexSet` prefilter. Returns `None` on
/// backreferences, unbalanced brackets, or quantified look-arounds.
fn strip_lookarounds(src: &str) -> Option<String> {
    let b = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    let mut copy_from = 0usize;
    let mut in_class = false;
    while i < b.len() {
        if b[i] == b'\\' {
            let next = *b.get(i + 1)?;
            if !in_class && next.is_ascii_digit() && next != b'0' {
                return None;
            }
            i += 2;
            continue;
        }
        if in_class {
            if b[i] == b']' {
                in_class = false;
            }
            i += 1;
            continue;
        }
        match b[i] {
            b'[' => {
                in_class = true;
                i += 1;
            }
            b'(' if b[i..].starts_with(b"(?=")
                || b[i..].starts_with(b"(?!")
                || b[i..].starts_with(b"(?<=")
                || b[i..].starts_with(b"(?<!") =>
            {
                out.push_str(&src[copy_from..i]);
                let skip = if b[i..].starts_with(b"(?<") { 4 } else { 3 };
                let close = find_closing_paren(b, i + skip)?;
                if matches!(b.get(close + 1), Some(b'?' | b'*' | b'+' | b'{')) {
                    return None;
                }
                i = close + 1;
                copy_from = i;
            }
            _ => i += 1,
        }
    }
    if in_class {
        return None;
    }
    out.push_str(&src[copy_from..]);
    (!out.is_empty()).then_some(out)
}

/// Compile a rule whose pattern is a rule-level `<regexp>`; `None` if the regex does not compile or
/// no suggestion renders. Also returns a linear regex source for `RegexSet` prefiltering (exact
/// for `TextRegex::Linear`, or look-around-stripped when valid for `TextRegex::Backtracking`).
fn compile_regexp_rule(r: &Rule) -> Option<(CompiledRegexpRule, Option<String>)> {
    let (pattern, mark, case_sensitive) = r.pattern.iter().find_map(|c| match c {
        Construct::Regexp {
            pattern,
            mark,
            case_sensitive,
        } => Some((pattern, *mark, *case_sensitive)),
        _ => None,
    })?;
    let src = if case_sensitive {
        pattern.clone()
    } else {
        format!("(?i){pattern}")
    };
    let translated = crate::java_regex::translate(&src);
    let regex = crate::lookaround::compile(&translated)?;
    let prefilter_src = match regex {
        TextRegex::Linear(_) => Some(translated.into_owned()),
        TextRegex::Backtracking(_) => {
            strip_lookarounds(&translated).filter(|s| crate::regex_cache::compile(s).is_some())
        }
    };
    let anti = regexp_anti_patterns(&r.pattern)?;
    // Capture groups carry no tags, so there is nothing to synthesize from.
    let suggestions = compile_suggestions(&r.suggestions, false)?;
    Some((
        CompiledRegexpRule {
            id: r.id.clone(),
            priority: r.priority,
            order: 0,
            message: r.message.clone(),
            regex,
            anti,
            mark,
            suggestions,
        },
        prefilter_src,
    ))
}

/// The antipatterns of a regexp rule's `RegexAntiPatternFilter` (LT v6.8,
/// `RegexAntiPatternFilter.java`: `args="antipatterns:p1|p2"`, each a Java regex with no spaces),
/// empty for a rule without a filter; `None` for a filter this matcher does not implement or a
/// pattern it cannot compile, which makes the rule unmatchable.
fn regexp_anti_patterns(pattern: &[Construct]) -> Option<Vec<TextRegex>> {
    let mut anti = Vec::new();
    for c in pattern {
        let Construct::Opaque { class, args } = c else {
            continue;
        };
        if class != "org.languagetool.rules.patterns.RegexAntiPatternFilter" {
            return None;
        }
        let list = args.trim().strip_prefix("antipatterns:")?;
        for p in list.split('|') {
            anti.push(crate::lookaround::compile(&crate::java_regex::translate(
                p,
            ))?);
        }
    }
    Some(anti)
}

/// Render a suggestion against regex capture groups (`<match no="N">` / `\N` → group N).
fn render_regexp_suggestion(
    sug: &CompiledSuggestion,
    caps: &Groups<'_>,
    lexicon: Option<&dyn Lexicon>,
) -> Option<String> {
    let mut out = String::new();
    for part in &sug.parts {
        match part {
            CompiledPart::Text(t) => out.push_str(t),
            CompiledPart::Token {
                no,
                case,
                regex,
                text: fixed,
                suppress_misspelled,
            } => {
                // A group that took no part renders as "" (`RegexPatternRule`, v6.8 lines
                // 169-172); a number past the regex's groups has nothing to render.
                if *no >= caps.len() {
                    return None;
                }
                let surface = caps.get(*no).unwrap_or("");
                let base = fixed.as_deref().unwrap_or(surface);
                let transformed = match regex {
                    Some((re, rep)) => re.replace_all(base, rep),
                    None => base.to_owned(),
                };
                let copy = apply_case(&transformed, *case, surface);
                if *suppress_misspelled
                    && lexicon.is_some_and(|lex| lex.word_tags(&copy).is_empty())
                {
                    return None;
                }
                out.push_str(&copy);
            }
            // Never compiled for a rule matched over text (compiled without synthesis).
            CompiledPart::Synth { .. } => return None,
            // A regex match has no pattern elements, so nothing was skipped.
            CompiledPart::Skipped { .. } => {}
        }
    }
    Some(out)
}

/// Collect rendered suggestion strings into [`Suggestion`]s, dropping duplicates (order-preserving)
/// — the same templates can render to the same correction — and empties, except those of a
/// template that is empty on purpose: `<suggestion></suggestion>` offers to delete the marked text
/// (LT keeps it as a suggestion with no replacement text), whereas a template whose references
/// render nothing has no correction to offer.
fn dedup_suggestions<'a>(rendered: impl Iterator<Item = (&'a [String], bool)>) -> Vec<Suggestion> {
    let mut seen: Vec<String> = Vec::new();
    let mut out = Vec::new();
    for (forms, deletes) in rendered {
        for rep in forms {
            if (rep.is_empty() && !deletes) || seen.contains(rep) {
                continue;
            }
            seen.push(rep.clone());
            out.push(Suggestion {
                replacement: rep.clone(),
            });
        }
    }
    out
}

struct CompiledAntiPattern {
    elements: Vec<Elem>,
    marker: Option<(usize, usize)>,
    unifications: Vec<CompiledUnifyBlock>,
    is_fixed_linear: bool,
}

/// Compile a construct list (antipattern body) into matchable elements, optional `<marker>` range,
/// and `<unify>` blocks; `None` if it contains an unsupported construct or an uncompilable regex
/// (so it cannot suppress).
fn compile_antipattern(constructs: &[Construct]) -> Option<CompiledAntiPattern> {
    let (elements, marker, unifications) = compile_pattern_constructs(constructs, false)?;
    let is_fixed_linear = elements_fixed_linear(&elements);
    Some(CompiledAntiPattern {
        elements,
        marker,
        unifications,
        is_fixed_linear,
    })
}

struct UnifyFrame {
    elem_start: usize,
    negate: bool,
    features: Vec<Vec<TokenMatcher>>,
    ignored: Vec<usize>,
}

type CompiledPatternParts = (Vec<Elem>, Option<(usize, usize)>, Vec<CompiledUnifyBlock>);

/// Compile a construct sequence (a rule's pattern, a disambig pattern, or an antipattern) into
/// matchable elements, optional `<marker>` range, and `<unify>` blocks.
fn compile_pattern_constructs(
    constructs: &[Construct],
    allow_opaque: bool,
) -> Option<CompiledPatternParts> {
    let mut elements = Vec::new();
    let mut marker_start = None;
    let mut marker = None;
    let mut unify_stack: Vec<UnifyFrame> = Vec::new();
    let mut unifications = Vec::new();
    let mut ignore_depth = 0usize;

    for c in constructs {
        match c {
            Construct::MarkerStart => marker_start = Some(elements.len()),
            Construct::MarkerEnd => marker = marker_start.map(|s| (s, elements.len())),
            Construct::UnifyStart { negate, features } => {
                if features.is_empty() {
                    return None;
                }
                let mut compiled_feats = Vec::with_capacity(features.len());
                let mut total = 1usize;
                for f in features {
                    let equivs: Vec<TokenMatcher> = f
                        .equivalences
                        .iter()
                        .map(|(_, tp)| compile_token(tp))
                        .collect::<Option<_>>()?;
                    if equivs.is_empty() {
                        return None;
                    }
                    total = total.checked_mul(equivs.len())?;
                    compiled_feats.push(equivs);
                }
                if total > 4096 {
                    return None;
                }
                unify_stack.push(UnifyFrame {
                    elem_start: elements.len(),
                    negate: *negate,
                    features: compiled_feats,
                    ignored: Vec::new(),
                });
            }
            Construct::UnifyEnd => {
                let frame = unify_stack.pop()?;
                unifications.push(CompiledUnifyBlock {
                    elem_start: frame.elem_start,
                    elem_end: elements.len(),
                    ignored: frame.ignored,
                    negate: frame.negate,
                    features: frame.features,
                });
            }
            Construct::UnifyIgnoreStart => ignore_depth += 1,
            Construct::UnifyIgnoreEnd => ignore_depth = ignore_depth.saturating_sub(1),
            Construct::Token(_) | Construct::RefToken(_) | Construct::Or(_) | Construct::And(_) => {
                let elem_idx = elements.len();
                elements.push(compile_construct(c)?);
                if ignore_depth > 0 {
                    for frame in &mut unify_stack {
                        frame.ignored.push(elem_idx);
                    }
                }
            }
            Construct::Opaque { .. } if allow_opaque => {}
            _ => return None,
        }
    }
    if !unify_stack.is_empty() || elements.is_empty() {
        return None;
    }
    Some((elements, marker, unifications))
}

/// Compile a construct list (antipattern body) into a [`CompiledPattern`]; `None` if it contains
/// an unsupported construct or an uncompilable regex (so it cannot suppress).
fn compile_elements(constructs: &[Construct]) -> Option<Vec<Elem>> {
    compile_pattern_constructs(constructs, false).map(|(elements, _, _)| elements)
}

/// Compile a single-position construct (`<token>`/`<or>`/`<and>`) into an [`Elem`]; `None` if a
/// regex fails to compile. Group elements (`<or>`/`<and>`) occupy exactly one token position.
fn compile_construct(c: &Construct) -> Option<Elem> {
    let (matcher, quant) = match c {
        Construct::Token(t) => (Matcher::One(compile_token(t)?), Some(t)),
        Construct::RefToken(r) => (Matcher::One(compile_ref_token(r)?), Some(&r.token)),
        // An `<and>`/`<or>` group is its first token with the others attached
        // (`XMLRuleHandler`, v6.8 lines 628-638, which rejects quantifiers on the others), so the
        // first token's `min`/`max`/`skip` are the group's.
        Construct::Or(alts) => (
            Matcher::Or(alts.iter().map(compile_token).collect::<Option<_>>()?),
            alts.first(),
        ),
        Construct::And(alts) => (
            Matcher::And(alts.iter().map(compile_token).collect::<Option<_>>()?),
            alts.first(),
        ),
        _ => return None,
    };
    let (min, max, skip) = quant.map_or((1, 1, 0), quantifiers);
    let has_ref =
        matches!(&matcher, Matcher::One(m) if matches!(m.text, Some(TextMatch::BackRef(_))));
    let has_next_exc = matcher_has_next_exc(&matcher);
    Some(Elem {
        matcher,
        min,
        max,
        skip,
        has_ref,
        has_next_exc,
    })
}

/// The `min`/`max`/`skip` quantifiers of a token (unbounded `-1` capped at [`UNBOUNDED_CAP`]).
fn quantifiers(t: &TokenPat) -> (usize, usize, usize) {
    let min = usize::try_from(t.min.unwrap_or(1)).unwrap_or(1);
    let max = match t.max {
        Some(-1) => UNBOUNDED_CAP,
        Some(m) => usize::try_from(m).unwrap_or(1).max(min),
        None => min.max(1),
    };
    let skip = match t.skip {
        Some(-1) => UNBOUNDED_CAP,
        Some(s) => usize::try_from(s).unwrap_or(0),
        None => 0,
    };
    (min, max, skip)
}

/// Compile a [`TokenPat`] into a single [`TokenMatcher`]; `None` if a regex does not compile.
fn compile_token(t: &TokenPat) -> Option<TokenMatcher> {
    let (text, postag) = compile_constraint(
        t.text.as_deref(),
        t.postag.as_deref(),
        t.regexp,
        t.postag_regexp,
        t.case_sensitive,
    )?;
    token_matcher(t, text, postag)
}

/// A [`TokenMatcher`] from `t`'s other attributes and its already compiled text and POS tests;
/// `None` if its `chunk_re` is not a valid regex.
fn token_matcher(
    t: &TokenPat,
    text: Option<TextMatch>,
    postag: Option<TagMatch>,
) -> Option<TokenMatcher> {
    let chunk = match t.chunk.as_deref() {
        Some(c) => Some(ChunkTest {
            test: compile_tag_match(&c.tag, c.regexp)?,
            tag: c.tag.clone(),
        }),
        None => None,
    };
    // Exceptions: drop any whose regex fails to compile rather than discard the whole rule.
    let exceptions = t.exceptions.iter().filter_map(compile_exception).collect();
    // Only a text test compiled from `t.text` itself: a back-reference's template is no word.
    let words = match &text {
        Some(TextMatch::Literal { folded, .. }) => {
            (!folded.is_empty()).then(|| vec![(**folded).to_owned()])
        }
        Some(TextMatch::WordSet {
            words,
            case_sensitive,
            ..
        }) => {
            if *case_sensitive {
                let mut folded: Vec<String> = words
                    .iter()
                    .map(|w| crate::fold_case(w).collect())
                    .collect();
                folded.sort_unstable();
                folded.dedup();
                Some(folded)
            } else {
                Some(words.iter().map(|w| (**w).to_owned()).collect())
            }
        }
        Some(TextMatch::Regex(_)) => t
            .text
            .as_deref()
            .and_then(|s| word_list(s, t.regexp, t.case_sensitive)),
        _ => None,
    };
    Some(TokenMatcher {
        text,
        postag,
        inflected: t.inflected,
        negate: t.negate,
        negate_pos: t.negate_pos,
        space_before: t.space_before,
        exceptions,
        words,
        scope: ExceptionScope::Current,
        chunk,
    })
}

/// The case-folded words a text test accepts, if it accepts only a fixed list of them: a literal,
/// or a regex that is an alternation of plain words (`a|an`, `(?:für|über)`), matched whole as
/// every token regex is.
///
/// A case-insensitive regex folds with Unicode's simple case folding, the literal and the token
/// with [`crate::fold_case`]; those agree on ASCII and Latin-1 letters except that the regex also
/// matches `ſ` for `s`, which the caller accounts for. Words with other letters are not listed for
/// a case-insensitive regex (`σ` would also match `ς`, which lower-cases to itself).
fn word_list(text: &str, regexp: bool, case_sensitive: bool) -> Option<Vec<String>> {
    if text.is_empty() {
        return None;
    }
    if !regexp {
        return Some(vec![crate::fold_case(text).collect()]);
    }
    let inner = strip_balanced_outer_group(text);
    let plain = |c: char| {
        matches!(c, '\'' | '’' | '-')
            || c.is_ascii_alphanumeric()
            || (case_sensitive && c.is_alphanumeric())
            || (('\u{c0}'..='\u{ff}').contains(&c) && c != '×' && c != '÷')
    };
    let mut words: Vec<String> = inner
        .split('|')
        .map(|w| (!w.is_empty() && w.chars().all(plain)).then(|| crate::fold_case(w).collect()))
        .collect::<Option<_>>()?;
    words.sort_unstable();
    words.dedup();
    Some(words)
}

/// Compile a [`RefToken`]: its text is the back-reference, so only the POS test is compiled here.
fn compile_ref_token(r: &RefToken) -> Option<TokenMatcher> {
    let t = &r.token;
    let (_, postag) = compile_constraint(
        None,
        t.postag.as_deref(),
        t.regexp,
        t.postag_regexp,
        t.case_sensitive,
    )?;
    let text = TextMatch::BackRef(Box::new(compile_back_ref(t, &r.back_ref)?));
    token_matcher(t, Some(text), postag)
}

/// Compile a token's [`BackRef`]; `None` if one of its regexes does not compile.
fn compile_back_ref(t: &TokenPat, b: &BackRef) -> Option<CompiledBackRef> {
    let transform = match &b.transform {
        Some((m, r)) => {
            let re = crate::lookaround::compile(&crate::java_regex::translate(m))?;
            let rep = crate::java_regex::translate_replacement(r, re.group_count());
            Some((re, rep))
        }
        None => None,
    };
    let synth = match &b.synth {
        Some(s) => Some(CompiledSynth::new(
            &s.postag,
            s.postag_regexp,
            s.postag_replace.as_deref(),
            None,
            false,
        )?),
        None => None,
    };
    let template = t.text.clone().unwrap_or_default();
    Some(CompiledBackRef {
        placeholder: format!("\\{}", b.no),
        template,
        no: b.no,
        regexp: t.regexp,
        case_sensitive: t.case_sensitive,
        case: b.case,
        transform,
        synth,
    })
}

fn compile_exception(e: &ExceptionPat) -> Option<TokenMatcher> {
    let (text, postag) = compile_constraint(
        e.text.as_deref(),
        e.postag.as_deref(),
        e.regexp,
        e.postag_regexp,
        e.case_sensitive,
    )?;
    Some(TokenMatcher {
        text,
        postag,
        inflected: e.inflected,
        negate: e.negate,
        negate_pos: e.negate_pos,
        space_before: e.space_before,
        exceptions: Vec::new(),
        words: None,
        scope: e.scope,
        chunk: None,
    })
}

fn compile_literal_text(s: &str, case_sensitive: bool) -> TextMatch {
    let folded: Box<str> = crate::fold_case(s).collect::<String>().into_boxed_str();
    TextMatch::Literal {
        value: s.into(),
        folded,
        case_sensitive,
        ascii_only: s.is_ascii(),
    }
}

fn ends_with_unescaped_char(s: &str, target: u8) -> bool {
    let b = s.as_bytes();
    if b.last() != Some(&target) {
        return false;
    }
    let mut backslashes = 0usize;
    let mut i = b.len() - 1;
    while i > 0 {
        i -= 1;
        if b[i] == b'\\' {
            backslashes += 1;
        } else {
            break;
        }
    }
    backslashes % 2 == 0
}

fn has_unescaped_top_level_pipe(s: &str) -> bool {
    let b = s.as_bytes();
    let mut paren = 0usize;
    let mut in_class = false;
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\\' {
            i += 2;
            continue;
        }
        if in_class {
            if b[i] == b']' {
                in_class = false;
            }
        } else {
            match b[i] {
                b'[' => in_class = true,
                b'(' => paren += 1,
                b')' => paren = paren.saturating_sub(1),
                b'|' if paren == 0 => return true,
                _ => {}
            }
        }
        i += 1;
    }
    false
}

/// Strip redundant outer `^`/`$` anchors (when `strip_anchors`) and balanced outer `(...)` / `(?:...)`
/// groups only when the group spans the entire slice (never closes before the last byte).
fn strip_outer_groups(mut s: &str, strip_anchors: bool) -> &str {
    loop {
        let before = s;
        if strip_anchors {
            if let Some(rest) = s.strip_prefix('^') {
                s = rest;
            }
            if ends_with_unescaped_char(s, b'$') {
                s = &s[..s.len() - 1];
            }
        }
        let bytes = s.as_bytes();
        let start_skip = if bytes.starts_with(b"(?:") {
            3
        } else {
            usize::from(bytes.starts_with(b"(") && bytes.get(1) != Some(&b'?'))
        };
        if start_skip > 0 && ends_with_unescaped_char(s, b')') {
            let mut paren = 0usize;
            let mut in_class = false;
            let mut closes_at_end = true;
            let mut i = 0;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if in_class {
                    if bytes[i] == b']' {
                        in_class = false;
                    }
                } else {
                    match bytes[i] {
                        b'[' => in_class = true,
                        b'(' => paren += 1,
                        b')' => {
                            paren = paren.saturating_sub(1);
                            if paren == 0 && i + 1 < bytes.len() {
                                closes_at_end = false;
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                i += 1;
            }
            if closes_at_end && paren == 0 {
                s = &s[start_skip..bytes.len() - 1];
            }
        }
        if s == before {
            break;
        }
    }
    s
}

fn strip_balanced_outer_group(s: &str) -> &str {
    strip_outer_groups(s, true)
}

const MAX_TAG_EXPANSIONS: usize = 32;

fn is_plain_tag_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'_' | b':'
                | b'-'
                | b','
                | b'='
                | b'/'
                | b'\''
                | b'`'
                | b'!'
                | b'@'
                | b'#'
                | b'%'
                | b'&'
                | b';'
                | b'<'
                | b'>'
                | b'~'
                | b' '
        )
}

fn is_escapable_tag_meta(b: u8) -> bool {
    matches!(
        b,
        b'.' | b'$'
            | b'+'
            | b'*'
            | b'?'
            | b'('
            | b')'
            | b'['
            | b']'
            | b'{'
            | b'}'
            | b'|'
            | b'^'
            | b'\\'
            | b':'
            | b'-'
    )
}

fn unescape_tag_literal(s: &str) -> Option<String> {
    if !s.is_ascii() {
        return None;
    }
    let b = s.as_bytes();
    let mut out = String::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\\' {
            let next = *b.get(i + 1)?;
            if !is_escapable_tag_meta(next) {
                return None;
            }
            out.push(next as char);
            i += 2;
        } else if is_plain_tag_byte(b[i]) {
            out.push(b[i] as char);
            i += 1;
        } else {
            return None;
        }
    }
    Some(out)
}

fn split_top_level_pipes(s: &str) -> Option<Vec<&str>> {
    let b = s.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0;
    let mut paren = 0usize;
    let mut in_class = false;
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\\' {
            if i + 1 >= b.len() {
                return None;
            }
            i += 2;
            continue;
        }
        if in_class {
            if b[i] == b']' {
                in_class = false;
            }
        } else {
            match b[i] {
                b'[' => in_class = true,
                b'(' => paren += 1,
                b')' => paren = paren.checked_sub(1)?,
                b'|' if paren == 0 => {
                    parts.push(&s[start..i]);
                    start = i + 1;
                }
                _ => {}
            }
        }
        i += 1;
    }
    if paren != 0 || in_class {
        return None;
    }
    parts.push(&s[start..]);
    Some(parts)
}

fn find_closing_paren(b: &[u8], mut j: usize) -> Option<usize> {
    let mut paren = 1usize;
    let mut in_class = false;
    while j < b.len() {
        if b[j] == b'\\' {
            j += 2;
            continue;
        }
        if in_class {
            if b[j] == b']' {
                in_class = false;
            }
        } else {
            match b[j] {
                b'[' => in_class = true,
                b'(' => paren += 1,
                b')' => {
                    paren -= 1;
                    if paren == 0 {
                        return Some(j);
                    }
                }
                _ => {}
            }
        }
        j += 1;
    }
    None
}

fn expand_tag_expr(raw: &str, depth: u8, allow_anchors: bool) -> Option<Vec<String>> {
    if depth > 3 || !raw.is_ascii() {
        return None;
    }
    let s = strip_outer_groups(raw, allow_anchors);
    let arms = split_top_level_pipes(s)?;
    if arms.len() > 1 {
        let mut all = Vec::new();
        for arm in arms {
            let mut sub = expand_tag_expr(arm, depth + 1, allow_anchors)?;
            if all.len() + sub.len() > MAX_TAG_EXPANSIONS {
                return None;
            }
            all.append(&mut sub);
        }
        return Some(all);
    }

    let b = s.as_bytes();
    let mut out = vec![String::new()];
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'(' {
            let skip = if b[i..].starts_with(b"(?:") {
                3
            } else if b.get(i + 1) == Some(&b'?') {
                return None;
            } else {
                1
            };
            let j = find_closing_paren(b, i + skip)?;
            let inner = &s[i + skip..j];
            let mut opts = expand_tag_expr(inner, depth + 1, false)?;
            i = j + 1;
            if b.get(i) == Some(&b'?') {
                i += 1;
                if matches!(b.get(i), Some(b'?' | b'*' | b'+')) {
                    return None;
                }
                opts.push(String::new());
            }
            if matches!(b.get(i), Some(b'*' | b'+' | b'{')) {
                return None;
            }
            if out.len().saturating_mul(opts.len()) > MAX_TAG_EXPANSIONS {
                return None;
            }
            let mut next = Vec::with_capacity(out.len() * opts.len());
            for prefix in &out {
                for opt in &opts {
                    next.push(format!("{prefix}{opt}"));
                }
            }
            out = next;
            continue;
        }

        let ch = if b[i] == b'\\' {
            let escaped = *b.get(i + 1)?;
            if !is_escapable_tag_meta(escaped) {
                return None;
            }
            i += 2;
            escaped as char
        } else if is_plain_tag_byte(b[i]) {
            let ch = b[i] as char;
            i += 1;
            ch
        } else {
            return None;
        };

        if b.get(i) == Some(&b'?') {
            i += 1;
            if matches!(b.get(i), Some(b'?' | b'*' | b'+')) {
                return None;
            }
            if out.len() * 2 > MAX_TAG_EXPANSIONS {
                return None;
            }
            let orig_len = out.len();
            for idx in 0..orig_len {
                let mut with_ch = out[idx].clone();
                with_ch.push(ch);
                out.push(with_ch);
            }
        } else if matches!(b.get(i), Some(b'*' | b'+' | b'{')) {
            return None;
        } else {
            for item in &mut out {
                item.push(ch);
            }
        }
    }
    Some(out)
}

fn dedup_boxed(items: Vec<String>) -> Box<[Box<str>]> {
    let mut unique: Vec<Box<str>> = Vec::with_capacity(items.len());
    for s in items {
        let bx: Box<str> = s.into_boxed_str();
        if !unique.contains(&bx) {
            unique.push(bx);
        }
    }
    unique.into_boxed_slice()
}

fn parse_simple_tag_match(raw: &str) -> Option<TagMatch> {
    if !raw.is_ascii() {
        return None;
    }
    let s = strip_balanced_outer_group(raw);
    if let Some(lit) = unescape_tag_literal(s) {
        return Some(TagMatch::Literal(lit.into_boxed_str()));
    }
    if let Some(lits) = expand_tag_expr(s, 0, true) {
        let deduped = dedup_boxed(lits);
        if deduped.len() == 1 {
            return Some(TagMatch::Literal(deduped[0].clone()));
        }
        return Some(TagMatch::OneOf(deduped));
    }
    if let Some(mid) = s.strip_prefix(".*").and_then(|t| t.strip_suffix(".*")) {
        if let Some(lit) = unescape_tag_literal(mid) {
            return Some(TagMatch::Contains(lit.into_boxed_str()));
        }
    }
    if !has_unescaped_top_level_pipe(s) {
        if let Some(prefix) = s.strip_suffix(".*") {
            if let Some(prefixes) = expand_tag_expr(prefix, 0, false) {
                let deduped = dedup_boxed(prefixes);
                if deduped.len() == 1 {
                    return Some(TagMatch::Prefix(deduped[0].clone()));
                }
                return Some(TagMatch::PrefixOneOf(deduped));
            }
        }
    }
    if let Some(prefix) = s.strip_suffix(".+") {
        if let Some(lit) = unescape_tag_literal(prefix) {
            return Some(TagMatch::PrefixNonEmpty(lit.into_boxed_str()));
        }
    }
    let arms = split_top_level_pipes(s)?;
    if arms.len() > 1 {
        let mut exact = Vec::new();
        let mut prefixes = Vec::new();
        for arm in arms {
            let arm = strip_balanced_outer_group(arm);
            if has_unescaped_top_level_pipe(arm) {
                return None;
            }
            let (is_prefix, mut expanded) = if let Some(prefix) = arm.strip_suffix(".*") {
                (true, expand_tag_expr(prefix, 0, false)?)
            } else {
                (false, expand_tag_expr(arm, 0, true)?)
            };
            if exact.len() + prefixes.len() + expanded.len() > MAX_TAG_EXPANSIONS {
                return None;
            }
            if is_prefix {
                prefixes.append(&mut expanded);
            } else {
                exact.append(&mut expanded);
            }
        }
        let exact = dedup_boxed(exact);
        let prefixes = dedup_boxed(prefixes);
        if prefixes.is_empty() {
            if exact.len() == 1 {
                return Some(TagMatch::Literal(exact[0].clone()));
            }
            return Some(TagMatch::OneOf(exact));
        }
        if exact.is_empty() {
            if prefixes.len() == 1 {
                return Some(TagMatch::Prefix(prefixes[0].clone()));
            }
            return Some(TagMatch::PrefixOneOf(prefixes));
        }
        return Some(TagMatch::Mixed { exact, prefixes });
    }
    None
}

fn infer_leading_ascii_byte(raw: &str) -> Option<u8> {
    if has_unescaped_top_level_pipe(raw) {
        return None;
    }
    let s = strip_balanced_outer_group(raw);
    if has_unescaped_top_level_pipe(s) {
        return None;
    }
    let b = s.as_bytes();
    let &first = b.first()?;
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return None;
    }
    if matches!(b.get(1), Some(b'?' | b'*' | b'{')) {
        return None;
    }
    Some(first)
}

fn compile_tag_match(p: &str, is_regexp: bool) -> Option<TagMatch> {
    if !is_regexp {
        return Some(TagMatch::Literal(p.into()));
    }
    if let Some(fast) = parse_simple_tag_match(p) {
        return Some(fast);
    }
    Some(TagMatch::Regex {
        re: anchored(p, false)?,
        leading_byte: infer_leading_ascii_byte(p),
    })
}

fn is_safe_folded_word_char(c: char) -> bool {
    c.is_ascii_alphanumeric()
        || matches!(
            c,
            '\'' | '-'
                | 'ä'
                | 'ö'
                | 'ü'
                | 'é'
                | 'á'
                | 'í'
                | 'ó'
                | 'ú'
                | 'ñ'
                | 'ç'
                | 'à'
                | 'è'
                | 'ì'
                | 'ò'
                | 'ù'
                | 'â'
                | 'ê'
                | 'î'
                | 'ô'
                | 'û'
                | 'ë'
                | 'ï'
                | 'ÿ'
                | 'Ä'
                | 'Ö'
                | 'Ü'
                | 'É'
                | 'Á'
                | 'Í'
                | 'Ó'
                | 'Ú'
                | 'Ñ'
                | 'Ç'
                | 'À'
                | 'È'
                | 'Ì'
                | 'Ò'
                | 'Ù'
                | 'Â'
                | 'Ê'
                | 'Î'
                | 'Ô'
                | 'Û'
                | 'Ë'
                | 'Ï'
                | 'Ÿ'
        )
}

const MAX_WORD_EXPANSIONS: usize = 64;

fn word_char_ok(c: char, case_sensitive: bool) -> bool {
    if matches!(
        c,
        '\n' | '.' | '*' | '+' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '|' | '^' | '$' | '\\'
    ) {
        return false;
    }
    if case_sensitive {
        return true;
    }
    is_safe_folded_word_char(c)
        || matches!(
            c,
            '&' | '/'
                | ','
                | ':'
                | ';'
                | '!'
                | '„'
                | '"'
                | '»'
                | '›'
                | '‚'
                | '‘'
                | '`'
                | '´'
                | 'ʻ'
                | '–'
                | '—'
                | '='
                | '%'
                | '€'
                | '£'
        )
}

fn is_escapable_word_lit(b: u8) -> bool {
    matches!(
        b,
        b'.' | b'/'
            | b'-'
            | b'$'
            | b'&'
            | b'+'
            | b'?'
            | b'('
            | b')'
            | b'['
            | b']'
            | b'{'
            | b'}'
            | b'|'
            | b'^'
            | b'\\'
            | b':'
    )
}

fn consume_opt_question(b: &[u8], i: &mut usize) -> Option<bool> {
    if b.get(*i) == Some(&b'?') {
        *i += 1;
        if matches!(b.get(*i), Some(b'?' | b'*' | b'+' | b'{')) {
            return None;
        }
        Some(true)
    } else if matches!(b.get(*i), Some(b'*' | b'+' | b'{')) {
        None
    } else {
        Some(false)
    }
}

fn cross_append(out: &mut Vec<String>, opts: &[String], max: usize) -> Option<()> {
    if out.len().saturating_mul(opts.len()) > max {
        return None;
    }
    let mut next = Vec::with_capacity(out.len() * opts.len());
    for prefix in out.iter() {
        for opt in opts {
            next.push(format!("{prefix}{opt}"));
        }
    }
    *out = next;
    Some(())
}

fn expand_word_expr(
    raw: &str,
    case_sensitive: bool,
    depth: u8,
    allow_anchors: bool,
) -> Option<Vec<String>> {
    if depth > 3 || raw.is_empty() {
        return None;
    }
    let s = strip_outer_groups(raw, allow_anchors);
    if s.is_empty() {
        return None;
    }
    let arms = split_top_level_pipes(s)?;
    if arms.len() > 1 {
        let mut all = Vec::new();
        for arm in arms {
            let mut sub = expand_word_expr(arm, case_sensitive, depth + 1, allow_anchors)?;
            if all.len() + sub.len() > MAX_WORD_EXPANSIONS {
                return None;
            }
            all.append(&mut sub);
        }
        return Some(all);
    }

    let b = s.as_bytes();
    let mut out = vec![String::new()];
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'(' {
            let skip = if b[i..].starts_with(b"(?:") {
                3
            } else if b.get(i + 1) == Some(&b'?') {
                return None;
            } else {
                1
            };
            let j = find_closing_paren(b, i + skip)?;
            let mut opts = expand_word_expr(&s[i + skip..j], case_sensitive, depth + 1, false)?;
            i = j + 1;
            if consume_opt_question(b, &mut i)? {
                opts.push(String::new());
            }
            cross_append(&mut out, &opts, MAX_WORD_EXPANSIONS)?;
            continue;
        }
        if b[i] == b'[' {
            let class_start = i + 1;
            let rest = &s[class_start..];
            if rest.starts_with('^') {
                return None;
            }
            let rel_end = rest.find(']')?;
            let class_str = &rest[..rel_end];
            if class_str.is_empty() || class_str.contains(['\\', '-', '[']) {
                return None;
            }
            let mut opts: Vec<String> = Vec::with_capacity(class_str.chars().count() + 1);
            for ch in class_str.chars() {
                if !word_char_ok(ch, case_sensitive) {
                    return None;
                }
                opts.push(ch.to_string());
            }
            i = class_start + rel_end + 1;
            if consume_opt_question(b, &mut i)? {
                opts.push(String::new());
            }
            cross_append(&mut out, &opts, MAX_WORD_EXPANSIONS)?;
            continue;
        }
        let ch = if b[i] == b'\\' {
            let escaped = *b.get(i + 1)?;
            if !is_escapable_word_lit(escaped) {
                return None;
            }
            i += 2;
            escaped as char
        } else {
            let ch = s[i..].chars().next()?;
            if !word_char_ok(ch, case_sensitive) {
                return None;
            }
            i += ch.len_utf8();
            ch
        };
        if consume_opt_question(b, &mut i)? {
            if out.len() * 2 > MAX_WORD_EXPANSIONS {
                return None;
            }
            let orig_len = out.len();
            for idx in 0..orig_len {
                let mut with_ch = out[idx].clone();
                with_ch.push(ch);
                out.push(with_ch);
            }
        } else {
            for item in &mut out {
                item.push(ch);
            }
        }
    }
    Some(out)
}

fn parse_simple_word_set(raw: &str, case_sensitive: bool) -> Option<TextMatch> {
    let expanded = expand_word_expr(raw, case_sensitive, 0, true)?;
    if expanded.is_empty() || expanded.iter().any(String::is_empty) {
        return None;
    }
    let mut words: Vec<Box<str>> = if case_sensitive {
        expanded.into_iter().map(String::into_boxed_str).collect()
    } else {
        expanded
            .into_iter()
            .map(|w| crate::fold_case(&w).collect::<String>().into_boxed_str())
            .collect()
    };
    words.sort_unstable();
    words.dedup();
    if case_sensitive && words.len() == 1 {
        return Some(compile_literal_text(&words[0], true));
    }
    let ascii_only = words.iter().all(|w| w.is_ascii());
    let set = (words.len() > 16).then(|| words.iter().cloned().collect());
    Some(TextMatch::WordSet {
        words: words.into_boxed_slice(),
        set,
        case_sensitive,
        ascii_only,
    })
}

fn parse_simple_text_pred(raw: &str, case_sensitive: bool) -> Option<TextPred> {
    let s = strip_balanced_outer_group(raw);
    match s {
        r"\d+" | "[0-9]+" => return Some(TextPred::AllAsciiDigits),
        r"\d\d?" | "[0-9][0-9]?" => return Some(TextPred::AsciiDigits1To2),
        _ => {}
    }
    if !case_sensitive {
        return match s {
            ".*[a-z0-9].*" => Some(TextPred::HasAsciiAlnumCi),
            ".*[a-z].*" => Some(TextPred::HasAsciiAlphaCi),
            _ => None,
        };
    }
    match s {
        "[A-Z].*" => Some(TextPred::StartsWithAsciiUpper { min_chars: 1 }),
        "[A-Z].+" => Some(TextPred::StartsWithAsciiUpper { min_chars: 2 }),
        "[A-ZÄÖÜ].*" => Some(TextPred::StartsWithDeUpper { min_chars: 1 }),
        "[A-ZÄÖÜ].+" => Some(TextPred::StartsWithDeUpper { min_chars: 2 }),
        "[a-zäöü].*" | "[a-zöäü].*" => Some(TextPred::StartsWithDeLower),
        "[A-Z][a-z]+" => Some(TextPred::AsciiTitleCase { min_lower: 1 }),
        "[A-Z][a-z]*" => Some(TextPred::AsciiTitleCase { min_lower: 0 }),
        "[a-z]+" => Some(TextPred::AllAsciiLower),
        "[A-Z]+" => Some(TextPred::AllAsciiUpper),
        _ => None,
    }
}

/// Compile the text + POS-tag constraints shared by tokens and exceptions. `text`/`postag` are
/// regexes when their respective `regexp` flag is set (the converter carries `postag_regexp`
/// explicitly, so the runtime never guesses). `None` if a regex fails to compile.
fn compile_constraint(
    text: Option<&str>,
    postag: Option<&str>,
    regexp: bool,
    postag_regexp: bool,
    case_sensitive: bool,
) -> Option<(Option<TextMatch>, Option<TagMatch>)> {
    let text = match text {
        Some(s) if regexp => {
            if let Some(ws) = parse_simple_word_set(s, case_sensitive) {
                Some(ws)
            } else if let Some(pred) = parse_simple_text_pred(s, case_sensitive) {
                Some(TextMatch::Pred(pred))
            } else {
                Some(TextMatch::Regex(anchored_text(s, !case_sensitive)?))
            }
        }
        Some(s) => Some(compile_literal_text(s, case_sensitive)),
        None => None,
    };
    let postag = match postag {
        Some(p) => Some(compile_tag_match(p, postag_regexp)?),
        None => None,
    };
    Some((text, postag))
}

/// Compile a whole-token-anchored regex (optionally case-insensitive). `None` on regex error.
/// A Java regex that must match a whole string (`String.matches`), case-sensitive.
pub(crate) fn anchored_regex(pattern: &str) -> Option<Arc<Regex>> {
    anchored(pattern, false)
}

fn anchored(pattern: &str, case_insensitive: bool) -> Option<Arc<Regex>> {
    let prefix = if case_insensitive { "(?i)" } else { "" };
    let pattern = crate::java_regex::translate(pattern);
    crate::regex_cache::compile(&format!("{prefix}^(?:{pattern})$"))
}

/// [`anchored`] for a token's text, which may use look-around (see [`crate::lookaround`]).
fn anchored_text(pattern: &str, case_insensitive: bool) -> Option<TextRegex> {
    let prefix = if case_insensitive { "(?i)" } else { "" };
    let pattern = crate::java_regex::translate(pattern);
    crate::lookaround::compile(&format!("{prefix}^(?:{pattern})$"))
}

/// Whether whitespace precedes `tokens[k]` — i.e. there is a gap between this token's start and the
/// previous token's end (the tokenizer drops only whitespace, so any gap is a space). The first token
/// is treated as preceded by whitespace (it follows the segment boundary).
fn has_space_before(tokens: &[Token], k: usize) -> bool {
    k == 0
        || tokens
            .get(k - 1)
            .is_none_or(|prev| tokens[k].span.start > prev.span.end)
}

impl Matcher {
    /// Whether this position-matcher accepts `tokens[k]`.
    fn matches(&self, tokens: &[Token], k: usize, ctx: &RefCtx<'_>) -> bool {
        match self {
            Matcher::One(m) => m.matches(tokens, k, ctx) && m.chunk_holds(&tokens[k]),
            Matcher::Or(ms) => ms
                .iter()
                .any(|m| m.matches(tokens, k, ctx) && m.chunk_holds(&tokens[k])),
            Matcher::And(ms) => {
                ms.iter().all(|m| m.matches(tokens, k, ctx))
                    && ms.first().is_none_or(|m| m.chunk_holds(&tokens[k]))
                    && ms.iter().skip(1).all(|m| m.chunk_literal_holds(&tokens[k]))
            }
        }
    }
}

/// Which readings of a token a test sees.
///
/// LT tests a `scope="next"` exception against only the first reading of the next token when the
/// element has no skip, and against every reading of the token after a skip
/// (`AbstractPatternRulePerformer.java:181-189` at v6.8). A [`Token`] keeps its tags and lemmas as
/// two deduplicated lists in reading order, so the first reading is the first tag and lemma.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Readings {
    All,
    First,
}

impl Readings {
    fn of(self, token: &Token) -> (&[String], &[String]) {
        match self {
            Readings::All => (&token.lemmas, &token.tags),
            Readings::First => (
                &token.lemmas[..token.lemmas.len().min(1)],
                &token.tags[..token.tags.len().min(1)],
            ),
        }
    }
}

impl Matcher {
    /// Whether a single reading POS `tag` qualifies for unification under this element matcher,
    /// mirroring LT's `AbstractPatternRulePerformer.testAllReadings`. For `<and>`, only the primary
    /// element (`ms[0]`) gates which readings enter the unifier.
    fn qualifies_tag(&self, tag: &str, tokens: &[Token], k: usize, ctx: &RefCtx<'_>) -> bool {
        match self {
            Matcher::One(m) => m.qualifies_tag(tag),
            Matcher::Or(ms) => ms.iter().any(|m| {
                m.matches(tokens, k, ctx) && m.chunk_holds(&tokens[k]) && m.qualifies_tag(tag)
            }),
            Matcher::And(ms) => ms.first().is_none_or(|m| m.qualifies_tag(tag)),
        }
    }

    /// `scope="next"` exceptions of every constraint in this position, tested against `token`.
    fn blocks_next(&self, tokens: &[Token], k: usize, readings: Readings) -> bool {
        match self {
            Matcher::One(m) => m.blocks_next(tokens, k, readings),
            Matcher::Or(ms) | Matcher::And(ms) => {
                ms.iter().any(|m| m.blocks_next(tokens, k, readings))
            }
        }
    }
}

impl TokenMatcher {
    /// Whether POS `tag` passes this matcher's `postag`/`negate_pos` filter.
    fn qualifies_tag(&self, tag: &str) -> bool {
        match &self.postag {
            None => !self.negate_pos,
            Some(p) => p.matches(tag) != self.negate_pos,
        }
    }

    /// Whether this matcher accepts a single reading `(token, tag)` (used for unification
    /// equivalences), checking text, single POS tag, and `Current`-scope exceptions.
    fn matches_reading(&self, token: &Token, tag: Option<&str>) -> bool {
        if !self.chunk_holds(token) {
            return false;
        }
        let check_tag = || match &self.postag {
            None => !self.negate_pos,
            Some(_) if tag.is_none() => self.negate_pos,
            Some(p) => tag.is_some_and(|t| p.matches(t) != self.negate_pos),
        };
        let check_text = || {
            let surface = std::slice::from_ref(&token.text);
            let subjects = if self.inflected && !token.lemmas.is_empty() {
                token.lemmas.as_slice()
            } else {
                surface
            };
            match &self.text {
                None => !self.negate,
                Some(TextMatch::BackRef(_)) => false,
                Some(tm) => subjects
                    .iter()
                    .any(|s| tm.matches_subject(s) != self.negate),
            }
        };
        let cheap_tag_first = self.postag.as_ref().is_some_and(TagMatch::is_cheap)
            && self.text.as_ref().is_some_and(TextMatch::is_expensive);
        #[allow(clippy::if_same_then_else)]
        // short-circuits cheap tag check before regex text check
        let ok = if cheap_tag_first {
            check_tag() && check_text()
        } else {
            check_text() && check_tag()
        };
        if !ok {
            return false;
        }
        !self
            .exceptions
            .iter()
            .any(|e| e.scope == ExceptionScope::Current && e.matches_reading(token, tag))
    }

    /// Whether this matcher accepts `tokens[k]` (applying the spacebefore constraint, negation, and
    /// exceptions).
    fn matches(&self, tokens: &[Token], k: usize, ctx: &RefCtx<'_>) -> bool {
        if let Some(want) = self.space_before {
            if has_space_before(tokens, k) != want {
                return false;
            }
        }
        let token = &tokens[k];
        if !self.constraint(token, tokens, ctx) {
            return false;
        }
        // Disqualified if any exception matches: `current` ones against this token, `previous` ones
        // against the token before it. `next` ones are applied by `match_elements`, see
        // `blocks_next`.
        !self.exceptions.iter().any(|e| match e.scope {
            ExceptionScope::Current => e.exception_hits(tokens, k, Readings::All),
            ExceptionScope::Previous => k > 0 && e.exception_hits(tokens, k - 1, Readings::All),
            ExceptionScope::Next => false,
        })
    }

    /// The chunk test of a token matcher (`AbstractPatternRulePerformer.testAllReadings`,
    /// v6.8 lines 246-254): $(\exists c \in \text{chunks}: \text{test}(c)) \oplus \text{negate}$.
    /// Checked per branch on `<or>` groups and on the first token of `<and>` groups. Holds when
    /// the token has no chunk information.
    fn chunk_holds(&self, token: &Token) -> bool {
        match (&self.chunk, &token.chunks) {
            (Some(c), Some(chunks)) => chunks.iter().any(|t| c.test.matches(t)) != self.negate,
            _ => true,
        }
    }

    /// The chunk test of a later `<and>` member (lines 256-262): its tag compared as written, even a
    /// `chunk_re` (`ChunkTag.equals` compares the strings), inverted by the member's `negate`.
    fn chunk_literal_holds(&self, token: &Token) -> bool {
        match (&self.chunk, &token.chunks) {
            (Some(c), Some(chunks)) => chunks.contains(&c.tag) != self.negate,
            _ => true,
        }
    }

    /// Whether this matcher, used as an exception, hits `tokens[k]` (with its `spacebefore`).
    fn exception_hits(&self, tokens: &[Token], k: usize, readings: Readings) -> bool {
        self.space_before
            .is_none_or(|want| has_space_before(tokens, k) == want)
            && self.constraint_on(&tokens[k], readings, tokens, &RefCtx::NONE)
    }

    /// Whether `token` matches one of this matcher's `scope="next"` exceptions (see
    /// `match_elements` for which tokens and readings that is tested against).
    fn blocks_next(&self, tokens: &[Token], k: usize, readings: Readings) -> bool {
        self.exceptions
            .iter()
            .any(|e| e.scope == ExceptionScope::Next && e.exception_hits(tokens, k, readings))
    }

    /// The text and POS constraint with `negate`/`negate_pos`, ignoring exceptions. As in LT's
    /// `PatternToken.isMatched`,
    /// $(\text{text\_ok} \oplus \text{negate}) \land (\text{tag\_ok} \oplus \text{negate\_pos})$,
    /// and a negated token without text matches nothing.
    fn constraint(&self, token: &Token, tokens: &[Token], ctx: &RefCtx<'_>) -> bool {
        self.constraint_on(token, Readings::All, tokens, ctx)
    }

    /// [`Self::constraint`] on the given readings of `token`.
    fn constraint_on(
        &self,
        token: &Token,
        readings: Readings,
        tokens: &[Token],
        ctx: &RefCtx<'_>,
    ) -> bool {
        let (lemmas, tags) = readings.of(token);
        // `negate_pos` flips the POS test per reading; an untagged token is one reading without a
        // tag, which a POS test fails (so a negated one passes). Without `postag` LT's POS test
        // holds, so `negate_pos` alone matches nothing.
        let check_tag = || match &self.postag {
            None => !self.negate_pos,
            Some(_) if tags.is_empty() => self.negate_pos,
            Some(p) => tags.iter().any(|t| p.matches(t) != self.negate_pos),
        };
        // LT's `PatternToken.getTestToken`: `inflected` tests the lemma, falling back to the surface
        // form for a reading without one; literal and regex text alike.
        // LT evaluates each reading on its own, so a negated lemma test holds if any lemma differs.
        let check_text = || {
            let surface = std::slice::from_ref(&token.text);
            let subjects = if self.inflected && !lemmas.is_empty() {
                lemmas
            } else {
                surface
            };
            match &self.text {
                None => !self.negate,
                Some(TextMatch::BackRef(b)) => {
                    let text = b.resolve(tokens, ctx);
                    if text.is_empty() {
                        !self.negate // LT sets no text test for an empty string
                    } else {
                        subjects.iter().any(|s| b.accepts(&text, s, self.negate))
                    }
                }
                Some(tm) => subjects
                    .iter()
                    .any(|s| tm.matches_subject(s) != self.negate),
            }
        };
        let cheap_tag_first = self.postag.as_ref().is_some_and(TagMatch::is_cheap)
            && self.text.as_ref().is_some_and(TextMatch::is_expensive);
        #[allow(clippy::if_same_then_else)]
        // short-circuits cheap tag check before regex text check
        if cheap_tag_first {
            check_tag() && check_text()
        } else {
            check_text() && check_tag()
        }
    }
}

fn match_word_set(
    words: &[Box<str>],
    set: Option<&FxHashSet<Box<str>>>,
    case_sensitive: bool,
    ascii_only: bool,
    subject: &str,
) -> bool {
    if case_sensitive {
        return match set {
            Some(s) => s.contains(subject),
            None => words.iter().any(|w| &**w == subject),
        };
    }
    if ascii_only && subject.is_ascii() {
        let Some(set) = set else {
            return words.iter().any(|w| {
                // nosemgrep: ascii-case-fold-on-text
                subject.eq_ignore_ascii_case(w)
            });
        };
        if subject.len() <= 64 {
            let mut buf = [0u8; 64];
            for (dst, &b) in buf.iter_mut().zip(subject.as_bytes()) {
                // nosemgrep: ascii-case-fold-on-text
                *dst = b.to_ascii_lowercase();
            }
            if let Ok(key) = std::str::from_utf8(&buf[..subject.len()]) {
                return set.contains(key);
            }
        }
        // nosemgrep: ascii-case-fold-on-text
        return set.contains(subject.to_ascii_lowercase().as_str());
    }
    let folded: String = subject
        .chars()
        .flat_map(|c| {
            let mapped = match c {
                '\u{017F}' => 's',
                '\u{212A}' => 'k',
                other => other,
            };
            mapped.to_lowercase()
        })
        .collect();
    match set {
        Some(s) => s.contains(folded.as_str()),
        None => words
            .binary_search_by(|w| (**w).cmp(folded.as_str()))
            .is_ok(),
    }
}

#[inline]
fn matches_pred(pred: TextPred, subject: &str) -> bool {
    match pred {
        TextPred::AllAsciiDigits => {
            !subject.is_empty() && subject.bytes().all(|b| b.is_ascii_digit())
        }
        TextPred::AsciiDigits1To2 => {
            (1..=2).contains(&subject.len()) && subject.bytes().all(|b| b.is_ascii_digit())
        }
        TextPred::HasAsciiAlnumCi => {
            !subject.contains('\n')
                && (subject.bytes().any(|b| b.is_ascii_alphanumeric())
                    || (!subject.is_ascii()
                        && subject
                            .chars()
                            .any(|c| matches!(c, '\u{017F}' | '\u{212A}'))))
        }
        TextPred::HasAsciiAlphaCi => {
            !subject.contains('\n')
                && (subject.bytes().any(|b| b.is_ascii_alphabetic())
                    || (!subject.is_ascii()
                        && subject
                            .chars()
                            .any(|c| matches!(c, '\u{017F}' | '\u{212A}'))))
        }
        TextPred::StartsWithAsciiUpper { min_chars } => {
            if subject.contains('\n') {
                return false;
            }
            let mut cs = subject.chars();
            cs.next().is_some_and(|c| c.is_ascii_uppercase())
                && (min_chars <= 1 || cs.next().is_some())
        }
        TextPred::StartsWithDeUpper { min_chars } => {
            if subject.contains('\n') {
                return false;
            }
            let mut cs = subject.chars();
            cs.next()
                .is_some_and(|c| c.is_ascii_uppercase() || matches!(c, 'Ä' | 'Ö' | 'Ü'))
                && (min_chars <= 1 || cs.next().is_some())
        }
        TextPred::StartsWithDeLower => {
            !subject.contains('\n')
                && subject
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_lowercase() || matches!(c, 'ä' | 'ö' | 'ü'))
        }
        TextPred::AsciiTitleCase { min_lower } => {
            let b = subject.as_bytes();
            b.len() > min_lower
                && b[0].is_ascii_uppercase()
                && b[1..].iter().all(u8::is_ascii_lowercase)
        }
        TextPred::AllAsciiLower => {
            !subject.is_empty() && subject.bytes().all(|b| b.is_ascii_lowercase())
        }
        TextPred::AllAsciiUpper => {
            !subject.is_empty() && subject.bytes().all(|b| b.is_ascii_uppercase())
        }
    }
}

impl TextMatch {
    fn is_expensive(&self) -> bool {
        matches!(self, Self::Regex(_) | Self::BackRef(_))
    }

    #[inline]
    fn matches_subject(&self, subject: &str) -> bool {
        match self {
            Self::Literal {
                value,
                case_sensitive: true,
                ..
            } => subject == &**value,
            Self::Literal {
                folded,
                case_sensitive: false,
                ascii_only: true,
                ..
            } if subject.is_ascii() => {
                // nosemgrep: ascii-case-fold-on-text
                subject.eq_ignore_ascii_case(folded)
            }
            Self::Literal {
                folded,
                case_sensitive: false,
                ..
            } => crate::fold_case(subject).eq(folded.chars()),
            Self::WordSet {
                words,
                set,
                case_sensitive,
                ascii_only,
            } => match_word_set(words, set.as_ref(), *case_sensitive, *ascii_only, subject),
            Self::Pred(p) => matches_pred(*p, subject),
            Self::Regex(re) => re.is_match(subject),
            Self::BackRef(_) => false,
        }
    }
}

/// String equality, optionally case-insensitive. LT compares literals with Java's
/// `equalsIgnoreCase` (`StringMatcher`, v6.8), which folds every letter, not only ASCII: "Über"
/// equals "über", and Cyrillic and Greek fold too.
fn eq(a: &str, b: &str, case_sensitive: bool) -> bool {
    if case_sensitive {
        a == b
    } else if a.is_ascii() && b.is_ascii() {
        // nosemgrep: ascii-case-fold-on-text
        a.eq_ignore_ascii_case(b)
    } else {
        crate::fold_case(a).eq(crate::fold_case(b))
    }
}

/// Scratch state for matching one pattern from one start token: each element's captured token
/// range.
#[derive(Default)]
struct MatchScratch {
    captures: Vec<Option<(usize, usize)>>,
    /// No element matches a token with [`Token::immunized`] set: true for grammar rules, whose
    /// matcher checks this (`PatternRuleMatcher.testAllReadings`, LT v6.8, line 110); false for
    /// disambiguation rules and anti-patterns, whose matcher does not.
    skip_immunized: bool,
    /// `pos` checks made, for tests that bound the work without timing it.
    #[cfg(test)]
    steps: u64,
}

impl MatchScratch {
    /// Prepare to capture `len` elements.
    fn reset(&mut self, len: usize) {
        self.captures.clear();
        self.captures.resize(len, None);
    }
}

/// Linear-scan fast path for fixed-width patterns (`min == 1`, `max == 1`, `skip == 0`, no
/// back-reference): avoids `MatchScratch::reset`, failure memoization tables, and recursion.
fn match_fixed_linear(
    elements: &[Elem],
    tokens: &[Token],
    start: usize,
    skip_first_match: bool,
    skip_immunized: bool,
    synth: Option<&dyn Synthesizer>,
    captures: &mut Vec<Option<(usize, usize)>>,
) -> Option<usize> {
    let end = start + elements.len();
    if end > tokens.len() {
        return None;
    }
    let ctx = RefCtx { first: None, synth };
    for (ei, elem) in elements.iter().enumerate() {
        let k = start + ei;
        if (ei != 0 || !skip_first_match)
            && ((skip_immunized && tokens[k].immunized) || !elem.matcher.matches(tokens, k, &ctx))
        {
            return None;
        }
        if elem.has_next_exc
            && k + 1 < tokens.len()
            && elem.matcher.blocks_next(tokens, k + 1, Readings::First)
        {
            return None;
        }
    }
    captures.clear();
    for ei in 0..elements.len() {
        let k = start + ei;
        captures.push(Some((k, k + 1)));
    }
    Some(end)
}

#[allow(
    clippy::too_many_arguments,
    reason = "mirrors LT's AbstractPatternRulePerformer.testAllReadings parameters"
)]
fn test_token(
    tokens: &[Token],
    elem: &Elem,
    prev_elem: Option<&Elem>,
    pos: usize,
    ctx: &RefCtx<'_>,
    prev_skip_next: usize,
    skip_immunized: bool,
    skip_match_check: bool,
    prev_matched: &mut bool,
) -> bool {
    if !skip_match_check && skip_immunized && tokens[pos].immunized {
        return false;
    }
    if !*prev_matched && prev_skip_next > 0 {
        if let Some(pm) = prev_elem {
            if pm.has_next_exc && pm.matcher.blocks_next(tokens, pos, Readings::All) {
                *prev_matched = true;
            }
        }
    }
    if !*prev_matched
        && prev_skip_next == 0
        && pos + 1 < tokens.len()
        && elem.has_next_exc
        && elem.matcher.blocks_next(tokens, pos + 1, Readings::First)
    {
        *prev_matched = true;
    }
    if *prev_matched {
        return false;
    }
    skip_match_check || elem.matcher.matches(tokens, pos, ctx)
}

#[allow(
    clippy::too_many_arguments,
    reason = "mirrors LT's AbstractPatternRulePerformer.skipMaxTokens parameters"
)]
fn skip_max_tokens(
    tokens: &[Token],
    elem: &Elem,
    prev_elem: Option<&Elem>,
    pos: usize,
    ctx: &RefCtx<'_>,
    prev_skip_next: usize,
    rem_after: usize,
    skip_immunized: bool,
    prev_matched: &mut bool,
) -> usize {
    let mut max_skip = 0;
    let limit = tokens.len().saturating_sub(rem_after);
    for i in 1..elem.max {
        if pos + i >= limit {
            break;
        }
        if test_token(
            tokens,
            elem,
            prev_elem,
            pos + i,
            ctx,
            prev_skip_next,
            skip_immunized,
            false,
            prev_matched,
        ) {
            max_skip += 1;
        } else {
            break;
        }
    }
    max_skip
}

#[allow(
    clippy::too_many_arguments,
    reason = "helper for match_elements_inner's min == 0 lookahead"
)]
fn next_optional_matches(
    tail: &[Elem],
    elem: &Elem,
    tokens: &[Token],
    pos: usize,
    first_match_token: Option<usize>,
    synth: Option<&dyn Synthesizer>,
    prev_skip_next: usize,
    skip_immunized: bool,
    prev_matched: &mut bool,
) -> bool {
    for next_elem in tail {
        let next_ctx = RefCtx {
            first: if next_elem.has_ref {
                first_match_token
            } else {
                None
            },
            synth,
        };
        if test_token(
            tokens,
            next_elem,
            Some(elem),
            pos,
            &next_ctx,
            prev_skip_next,
            skip_immunized,
            false,
            prev_matched,
        ) {
            return true;
        }
        if next_elem.min > 0 {
            break;
        }
    }
    false
}

/// Iterative non-backtracking match of `elements` against `tokens[start..]`, mirroring LT 6.8's
/// `AbstractPatternRulePerformer.matchFrom`.
#[cfg_attr(not(test), allow(dead_code))]
fn match_elements(
    elements: &[Elem],
    tokens: &[Token],
    start: usize,
    scratch: &mut MatchScratch,
    synth: Option<&dyn Synthesizer>,
) -> Option<usize> {
    match_elements_inner(elements, tokens, start, scratch, synth, false)
}

fn match_elements_inner(
    elements: &[Elem],
    tokens: &[Token],
    start: usize,
    scratch: &mut MatchScratch,
    synth: Option<&dyn Synthesizer>,
    skip_first_match: bool,
) -> Option<usize> {
    if elements.is_empty() {
        return Some(start);
    }
    let min_occur_correction = elements.iter().filter(|e| e.min == 0).count();
    let mut skip_shift = 0usize;
    let mut min_occur_skip = 0usize;
    let mut prev_skip_next = 0usize;
    let mut first_match_token: Option<usize> = None;
    let mut last_match_token = 0usize;

    for ei in 0..elements.len() {
        let prev_elem = ei.checked_sub(1).map(|p| &elements[p]);
        let elem = &elements[ei];
        let ctx = RefCtx {
            first: if elem.has_ref {
                first_match_token
            } else {
                None
            },
            synth,
        };
        let next_pos = (start + ei + skip_shift).checked_sub(min_occur_skip)?;
        let rem_tokens = tokens.len().checked_sub(next_pos + 1)?;
        prev_skip_next = prev_skip_next.min(rem_tokens);
        let rem = elements.len() - ei;
        let limit_b = (tokens.len() + min_occur_correction).checked_sub(rem)?;
        let max_tok = (next_pos + prev_skip_next).min(limit_b);
        if max_tok < next_pos {
            return None;
        }
        let mut prev_matched = false;
        let mut matched_elem = false;
        for pos in next_pos..=max_tok {
            #[cfg(test)]
            {
                scratch.steps += 1;
            }
            let this_matched = test_token(
                tokens,
                elem,
                prev_elem,
                pos,
                &ctx,
                prev_skip_next,
                scratch.skip_immunized,
                skip_first_match && ei == 0 && pos == start,
                &mut prev_matched,
            );
            if elem.min == 0
                && next_optional_matches(
                    &elements[ei + 1..],
                    elem,
                    tokens,
                    pos,
                    first_match_token,
                    synth,
                    prev_skip_next,
                    scratch.skip_immunized,
                    &mut prev_matched,
                )
            {
                min_occur_skip += 1;
                scratch.captures[ei] = None;
                matched_elem = true;
                break;
            }
            if this_matched {
                let extra = skip_max_tokens(
                    tokens,
                    elem,
                    prev_elem,
                    pos,
                    &ctx,
                    prev_skip_next,
                    elements.len() - ei - 1,
                    scratch.skip_immunized,
                    &mut prev_matched,
                );
                if 1 + extra < elem.min {
                    continue;
                }
                last_match_token = pos + extra;
                scratch.captures[ei] = Some((pos, last_match_token + 1));
                skip_shift += last_match_token - next_pos;
                prev_skip_next = elem.skip;
                if first_match_token.is_none() {
                    first_match_token = Some(pos);
                }
                matched_elem = true;
                break;
            }
        }
        if !matched_elem {
            return None;
        }
    }
    Some(last_match_token + 1)
}

#[derive(Clone, Copy)]
struct UnifyEval<'a> {
    elements: &'a [Elem],
    tokens: &'a [Token],
    captures: &'a [Option<(usize, usize)>],
    synth: Option<&'a dyn Synthesizer>,
}

impl<'a> UnifyEval<'a> {
    fn ctx_for(&self, ei: usize) -> RefCtx<'a> {
        RefCtx {
            first: if self.elements[ei].has_ref {
                self.captures[..ei].iter().flatten().next().map(|c| c.0)
            } else {
                None
            },
            synth: self.synth,
        }
    }
}

fn collect_unify_pairs(
    block: &CompiledUnifyBlock,
    captures: &[Option<(usize, usize)>],
) -> Vec<(usize, usize)> {
    let mut tok_pairs: Vec<(usize, usize)> = Vec::new();
    for (ei, cap) in captures
        .iter()
        .enumerate()
        .take(block.elem_end)
        .skip(block.elem_start)
    {
        if block.ignored.contains(&ei) {
            continue;
        }
        if let Some((ts, te)) = *cap {
            for k in ts..te {
                tok_pairs.push((ei, k));
            }
        }
    }
    tok_pairs
}

/// Whether every `<unify>` block in `blocks` is satisfied for the captured tokens.
fn unifications_hold(
    blocks: &[CompiledUnifyBlock],
    elements: &[Elem],
    tokens: &[Token],
    captures: &[Option<(usize, usize)>],
    synth: Option<&dyn Synthesizer>,
) -> bool {
    let eval = UnifyEval {
        elements,
        tokens,
        captures,
        synth,
    };
    blocks.iter().all(|b| check_unification(b, &eval))
}

fn check_unification(block: &CompiledUnifyBlock, eval: &UnifyEval<'_>) -> bool {
    let tok_pairs = collect_unify_pairs(block, eval.captures);
    if tok_pairs.is_empty() {
        return true;
    }
    if tok_pairs.len() == 1 {
        return !block.negate;
    }
    let total: usize = block.features.iter().map(Vec::len).product();
    let unified = if total <= 64 {
        common_unify_mask_u64(block, eval, &tok_pairs, total).is_some()
    } else {
        common_unify_mask_wide(block, eval, &tok_pairs, total).is_some()
    };
    unified != block.negate
}

fn reading_tuple_mask_u64(block: &CompiledUnifyBlock, token: &Token, tag: Option<&str>) -> u64 {
    let mut r_mask = 1u64;
    let mut stride = 1usize;
    for equivs in &block.features {
        let mut f_bits = 0u64;
        for (e, eq_matcher) in equivs.iter().enumerate() {
            if eq_matcher.matches_reading(token, tag) {
                f_bits |= 1u64 << e;
            }
        }
        if f_bits == 0 {
            return 0;
        }
        let mut next = 0u64;
        for e in 0..equivs.len() {
            if (f_bits & (1u64 << e)) != 0 {
                next |= r_mask << (e * stride);
            }
        }
        r_mask = next;
        stride *= equivs.len();
    }
    r_mask
}

fn common_unify_mask_u64(
    block: &CompiledUnifyBlock,
    eval: &UnifyEval<'_>,
    tok_pairs: &[(usize, usize)],
    total: usize,
) -> Option<u64> {
    let mut common = if total == 64 {
        u64::MAX
    } else {
        (1u64 << total) - 1
    };
    for &(ei, k) in tok_pairs {
        let ctx = eval.ctx_for(ei);
        let token = &eval.tokens[k];
        let mut tok_mask = 0u64;
        if token.tags.is_empty() {
            tok_mask |= reading_tuple_mask_u64(block, token, None);
        } else {
            for t in &token.tags {
                if eval.elements[ei]
                    .matcher
                    .qualifies_tag(t, eval.tokens, k, &ctx)
                {
                    tok_mask |= reading_tuple_mask_u64(block, token, Some(t.as_str()));
                }
            }
        }
        common &= tok_mask;
        if common == 0 {
            return None;
        }
    }
    (common != 0).then_some(common)
}

fn accum_reading_wide(
    block: &CompiledUnifyBlock,
    token: &Token,
    tag: Option<&str>,
    r_mask: &mut [u64],
    next_mask: &mut [u64],
    out_mask: &mut [u64],
) {
    r_mask.fill(0);
    r_mask[0] = 1;
    let mut cur_max_idx = 0usize;
    let mut stride = 1usize;
    for equivs in &block.features {
        next_mask.fill(0);
        let mut any = false;
        for (e, eq_matcher) in equivs.iter().enumerate() {
            if !eq_matcher.matches_reading(token, tag) {
                continue;
            }
            any = true;
            let shift = e * stride;
            let cur_words = (cur_max_idx / 64) + 1;
            let w_shift = shift / 64;
            let b_shift = shift % 64;
            for wi in 0..cur_words {
                let val = r_mask[wi];
                if val == 0 {
                    continue;
                }
                if wi + w_shift < next_mask.len() {
                    next_mask[wi + w_shift] |= val << b_shift;
                }
                if b_shift != 0 && wi + w_shift + 1 < next_mask.len() {
                    next_mask[wi + w_shift + 1] |= val >> (64 - b_shift);
                }
            }
        }
        if !any {
            return;
        }
        r_mask.copy_from_slice(next_mask);
        cur_max_idx = (cur_max_idx + 1) * equivs.len() - 1;
        stride *= equivs.len();
    }
    for (om, rm) in out_mask.iter_mut().zip(r_mask.iter()) {
        *om |= *rm;
    }
}

fn common_unify_mask_wide(
    block: &CompiledUnifyBlock,
    eval: &UnifyEval<'_>,
    tok_pairs: &[(usize, usize)],
    total: usize,
) -> Option<Vec<u64>> {
    let words = total.div_ceil(64);
    let mut common = vec![u64::MAX; words];
    let rem = total % 64;
    if rem != 0 {
        common[words - 1] = (1u64 << rem) - 1;
    }
    let mut r_mask = vec![0u64; words];
    let mut next_mask = vec![0u64; words];
    let mut tok_mask = vec![0u64; words];

    for &(ei, k) in tok_pairs {
        let ctx = eval.ctx_for(ei);
        let token = &eval.tokens[k];
        tok_mask.fill(0);

        if token.tags.is_empty() {
            accum_reading_wide(
                block,
                token,
                None,
                &mut r_mask,
                &mut next_mask,
                &mut tok_mask,
            );
        } else {
            for t in &token.tags {
                if eval.elements[ei]
                    .matcher
                    .qualifies_tag(t, eval.tokens, k, &ctx)
                {
                    accum_reading_wide(
                        block,
                        token,
                        Some(t.as_str()),
                        &mut r_mask,
                        &mut next_mask,
                        &mut tok_mask,
                    );
                }
            }
        }
        let mut non_zero = false;
        for (c, tm) in common.iter_mut().zip(tok_mask.iter()) {
            *c &= *tm;
            non_zero |= *c != 0;
        }
        if !non_zero {
            return None;
        }
    }
    common.iter().any(|&w| w != 0).then_some(common)
}

/// Whether any of `antipatterns` matches an unmarked/marked token range overlapping
/// `rule_captures` — the LT suppression rule, shared by the grammar matcher and the disambiguator.
fn antipatterns_suppress(
    antipatterns: &[CompiledAntiPattern],
    tokens: &[Token],
    start: usize,
    end: usize,
    rule_captures: &[Option<(usize, usize)>],
    synth: Option<&dyn Synthesizer>,
    scratch: &mut MatchScratch,
) -> bool {
    scratch.skip_immunized = false;
    let is_sent_start = |t: &Token| t.text.is_empty() && t.span.start == t.span.end;
    let sent_lo = (0..=start.min(tokens.len().saturating_sub(1)))
        .rev()
        .find(|&k| is_sent_start(&tokens[k]))
        .unwrap_or(0);
    let sent_hi = (start.saturating_add(1)..tokens.len())
        .find(|&k| is_sent_start(&tokens[k]))
        .unwrap_or(tokens.len());
    let sent_tokens = &tokens[..sent_hi];
    antipatterns.iter().any(|ap| {
        // Overlap requires the antipattern to start before the rule match ends, and to end after
        // it starts. A match from `from` ends by `from + reach` (every element at its longest run
        // and skip), so it must start after `start - reach`. Clamp to the enclosing sentence so
        // `skip` antipatterns never suppress matches in the next sentence (matching LT's
        // per-sentence `match(AnalyzedSentence)`), and avoid quadratic scans on long texts.
        let reach: usize = ap.elements.iter().map(|e| e.max + e.skip).sum();
        let lo = start.saturating_sub(reach).max(sent_lo);
        let hi = end.min(sent_hi);
        (lo..hi).any(|from| {
            let stop = if ap.is_fixed_linear {
                match_fixed_linear(
                    &ap.elements,
                    sent_tokens,
                    from,
                    false,
                    false,
                    synth,
                    &mut scratch.captures,
                )
            } else {
                scratch.reset(ap.elements.len());
                match_elements_inner(&ap.elements, sent_tokens, from, scratch, synth, false)
            };
            let Some(stop) = stop else {
                return false;
            };
            let Some((ap_start, ap_end)) =
                marker_token_range(ap.marker, &scratch.captures, from, stop)
            else {
                return false;
            };
            let overlaps = rule_captures
                .iter()
                .flatten()
                .any(|&(cs, ce)| cs < ap_end && ap_start < ce);
            overlaps
                && unifications_hold(
                    &ap.unifications,
                    &ap.elements,
                    tokens,
                    &scratch.captures,
                    synth,
                )
        })
    })
}

/// Whether any of `rule`'s antipatterns suppresses its match `[start, end)` / `rule_captures`.
fn suppressed(
    rule: &CompiledRule,
    tokens: &[Token],
    start: usize,
    end: usize,
    rule_captures: &[Option<(usize, usize)>],
    synth: Option<&dyn Synthesizer>,
    scratch: &mut MatchScratch,
) -> bool {
    antipatterns_suppress(
        &rule.antipatterns,
        tokens,
        start,
        end,
        rule_captures,
        synth,
        scratch,
    )
}

/// Build a diagnostic from a successful match, or `None` if the marker is empty or no suggestion
/// renders.
/// LT's `matchPreservesCase` (`PatternRuleMatcher`, v6.8): a rule whose first suggestion starts with
/// a token reference, while some reference converts case, keeps its suggestions' case as written.
/// LT checks the suggestions inside `<message>` and those after it separately; the IR keeps one
/// list, so this checks the first suggestion of that list.
fn preserves_case(suggestions: &[IrSuggestion]) -> bool {
    let starts_with_ref = suggestions
        .first()
        .is_some_and(|s| matches!(s.parts.first(), Some(SugPart::Token { .. })));
    let converts = suggestions
        .iter()
        .flat_map(|s| &s.parts)
        .any(|p| matches!(p, SugPart::Token { case, .. } if !matches!(case, Case::Keep)));
    !(starts_with_ref && converts)
}

/// LT's adjustment of a suggestion's case to the matched text (`PatternRuleMatcher.createRuleMatch`
/// and the `RuleMatch` constructor, v6.8): all upper-case when the matched words are, otherwise a
/// capital first letter when the first marked word has one (the word after the sentence start, if
/// the marker begins there).
struct CaseAdjust<'a> {
    all_upper: bool,
    start_upper: bool,
    /// The marked text: an all-upper-case suggestion equal to it is left as written.
    original: &'a str,
}

impl<'a> CaseAdjust<'a> {
    /// The adjustment for a match whose marker starts at token `first`, whose pattern ends before
    /// token `end`, and whose marked text is `original`.
    fn new(adjust: bool, tokens: &[Token], first: usize, end: usize, original: &'a str) -> Self {
        let words: Vec<&str> = tokens[first..end].iter().map(|t| t.text.as_str()).collect();
        let first_text = words.first().copied().unwrap_or_default();
        let all_upper = words.iter().all(|w| !w.chars().any(char::is_lowercase))
            && words.iter().any(|w| w.chars().any(char::is_alphabetic))
            && (first_text.replace('\'', "").chars().count() > 1 || end - first > 1);
        // The zero-width sentence-start token has no case of its own: LT looks at the next one.
        let lead = if first_text.is_empty() && first + 1 < tokens.len() {
            tokens[first + 1].text.as_str()
        } else {
            first_text
        };
        Self {
            all_upper: adjust && all_upper,
            start_upper: adjust && lead.chars().next().is_some_and(char::is_uppercase),
            original,
        }
    }

    fn apply(&self, suggestion: String) -> String {
        // A single mixed-case word (`iPhone`) keeps its case even in upper-case text.
        if self.all_upper
            && (!crate::string_tools::is_mixed_case(&suggestion) || suggestion.contains(' '))
        {
            let upper = suggestion.to_uppercase();
            if upper == self.original {
                suggestion
            } else {
                upper
            }
        } else if self.start_upper {
            crate::capitalize_first(&suggestion)
        } else {
            suggestion
        }
    }
}

/// For a filter: the index of the last token each element matched, running over the elements (see
/// [`Matched::lasts`]).
fn last_tokens(captures: &[Option<(usize, usize)>]) -> Vec<Option<usize>> {
    let mut last = None;
    captures
        .iter()
        .map(|c| {
            if let Some((_, end)) = c {
                last = Some(end - 1);
            }
            last
        })
        .collect()
}

/// Replace each `(placeholder, value)` of a filter in `text`.
fn substitute(text: &str, subst: &[(&str, String)]) -> String {
    subst
        .iter()
        .fold(text.to_owned(), |t, (from, to)| t.replace(from, to))
}

fn allows_empty(rule: &CompiledRule) -> bool {
    rule.suggestions.is_empty()
        && rule
            .filter
            .as_ref()
            .is_none_or(|f| !f.supplies_suggestions())
}

#[allow(
    clippy::too_many_arguments,
    reason = "the match, its analysis and the filter's verdict all feed one diagnostic"
)]
fn render(
    rule: &CompiledRule,
    text: &str,
    tokens: &[Token],
    sentence: std::ops::Range<usize>,
    start: usize,
    end: usize,
    captures: &[Option<(usize, usize)>],
    synthesizer: Option<&dyn Synthesizer>,
    lexicon: Option<&dyn Lexicon>,
    verdict: Verdict,
) -> Option<Diagnostic> {
    let (mtok_start, mtok_end) = marker_token_range(rule.marker, captures, start, end)?;
    let span = Span {
        start: tokens[mtok_start].span.start,
        end: tokens[mtok_end - 1].span.end,
    };

    let case = CaseAdjust::new(
        rule.adjust_case,
        tokens,
        mtok_start,
        end,
        text.get(span.start..span.end).unwrap_or_default(),
    );
    // A filter that keeps the match may fill placeholders (`{realYear}`) in its message and
    // suggestions; one that replaces it brings its own span, suggestions and maybe message.
    let subst: &[(&str, String)] = match &verdict {
        Verdict::Keep(subst) => subst,
        Verdict::Reject | Verdict::Rewrite(_) | Verdict::Replace(_) => &[],
    };
    let rendered: Vec<Vec<String>> = rule
        .suggestions
        .iter()
        .map(|s| {
            s.as_ref().map_or_else(Vec::new, |s| {
                render_suggestion(s, text, tokens, captures, synthesizer, lexicon)
                    .into_iter()
                    .map(|r| case.apply(substitute(&r, subst)))
                    .collect()
            })
        })
        .collect();
    let message = |subst: &[(&str, String)]| {
        substitute(
            &render_message(&rule.message, &rendered, |n| {
                captured_surface(n, text, tokens, captures)
            }),
            subst,
        )
    };
    if let Verdict::Replace(rep) = verdict {
        if rep.suggestions.is_empty() {
            return None;
        }
        let suggestions = dedup_suggestions(std::iter::once((rep.suggestions.as_slice(), false)));
        return Some(Diagnostic {
            span: rep.span,
            code: rule.id.clone(),
            message: rep.message.unwrap_or_else(|| message(&rep.subst)),
            suggestions,
            source: Source::Grammar,
            priority: rule.priority,
        });
    }
    let suggestions = dedup_suggestions(rendered.iter().zip(&rule.suggestions).map(|(r, t)| {
        (
            r.as_slice(),
            t.as_ref().is_some_and(CompiledSuggestion::deletes),
        )
    }));
    let (mut span, mut suggestions) = match &verdict {
        Verdict::Rewrite(edit) => rewrite(edit, text, span, suggestions),
        _ => (span, suggestions),
    };
    let mut msg = message(subst);
    let mut allow_empty = allows_empty(rule);
    if let Some(f) = rule.filter.as_ref().filter(|f| f.is_post_render()) {
        let lasts = last_tokens(captures);
        let outcome = apply_post_filter(
            rule,
            f,
            PostFilterCtx {
                text,
                tokens,
                sentence_start: sentence.start,
                sentence_end: sentence.end,
                match_start: start,
                match_end: end,
                lasts: &lasts,
                span,
                message: msg,
                suggestions: suggestions.into_iter().map(|s| s.replacement).collect(),
                synthesizer,
                lexicon,
            },
        )?;
        span = outcome.0;
        msg = outcome.1;
        suggestions = outcome.2;
        allow_empty = outcome.3;
    }
    if suggestions.is_empty() && !allow_empty {
        return None;
    }
    Some(finalize_diagnostic(
        rule,
        text,
        tokens,
        sentence.start,
        mtok_start,
        span,
        msg,
        suggestions,
    ))
}

/// Mirror LT 6.8 `PatternRuleMatcher`: when a rule's suggestions start with `,` (e.g.
/// `<suggestion>, pero</suggestion>`, `<suggestion>, and</suggestion>`, `<suggestion>, ob</suggestion>`),
/// extend `span.start` back over the preceding whitespace to the previous token's end so
/// replacing `span` produces `", word"` instead of `" , word"`.
#[allow(clippy::too_many_arguments)]
fn finalize_diagnostic(
    rule: &CompiledRule,
    text: &str,
    tokens: &[Token],
    sentence_start: usize,
    mtok_start: usize,
    mut span: Span,
    message: String,
    suggestions: Vec<Suggestion>,
) -> Diagnostic {
    let has_leading_comma = suggestions.iter().any(|s| s.replacement.starts_with(','));
    let all_comma_or_space = suggestions
        .iter()
        .all(|s| s.replacement.starts_with(',') || s.replacement.starts_with(' '));
    if mtok_start > sentence_start
        && span.start == tokens[mtok_start].span.start
        && has_leading_comma
        && all_comma_or_space
    {
        let prev = &tokens[mtok_start - 1];
        if prev.span.start < prev.span.end
            && prev.span.end < span.start
            && text
                .get(prev.span.end..span.start)
                .is_some_and(|gap| gap.chars().all(char::is_whitespace))
        {
            span.start = prev.span.end;
        }
    }
    Diagnostic {
        span,
        code: rule.id.clone(),
        message,
        suggestions,
        source: Source::Grammar,
        priority: rule.priority,
    }
}

fn apply_post_filter(
    rule: &CompiledRule,
    filter: &CompiledFilter,
    ctx: PostFilterCtx<'_>,
) -> Option<(Span, String, Vec<Suggestion>, bool)> {
    match filter.evaluate_post(ctx)? {
        PostVerdict::Reject => None,
        PostVerdict::Keep {
            span,
            message,
            suggestions,
            allow_empty_suggestions,
        } => {
            let deletes = rule
                .suggestions
                .iter()
                .any(|s| s.as_ref().is_some_and(CompiledSuggestion::deletes));
            let deduped = dedup_suggestions(std::iter::once((suggestions.as_slice(), deletes)));
            Some((span, message, deduped, allow_empty_suggestions))
        }
    }
}

/// Apply a filter's [`Rewrite`] to a rendered match; the message is not touched, as in LT.
fn rewrite(
    edit: &Rewrite,
    text: &str,
    span: Span,
    suggestions: Vec<Suggestion>,
) -> (Span, Vec<Suggestion>) {
    let only = |replacement: String| vec![Suggestion { replacement }];
    match edit {
        Rewrite::OrdinalSuffix => {
            let first = suggestions
                .first()
                .map(|s| crate::suggestion_filter::ordinal_suffix(&s.replacement));
            (span, first.map_or(suggestions, only))
        }
        Rewrite::Suggestion(replacement) => (span, only(replacement.clone())),
        Rewrite::Suggestions(all) => (
            span,
            all.iter()
                .map(|r| Suggestion {
                    replacement: r.clone(),
                })
                .collect(),
        ),
        Rewrite::SuppressMisspelled(filter) => (
            span,
            filter
                .apply(suggestions.into_iter().map(|s| s.replacement).collect())
                .into_iter()
                .map(|replacement| Suggestion { replacement })
                .collect(),
        ),
        Rewrite::UnderlineSpaces { before, after } => (
            crate::suggestion_filter::underline_spaces(text, span, *before, *after),
            suggestions,
        ),
        Rewrite::InsertComma(filter) => {
            let rendered: Vec<String> = suggestions.into_iter().map(|s| s.replacement).collect();
            (
                span,
                filter
                    .apply(&rendered)
                    .into_iter()
                    .map(|replacement| Suggestion { replacement })
                    .collect(),
            )
        }
        Rewrite::FindSuggestions(found) => {
            let rendered = suggestions.into_iter().map(|s| s.replacement).collect();
            let original = text.get(span.start..span.end).unwrap_or_default();
            let out = crate::find_suggestions::finish(found, rendered, original);
            (
                span,
                out.into_iter()
                    .map(|replacement| Suggestion { replacement })
                    .collect(),
            )
        }
    }
}

/// The text of the token(s) captured by the `no`-th (1-based) pattern element, or `None` if that
/// element matched nothing: one token's own text, or the source span of several. Shared by suggestion
/// and message rendering.
fn captured_surface(
    no: usize,
    text: &str,
    tokens: &[Token],
    captures: &[Option<(usize, usize)>],
) -> Option<String> {
    let (ts, te) = captures
        .get(capture_index(no, captures)?)
        .copied()
        .flatten()?;
    // LT renders a reference from the token's text, which its tokenizer may have normalised (the
    // English one turns `’s` into `'s`), not from the source (MatchState.java:116-117 at v6.8).
    if te - ts == 1 {
        return Some(tokens[ts].text.clone());
    }
    text.get(tokens[ts].span.start..tokens[te - 1].span.end)
        .map(str::to_owned)
}

/// Render a rule message: each inline-suggestion marker (see [`rlt_ir::MESSAGE_SUGGESTION_START`])
/// becomes what that suggestion rendered, forms joined by ", " as LT lists several synthesized forms
/// (`PatternRuleMatcher.formatMultipleSynthesis`), or its `\N` fallback when it rendered nothing;
/// the remaining text has its `\N` references resolved. Rendered suggestions are not scanned again.
fn render_message(
    message: &str,
    rendered: &[Vec<String>],
    resolve: impl Fn(usize) -> Option<String>,
) -> String {
    let mut out = String::with_capacity(message.len());
    let mut rest = message;
    while let Some(start) = rest.find(rlt_ir::MESSAGE_SUGGESTION_START) {
        out.push_str(&render_message_refs(&rest[..start], &resolve));
        let body = &rest[start + rlt_ir::MESSAGE_SUGGESTION_START.len_utf8()..];
        let Some(end) = body.find(rlt_ir::MESSAGE_SUGGESTION_END) else {
            rest = body; // malformed: drop the stray marker, keep the text
            continue;
        };
        let (index, fallback) = body[..end]
            .split_once(rlt_ir::MESSAGE_SUGGESTION_FALLBACK)
            .unwrap_or(("", &body[..end]));
        match index.parse::<usize>().ok().and_then(|k| rendered.get(k)) {
            Some(forms) if !forms.is_empty() => out.push_str(&forms.join(", ")),
            _ => out.push_str(&render_message_refs(fallback, &resolve)),
        }
        rest = &body[end + rlt_ir::MESSAGE_SUGGESTION_END.len_utf8()..];
    }
    out.push_str(&render_message_refs(rest, &resolve));
    out
}

/// Substitute `\N` backreferences in a message with `resolve(N)` (the Nth matched token/group surface);
/// an unresolved ref is left literal. LT messages embed `<match>`/`<suggestion>` (lowered to `\N`), so
/// without this they render with the words missing or the raw `\1` showing.
fn render_message_refs(message: &str, resolve: &impl Fn(usize) -> Option<String>) -> String {
    let mut out = String::with_capacity(message.len());
    let mut rest = message;
    while let Some(bs) = rest.find('\\') {
        out.push_str(&rest[..bs]);
        let after = &rest[bs + 1..];
        let digits: String = after.chars().take_while(char::is_ascii_digit).collect();
        if let Some(v) = digits.parse::<usize>().ok().and_then(resolve) {
            out.push_str(&v);
        } else {
            out.push('\\');
            out.push_str(&digits);
        }
        rest = &after[digits.len()..];
    }
    out.push_str(rest);
    out
}

/// Token-index range `[start, end)` the diagnostic span covers: the marked elements' captures, or
/// the whole match when there is no `<marker>`.
fn marker_token_range(
    marker: Option<(usize, usize)>,
    captures: &[Option<(usize, usize)>],
    start: usize,
    end: usize,
) -> Option<(usize, usize)> {
    let Some((mi_start, mi_end)) = marker else {
        return (end > start).then_some((start, end));
    };
    let mut lo = usize::MAX;
    let mut hi = 0;
    for cap in captures.iter().take(mi_end).skip(mi_start).flatten() {
        lo = lo.min(cap.0);
        hi = hi.max(cap.1);
    }
    (hi > lo).then_some((lo, hi))
}

/// Render one suggestion template against the captured tokens: one string per combination of the
/// forms its [`CompiledPart::Synth`] parts produce (the first such part varies slowest, as in LT's
/// `PatternRuleMatcher.formatMultipleSynthesis`), or none if a token reference is missing.
///
/// A reference to an optional element that matched nothing renders as nothing and takes one of the
/// spaces around it with it (LT `formatMatches`, lines 273-279, and `concatWithoutExtraSpace`).
fn render_suggestion(
    sug: &CompiledSuggestion,
    text: &str,
    tokens: &[Token],
    captures: &[Option<(usize, usize)>],
    synthesizer: Option<&dyn Synthesizer>,
    lexicon: Option<&dyn Lexicon>,
) -> Vec<String> {
    let mut out = vec![String::new()];
    let mut skip_leading_space = false;
    for (i, part) in sug.parts.iter().enumerate() {
        match part {
            CompiledPart::Text(t) => {
                let t = if std::mem::take(&mut skip_leading_space) {
                    t.strip_prefix(' ').unwrap_or(t)
                } else {
                    t
                };
                for o in &mut out {
                    o.push_str(t);
                }
            }
            CompiledPart::Token { no, .. } | CompiledPart::Synth { no, .. }
                if is_unmatched_optional(*no, captures) =>
            {
                // The element's own skipped tokens (`include_skipped`) render nothing either.
                let next = sug.parts[i + 1..]
                    .iter()
                    .find(|p| !matches!(p, CompiledPart::Skipped { no: n, .. } if n == no));
                skip_leading_space = drop_extra_space(&mut out, next);
            }
            CompiledPart::Token {
                no,
                case,
                regex,
                text: fixed,
                suppress_misspelled,
            } => {
                let Some(surface) = captured_surface(*no, text, tokens, captures) else {
                    return Vec::new();
                };
                let base = fixed.as_deref().unwrap_or(&surface);
                let transformed = match regex {
                    Some((re, rep)) => re.replace_all(base, rep),
                    None => base.to_owned(),
                };
                let copy = apply_case(&transformed, *case, &surface);
                if *suppress_misspelled
                    && lexicon.is_some_and(|lex| lex.word_tags(&copy).is_empty())
                {
                    return Vec::new();
                }
                for o in &mut out {
                    o.push_str(&copy);
                }
            }
            CompiledPart::Synth { no, case, synth } => {
                let (Some(synthesizer), Some(token)) =
                    (synthesizer, captured_token(*no, tokens, captures))
                else {
                    return Vec::new();
                };
                let Some(forms) = synth.forms(synthesizer, token) else {
                    return Vec::new();
                };
                let forms: Vec<String> = forms
                    .iter()
                    .map(|f| apply_case(f, *case, &token.text))
                    .collect();
                out = out
                    .iter()
                    .flat_map(|prefix| forms.iter().map(move |f| format!("{prefix}{f}")))
                    .collect();
            }
            CompiledPart::Skipped { no, following } => {
                let skipped = skipped_surface(*no, *following, text, tokens, captures);
                for o in &mut out {
                    o.push_str(&skipped);
                }
            }
        }
    }
    out
}

/// The tokens between the `no`-th element's match and the next element that matched, as LT's
/// `MatchState.setToken` joins them (`MatchState.java:92-103`, v6.8): each token's text, after a
/// space where whitespace precedes it, except before the first one when `following`. Empty when
/// the element matched nothing, skipped nothing, or no later element matched.
fn skipped_surface(
    no: usize,
    following: bool,
    text: &str,
    tokens: &[Token],
    captures: &[Option<(usize, usize)>],
) -> String {
    let Some(i) = capture_index(no, captures) else {
        return String::new();
    };
    let (Some((_, end)), Some((next, _))) = (
        captures[i],
        captures[i + 1..].iter().flatten().next().copied(),
    ) else {
        return String::new();
    };
    let mut out = String::new();
    for k in end..next {
        let gap = text
            .get(tokens[k - 1].span.end..tokens[k].span.start)
            .unwrap_or_default();
        if gap.chars().any(char::is_whitespace) && !(following && k == end) {
            out.push(' ');
        }
        out.push_str(&tokens[k].text);
    }
    out
}

/// Whether pattern element `no` (1-based) exists but matched no token (`min="0"`).
fn is_unmatched_optional(no: usize, captures: &[Option<(usize, usize)>]) -> bool {
    no.checked_sub(1)
        .and_then(|i| captures.get(i))
        .is_some_and(Option::is_none)
}

/// The capture slot a 1-based reference `no` reads. LT clamps a reference past the pattern's last
/// element to that element (`PatternRuleMatcher.formatMatches`, v6.8 line 284:
/// `l <= Math.min(j, positions.length - 1)`), for `\N` and `<match no>` alike.
fn capture_index(no: usize, captures: &[Option<(usize, usize)>]) -> Option<usize> {
    Some(no.checked_sub(1)?.min(captures.len().checked_sub(1)?))
}

/// LT's `concatWithoutExtraSpace` for a removed reference between `out` and the `next` part: a
/// space before it goes when what follows starts with whitespace or punctuation (or ends the
/// suggestion); at the start of the suggestion, a space after it goes instead. Returns whether the
/// next text part must drop its leading space.
fn drop_extra_space(out: &mut [String], next: Option<&CompiledPart>) -> bool {
    let next_text = match next {
        None => Some(""),
        Some(CompiledPart::Text(t)) => Some(t.as_str()),
        Some(_) => None,
    };
    let Some(right) = next_text else {
        return false;
    };
    let closes_gap =
        right.is_empty() || right.starts_with(|c: char| c.is_whitespace() || ",:;.!?".contains(c));
    let mut popped = false;
    if closes_gap {
        for o in out.iter_mut() {
            if o.ends_with(' ') {
                o.pop();
                popped = true;
            }
        }
    }
    // Only at the start of the suggestion, where there is no text to the left.
    !popped && out.iter().all(String::is_empty) && right.starts_with(' ')
}

/// The first token captured by the `no`-th (1-based) pattern element: the one LT's `MatchState`
/// formats (`setToken(tokens, index, next)`), or `None` if that element matched nothing.
fn captured_token<'t>(
    no: usize,
    tokens: &'t [Token],
    captures: &[Option<(usize, usize)>],
) -> Option<&'t Token> {
    let (first, _) = captures
        .get(capture_index(no, captures)?)
        .copied()
        .flatten()?;
    tokens.get(first)
}

/// Apply a [`Case`] transform to a copied token surface.
/// Apply a `case_conversion` to `s`; `sample` is the matched token's surface, which `Preserve`
/// follows (LT's `CaseConversionHelper.convertCase`).
fn apply_case(s: &str, case: Case, sample: &str) -> String {
    match case {
        Case::Upper => s.to_uppercase(),
        Case::Lower => s.to_lowercase(),
        Case::StartUpper => crate::capitalize_first(s),
        Case::StartLower => crate::lowercase_first(s),
        Case::FirstUpper => crate::capitalize_first(&s.to_lowercase()),
        Case::Preserve if sample.chars().next().is_some_and(char::is_uppercase) => {
            if sample.chars().any(char::is_lowercase) {
                crate::capitalize_first(s)
            } else {
                s.to_uppercase()
            }
        }
        Case::Keep | Case::Preserve => s.to_owned(),
    }
}

// ---- Disambiguation: applying disambiguation.xml tag-actions over a tagged token sequence --------

/// Runs LanguageTool's `disambiguation.xml` rules (plus optional `multiwords.txt` chunker) over
/// a tagged token sequence, mutating tags/lemmas/chunks/flags to narrow or fix the raw-lexicon
/// analyses before the L2 grammar matcher keys on them. Reuses the exact pattern-matching engine
/// the grammar matcher uses.
pub struct Disambiguator {
    multiwords: MultiWordMatcher,
    has_add_chunk: bool,
    rules: Vec<CompiledDisambig>,
    by_word: FxHashMap<Box<str>, Vec<usize>>,
    always: Vec<usize>,
    writes_sent_start: bool,
    first_text_regexes: Vec<TextRegex>,
    /// The taggers the rules' filters tag single words with.
    lexicons: FilterLexicons,
}

/// LT's `MultiWordChunker` lexicon index for phrases from `multiwords.txt`.
#[derive(Default)]
struct MultiWordMatcher {
    /// First space-separated word (plus hyphen/apostrophe prefix) -> max space-word count.
    m_start_space: FxHashMap<String, usize>,
    /// First char of space-free phrase -> max character length.
    m_start_no_space: FxHashMap<char, usize>,
    /// Exact and cased phrase variants -> assigned multiword POS tag.
    phrase_tags: FxHashMap<String, String>,
}

impl MultiWordMatcher {
    fn new(entries: &[MultiwordEntry]) -> Self {
        let mut m_start_space: FxHashMap<String, usize> = FxHashMap::default();
        let mut m_start_no_space: FxHashMap<char, usize> = FxHashMap::default();
        let mut phrase_tags: FxHashMap<String, String> =
            FxHashMap::with_capacity_and_hasher(entries.len() * 3, FxBuildHasher);

        let bump_space = |map: &mut FxHashMap<String, usize>, key: String, words: usize| {
            map.entry(key)
                .and_modify(|max| *max = (*max).max(words))
                .or_insert(words);
        };
        let bump_no_space = |map: &mut FxHashMap<char, usize>, key: char, chars: usize| {
            map.entry(key)
                .and_modify(|max| *max = (*max).max(chars))
                .or_insert(chars);
        };

        // Pass 1: exact entries (later entries overwrite earlier ones, matching Java `Map.put`).
        for entry in entries {
            if entry.phrase.is_empty() {
                continue;
            }
            phrase_tags.insert(entry.phrase.clone(), entry.postag.clone());
            if let Some((first_word, _)) = entry.phrase.split_once(' ') {
                let word_count = entry.phrase.split(' ').count();
                bump_space(&mut m_start_space, first_word.to_owned(), word_count);
                bump_space(
                    &mut m_start_space,
                    crate::capitalize_first(first_word),
                    word_count,
                );
                bump_space(&mut m_start_space, first_word.to_uppercase(), word_count);
                if let Some(pos) = first_word.find(['-', '\'']) {
                    if pos > 0 {
                        let prefix = &first_word[..pos];
                        bump_space(&mut m_start_space, prefix.to_owned(), word_count);
                        bump_space(
                            &mut m_start_space,
                            crate::capitalize_first(prefix),
                            word_count,
                        );
                        bump_space(&mut m_start_space, prefix.to_uppercase(), word_count);
                    }
                }
            } else if let Some(first_char) = entry.phrase.chars().next() {
                let char_len = entry.phrase.chars().count();
                bump_no_space(&mut m_start_no_space, first_char, char_len);
                for uc in first_char.to_uppercase() {
                    bump_no_space(&mut m_start_no_space, uc, char_len);
                }
            }
        }

        // Pass 2: case variants (`allowFirstCapitalized = true`, `allowAllUppercase = true`) with
        // lower priority than exact lexicon entries.
        for entry in entries {
            if entry.phrase.is_empty() {
                continue;
            }
            phrase_tags
                .entry(crate::capitalize_first(&entry.phrase))
                .or_insert_with(|| entry.postag.clone());
            phrase_tags
                .entry(entry.phrase.to_uppercase())
                .or_insert_with(|| entry.postag.clone());
        }

        Self {
            m_start_space,
            m_start_no_space,
            phrase_tags,
        }
    }

    fn apply(&self, tokens: &mut [Token]) {
        if self.phrase_tags.is_empty() {
            return;
        }
        let mut i = 0;
        while i < tokens.len() {
            if tokens[i].text.is_empty() {
                i += 1;
                continue;
            }
            let mut best: Option<(usize, &str, String)> = None;

            if let Some(&max_words) = self.m_start_space.get(&tokens[i].text) {
                let mut buf = tokens[i].text.clone();
                let mut words = 1usize;
                for j in i + 1..tokens.len() {
                    if tokens[j].text.is_empty() {
                        break;
                    }
                    if has_space_before(tokens, j) {
                        words += 1;
                        if words > max_words {
                            break;
                        }
                        buf.push(' ');
                    }
                    buf.push_str(&tokens[j].text);
                    if let Some(tag) = self.phrase_tags.get(&buf) {
                        if best.as_ref().is_none_or(|b| j > b.0) {
                            best = Some((j, tag.as_str(), buf.clone()));
                        }
                    }
                }
            }

            if let Some(fc) = tokens[i].text.chars().next() {
                if let Some(&max_chars) = self.m_start_no_space.get(&fc) {
                    let mut buf = String::new();
                    let mut chars = 0usize;
                    for j in i..tokens.len() {
                        if tokens[j].text.is_empty() || (j > i && has_space_before(tokens, j)) {
                            break;
                        }
                        buf.push_str(&tokens[j].text);
                        chars += tokens[j].text.chars().count();
                        if chars > max_chars {
                            break;
                        }
                        if let Some(tag) = self.phrase_tags.get(&buf) {
                            if best.as_ref().is_none_or(|b| j > b.0) {
                                best = Some((j, tag.as_str(), buf.clone()));
                            }
                        }
                    }
                }
            }

            if let Some((end_idx, postag, phrase)) = best {
                for tok in &mut tokens[i..=end_idx] {
                    tok.ignore_spelling = true;
                }
                if postag != "_NONE_" && !postag.is_empty() {
                    if end_idx == i {
                        crate::push_unique(&mut tokens[i].tags, postag);
                        crate::push_unique(&mut tokens[i].lemmas, &phrase);
                    } else {
                        let next_tag = multiword_next_postag(postag);
                        for (off, tok) in tokens[i..=end_idx].iter_mut().enumerate() {
                            let tag = if off == 0 { postag } else { next_tag.as_str() };
                            replace_tags_preserving_boundaries(&mut tok.tags, &[tag.to_owned()]);
                            tok.lemmas = vec![phrase.clone()];
                        }
                    }
                }
                i = end_idx + 1;
            } else {
                i += 1;
            }
        }
    }
}

fn multiword_next_postag(tag: &str) -> String {
    if tag.starts_with("NC") && tag.len() >= 4 {
        format!("AQ0{}0", &tag[2..4])
    } else if let Some(rest) = tag.strip_prefix("N ") {
        format!("J {rest}")
    } else {
        tag.to_owned()
    }
}

fn is_boundary_tag(tag: &str) -> bool {
    tag == "SENT_START" || tag == "SENT_END"
}

fn add_disambig_tag(tags: &mut Vec<String>, pos: &str) {
    if !is_boundary_tag(pos) && pos != "UNKNOWN" {
        tags.retain(|t| t != "UNKNOWN");
    }
    crate::push_unique(tags, pos);
}

fn ensure_unknown_if_untagged(tags: &mut Vec<String>) {
    if !tags.iter().any(|t| !is_boundary_tag(t)) {
        crate::push_unique(tags, "UNKNOWN");
    }
}

fn replace_tags_preserving_boundaries(tags: &mut Vec<String>, new_tags: &[String]) {
    let has_start = tags.iter().any(|t| t == "SENT_START");
    let has_end = tags.iter().any(|t| t == "SENT_END");
    tags.clear();
    for t in new_tags {
        crate::push_unique(tags, t);
    }
    if has_start {
        crate::push_unique(tags, "SENT_START");
    }
    if has_end {
        crate::push_unique(tags, "SENT_END");
    }
}

/// A disambiguation rule compiled for matching: pattern elements, the marked element range (the
/// tokens the action mutates), the antipatterns that suppress it, and the action.
struct CompiledDisambig {
    /// The LT rule id, for tracing.
    id: String,
    elements: Vec<Elem>,
    /// Words a text needs for the rule to match ([`CompiledRule::required_words`]). Actions change
    /// only tags, lemmas, chunks, or flags, never a token's text, so this holds throughout.
    required: Vec<Vec<String>>,
    /// Whether element 0 is `min >= 1`, no back-ref, and requires `SENT_START`.
    first_sent_start: bool,
    /// Optional small surface-word filter on element 0 (when `1..=16` words).
    first_words: Option<Box<[Box<str>]>>,
    is_fixed_linear: bool,
    /// Cached element-0 immutable text regex: `(re_id, negate, is_sole_first_test)`.
    first_text_re: Option<(usize, bool, bool)>,
    marker: Option<(usize, usize)>,
    /// The pattern's `<unify>` blocks, checked on every match.
    unifications: Vec<CompiledUnifyBlock>,
    /// The antipatterns, those without `chunk`/`chunk_re` constraints first.
    antipatterns: Vec<CompiledAntiPattern>,
    /// How many of `antipatterns` have no chunk constraint: the ones that apply to a sentence
    /// without chunk tags.
    chunk_free_antipatterns: usize,
    /// The pattern has a `chunk`/`chunk_re` constraint, so the rule runs only on a sentence that
    /// carries chunk tags. Without them it stays inert and its chunk-constrained antipatterns are
    /// left out, rather than either running unconstrained.
    needs_chunks: bool,
    /// The rule's `<filter>`, which may reject a match.
    filter: Option<DisambigFilter>,
    action: CompiledAction,
}

/// A compiled [`TagAction`]: postag/lemma/chunk/flag edits applied to matched token(s).
enum CompiledAction {
    Replace {
        postags: Vec<String>,
        lemmas: Vec<String>,
    },
    ReplacePerToken {
        readings: Vec<WdReading>,
    },
    Add {
        postags: Vec<String>,
        lemmas: Vec<String>,
    },
    AddPerToken {
        readings: Vec<WdReading>,
    },
    Remove {
        tags: Vec<TagMatch>,
        lemmas: Vec<String>,
    },
    RemovePerToken {
        readings: Vec<WdReading>,
    },
    Filter {
        tags: Vec<TagMatch>,
    },
    FilterAll,
    Unify,
    /// Set [`Token::immunized`].
    Immunize,
    /// Set [`Token::ignore_spelling`].
    IgnoreSpelling,
    /// Attach chunk tags 1-to-1 across marked tokens.
    AddChunk {
        chunks: Vec<String>,
    },
}

struct DisambigHit {
    start: usize,
    end: usize,
    captures: Vec<Option<(usize, usize)>>,
}

struct DisambigIndex {
    by_word: FxHashMap<Box<str>, Vec<usize>>,
    always: Vec<usize>,
    writes_sent_start: bool,
    first_text_regexes: Vec<TextRegex>,
}

fn build_disambig_index(rules: &mut [CompiledDisambig]) -> DisambigIndex {
    let mut by_word: FxHashMap<Box<str>, Vec<usize>> = FxHashMap::default();
    let mut always = Vec::new();
    let mut writes_sent_start = false;
    let mut first_text_regexes: Vec<TextRegex> = Vec::new();
    let mut re_ids: FxHashMap<(u8, usize), usize> = FxHashMap::default();
    for (idx, rule) in rules.iter_mut().enumerate() {
        writes_sent_start |= match &rule.action {
            CompiledAction::Replace { postags, .. } | CompiledAction::Add { postags, .. } => {
                postags.iter().any(|t| t == "SENT_START")
            }
            CompiledAction::ReplacePerToken { readings }
            | CompiledAction::AddPerToken { readings } => readings
                .iter()
                .any(|r| r.pos.as_deref() == Some("SENT_START")),
            _ => false,
        };
        if let Some(first) = rule.elements.first() {
            if first.min >= 1 && !first.has_ref {
                if let Matcher::One(m) = &first.matcher {
                    if !m.inflected {
                        if let Some(TextMatch::Regex(re)) = &m.text {
                            let key = match re {
                                TextRegex::Linear(arc) => (0u8, Arc::as_ptr(arc) as usize),
                                TextRegex::Backtracking(arc) => (1u8, Arc::as_ptr(arc) as usize),
                            };
                            let re_id = *re_ids.entry(key).or_insert_with(|| {
                                let id = first_text_regexes.len();
                                first_text_regexes.push(re.clone());
                                id
                            });
                            let is_sole = m.postag.is_none()
                                && !m.negate_pos
                                && m.chunk.is_none()
                                && m.space_before.is_none()
                                && m.exceptions.is_empty();
                            rule.first_text_re = Some((re_id, m.negate, is_sole));
                        }
                    }
                }
            }
        }
        if let Some(clause) = smallest_clause(&rule.required) {
            for w in clause {
                if let Some(list) = by_word.get_mut(w.as_str()) {
                    list.push(idx);
                } else {
                    by_word.insert(w.as_str().into(), vec![idx]);
                }
            }
        } else {
            always.push(idx);
        }
    }
    DisambigIndex {
        by_word,
        always,
        writes_sent_start,
        first_text_regexes,
    }
}

impl Disambiguator {
    /// Compile a set of disambiguation rules (skipping unsupported/unmatchable ones).
    #[must_use]
    pub fn new(rules: &[DisambigRule]) -> Self {
        let mut compiled: Vec<CompiledDisambig> =
            crate::regex_cache::scoped(|| rules.iter().filter_map(compile_disambig).collect());
        let idx = build_disambig_index(&mut compiled);
        let has_add_chunk = compiled
            .iter()
            .any(|r| matches!(r.action, CompiledAction::AddChunk { .. }));
        Self {
            multiwords: MultiWordMatcher::default(),
            has_add_chunk,
            rules: compiled,
            by_word: idx.by_word,
            always: idx.always,
            writes_sent_start: idx.writes_sent_start,
            first_text_regexes: idx.first_text_regexes,
            lexicons: FilterLexicons::default(),
        }
    }

    /// Compile from a full [`DisambigBundle`] (multiword entries + XML rules).
    #[must_use]
    pub fn from_bundle(bundle: &DisambigBundle) -> Self {
        let mut compiled: Vec<CompiledDisambig> = crate::regex_cache::scoped(|| {
            bundle.rules.iter().filter_map(compile_disambig).collect()
        });
        let idx = build_disambig_index(&mut compiled);
        let has_add_chunk = compiled
            .iter()
            .any(|r| matches!(r.action, CompiledAction::AddChunk { .. }));
        Self {
            multiwords: MultiWordMatcher::new(&bundle.multiwords),
            has_add_chunk,
            rules: compiled,
            by_word: idx.by_word,
            always: idx.always,
            writes_sent_start: idx.writes_sent_start,
            first_text_regexes: idx.first_text_regexes,
            lexicons: FilterLexicons::default(),
        }
    }

    /// Give the rules' filters the language's own tagger (`PartialPosTagFilter`), as single-word
    /// lookups. Without it those rules never apply.
    pub fn set_lexicon(&mut self, own: Arc<dyn Lexicon>) {
        self.lexicons.own = Some(own);
    }

    /// Whether some rule's filter needs LT's en-US tagger ([`set_english_lexicon`](Self::set_english_lexicon)).
    #[must_use]
    pub fn needs_english(&self) -> bool {
        self.rules
            .iter()
            .any(|r| matches!(r.filter, Some(DisambigFilter::IsEnglishWord { .. })))
    }

    /// Give the rules' filters LT's en-US tagger (`IsEnglishWordFilter`, used by de, fr and es).
    /// Without it those rules never apply, as in LT without English.
    pub fn set_english_lexicon(&mut self, english: Arc<dyn Lexicon>) {
        self.lexicons.english = Some(english);
    }

    /// Compile from the rkyv artifact produced by the converter.
    ///
    /// # Errors
    /// Returns an error if `bytes` is not a valid disambiguation bundle.
    pub fn from_rkyv_bytes(bytes: &[u8]) -> Result<Self, rkyv::rancor::Error> {
        Ok(Self::from_bundle(&rlt_ir::deserialize_disambig_bundle(
            bytes,
        )?))
    }

    /// Number of compiled (applicable) rules.
    #[must_use]
    pub fn rule_count(&self) -> usize {
        self.rules.len()
    }

    /// Apply multiwords first, then every rule in order, mutating `tokens`.
    pub fn disambiguate(&self, tokens: &mut [Token]) {
        if tokens.is_empty() {
            return;
        }
        self.multiwords.apply(tokens);
        if self.has_add_chunk {
            for tok in tokens.iter_mut() {
                tok.chunks.get_or_insert_with(Vec::new);
            }
        }
        if self.rules.is_empty() {
            return;
        }
        let lower: Vec<String> = tokens
            .iter()
            .map(|t| crate::fold_case(&t.text).collect())
            .collect();
        let sent_starts: Vec<usize> = tokens
            .iter()
            .enumerate()
            .filter_map(|(k, tok)| tok.tags.iter().any(|t| t == "SENT_START").then_some(k))
            .collect();
        let words = TextWords::from_lower(&lower);
        let chunked = tokens.first().is_some_and(|t| t.chunks.is_some());
        let mut cands = Vec::with_capacity(self.always.len() + lower.len() * 2);
        cands.extend_from_slice(&self.always);
        for w in &words.present {
            if let Some(list) = self.by_word.get(w.as_str()) {
                cands.extend_from_slice(list);
            }
        }
        cands.sort_unstable();
        cands.dedup();

        let cache_len = self
            .first_text_regexes
            .len()
            .checked_mul(tokens.len())
            .filter(|&n| n <= 1_000_000)
            .unwrap_or(0);
        let mut re_cache = vec![0u8; cache_len];
        let mut scratch = MatchScratch::default();
        let mut anti_scratch = MatchScratch::default();
        let mut hits = Vec::new();
        for ri in cands {
            let rule = &self.rules[ri];
            if (chunked || !rule.needs_chunks) && words.allows(&rule.required) {
                let antipatterns = if chunked {
                    &rule.antipatterns[..]
                } else {
                    &rule.antipatterns[..rule.chunk_free_antipatterns]
                };
                apply_disambig_rule(
                    rule,
                    antipatterns,
                    &self.lexicons,
                    tokens,
                    &lower,
                    &sent_starts,
                    self.writes_sent_start,
                    &self.first_text_regexes,
                    &mut re_cache,
                    &mut scratch,
                    &mut anti_scratch,
                    &mut hits,
                );
            }
        }
    }
}

fn matches_folded_word(lower_tok: &str, fws: &[Box<str>]) -> bool {
    if fws.iter().any(|w| &**w == lower_tok) {
        return true;
    }
    if lower_tok.contains('ſ') {
        let replaced = lower_tok.replace('ſ', "s");
        return fws.iter().any(|w| &**w == replaced.as_str());
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn match_disambig_at(
    rule: &CompiledDisambig,
    antipatterns: &[CompiledAntiPattern],
    lexicons: &FilterLexicons,
    tokens: &[Token],
    lower: &[String],
    first_text_regexes: &[TextRegex],
    re_cache: &mut [u8],
    ti: usize,
    check_first: bool,
    scratch: &mut MatchScratch,
    anti_scratch: &mut MatchScratch,
    hits: &mut Vec<DisambigHit>,
    need_captures: bool,
) -> Option<usize> {
    if !rule.first_sent_start {
        if let Some(fws) = &rule.first_words {
            if !matches_folded_word(&lower[ti], fws) {
                return None;
            }
        }
    }
    let mut skip_first = false;
    if let Some((re_id, negate, is_sole)) = rule.first_text_re {
        let hit = if re_cache.is_empty() {
            first_text_regexes[re_id].is_match(&tokens[ti].text)
        } else {
            let slot = re_id * tokens.len() + ti;
            if re_cache[slot] == 0 {
                re_cache[slot] = if first_text_regexes[re_id].is_match(&tokens[ti].text) {
                    1
                } else {
                    2
                };
            }
            re_cache[slot] == 1
        };
        if hit == negate {
            return None;
        }
        skip_first = is_sole;
    }
    let matched = if rule.is_fixed_linear {
        match_fixed_linear(
            &rule.elements,
            tokens,
            ti,
            skip_first,
            false,
            None,
            &mut scratch.captures,
        )
    } else {
        let mut did_first = skip_first;
        if check_first && !skip_first {
            if !rule.elements[0].matcher.matches(tokens, ti, &RefCtx::NONE) {
                return None;
            }
            did_first = true;
        }
        scratch.reset(rule.elements.len());
        match_elements_inner(&rule.elements, tokens, ti, scratch, None, did_first)
    };
    let end = matched?;
    let rejected = || {
        rule.filter.as_ref().is_some_and(|f| {
            let texts = |i: usize| tokens.get(i).map(|t| t.text.clone());
            !f.accepts(&texts, ti, &last_tokens(&scratch.captures), lexicons)
        })
    };
    if end <= ti
        || !unifications_hold(
            &rule.unifications,
            &rule.elements,
            tokens,
            &scratch.captures,
            None,
        )
        || antipatterns_suppress(
            antipatterns,
            tokens,
            ti,
            end,
            &[Some((ti, end))],
            None,
            anti_scratch,
        )
        || rejected()
    {
        return None;
    }
    if let Some((start, end)) = marker_token_range(rule.marker, &scratch.captures, ti, end) {
        hits.push(DisambigHit {
            start,
            end,
            captures: if need_captures {
                scratch.captures.clone()
            } else {
                Vec::new()
            },
        });
    }
    Some(end)
}

/// Scan `tokens` for every (non-overlapping) match of `rule`, then apply its action to each match's
/// marked tokens. Matches are collected before mutating so the scan can borrow `tokens` immutably.
#[allow(clippy::too_many_arguments)]
fn apply_disambig_rule(
    rule: &CompiledDisambig,
    antipatterns: &[CompiledAntiPattern],
    lexicons: &FilterLexicons,
    tokens: &mut [Token],
    lower: &[String],
    sent_starts: &[usize],
    writes_sent_start: bool,
    first_text_regexes: &[TextRegex],
    re_cache: &mut [u8],
    scratch: &mut MatchScratch,
    anti_scratch: &mut MatchScratch,
    hits: &mut Vec<DisambigHit>,
) {
    hits.clear();
    let need_captures = matches!(
        rule.action,
        CompiledAction::FilterAll | CompiledAction::Unify
    );
    let check_first =
        !rule.is_fixed_linear && rule.elements[0].min >= 1 && !rule.elements[0].has_ref;
    if rule.first_sent_start && !writes_sent_start {
        let mut min_ti = 0;
        for &ti in sent_starts {
            if ti < min_ti {
                continue;
            }
            if let Some(end) = match_disambig_at(
                rule,
                antipatterns,
                lexicons,
                tokens,
                lower,
                first_text_regexes,
                re_cache,
                ti,
                check_first,
                scratch,
                anti_scratch,
                hits,
                need_captures,
            ) {
                min_ti = end;
            }
        }
    } else {
        let mut ti = 0;
        while ti < tokens.len() {
            if let Some(end) = match_disambig_at(
                rule,
                antipatterns,
                lexicons,
                tokens,
                lower,
                first_text_regexes,
                re_cache,
                ti,
                check_first,
                scratch,
                anti_scratch,
                hits,
                need_captures,
            ) {
                ti = end; // non-overlapping: resume past this match
            } else {
                ti += 1;
            }
        }
    }
    if !hits.is_empty() {
        apply_disambig_hits(rule, hits, tokens);
    }
}

fn apply_replace_reading(tok: &mut Token, pos: Option<&str>, lemma: Option<&str>) {
    if let Some(pos) = pos {
        replace_tags_preserving_boundaries(&mut tok.tags, &[pos.to_owned()]);
    }
    if let Some(lemma) = lemma {
        tok.lemmas = vec![lemma.to_owned()];
    }
}

fn apply_disambig_hits(rule: &CompiledDisambig, hits: &[DisambigHit], tokens: &mut [Token]) {
    for hit in hits {
        tracing::trace!(rule = %rule.id, start = hit.start, end = hit.end, "disambiguation rule applies");
    }
    match &rule.action {
        CompiledAction::FilterAll => {
            let snapshot = tokens.to_vec();
            apply_filterall_action(rule, hits, tokens, &snapshot);
        }
        CompiledAction::Unify => {
            let snapshot = tokens.to_vec();
            apply_unify_action(rule, hits, tokens, &snapshot);
        }
        CompiledAction::ReplacePerToken { readings } => {
            for hit in hits {
                if readings.len() != hit.end - hit.start {
                    continue;
                }
                for (tok, r) in tokens[hit.start..hit.end].iter_mut().zip(readings) {
                    apply_replace_reading(tok, r.pos.as_deref(), r.lemma.as_deref());
                }
            }
        }
        CompiledAction::AddPerToken { readings } => {
            for hit in hits {
                if readings.len() != hit.end - hit.start {
                    continue;
                }
                for (tok, r) in tokens[hit.start..hit.end].iter_mut().zip(readings) {
                    if let Some(pos) = &r.pos {
                        add_disambig_tag(&mut tok.tags, pos);
                    }
                    if let Some(lemma) = &r.lemma {
                        crate::push_unique(&mut tok.lemmas, lemma);
                    }
                }
            }
        }
        CompiledAction::RemovePerToken { readings } => {
            for hit in hits {
                if readings.len() != hit.end - hit.start {
                    continue;
                }
                for (tok, r) in tokens[hit.start..hit.end].iter_mut().zip(readings) {
                    if let Some(pos) = &r.pos {
                        let before = tok.tags.len();
                        tok.tags.retain(|t| t != pos);
                        if tok.tags.len() < before {
                            ensure_unknown_if_untagged(&mut tok.tags);
                        }
                    }
                    if let Some(lemma) = &r.lemma {
                        tok.lemmas.retain(|l| l != lemma);
                    }
                }
            }
        }
        CompiledAction::Immunize => {
            for hit in hits {
                for tok in &mut tokens[hit.start..hit.end] {
                    tok.immunized = true;
                }
            }
        }
        CompiledAction::IgnoreSpelling => {
            for hit in hits {
                for tok in &mut tokens[hit.start..hit.end] {
                    tok.ignore_spelling = true;
                }
            }
        }
        CompiledAction::AddChunk { chunks } => {
            for hit in hits {
                if chunks.len() != hit.end - hit.start {
                    continue;
                }
                for (tok, ch) in tokens[hit.start..hit.end].iter_mut().zip(chunks) {
                    crate::push_unique(tok.chunks.get_or_insert_with(Vec::new), ch);
                }
            }
        }
        _ => {
            for hit in hits {
                // LT's FILTER acts on the first marked token only (`fromPos`); the other actions on all.
                let end = if matches!(rule.action, CompiledAction::Filter { .. }) {
                    hit.start + 1
                } else {
                    hit.end
                };
                for token in &mut tokens[hit.start..end] {
                    apply_action(&rule.action, token);
                }
            }
        }
    }
}

fn apply_filterall_action(
    rule: &CompiledDisambig,
    hits: &[DisambigHit],
    tokens: &mut [Token],
    snapshot: &[Token],
) {
    let (em_start, em_end) = rule.marker.unwrap_or((0, rule.elements.len()));
    for hit in hits {
        for ei in em_start..em_end {
            let Some((ts, te)) = hit.captures.get(ei).copied().flatten() else {
                continue;
            };
            let ctx = RefCtx {
                first: if rule.elements[ei].has_ref {
                    hit.captures[..ei].iter().flatten().next().map(|c| c.0)
                } else {
                    None
                },
                synth: None,
            };
            for k in ts..te {
                if k < hit.start || k >= hit.end {
                    continue;
                }
                let kept: Vec<String> = snapshot[k]
                    .tags
                    .iter()
                    .filter(|t| {
                        !is_boundary_tag(t)
                            && rule.elements[ei]
                                .matcher
                                .qualifies_tag(t, snapshot, k, &ctx)
                    })
                    .cloned()
                    .collect();
                if !kept.is_empty() {
                    replace_tags_preserving_boundaries(&mut tokens[k].tags, &kept);
                }
            }
        }
    }
}

fn apply_unify_action(
    rule: &CompiledDisambig,
    hits: &[DisambigHit],
    tokens: &mut [Token],
    snapshot: &[Token],
) {
    for hit in hits {
        let eval = UnifyEval {
            elements: &rule.elements,
            tokens: snapshot,
            captures: &hit.captures,
            synth: None,
        };
        for block in &rule.unifications {
            if block.negate {
                continue;
            }
            let tok_pairs = collect_unify_pairs(block, &hit.captures);
            if tok_pairs.is_empty() {
                continue;
            }
            let total: usize = block.features.iter().map(Vec::len).product();
            if total <= 64 {
                let Some(common) = common_unify_mask_u64(block, &eval, &tok_pairs, total) else {
                    continue;
                };
                for &(ei, k) in &tok_pairs {
                    if k < hit.start || k >= hit.end {
                        continue;
                    }
                    let ctx = eval.ctx_for(ei);
                    let kept: Vec<String> = tokens[k]
                        .tags
                        .iter()
                        .filter(|t| {
                            !is_boundary_tag(t)
                                && rule.elements[ei]
                                    .matcher
                                    .qualifies_tag(t, snapshot, k, &ctx)
                                && (reading_tuple_mask_u64(block, &snapshot[k], Some(t.as_str()))
                                    & common)
                                    != 0
                        })
                        .cloned()
                        .collect();
                    if !kept.is_empty() {
                        replace_tags_preserving_boundaries(&mut tokens[k].tags, &kept);
                    }
                }
            } else {
                let Some(common) = common_unify_mask_wide(block, &eval, &tok_pairs, total) else {
                    continue;
                };
                let words = total.div_ceil(64);
                let mut r_mask = vec![0u64; words];
                let mut next_mask = vec![0u64; words];
                let mut reading_mask = vec![0u64; words];
                for &(ei, k) in &tok_pairs {
                    if k < hit.start || k >= hit.end {
                        continue;
                    }
                    let ctx = eval.ctx_for(ei);
                    let mut kept = Vec::new();
                    for t in &tokens[k].tags {
                        if is_boundary_tag(t)
                            || !rule.elements[ei]
                                .matcher
                                .qualifies_tag(t, snapshot, k, &ctx)
                        {
                            continue;
                        }
                        reading_mask.fill(0);
                        accum_reading_wide(
                            block,
                            &snapshot[k],
                            Some(t.as_str()),
                            &mut r_mask,
                            &mut next_mask,
                            &mut reading_mask,
                        );
                        if reading_mask.iter().zip(&common).any(|(a, b)| (a & b) != 0) {
                            kept.push(t.clone());
                        }
                    }
                    if !kept.is_empty() {
                        replace_tags_preserving_boundaries(&mut tokens[k].tags, &kept);
                    }
                }
            }
        }
    }
}

/// Apply one single-target compiled action to a token's flattened tag/lemma lists.
fn apply_action(action: &CompiledAction, token: &mut Token) {
    match action {
        CompiledAction::Replace { postags, lemmas } => {
            if !postags.is_empty() {
                replace_tags_preserving_boundaries(&mut token.tags, postags);
            }
            if !lemmas.is_empty() {
                token.lemmas.clone_from(lemmas);
            }
        }
        CompiledAction::Add { postags, lemmas } => {
            for p in postags {
                add_disambig_tag(&mut token.tags, p);
            }
            for l in lemmas {
                crate::push_unique(&mut token.lemmas, l);
            }
        }
        CompiledAction::Remove { tags, lemmas } => {
            let before = token.tags.len();
            token.tags.retain(|t| !tags.iter().any(|m| m.matches(t)));
            if token.tags.len() < before {
                ensure_unknown_if_untagged(&mut token.tags);
            }
            if !lemmas.is_empty() {
                token.lemmas.retain(|l| !lemmas.iter().any(|rm| rm == l));
            }
        }
        CompiledAction::Filter { tags } => {
            // LT only filters when some reading matches; otherwise the token is left as it is.
            if token
                .tags
                .iter()
                .any(|t| !is_boundary_tag(t) && tags.iter().any(|m| m.matches(t)))
            {
                token
                    .tags
                    .retain(|t| is_boundary_tag(t) || tags.iter().any(|m| m.matches(t)));
            }
        }
        _ => {}
    }
}

/// Compile a [`DisambigRule`] for matching; `None` if its action is unsupported or its pattern
/// contains an unmatchable construct.
fn compile_disambig(r: &DisambigRule) -> Option<CompiledDisambig> {
    let action = compile_action(&r.action)?;
    let (elements, marker, unifications) = compile_pattern_constructs(&r.pattern, true)?;
    // A filter not ported leaves the rule inert rather than applying it unfiltered.
    let mut filter = None;
    for c in &r.pattern {
        if let Construct::Opaque { class, args } = c {
            filter = Some(DisambigFilter::compile(class, args)?);
        }
    }
    // Drop (don't skip the rule for) any antipattern with an unmatchable construct — a missing
    // antipattern only costs precision, same policy as the grammar matcher.
    let (chunk_free, chunked): (Vec<_>, Vec<_>) = r
        .antipatterns
        .iter()
        .filter_map(|ap| Some((uses_chunks(ap), compile_antipattern(ap)?)))
        .partition(|(chunks, _)| !chunks);
    let chunk_free_antipatterns = chunk_free.len();
    let antipatterns = chunk_free
        .into_iter()
        .chain(chunked)
        .map(|(_, ap)| ap)
        .collect();
    let first_sent_start = elem_requires_sent_start(&elements[0]);
    let is_fixed_linear = elements_fixed_linear(&elements);
    let first_words = first_surface_words(&elements[0])
        .filter(|ws| !ws.is_empty() && ws.len() <= 16)
        .map(Vec::into_boxed_slice);
    Some(CompiledDisambig {
        id: r.id.clone(),
        required: CompiledRule::required_words(&elements),
        first_sent_start,
        first_words,
        is_fixed_linear,
        first_text_re: None,
        elements,
        marker,
        unifications,
        antipatterns,
        chunk_free_antipatterns,
        needs_chunks: uses_chunks(&r.pattern),
        filter,
        action,
    })
}

/// Whether any token of `pattern` has a `chunk`/`chunk_re` constraint.
fn uses_chunks(pattern: &[Construct]) -> bool {
    pattern.iter().any(|c| match c {
        Construct::Token(t) => t.chunk.is_some(),
        Construct::RefToken(r) => r.token.chunk.is_some(),
        Construct::Or(ts) | Construct::And(ts) => ts.iter().any(|t| t.chunk.is_some()),
        _ => false,
    })
}

/// Compile a [`TagAction`] into a [`CompiledAction`]; `None` if unsupported or a postag regex fails.
fn compile_action(a: &TagAction) -> Option<CompiledAction> {
    let tag_matches = |postags: &[String], regexp: bool| -> Option<Vec<TagMatch>> {
        postags
            .iter()
            .map(|p| compile_tag_match(p, regexp))
            .collect()
    };
    Some(match a {
        TagAction::Replace { postags, lemmas } => CompiledAction::Replace {
            postags: postags.clone(),
            lemmas: lemmas.clone(),
        },
        TagAction::ReplacePerToken { readings } => CompiledAction::ReplacePerToken {
            readings: readings.clone(),
        },
        TagAction::Add { postags, lemmas } => CompiledAction::Add {
            postags: postags.clone(),
            lemmas: lemmas.clone(),
        },
        TagAction::AddPerToken { readings } => CompiledAction::AddPerToken {
            readings: readings.clone(),
        },
        TagAction::Remove {
            postags,
            lemmas,
            postag_regexp,
        } => CompiledAction::Remove {
            tags: tag_matches(postags, *postag_regexp)?,
            lemmas: lemmas.clone(),
        },
        TagAction::RemovePerToken { readings } => CompiledAction::RemovePerToken {
            readings: readings.clone(),
        },
        TagAction::Filter {
            postags,
            postag_regexp,
        } => CompiledAction::Filter {
            tags: tag_matches(postags, *postag_regexp)?,
        },
        TagAction::FilterAll => CompiledAction::FilterAll,
        TagAction::Unify => CompiledAction::Unify,
        TagAction::Immunize => CompiledAction::Immunize,
        TagAction::IgnoreSpelling => CompiledAction::IgnoreSpelling,
        TagAction::AddChunk { chunks } => CompiledAction::AddChunk {
            chunks: chunks.clone(),
        },
        _ => return None, // TagAction::Unsupported (and any future variant)
    })
}

#[cfg(test)]
mod tests {
    use rlt_ir::TokenPat;

    use super::*;
    use crate::clock::{Date, FixedClock};

    /// Build an analysis by splitting on spaces, with given per-token (tags, lemmas).
    fn analyze(text: &str, tagged: &[(&str, &[&str], &[&str])]) -> Analysis {
        let mut tokens = Vec::new();
        let mut pos = 0;
        for (i, raw) in text.split(' ').enumerate() {
            let start = pos;
            pos += raw.len() + 1; // +1 for the space
            let (_, tags, lemmas) = tagged[i];
            tokens.push(Token {
                text: raw.to_owned(),
                span: Span {
                    start,
                    end: start + raw.len(),
                },
                tags: tags.iter().map(|s| (*s).to_owned()).collect(),
                lemmas: lemmas.iter().map(|s| (*s).to_owned()).collect(),
                chunks: None,
                immunized: false,
                ignore_spelling: false,
            });
        }
        Analysis { tokens }
    }

    fn lit(word: &str) -> Construct {
        Construct::Token(TokenPat {
            text: Some(word.to_owned()),
            ..Default::default()
        })
    }

    #[test]
    fn message_shows_what_its_inline_suggestion_renders() {
        use rlt_ir::{
            MESSAGE_SUGGESTION_END as END, MESSAGE_SUGGESTION_FALLBACK as SEP,
            MESSAGE_SUGGESTION_START as START,
        };
        let resolve = |n: usize| (n == 2).then(|| "schnelle".to_owned());
        let message = format!("Meinten Sie {START}0{SEP}\\2{END}? Oder {START}1{SEP}\\2{END}.");
        // Suggestion 0 rendered two forms; suggestion 1 rendered nothing, so its fallback shows.
        let rendered = [vec!["schnell".to_owned(), "schneller".to_owned()], vec![]];
        assert_eq!(
            render_message(&message, &rendered, resolve),
            "Meinten Sie schnell, schneller? Oder schnelle."
        );
    }

    #[test]
    fn render_message_refs_substitutes_known_and_keeps_unknown() {
        let resolve = |n: usize| (n == 1).then(|| "should".to_owned());
        assert_eq!(
            render_message_refs("Use \\1 have.", &resolve),
            "Use should have."
        );
        assert_eq!(render_message_refs("a \\2 b", &resolve), "a \\2 b"); // unresolved → literal
        assert_eq!(render_message_refs("plain text", &resolve), "plain text");
    }

    #[test]
    fn has_space_before_reflects_the_gap_between_token_spans() {
        let tok = |s: usize, e: usize| Token {
            text: String::new(),
            span: Span { start: s, end: e },
            tags: Vec::new(),
            lemmas: Vec::new(),
            chunks: None,
            immunized: false,
            ignore_spelling: false,
        };
        // "pan. No": pan[0,3] .[3,4] No[5,7] — a space precedes "No".
        let spaced = [tok(0, 3), tok(3, 4), tok(5, 7)];
        // "pan.No":  pan[0,3] .[3,4] No[4,6] — "No" is adjacent to the period.
        let adjacent = [tok(0, 3), tok(3, 4), tok(4, 6)];
        assert!(
            has_space_before(&spaced, 0),
            "first token treated as preceded by the boundary"
        );
        assert!(!has_space_before(&spaced, 1), "'.' is adjacent to 'pan'");
        assert!(has_space_before(&spaced, 2), "'No' has a space before it");
        assert!(
            !has_space_before(&adjacent, 2),
            "'No' is adjacent to '.' — no space"
        );
    }

    #[test]
    fn chunk_constrained_disambiguation_runs_only_on_chunk_tagged_sentences() {
        use rlt_ir::{ChunkPat, DisambigRule, TagAction};

        let in_np = |word: &str| {
            Construct::Token(TokenPat {
                text: Some(word.to_owned()),
                chunk: Some(Box::new(ChunkPat {
                    tag: "I-NP.*".to_owned(),
                    regexp: true,
                })),
                ..Default::default()
            })
        };
        let remove = |tag: &str| TagAction::Remove {
            postags: vec![tag.to_owned()],
            lemmas: vec![],
            postag_regexp: false,
        };
        let dis = Disambiguator::new(&[
            // Pattern needs a chunk: inert without chunk tags.
            DisambigRule {
                id: "P".to_owned(),
                pattern: vec![in_np("working")],
                antipatterns: vec![],
                action: remove("VBG"),
            },
            // Chunk-constrained antipattern: left out without chunk tags.
            DisambigRule {
                id: "A".to_owned(),
                pattern: vec![lit("working")],
                antipatterns: vec![vec![in_np("working")]],
                action: remove("JJ"),
            },
        ]);
        let sentence = |chunks: Option<&[&str]>| {
            vec![
                Token {
                    chunks: chunks.map(|_| Vec::new()),
                    ..Default::default()
                },
                Token {
                    text: "working".to_owned(),
                    tags: vec!["JJ".to_owned(), "VBG".to_owned()],
                    chunks: chunks.map(|c| c.iter().map(|&t| t.to_owned()).collect()),
                    ..Default::default()
                },
            ]
        };
        let tags = |mut s: Vec<Token>| {
            dis.disambiguate(&mut s);
            s.swap_remove(1).tags
        };
        // No chunker: P does not run, A runs without its antipattern.
        assert_eq!(tags(sentence(None)), ["VBG"]);
        // In a noun phrase: P removes VBG, A's antipattern suppresses it.
        assert_eq!(tags(sentence(Some(&["I-NP-singular"]))), ["JJ"]);
        // Outside one: P does not match, A runs.
        assert_eq!(tags(sentence(Some(&["B-VP"]))), ["VBG"]);
    }

    #[test]
    fn immunized_tokens_match_no_grammar_rule_but_later_disambiguation_rules() {
        use rlt_ir::{DisambigRule, TagAction};

        // de disambiguation.xml EARL_GREY immunizes "Earl Grey"; a later rule still sees the
        // tokens (DisambiguationPatternRuleReplacer has no immunization check), grammar rules do
        // not (PatternRuleMatcher.testAllReadings, LT v6.8, line 110).
        let dis = Disambiguator::new(&[
            DisambigRule {
                id: "EARL_GREY".to_owned(),
                pattern: vec![lit("Earl"), lit("Grey")],
                antipatterns: vec![],
                action: TagAction::Immunize,
            },
            DisambigRule {
                id: "LATER".to_owned(),
                pattern: vec![lit("Grey")],
                antipatterns: vec![],
                action: TagAction::Add {
                    postags: vec!["X".to_owned()],
                    lemmas: vec![],
                },
            },
        ]);
        let matcher = IrMatcher::new(&[
            rule_of("GREY", vec![lit("Grey")]),
            rule_of("TEA", vec![lit("Tea")]),
        ]);
        let text = "Earl Grey Tea";
        let mut analysis = plain(text);
        let codes = |a: &Analysis| -> Vec<String> {
            matcher
                .grammar_diagnostics(text, a)
                .into_iter()
                .map(|d| d.code)
                .collect()
        };
        assert_eq!(codes(&analysis), ["GREY", "TEA"]);
        dis.disambiguate(&mut analysis.tokens);
        let flags: Vec<bool> = analysis.tokens.iter().map(|t| t.immunized).collect();
        assert_eq!(flags, [true, true, false]);
        assert_eq!(analysis.tokens[1].tags, ["X"]);
        assert_eq!(codes(&analysis), ["TEA"]);
    }

    #[test]
    fn disambiguator_applies_remove_add_filter_and_replace() {
        use rlt_ir::{DisambigRule, TagAction};

        let tok = |text: &str, tags: &[&str]| Token {
            text: text.to_owned(),
            tags: tags.iter().map(|s| (*s).to_owned()).collect(),
            ..Default::default()
        };
        let rule = |id: &str, word: &str, action: TagAction| DisambigRule {
            id: id.to_owned(),
            pattern: vec![lit(word)],
            antipatterns: vec![],
            action,
        };
        let dis = Disambiguator::new(&[
            // remove NNS from the verb "gives"
            rule(
                "R",
                "gives",
                TagAction::Remove {
                    postags: vec!["NNS".to_owned()],
                    lemmas: vec![],
                    postag_regexp: false,
                },
            ),
            // add PCT to a comma
            rule(
                "A",
                ",",
                TagAction::Add {
                    postags: vec!["PCT".to_owned()],
                    lemmas: vec![],
                },
            ),
            // replace: "or" narrows to CC — JJ/NN:U dropped
            rule(
                "S",
                "or",
                TagAction::Replace {
                    postags: vec!["CC".to_owned()],
                    lemmas: vec![],
                },
            ),
            // hard-replace where target absent → clobbers FOO with CD while preserving SENT_END
            rule(
                "S2",
                "10",
                TagAction::Replace {
                    postags: vec!["CD".to_owned()],
                    lemmas: vec![],
                },
            ),
        ]);

        let mut tokens = vec![
            tok("gives", &["NNS", "VBZ"]),
            tok(",", &[]),
            tok("or", &["CC", "JJ", "NN:U"]),
            tok("10", &["FOO", "SENT_END"]),
        ];
        dis.disambiguate(&mut tokens);
        assert_eq!(tokens[0].tags, vec!["VBZ"], "NNS removed");
        assert_eq!(tokens[1].tags, vec!["PCT"], "PCT added");
        assert_eq!(tokens[2].tags, vec!["CC"], "narrowed to the target");
        assert_eq!(
            tokens[3].tags,
            vec!["CD", "SENT_END"],
            "hard-replace sets target while preserving SENT_END"
        );
    }

    #[test]
    fn disambiguator_filter_keeps_matching_readings_on_first_marked_token() {
        use rlt_ir::{DisambigRule, TagAction};

        let tok = |text: &str, tags: &[&str]| Token {
            text: text.to_owned(),
            tags: tags.iter().map(|s| (*s).to_owned()).collect(),
            ..Default::default()
        };
        let any = || {
            Construct::Token(TokenPat {
                text: Some(".*".to_owned()),
                regexp: true,
                ..Default::default()
            })
        };
        let dis = Disambiguator::new(&[DisambigRule {
            id: "F".to_owned(),
            pattern: vec![
                lit("the"),
                Construct::MarkerStart,
                any(),
                any(),
                Construct::MarkerEnd,
            ],
            antipatterns: vec![],
            action: TagAction::Filter {
                postags: vec!["NN.*".to_owned()],
                postag_regexp: true,
            },
        }]);
        let mut tokens = vec![
            tok("the", &["DT"]),
            tok("are", &["NN", "VBP"]),
            tok("dogs", &["NNS", "VBZ"]),
        ];
        dis.disambiguate(&mut tokens);
        assert_eq!(
            tokens[1].tags,
            vec!["NN"],
            "filtered to the matching reading"
        );
        assert_eq!(
            tokens[2].tags,
            vec!["NNS", "VBZ"],
            "only the first marked token"
        );

        let mut no_match = vec![tok("the", &["DT"]), tok("go", &["VB"]), tok("x", &[])];
        dis.disambiguate(&mut no_match);
        assert_eq!(
            no_match[1].tags,
            vec!["VB"],
            "no matching reading: left as it is"
        );
    }

    #[test]
    fn disambiguator_antipattern_suppresses_in_excluded_context() {
        use rlt_ir::{DisambigRule, TagAction};

        let tok = |text: &str, tags: &[&str]| Token {
            text: text.to_owned(),
            tags: tags.iter().map(|s| (*s).to_owned()).collect(),
            ..Default::default()
        };
        // Remove NNP from "May" — but NOT when preceded by "in" (the antipattern context).
        let dis = Disambiguator::new(&[DisambigRule {
            id: "MAY".to_owned(),
            pattern: vec![lit("May")],
            antipatterns: vec![vec![lit("in"), lit("May")]],
            action: TagAction::Remove {
                postags: vec!["NNP".to_owned()],
                lemmas: vec![],
                postag_regexp: false,
            },
        }]);

        let mut alone = vec![tok("May", &["NNP", "VB"])];
        dis.disambiguate(&mut alone);
        assert_eq!(
            alone[0].tags,
            vec!["VB"],
            "rule applies outside the antipattern context"
        );

        let mut ctx = vec![tok("in", &["IN"]), tok("May", &["NNP", "VB"])];
        dis.disambiguate(&mut ctx);
        assert_eq!(
            ctx[1].tags,
            vec!["NNP", "VB"],
            "antipattern context suppresses the action"
        );
    }

    #[test]
    fn multiword_matcher_tags_space_nospace_uppercase_and_preserves_sent_end() {
        use rlt_ir::{DisambigBundle, MultiwordEntry};

        let tok_span = |text: &str, start: usize, tags: &[&str]| Token {
            text: text.to_owned(),
            span: Span {
                start,
                end: start + text.len(),
            },
            tags: tags.iter().map(|s| (*s).to_owned()).collect(),
            lemmas: vec![text.to_owned()],
            ..Default::default()
        };

        let bundle = DisambigBundle {
            multiwords: vec![
                MultiwordEntry {
                    phrase: "status quo".to_owned(),
                    postag: "NN:UN".to_owned(),
                },
                MultiwordEntry {
                    phrase: "time-lapse".to_owned(),
                    postag: "AQ0CN0".to_owned(),
                },
                MultiwordEntry {
                    phrase: "time-lapse".to_owned(),
                    postag: "NCMS000".to_owned(),
                },
                MultiwordEntry {
                    phrase: "Foo Bar".to_owned(),
                    postag: "_NONE_".to_owned(),
                },
            ],
            rules: vec![],
        };
        let dis = Disambiguator::from_bundle(&bundle);

        // "status quo." — space phrase before adjacent period; trailing period keeps SENT_END.
        let mut s_period = vec![
            tok_span("status", 0, &["NN"]),
            tok_span("quo", 7, &["UNKNOWN"]),
            tok_span(".", 10, &[".", "SENT_END"]),
        ];
        dis.disambiguate(&mut s_period);
        assert_eq!(s_period[0].tags, vec!["NN:UN"]);
        assert_eq!(s_period[1].tags, vec!["NN:UN"]);
        assert_eq!(s_period[0].lemmas, vec!["status quo"]);
        assert_eq!(s_period[1].lemmas, vec!["status quo"]);
        assert!(s_period[0].ignore_spelling && s_period[1].ignore_spelling);
        assert!(!s_period[2].ignore_spelling);
        assert_eq!(s_period[2].tags, vec![".", "SENT_END"]);

        // "STATUS QUO" without punctuation preserves SENT_END on final word.
        let mut s_upper = vec![
            tok_span("STATUS", 0, &["NN"]),
            tok_span("QUO", 7, &["UNKNOWN", "SENT_END"]),
        ];
        dis.disambiguate(&mut s_upper);
        assert_eq!(s_upper[0].tags, vec!["NN:UN"]);
        assert_eq!(s_upper[1].tags, vec!["NN:UN", "SENT_END"]);
        assert_eq!(s_upper[1].lemmas, vec!["STATUS QUO"]);

        // ES "time-lapse" split ("time", "-", "lapse"): latter entry NCMS000 wins, next gets AQ0MS0.
        let mut s_split = vec![
            tok_span("time", 0, &["X"]),
            tok_span("-", 4, &["HYPH"]),
            tok_span("lapse", 5, &["Y"]),
        ];
        dis.disambiguate(&mut s_split);
        assert_eq!(s_split[0].tags, vec!["NCMS000"]);
        assert_eq!(s_split[1].tags, vec!["AQ0MS0"]);
        assert_eq!(s_split[2].tags, vec!["AQ0MS0"]);
        assert_eq!(s_split[0].lemmas, vec!["time-lapse"]);
        assert!(s_split.iter().all(|t| t.ignore_spelling));

        // ES unsplit single-token "time-lapse" keeps existing tags and adds NCMS000.
        let mut s_unsplit = vec![tok_span("time-lapse", 0, &["OLD"])];
        dis.disambiguate(&mut s_unsplit);
        assert_eq!(s_unsplit[0].tags, vec!["OLD", "NCMS000"]);
        assert!(s_unsplit[0].ignore_spelling);

        // "_NONE_" sets ignore_spelling without altering tags.
        let mut s_none = vec![
            tok_span("Foo", 0, &["ORIG1"]),
            tok_span("Bar", 4, &["ORIG2"]),
        ];
        dis.disambiguate(&mut s_none);
        assert_eq!(s_none[0].tags, vec!["ORIG1"]);
        assert_eq!(s_none[1].tags, vec!["ORIG2"]);
        assert!(s_none[0].ignore_spelling && s_none[1].ignore_spelling);
    }

    #[test]
    fn disambiguator_per_token_replace_add_remove_and_length_guard() {
        use rlt_ir::{DisambigRule, TagAction, WdReading};

        let tok = |text: &str, tags: &[&str], lemmas: &[&str]| Token {
            text: text.to_owned(),
            tags: tags.iter().map(|s| (*s).to_owned()).collect(),
            lemmas: lemmas.iter().map(|s| (*s).to_owned()).collect(),
            ..Default::default()
        };

        let dis = Disambiguator::new(&[
            DisambigRule {
                id: "REP2".to_owned(),
                pattern: vec![lit("new"), lit("york")],
                antipatterns: vec![],
                action: TagAction::ReplacePerToken {
                    readings: vec![
                        WdReading {
                            pos: Some("NNP".to_owned()),
                            lemma: Some("New".to_owned()),
                        },
                        WdReading {
                            pos: Some("NNP".to_owned()),
                            lemma: Some("York".to_owned()),
                        },
                    ],
                },
            },
            DisambigRule {
                id: "ADD2".to_owned(),
                pattern: vec![lit("a"), lit("lot")],
                antipatterns: vec![],
                action: TagAction::AddPerToken {
                    readings: vec![
                        WdReading {
                            pos: Some("ADV".to_owned()),
                            lemma: None,
                        },
                        WdReading {
                            pos: Some("ADV".to_owned()),
                            lemma: Some("alot".to_owned()),
                        },
                    ],
                },
            },
            DisambigRule {
                id: "REM2".to_owned(),
                pattern: vec![lit("red"), lit("car")],
                antipatterns: vec![],
                action: TagAction::RemovePerToken {
                    readings: vec![
                        WdReading {
                            pos: Some("NN".to_owned()),
                            lemma: None,
                        },
                        WdReading {
                            pos: Some("VB".to_owned()),
                            lemma: None,
                        },
                    ],
                },
            },
            // Mismatched reading length (1 reading for 2 marked tokens) must be a no-op.
            DisambigRule {
                id: "BAD_LEN".to_owned(),
                pattern: vec![lit("too"), lit("short")],
                antipatterns: vec![],
                action: TagAction::AddPerToken {
                    readings: vec![WdReading {
                        pos: Some("BAD".to_owned()),
                        lemma: None,
                    }],
                },
            },
        ]);

        let mut tokens = vec![
            tok("new", &["JJ", "NNP"], &["new", "New"]),
            tok("york", &["NN", "SENT_END"], &["york"]),
        ];
        dis.disambiguate(&mut tokens);
        assert_eq!(tokens[0].tags, vec!["NNP"]);
        assert_eq!(tokens[0].lemmas, vec!["New"]);
        assert_eq!(tokens[1].tags, vec!["NNP", "SENT_END"]);
        assert_eq!(tokens[1].lemmas, vec!["York"]);

        let mut add_toks = vec![tok("a", &["DT"], &["a"]), tok("lot", &["NN"], &["lot"])];
        dis.disambiguate(&mut add_toks);
        assert_eq!(add_toks[0].tags, vec!["DT", "ADV"]);
        assert_eq!(add_toks[1].tags, vec!["NN", "ADV"]);
        assert_eq!(add_toks[1].lemmas, vec!["lot", "alot"]);

        let mut rem_toks = vec![
            tok("red", &["JJ", "NN"], &["red"]),
            tok("car", &["NN", "VB"], &["car"]),
        ];
        dis.disambiguate(&mut rem_toks);
        assert_eq!(rem_toks[0].tags, vec!["JJ"]);
        assert_eq!(rem_toks[1].tags, vec!["NN"]);

        let mut guard_toks = vec![
            tok("too", &["RB"], &["too"]),
            tok("short", &["JJ"], &["short"]),
        ];
        dis.disambiguate(&mut guard_toks);
        assert_eq!(guard_toks[0].tags, vec!["RB"]);
        assert_eq!(guard_toks[1].tags, vec!["JJ"]);
    }

    #[test]
    fn disambiguator_filterall_and_unify_narrow_marked_tokens_preserving_boundaries() {
        use rlt_ir::{DisambigRule, TagAction, UnifyFeatureDef};

        let tok = |text: &str, tags: &[&str]| Token {
            text: text.to_owned(),
            tags: tags.iter().map(|s| (*s).to_owned()).collect(),
            ..Default::default()
        };
        let pos_pat = |p: &str| {
            Construct::Token(TokenPat {
                postag: Some(p.to_owned()),
                postag_regexp: true,
                ..Default::default()
            })
        };

        let filter_dis = Disambiguator::new(&[DisambigRule {
            id: "FA".to_owned(),
            pattern: vec![
                lit("the"),
                Construct::MarkerStart,
                pos_pat("JJ.*"),
                pos_pat("NN.*"),
                Construct::MarkerEnd,
            ],
            antipatterns: vec![],
            action: TagAction::FilterAll,
        }]);
        let mut fa_toks = vec![
            tok("the", &["DT"]),
            tok("fast", &["JJ", "VB", "RB"]),
            tok("cars", &["NNS", "VBZ", "SENT_END"]),
        ];
        filter_dis.disambiguate(&mut fa_toks);
        assert_eq!(fa_toks[1].tags, vec!["JJ"]);
        assert_eq!(fa_toks[2].tags, vec!["NNS", "SENT_END"]);

        let num_feature = UnifyFeatureDef {
            feature: "number".to_owned(),
            equivalences: vec![
                (
                    "sg".to_owned(),
                    TokenPat {
                        postag: Some(".*SG".to_owned()),
                        postag_regexp: true,
                        ..Default::default()
                    },
                ),
                (
                    "pl".to_owned(),
                    TokenPat {
                        postag: Some(".*PL".to_owned()),
                        postag_regexp: true,
                        ..Default::default()
                    },
                ),
            ],
        };
        let unify_dis = Disambiguator::new(&[DisambigRule {
            id: "UN".to_owned(),
            pattern: vec![
                Construct::UnifyStart {
                    negate: false,
                    features: vec![num_feature],
                },
                Construct::Token(TokenPat::default()),
                Construct::Token(TokenPat::default()),
                Construct::UnifyEnd,
            ],
            antipatterns: vec![],
            action: TagAction::Unify,
        }]);
        let mut un_toks = vec![
            tok("die", &["ART:SG", "ART:PL"]),
            tok("katze", &["N:SG", "SENT_END"]),
        ];
        unify_dis.disambiguate(&mut un_toks);
        assert_eq!(un_toks[0].tags, vec!["ART:SG"]);
        assert_eq!(un_toks[1].tags, vec!["N:SG", "SENT_END"]);
    }

    #[test]
    fn disambiguator_ignore_spelling_and_addchunk() {
        use rlt_ir::{DisambigRule, TagAction};

        let mut tokens = vec![
            Token {
                text: "ha".to_owned(),
                span: Span { start: 0, end: 2 },
                tags: vec!["V".to_owned()],
                ..Default::default()
            },
            Token {
                text: "cantado".to_owned(),
                span: Span { start: 3, end: 10 },
                tags: vec!["VMP".to_owned()],
                ..Default::default()
            },
            Token {
                text: "xyzzy".to_owned(),
                span: Span { start: 11, end: 16 },
                tags: vec!["X".to_owned()],
                ..Default::default()
            },
        ];
        let dis = Disambiguator::new(&[
            DisambigRule {
                id: "CHUNK".to_owned(),
                pattern: vec![lit("ha"), lit("cantado")],
                antipatterns: vec![],
                action: TagAction::AddChunk {
                    chunks: vec!["GV".to_owned(), "GV".to_owned()],
                },
            },
            DisambigRule {
                id: "IGN".to_owned(),
                pattern: vec![lit("xyzzy")],
                antipatterns: vec![],
                action: TagAction::IgnoreSpelling,
            },
        ]);
        dis.disambiguate(&mut tokens);
        assert_eq!(tokens[0].chunks, Some(vec!["GV".to_owned()]));
        assert_eq!(tokens[1].chunks, Some(vec!["GV".to_owned()]));
        assert_eq!(tokens[2].chunks, Some(Vec::new()));
        assert!(tokens[2].ignore_spelling);
        assert!(!tokens[0].ignore_spelling);
    }

    #[test]
    fn matches_should_of_and_renders_literal_suggestion() {
        // Rule: <marker>should of</marker> -> "should have"
        let rule = Rule {
            id: "MODAL_OF".to_owned(),
            pattern: vec![
                Construct::MarkerStart,
                lit("should"),
                lit("of"),
                Construct::MarkerEnd,
            ],
            antipatterns: vec![],
            message: "Did you mean “should have”?".to_owned(),
            suggestions: vec![IrSuggestion {
                parts: vec![SugPart::Text("should have".to_owned())],
            }],
            priority: 0,
        };
        let matcher = IrMatcher::new(&[rule]);

        let text = "It should of worked";
        let analysis = analyze(
            text,
            &[
                ("It", &["PRP"], &["it"]),
                ("should", &["MD"], &["should"]),
                ("of", &["IN"], &["of"]),
                ("worked", &["VBD"], &["work"]),
            ],
        );
        let diags = matcher.grammar_diagnostics(text, &analysis);

        assert_eq!(diags.len(), 1, "got {diags:?}");
        assert_eq!(diags[0].code, "MODAL_OF");
        assert_eq!(diags[0].suggestions[0].replacement, "should have");
        // Span covers exactly "should of".
        assert_eq!(&text[diags[0].span.start..diags[0].span.end], "should of");
    }

    #[test]
    fn inflected_and_match_reference_render() {
        // Rule: <marker><token inflected>be</token></marker> <token postag=DT/> -> match copy.
        let rule = Rule {
            id: "DEMO".to_owned(),
            pattern: vec![
                Construct::MarkerStart,
                Construct::Token(TokenPat {
                    text: Some("be".to_owned()),
                    inflected: true,
                    ..Default::default()
                }),
                Construct::MarkerEnd,
                Construct::Token(TokenPat {
                    postag: Some("DT".to_owned()),
                    ..Default::default()
                }),
            ],
            antipatterns: vec![],
            message: String::new(),
            suggestions: vec![IrSuggestion {
                parts: vec![SugPart::Token {
                    no: 1,
                    case: Case::StartUpper,
                    transform: None,
                    text: None,
                    suppress_misspelled: false,
                }],
            }],
            priority: 0,
        };
        let matcher = IrMatcher::new(&[rule]);

        let text = "were the best";
        let analysis = analyze(
            text,
            &[
                ("were", &["VBD"], &["be"]),
                ("the", &["DT"], &["the"]),
                ("best", &["JJS"], &["best"]),
            ],
        );
        let diags = matcher.grammar_diagnostics(text, &analysis);
        assert_eq!(
            diags.len(),
            1,
            "inflected `were`→lemma `be` should match: {diags:?}"
        );
        // <match no=1> copies the first token surface ("were"), StartUpper → "Were".
        assert_eq!(diags[0].suggestions[0].replacement, "Were");
    }

    /// A synthesizer over a literal `(lemma, tag) -> forms` table.
    struct Forms(Vec<(&'static str, &'static str, &'static [&'static str])>);

    impl Synthesizer for Forms {
        fn synthesize(&self, lemma: &str, tag: &str) -> Vec<String> {
            self.synthesize_matching(
                lemma,
                &Regex::new(&format!("^{}$", regex::escape(tag))).unwrap(),
            )
        }

        fn synthesize_matching(&self, lemma: &str, tags: &Regex) -> Vec<String> {
            self.0
                .iter()
                .filter(|(l, t, _)| *l == lemma && tags.is_match(t))
                .flat_map(|(_, _, forms)| forms.iter().map(|f| (*f).to_owned()))
                .collect()
        }
    }

    fn synth_part(no: usize, postag: &str, replace: Option<&str>, suppress: bool) -> SugPart {
        SugPart::Synth {
            no,
            case: Case::Keep,
            transform: None,
            postag: postag.to_owned(),
            postag_regexp: true,
            postag_replace: replace.map(str::to_owned),
            lemma: None,
            suppress_misspelled: suppress,
        }
    }

    /// `<marker><token>schnelle</token> <token>Autos</token></marker>` suggesting `parts`.
    fn synth_rule(parts: Vec<SugPart>) -> Rule {
        Rule {
            id: "SYNTH".to_owned(),
            pattern: vec![
                Construct::MarkerStart,
                lit("schnelle"),
                lit("Autos"),
                Construct::MarkerEnd,
            ],
            antipatterns: vec![],
            message: String::new(),
            suggestions: vec![IrSuggestion { parts }],
            priority: 0,
        }
    }

    fn synth_analysis() -> (&'static str, Analysis) {
        let text = "schnelle Autos";
        let analysis = analyze(
            text,
            &[
                ("schnelle", &["ADJ:NOM:PLU:NEU:GRU:DEF"], &["schnell"]),
                ("Autos", &["SUB:NOM:PLU:NEU"], &["Auto"]),
            ],
        );
        (text, analysis)
    }

    fn german_forms() -> Arc<dyn Synthesizer> {
        Arc::new(Forms(vec![
            ("schnell", "ADJ:PRD:GRU", &["schnell"]),
            (
                "schnell",
                "ADJ:NOM:PLU:NEU:GRU:SOL",
                &["schnelle", "schnelle2"],
            ),
            ("Auto", "SUB:NOM:SIN:NEU", &["Auto", "Auto2"]),
        ]))
    }

    fn replacements(matcher: &IrMatcher, text: &str, analysis: &Analysis) -> Vec<String> {
        matcher
            .grammar_diagnostics(text, analysis)
            .into_iter()
            .flat_map(|d| d.suggestions.into_iter().map(|s| s.replacement))
            .collect()
    }

    #[test]
    fn a_synth_part_renders_every_form_as_its_own_suggestion() {
        let (text, analysis) = synth_analysis();
        let rule = synth_rule(vec![
            synth_part(1, "ADJ:NOM:(.*):GRU:DEF", Some("ADJ:NOM:$1:GRU:SOL"), false),
            SugPart::Text(" Autos".to_owned()),
        ]);
        let matcher = IrMatcher::with_synthesizer(&[rule], Some(german_forms()));
        assert_eq!(
            replacements(&matcher, text, &analysis),
            ["schnelle Autos", "schnelle2 Autos"]
        );
    }

    #[test]
    fn two_synth_parts_give_the_product_with_the_first_varying_slowest() {
        let (text, analysis) = synth_analysis();
        let rule = synth_rule(vec![
            synth_part(1, "ADJ:NOM:(.*):GRU:DEF", Some("ADJ:NOM:$1:GRU:SOL"), false),
            SugPart::Text("+".to_owned()),
            synth_part(2, "SUB:NOM:PLU:NEU", Some("SUB:NOM:SIN:NEU"), false),
        ]);
        let matcher = IrMatcher::with_synthesizer(&[rule], Some(german_forms()));
        assert_eq!(
            replacements(&matcher, text, &analysis),
            [
                "schnelle+Auto",
                "schnelle+Auto2",
                "schnelle2+Auto",
                "schnelle2+Auto2"
            ]
        );
    }

    #[test]
    fn synthesized_forms_follow_the_requested_case_of_the_matched_surface() {
        let (text, analysis) = synth_analysis();
        let mut part = synth_part(1, "ADJ:NOM:(.*):GRU:DEF", Some("ADJ:PRD:GRU"), false);
        if let SugPart::Synth { case, .. } = &mut part {
            *case = Case::StartUpper;
        }
        let matcher = IrMatcher::with_synthesizer(&[synth_rule(vec![part])], Some(german_forms()));
        assert_eq!(replacements(&matcher, text, &analysis), ["Schnell"]);
    }

    #[test]
    fn suppress_misspelled_drops_a_suggestion_nothing_was_synthesized_for() {
        let (text, analysis) = synth_analysis();
        let parts = |suppress| {
            vec![
                synth_part(2, "ADJ:.*", None, suppress),
                SugPart::Text(" x".to_owned()),
            ]
        };
        let shown = IrMatcher::with_synthesizer(&[synth_rule(parts(false))], Some(german_forms()));
        assert_eq!(replacements(&shown, text, &analysis), ["(Autos) x"]);
        let dropped = IrMatcher::with_synthesizer(&[synth_rule(parts(true))], Some(german_forms()));
        assert_eq!(replacements(&dropped, text, &analysis), [] as [String; 0]);
    }

    #[test]
    fn without_a_synthesizer_the_matcher_behaves_as_before() {
        let (text, analysis) = synth_analysis();
        // `postag_replace` needs forms: the suggestion (and so this rule) was never rendered.
        let replaced = synth_rule(vec![synth_part(1, "ADJ:(.*)", Some("ADJ:PRD:GRU"), false)]);
        assert_eq!(IrMatcher::new(&[replaced]).rule_count(), 0);
        // A plain `postag` copied the matched surface, with its `regexp_replace`.
        let mut copy = synth_part(1, "ADJ:.*", None, false);
        if let SugPart::Synth { transform, .. } = &mut copy {
            *transform = Some(("e$".to_owned(), "em".to_owned()));
        }
        let matcher = IrMatcher::new(&[synth_rule(vec![copy])]);
        assert_eq!(replacements(&matcher, text, &analysis), ["schnellem"]);
    }

    /// `a [b]? c` suggesting `parts`, run over `a c` and `a b c`.
    fn optional_middle(parts: Vec<SugPart>) -> (Vec<String>, Vec<String>) {
        let optional = Construct::Token(TokenPat {
            text: Some("b".to_owned()),
            min: Some(0),
            ..Default::default()
        });
        let rule = Rule {
            id: "OPT".to_owned(),
            pattern: vec![lit("a"), optional, lit("c")],
            antipatterns: vec![],
            message: String::new(),
            suggestions: vec![IrSuggestion { parts }],
            priority: 0,
        };
        let matcher = IrMatcher::new(&[rule]);
        let run = |text: &str, words: &[&str]| {
            let tagged: Vec<(&str, &[&str], &[&str])> =
                words.iter().map(|w| (*w, &[][..], &[][..])).collect();
            replacements(&matcher, text, &analyze(text, &tagged))
        };
        (run("a c", &["a", "c"]), run("a b c", &["a", "b", "c"]))
    }

    fn copy(no: usize) -> SugPart {
        SugPart::Token {
            no,
            case: Case::Keep,
            transform: None,
            text: None,
            suppress_misspelled: false,
        }
    }

    fn text(t: &str) -> SugPart {
        SugPart::Text(t.to_owned())
    }

    #[test]
    fn a_reference_renders_the_token_text_not_the_source() {
        // APOSTROPHE_IN_DATES[1]: LT's English tokenizer turns `’s` into `'s`, and `<match no="2"
        // regexp_match="'" regexp_replace=""/>` works on that text (MatchState.java:116-117 at v6.8).
        let matcher = IrMatcher::new(&[rlt_ir::Rule {
            suggestions: vec![IrSuggestion {
                parts: vec![
                    copy(1),
                    SugPart::Token {
                        no: 2,
                        case: Case::Keep,
                        transform: Some(("'".to_owned(), String::new())),
                        text: None,
                        suppress_misspelled: false,
                    },
                ],
            }],
            ..rule_of("DATES", vec![lit("1990"), lit("'s")])
        }]);
        let text = "1990 ’s";
        let mut analysis = analyze(text, &[("1990", &[], &[]), ("’s", &[], &[])]);
        analysis.tokens[1].text = "'s".to_owned();
        assert_eq!(replacements(&matcher, text, &analysis), ["1990s"]);
    }

    #[test]
    fn a_reference_to_a_skipped_optional_token_takes_one_space_with_it() {
        // `\1 \2 \3`: the gap closes in the middle.
        let (without, with) =
            optional_middle(vec![copy(1), text(" "), copy(2), text(" "), copy(3)]);
        assert_eq!(
            (without, with),
            (
                ["a c"].map(String::from).to_vec(),
                ["a b c"].map(String::from).to_vec()
            )
        );
        // `\1 \2`: the trailing space goes, since nothing follows.
        let (without, _) = optional_middle(vec![copy(1), text(" "), copy(2)]);
        assert_eq!(without, ["a"]);
        // `\2 \3`: at the start, the space after it goes.
        let (without, _) = optional_middle(vec![copy(2), text(" "), copy(3)]);
        assert_eq!(without, ["c"]);
        // Punctuation after it also closes the gap: `\1 \2, \3`.
        let (without, _) = optional_middle(vec![copy(1), text(" "), copy(2), text(", "), copy(3)]);
        assert_eq!(without, ["a, c"]);
    }

    #[test]
    fn next_scope_exception_blocks_skip_over_comma() {
        // `a` (skip=-1, exception scope=next ",") … `b`: a skip may not pass over a comma.
        let rule = Rule {
            id: "SCOPE_NEXT".to_owned(),
            pattern: vec![
                Construct::Token(TokenPat {
                    text: Some("a".to_owned()),
                    skip: Some(-1),
                    exceptions: vec![rlt_ir::ExceptionPat {
                        text: Some(",".to_owned()),
                        scope: rlt_ir::ExceptionScope::Next,
                        ..Default::default()
                    }],
                    ..Default::default()
                }),
                Construct::Token(TokenPat {
                    text: Some("b".to_owned()),
                    ..Default::default()
                }),
            ],
            antipatterns: vec![],
            message: String::new(),
            suggestions: vec![IrSuggestion {
                parts: vec![SugPart::Text("x".to_owned())],
            }],
            priority: 0,
        };
        let matcher = IrMatcher::new(&[rule]);
        let plain = analyze(
            "a x b",
            &[("a", &[], &[]), ("x", &[], &[]), ("b", &[], &[])],
        );
        assert_eq!(matcher.grammar_diagnostics("a x b", &plain).len(), 1);
        let comma = analyze(
            "a x , b",
            &[
                ("a", &[], &[]),
                ("x", &[], &[]),
                (",", &[], &[]),
                ("b", &[], &[]),
            ],
        );
        assert_eq!(
            matcher.grammar_diagnostics("a x , b", &comma),
            [] as [Diagnostic; 0]
        );
    }

    fn tok_next_exc(text: &str, skip: Option<i32>, exc: &str) -> Construct {
        Construct::Token(TokenPat {
            text: Some(text.to_owned()),
            skip,
            exceptions: vec![rlt_ir::ExceptionPat {
                text: Some(exc.to_owned()),
                scope: rlt_ir::ExceptionScope::Next,
                ..Default::default()
            }],
            ..Default::default()
        })
    }

    fn rule_of(id: &str, pattern: Vec<Construct>) -> Rule {
        Rule {
            id: id.to_owned(),
            pattern,
            antipatterns: vec![],
            message: String::new(),
            suggestions: vec![IrSuggestion {
                parts: vec![SugPart::Text("x".to_owned())],
            }],
            priority: 0,
        }
    }

    fn plain(text: &str) -> Analysis {
        let words: Vec<(&str, &[&str], &[&str])> =
            text.split(' ').map(|w| (w, &[][..], &[][..])).collect();
        analyze(text, &words)
    }

    #[test]
    fn next_scope_exception_on_last_element_checks_following_token() {
        // LT checks a last element's `scope="next"` exception against the token after the match:
        // `a` not followed by `b`.
        let matcher = IrMatcher::new(&[rule_of("LAST_NEXT", vec![tok_next_exc("a", None, "b")])]);
        assert_eq!(matcher.grammar_diagnostics("a c", &plain("a c")).len(), 1);
        assert_eq!(matcher.grammar_diagnostics("c a", &plain("c a")).len(), 1);
        assert_eq!(
            matcher.grammar_diagnostics("a b", &plain("a b")),
            [] as [Diagnostic; 0]
        );
    }

    #[test]
    fn next_scope_exception_after_skip_element_is_not_checked() {
        // LT only tests an element's own `scope="next"` exception when the element before it has
        // no `skip` (`prevSkipNext == 0` in `testAllReadings`); after a skipping element it is inert.
        let matcher = IrMatcher::new(&[rule_of(
            "QUIRK",
            vec![
                Construct::Token(TokenPat {
                    text: Some("a".to_owned()),
                    skip: Some(-1),
                    ..Default::default()
                }),
                tok_next_exc("b", None, "c"),
                lit("c"),
            ],
        )]);
        let text = "a b c";
        assert_eq!(matcher.grammar_diagnostics(text, &plain(text)).len(), 1);
        // The same element after a non-skipping predecessor is checked, and blocks the match.
        let checked = IrMatcher::new(&[rule_of(
            "CHECKED",
            vec![lit("a"), tok_next_exc("b", None, "c"), lit("c")],
        )]);
        assert_eq!(
            checked.grammar_diagnostics(text, &plain(text)),
            [] as [Diagnostic; 0]
        );
    }

    #[test]
    fn next_scope_exception_without_skip_sees_only_the_first_reading() {
        // VERB_APOSTROPHE_S[4]: `'s` with `<exception scope="next" postag="VBN"/>` before "used"
        // (JJ, VBD, VBN). LT tests the next token's first reading only when there is no skip
        // (AbstractPatternRulePerformer.java:186-189 at v6.8), so the exception does not fire.
        let exc_vbn = |skip| {
            Construct::Token(TokenPat {
                text: Some("'s".to_owned()),
                skip,
                exceptions: vec![rlt_ir::ExceptionPat {
                    postag: Some("VBN".to_owned()),
                    scope: rlt_ir::ExceptionScope::Next,
                    ..Default::default()
                }],
                ..Default::default()
            })
        };
        let text = "get 's used";
        let words: [(&str, &[&str], &[&str]); 3] = [
            ("get", &["VB"], &["get"]),
            ("'s", &["POS"], &["'s"]),
            ("used", &["JJ", "VBD", "VBN"], &["used", "use"]),
        ];
        let analysis = analyze(text, &words);
        let rule = IrMatcher::new(&[rule_of("FIRST", vec![lit("get"), exc_vbn(None)])]);
        assert_eq!(rule.grammar_diagnostics(text, &analysis).len(), 1);
        // A first reading that is VBN does block it.
        let vbn_first: [(&str, &[&str], &[&str]); 3] = [
            words[0],
            words[1],
            ("used", &["VBN", "JJ"], &["use", "used"]),
        ];
        assert_eq!(
            rule.grammar_diagnostics(text, &analyze(text, &vbn_first)),
            [] as [Diagnostic; 0]
        );
        // After a skip LT tests every reading of the token reached, so any VBN reading blocks.
        let skipping =
            IrMatcher::new(&[rule_of("ALL", vec![lit("get"), exc_vbn(Some(1)), lit("x")])]);
        let skip_text = "get 's used x";
        let skip_words: [(&str, &[&str], &[&str]); 4] =
            [words[0], words[1], words[2], ("x", &[], &[])];
        assert_eq!(
            skipping.grammar_diagnostics(skip_text, &analyze(skip_text, &skip_words)),
            [] as [Diagnostic; 0]
        );
    }

    #[test]
    fn inflected_regex_matches_lemma_and_falls_back_to_surface() {
        let matcher = IrMatcher::new(&[rule_of(
            "INFL_RE",
            vec![Construct::Token(TokenPat {
                text: Some("be|have".to_owned()),
                regexp: true,
                inflected: true,
                ..Default::default()
            })],
        )]);
        let lemma = analyze("was", &[("was", &["VBD"], &["be"])]);
        assert_eq!(matcher.grammar_diagnostics("was", &lemma).len(), 1);
        let surface_only = analyze("have", &[("have", &[], &[])]);
        assert_eq!(matcher.grammar_diagnostics("have", &surface_only).len(), 1);
        let other_lemma = analyze("have", &[("have", &["NN"], &["haves"])]);
        assert_eq!(
            matcher.grammar_diagnostics("have", &other_lemma),
            [] as [Diagnostic; 0]
        );
    }

    #[test]
    fn negate_inverts_only_the_text_test() {
        // LT: `<token negate="yes" postag="NN">run</token>` is a noun other than "run".
        let matcher = IrMatcher::new(&[rule_of(
            "NEG",
            vec![Construct::Token(TokenPat {
                text: Some("run".to_owned()),
                postag: Some("NN".to_owned()),
                negate: true,
                ..Default::default()
            })],
        )]);
        let noun = analyze("walk", &[("walk", &["NN"], &[])]);
        assert_eq!(matcher.grammar_diagnostics("walk", &noun).len(), 1);
        let verb = analyze("walk", &[("walk", &["VB"], &[])]);
        assert_eq!(
            matcher.grammar_diagnostics("walk", &verb),
            [] as [Diagnostic; 0]
        );
        let run = analyze("run", &[("run", &["NN"], &[])]);
        assert_eq!(
            matcher.grammar_diagnostics("run", &run),
            [] as [Diagnostic; 0]
        );
    }

    #[test]
    fn negate_pos_inverts_the_pos_test() {
        // `<token postag="VB.*" postag_regexp="yes" negate_pos="yes"/>`: a token with a non-verb reading,
        // and an exception that disqualifies non-nouns.
        let matcher = IrMatcher::new(&[rule_of(
            "NEG_POS",
            vec![Construct::Token(TokenPat {
                postag: Some("VB.*".to_owned()),
                postag_regexp: true,
                negate_pos: true,
                exceptions: vec![rlt_ir::ExceptionPat {
                    postag: Some("NN".to_owned()),
                    negate_pos: true,
                    ..Default::default()
                }],
                ..Default::default()
            })],
        )]);
        let noun = analyze("dog", &[("dog", &["NN"], &[])]);
        assert_eq!(matcher.grammar_diagnostics("dog", &noun).len(), 1);
        let verb = analyze("go", &[("go", &["VB"], &[])]);
        assert_eq!(
            matcher.grammar_diagnostics("go", &verb),
            [] as [Diagnostic; 0]
        );
        let adj = analyze("red", &[("red", &["JJ"], &[])]);
        assert_eq!(
            matcher.grammar_diagnostics("red", &adj),
            [] as [Diagnostic; 0]
        );
    }

    #[test]
    fn exception_spacebefore_constrains_the_tested_token() {
        // `-` unless it is glued to the previous token: `<exception spacebefore="no">-</exception>`.
        let matcher = IrMatcher::new(&[rule_of(
            "DASH",
            vec![Construct::Token(TokenPat {
                text: Some("-".to_owned()),
                exceptions: vec![rlt_ir::ExceptionPat {
                    text: Some("-".to_owned()),
                    space_before: Some(false),
                    ..Default::default()
                }],
                ..Default::default()
            })],
        )]);
        let spaced = plain("a - b");
        assert_eq!(matcher.grammar_diagnostics("a - b", &spaced).len(), 1);
        let glued = Analysis {
            tokens: vec![
                Token {
                    text: "a".to_owned(),
                    span: Span { start: 0, end: 1 },
                    ..Default::default()
                },
                Token {
                    text: "-".to_owned(),
                    span: Span { start: 1, end: 2 },
                    ..Default::default()
                },
            ],
        };
        assert_eq!(
            matcher.grammar_diagnostics("a-", &glued),
            [] as [Diagnostic; 0]
        );
    }

    #[test]
    fn case_conversions_follow_lt() {
        assert_eq!(apply_case("Haus", Case::StartLower, "Haus"), "haus");
        assert_eq!(apply_case("hAUS", Case::FirstUpper, "x"), "Haus");
        assert_eq!(apply_case("haus", Case::Preserve, "Baum"), "Haus");
        assert_eq!(apply_case("haus", Case::Preserve, "BAUM"), "HAUS");
        assert_eq!(apply_case("Haus", Case::Preserve, "baum"), "Haus");
        assert_eq!(apply_case("", Case::StartLower, "x"), "");
    }

    #[test]
    fn suggestion_case_follows_the_marked_text() {
        let fix = |parts: Vec<SugPart>| IrSuggestion { parts };
        let rule = |id: &str, sug: IrSuggestion| Rule {
            id: id.to_owned(),
            pattern: vec![lit("viele"), lit("erfolg")],
            antipatterns: vec![],
            message: String::new(),
            suggestions: vec![sug],
            priority: 0,
        };
        let literal = IrMatcher::new(&[rule(
            "LIT",
            fix(vec![SugPart::Text("viel Erfolg".to_owned())]),
        )]);
        let check = |m: &IrMatcher, text: &str| {
            m.grammar_diagnostics(text, &plain(text))[0].suggestions[0]
                .replacement
                .clone()
        };
        assert_eq!(check(&literal, "Viele Erfolg"), "Viel Erfolg");
        assert_eq!(check(&literal, "viele Erfolg"), "viel Erfolg");
        assert_eq!(check(&literal, "VIELE ERFOLG"), "VIEL ERFOLG");
        // First suggestion starts with a reference that converts case: written case is kept.
        let converting = IrMatcher::new(&[rule(
            "REF",
            fix(vec![SugPart::Token {
                no: 1,
                case: Case::Lower,
                transform: None,
                text: None,
                suppress_misspelled: false,
            }]),
        )]);
        assert_eq!(check(&converting, "Viele Erfolg"), "viele");
    }

    /// Skip patterns must not blow up: four `skip="-1"` wildcards before a token that never
    /// matches took `n^4` steps without failure memoization (8.5 s at 200 tokens). With it, each
    /// start costs at most elements x reachable tokens x (skip width + 1) calls.
    #[test]
    fn required_words_are_the_mandatory_surface_literals() {
        let tok = |text: &str, f: fn(&mut TokenPat)| {
            let mut t = TokenPat {
                text: Some(text.to_owned()),
                ..Default::default()
            };
            f(&mut t);
            Construct::Token(t)
        };
        let pattern = vec![
            Construct::Token(TokenPat {
                postag: Some("MD".to_owned()),
                ..Default::default()
            }),
            lit("Of"),
            tok("maybe", |t| t.min = Some(0)),
            tok("not", |t| t.negate = true),
            tok("go", |t| t.inflected = true),
            tok("i.e|e.g", |t| t.regexp = true),
            tok("(?:An|a)", |t| t.regexp = true),
            tok("σ|x", |t| t.regexp = true),
            tok("σ|x", |t| {
                t.regexp = true;
                t.case_sensitive = true;
            }),
            lit("Of"),
        ];
        let elements = compile_elements(&pattern).expect("compiles");
        assert_eq!(
            CompiledRule::required_words(&elements),
            [vec!["a", "an"], vec!["of"], vec!["x", "σ"]]
        );
    }

    #[test]
    fn a_rule_runs_only_in_texts_with_its_required_words() {
        // The first element is a POS test, so the rule is not indexed by its first word; "of" is
        // required, matched case-insensitively.
        let rule = Rule {
            id: "MODAL_OF".to_owned(),
            pattern: vec![
                Construct::Token(TokenPat {
                    postag: Some("MD".to_owned()),
                    ..Default::default()
                }),
                lit("of"),
            ],
            antipatterns: vec![],
            message: "Did you mean \"have\"?".to_owned(),
            suggestions: vec![IrSuggestion {
                parts: vec![SugPart::Text("should have".to_owned())],
            }],
            priority: 0,
        };
        let matcher = IrMatcher::new(&[rule]);
        assert_eq!(matcher.general, [] as [usize; 0]);
        assert_eq!(matcher.general_by_word.len(), 0);
        assert!(
            matcher
                .by_word_at_offset
                .get("of")
                .is_some_and(|v| v.contains(&(0, 1)))
        );
        let fired = |text: &str, tokens: &[(&str, &[&str], &[&str])]| {
            matcher
                .grammar_diagnostics(text, &analyze(text, tokens))
                .len()
        };
        assert_eq!(
            fired(
                "should OF",
                &[("should", &["MD"], &["should"]), ("OF", &["IN"], &["of"])]
            ),
            1
        );
        assert_eq!(
            fired(
                "should have",
                &[
                    ("should", &["MD"], &["should"]),
                    ("have", &["VB"], &["have"])
                ]
            ),
            0
        );
    }

    #[test]
    #[cfg_attr(miri, ignore = "a work-bound test; tens of minutes under miri")]
    fn skip_patterns_do_bounded_work() {
        let pattern: Vec<Construct> = (0..4)
            .map(|_| {
                Construct::Token(TokenPat {
                    text: Some("a".to_owned()),
                    skip: Some(-1),
                    ..Default::default()
                })
            })
            .chain([lit("z")])
            .collect();
        let elements = compile_elements(&pattern).expect("compiles");
        let n = 300;
        let words = vec!["a"; n].join(" ");
        let tokens = plain(&words).tokens;
        let mut scratch = MatchScratch::default();
        for start in 0..n {
            scratch.reset(elements.len());
            assert_eq!(
                match_elements(&elements, &tokens, start, &mut scratch, None),
                None
            );
        }
        let reach: usize = elements.iter().map(|e| e.max + e.skip).sum();
        let bound = n * (elements.len() + 1) * (reach + 1) * (UNBOUNDED_CAP + 2);
        assert!(
            scratch.steps <= bound as u64,
            "{} calls, more than the bound {bound}",
            scratch.steps
        );
    }

    #[test]
    fn case_insensitive_literals_fold_non_ascii_letters() {
        let rule = |word: &str| rule_of("FOLD", vec![lit(word)]);
        let matcher = IrMatcher::new(&[rule("über"), rule("мама")]);
        for text in ["Über", "МАМА"] {
            assert_eq!(
                matcher.grammar_diagnostics(text, &plain(text)).len(),
                1,
                "{text}"
            );
        }
    }

    #[test]
    fn previous_scope_exception_checks_preceding_token() {
        let rule = Rule {
            id: "SCOPE_PREV".to_owned(),
            pattern: vec![Construct::Token(TokenPat {
                text: Some("b".to_owned()),
                exceptions: vec![rlt_ir::ExceptionPat {
                    text: Some("a".to_owned()),
                    scope: rlt_ir::ExceptionScope::Previous,
                    ..Default::default()
                }],
                ..Default::default()
            })],
            antipatterns: vec![],
            message: String::new(),
            suggestions: vec![IrSuggestion {
                parts: vec![SugPart::Text("x".to_owned())],
            }],
            priority: 0,
        };
        let matcher = IrMatcher::new(&[rule]);
        let hit = analyze("c b", &[("c", &[], &[]), ("b", &[], &[])]);
        assert_eq!(matcher.grammar_diagnostics("c b", &hit).len(), 1);
        let blocked = analyze("a b", &[("a", &[], &[]), ("b", &[], &[])]);
        assert_eq!(
            matcher.grammar_diagnostics("a b", &blocked),
            [] as [Diagnostic; 0]
        );
    }

    /// A chunk test is checked only on tokens with chunk tags: exact, as a whole-tag regex, inverted
    /// by `negate`, per-branch on `<or>`, and on later `<and>` members literally.
    #[test]
    fn chunk_constraints_follow_lt_on_chunked_tokens_and_are_skipped_without_chunks() {
        let chunk = |tag: &str, regexp: bool| {
            Some(Box::new(rlt_ir::ChunkPat {
                tag: tag.to_owned(),
                regexp,
            }))
        };
        let tok = |text: Option<&str>, negate: bool, c| TokenPat {
            text: text.map(str::to_owned),
            negate,
            chunk: c,
            ..Default::default()
        };
        let fires = |pattern: Construct, chunks: Option<&[&str]>| {
            let rule = Rule {
                id: "CHUNK".to_owned(),
                pattern: vec![pattern],
                antipatterns: vec![],
                message: String::new(),
                suggestions: vec![IrSuggestion {
                    parts: vec![SugPart::Text("x".to_owned())],
                }],
                priority: 0,
            };
            let mut a = analyze("its", &[("its", &["PRP$"], &["its"])]);
            a.tokens[0].chunks = chunks.map(|c| c.iter().map(|s| (*s).to_owned()).collect());
            !IrMatcher::new(&[rule])
                .grammar_diagnostics("its", &a)
                .is_empty()
        };
        let one = |negate, c| Construct::Token(tok(Some("its"), negate, c));
        assert!(fires(one(false, chunk("B-VP", false)), Some(&["B-VP"])));
        assert!(!fires(one(false, chunk("B-VP", false)), Some(&["I-VP"])));
        assert!(!fires(one(false, chunk("B-VP", false)), Some(&[])));
        // No chunker ran: not checked.
        assert!(fires(one(false, chunk("B-VP", false)), None));
        // chunk_re matches a whole tag.
        assert!(fires(
            one(false, chunk("B-NP-.*", true)),
            Some(&["B-NP-plural"])
        ));
        assert!(!fires(
            one(false, chunk("NP", true)),
            Some(&["B-NP-plural"])
        ));
        // negate inverts the chunk test too: "not its" fails on the text, but a token with another
        // text and no chunk passes both.
        assert!(fires(
            Construct::Token(tok(Some("it"), true, chunk("B-VP", false))),
            Some(&["O"])
        ));
        assert!(!fires(
            Construct::Token(tok(Some("it"), true, chunk("B-VP", false))),
            Some(&["B-VP"])
        ));
        // <or>: each branch checks its own chunk tag.
        let or = |first, second| {
            Construct::Or(vec![
                tok(Some("its"), false, first),
                tok(Some("its"), false, second),
            ])
        };
        assert!(fires(or(None, chunk("B-VP", false)), Some(&["O"])));
        assert!(fires(or(chunk("B-VP", false), None), Some(&["O"])));
        assert!(!fires(
            or(chunk("B-VP", false), chunk("I-VP", false)),
            Some(&["O"])
        ));
        assert!(fires(
            or(chunk("B-VP", false), chunk("I-VP", false)),
            Some(&["I-VP"])
        ));
        // <and>: a later member's chunk_re is compared as a literal string.
        let and = |second| {
            Construct::And(vec![
                tok(Some("its"), false, None),
                tok(None, false, second),
            ])
        };
        assert!(fires(and(chunk("B-VP", false)), Some(&["B-VP"])));
        assert!(!fires(and(chunk("B-.*", true)), Some(&["B-VP"])));
        assert!(fires(and(chunk("B-.*", true)), Some(&["B-.*"])));
    }

    #[test]
    fn exception_suppresses_match() {
        // Token matches any "run" EXCEPT when tagged NN.
        let rule = Rule {
            id: "EXC".to_owned(),
            pattern: vec![Construct::Token(TokenPat {
                text: Some("run".to_owned()),
                exceptions: vec![rlt_ir::ExceptionPat {
                    postag: Some("NN".to_owned()),
                    ..Default::default()
                }],
                ..Default::default()
            })],
            antipatterns: vec![],
            message: String::new(),
            suggestions: vec![IrSuggestion {
                parts: vec![SugPart::Text("x".to_owned())],
            }],
            priority: 0,
        };
        let matcher = IrMatcher::new(&[rule]);

        let noun = analyze("run", &[("run", &["NN"], &["run"])]);
        assert!(
            matcher.grammar_diagnostics("run", &noun).is_empty(),
            "NN exception suppresses"
        );

        let verb = analyze("run", &[("run", &["VB"], &["run"])]);
        assert_eq!(
            matcher.grammar_diagnostics("run", &verb).len(),
            1,
            "VB is not excepted"
        );
    }

    #[test]
    fn an_antipattern_starting_before_the_match_suppresses_it_deep_into_a_text() {
        // "lead" fires unless "the lead" covers it; the antipattern starts one token before the
        // match, 300 tokens into the text, so the window of start positions must reach back to it.
        let rule = Rule {
            id: "LEAD".to_owned(),
            pattern: vec![lit("lead")],
            antipatterns: vec![vec![lit("the"), lit("lead")]],
            message: String::new(),
            suggestions: vec![IrSuggestion {
                parts: vec![SugPart::Text("led".to_owned())],
            }],
            priority: 0,
        };
        let matcher = IrMatcher::new(&[rule]);
        let filler = vec![("x", &["NN"][..], &["x"][..]); 300];
        let check = |tail: &[(&str, &[&str], &[&str])]| {
            let words: Vec<(&str, &[&str], &[&str])> =
                filler.iter().copied().chain(tail.iter().copied()).collect();
            let text = words.iter().map(|w| w.0).collect::<Vec<_>>().join(" ");
            matcher
                .grammar_diagnostics(&text, &analyze(&text, &words))
                .len()
        };
        let the = ("the", &["DT"][..], &["the"][..]);
        let lead = ("lead", &["NN"][..], &["lead"][..]);
        let other = ("role", &["NN"][..], &["role"][..]);
        assert_eq!(check(&[the, lead]), 0, "the antipattern covers the match");
        // An antipattern that ends before the match does not suppress it.
        assert_eq!(
            check(&[the, lead, other, lead]),
            1,
            "only the second lead fires"
        );
    }

    #[test]
    fn a_rule_is_tried_only_in_sentences_that_hold_its_words() {
        // "done <any> please": the any-token can be the zero-width token opening the next
        // sentence, but neither sentence holds both words, so the rule is not tried and
        // "done." + "please" does not fire (LT, matching one sentence at a time, cannot match it);
        // within one sentence it does.
        let rule = Rule {
            id: "DONE_PLEASE".to_owned(),
            pattern: vec![
                lit("done"),
                Construct::Token(TokenPat::default()),
                lit("please"),
            ],
            antipatterns: vec![],
            message: String::new(),
            suggestions: vec![IrSuggestion {
                parts: vec![SugPart::Text("done, please".to_owned())],
            }],
            priority: 0,
        };
        let matcher = IrMatcher::new(&[rule]);
        let token = |text: &str, at: usize| Token {
            text: text.to_owned(),
            span: Span {
                start: at,
                end: at + text.len(),
            },
            tags: vec![],
            lemmas: vec![],
            chunks: None,
            immunized: false,
            ignore_spelling: false,
        };
        let sentence_start = |at: usize| Token {
            tags: vec!["SENT_START".to_owned()],
            ..token("", at)
        };
        let across = "done please";
        let tokens = vec![
            sentence_start(0),
            token("done", 0),
            sentence_start(5),
            token("please", 5),
        ];
        assert_eq!(
            matcher
                .grammar_diagnostics(across, &Analysis { tokens })
                .len(),
            0,
            "the match would start in one sentence and end in the next"
        );
        let within = "done now please";
        let tokens = vec![
            sentence_start(0),
            token("done", 0),
            token("now", 5),
            token("please", 9),
        ];
        assert_eq!(
            matcher
                .grammar_diagnostics(within, &Analysis { tokens })
                .len(),
            1
        );
    }

    #[test]
    fn antipattern_suppresses_overlapping_match() {
        // Rule fires on the word "lead"; antipattern "lead singer" suppresses it.
        let rule = Rule {
            id: "LEAD".to_owned(),
            pattern: vec![lit("lead")],
            antipatterns: vec![vec![lit("lead"), lit("singer")]],
            message: String::new(),
            suggestions: vec![IrSuggestion {
                parts: vec![SugPart::Text("led".to_owned())],
            }],
            priority: 0,
        };
        let matcher = IrMatcher::new(&[rule]);

        // "lead role" → fires (antipattern doesn't match).
        let fires_on = analyze(
            "lead role",
            &[("lead", &["NN"], &["lead"]), ("role", &["NN"], &["role"])],
        );
        assert_eq!(matcher.grammar_diagnostics("lead role", &fires_on).len(), 1);

        // "lead singer" → suppressed by the antipattern.
        let singer = analyze(
            "lead singer",
            &[
                ("lead", &["NN"], &["lead"]),
                ("singer", &["NN"], &["singer"]),
            ],
        );
        assert!(
            matcher
                .grammar_diagnostics("lead singer", &singer)
                .is_empty(),
            "antipattern suppresses"
        );
    }

    #[test]
    fn or_matches_any_alternative() {
        // <marker><or>cat|dog</or></marker> -> "pet"
        let rule = Rule {
            id: "OR".to_owned(),
            pattern: vec![
                Construct::MarkerStart,
                Construct::Or(vec![
                    TokenPat {
                        text: Some("cat".to_owned()),
                        ..Default::default()
                    },
                    TokenPat {
                        text: Some("dog".to_owned()),
                        ..Default::default()
                    },
                ]),
                Construct::MarkerEnd,
            ],
            antipatterns: vec![],
            message: String::new(),
            suggestions: vec![IrSuggestion {
                parts: vec![SugPart::Text("pet".to_owned())],
            }],
            priority: 0,
        };
        let matcher = IrMatcher::new(&[rule]);
        assert_eq!(
            matcher
                .grammar_diagnostics("dog", &analyze("dog", &[("dog", &[], &[])]))
                .len(),
            1
        );
        assert_eq!(
            matcher
                .grammar_diagnostics("cat", &analyze("cat", &[("cat", &[], &[])]))
                .len(),
            1
        );
        let diags = matcher.grammar_diagnostics("fish", &analyze("fish", &[("fish", &[], &[])]));
        assert_eq!(diags, [], "expected no diagnostics, got {diags:?}");
    }

    #[test]
    fn match_regexp_replace_transforms_surface() {
        // <marker>cats</marker> -> <match no="1" regexp_match="s$" regexp_replace=""/> (strip plural)
        let rule = Rule {
            id: "DEPLURAL".to_owned(),
            pattern: vec![
                Construct::MarkerStart,
                Construct::Token(TokenPat {
                    text: Some(r"\w+s".to_owned()),
                    regexp: true,
                    ..Default::default()
                }),
                Construct::MarkerEnd,
            ],
            antipatterns: vec![],
            message: String::new(),
            suggestions: vec![IrSuggestion {
                parts: vec![SugPart::Token {
                    no: 1,
                    case: Case::Keep,
                    transform: Some(("s$".to_owned(), String::new())),
                    text: None,
                    suppress_misspelled: false,
                }],
            }],
            priority: 0,
        };
        let matcher = IrMatcher::new(&[rule]);
        let diags =
            matcher.grammar_diagnostics("cats", &analyze("cats", &[("cats", &["NNS"], &[])]));
        assert_eq!(diags.len(), 1, "{diags:?}");
        assert_eq!(diags[0].suggestions[0].replacement, "cat");
    }

    /// The `regexp_match` of a `<match>` may use look-around and Java's empty flag group `(?)`:
    /// en COUD_T `(?<=ou)[ldn]+$`, ISEN_T `[ieun](?=n$)`, LIFE_LIVE and ID_CASING `(?)ife`
    /// (LT v6.8 `en/grammar.xml`, rules `COUD_T`, `ISEN_T`, `LIFE_LIVE`, `ID_CASING`).
    #[test]
    fn match_regexp_replace_reads_look_around_and_empty_flags() {
        for (word, pattern, replacement, expected) in [
            ("coudn", "(?<=ou)[ldn]+$", "ldn", "couldn"),
            ("could", "(?<=ou)[ldn]+$", "ldn", "couldn"),
            ("isen", "[ieun](?=n$)", "", "isn"),
            ("hasen", "[ieun](?=n$)", "", "hasn"),
            ("life", "(?)ife", "ive", "live"),
            ("id", "(?)id", "ID", "ID"),
        ] {
            let rule = Rule {
                id: "T".to_owned(),
                pattern: vec![
                    Construct::MarkerStart,
                    Construct::Token(TokenPat {
                        text: Some(word.to_owned()),
                        ..Default::default()
                    }),
                    Construct::MarkerEnd,
                ],
                antipatterns: vec![],
                message: String::new(),
                suggestions: vec![IrSuggestion {
                    parts: vec![SugPart::Token {
                        no: 1,
                        case: Case::Keep,
                        transform: Some((pattern.to_owned(), replacement.to_owned())),
                        text: None,
                        suppress_misspelled: false,
                    }],
                }],
                priority: 0,
            };
            let matcher = IrMatcher::new(&[rule]);
            assert_eq!(matcher.rule_count(), 1, "{pattern} must compile");
            let diags = matcher.grammar_diagnostics(word, &analyze(word, &[(word, &[], &[])]));
            assert_eq!(diags.len(), 1, "{word}: {diags:?}");
            assert_eq!(diags[0].suggestions[0].replacement, expected, "{word}");
        }
    }

    #[test]
    fn regexp_rule_matches_over_text_and_renders_groups() {
        // Rule-level <regexp> "(\d+) dollars" → suggest "$<group 1>".
        let rule = Rule {
            id: "DOLLARS".to_owned(),
            pattern: vec![Construct::Regexp {
                pattern: r"(\d+) dollars".to_owned(),
                mark: None,
                case_sensitive: false,
            }],
            antipatterns: vec![],
            message: "Use the $ sign.".to_owned(),
            suggestions: vec![IrSuggestion {
                parts: vec![
                    SugPart::Text("$".to_owned()),
                    SugPart::Token {
                        no: 1,
                        case: Case::Keep,
                        transform: None,
                        text: None,
                        suppress_misspelled: false,
                    },
                ],
            }],
            priority: 0,
        };
        let matcher = IrMatcher::new(&[rule]);
        let text = "I have 50 dollars left";
        // Regexp rules match over text, not tokens, so the token graph is irrelevant.
        let diags = matcher.grammar_diagnostics(text, &Analysis { tokens: vec![] });
        assert_eq!(diags.len(), 1, "{diags:?}");
        assert_eq!(diags[0].suggestions[0].replacement, "$50");
        assert_eq!(&text[diags[0].span.start..diags[0].span.end], "50 dollars");
    }

    /// GENANT_SPELLING_RULE: `genant(e[rsnm]?)?` suggesting `genannt\1`. A group that took no part
    /// renders as "" (`RegexPatternRule`, v6.8 lines 169-172); a group the regex lacks renders
    /// nothing.
    #[test]
    fn regexp_rule_renders_a_group_that_took_no_part_as_empty() {
        let rule = |no: usize| Rule {
            id: "GENANT".to_owned(),
            pattern: vec![Construct::Regexp {
                pattern: r"\bgenant(e[rsnm]?)?\b".to_owned(),
                mark: None,
                case_sensitive: false,
            }],
            antipatterns: vec![],
            message: String::new(),
            suggestions: vec![IrSuggestion {
                parts: vec![
                    SugPart::Text("genannt".to_owned()),
                    SugPart::Token {
                        no,
                        case: Case::Keep,
                        transform: None,
                        text: None,
                        suppress_misspelled: false,
                    },
                ],
            }],
            priority: 0,
        };
        let none = Analysis { tokens: vec![] };
        let render = |m: &IrMatcher, text: &str| -> Vec<String> {
            m.grammar_diagnostics(text, &none)
                .into_iter()
                .flat_map(|d| d.suggestions)
                .map(|s| s.replacement)
                .collect()
        };
        let matcher = IrMatcher::new(&[rule(1)]);
        assert_eq!(render(&matcher, "der genant Mann"), ["genannt"]);
        assert_eq!(render(&matcher, "der genanten Mann"), ["genannten"]);
        assert_eq!(
            render(&IrMatcher::new(&[rule(2)]), "der genant Mann"),
            [] as [String; 0]
        );
    }

    /// THE_DUTCH: a one-token pattern suggesting `<match no="2"/>`. LT clamps a reference past the
    /// last pattern element to that element (`PatternRuleMatcher.formatMatches`, v6.8 line 284).
    #[test]
    fn a_reference_past_the_last_element_reads_the_last_element() {
        let rule = Rule {
            id: "THE_DUTCH".to_owned(),
            pattern: vec![lit("dutch")],
            antipatterns: vec![],
            message: String::new(),
            suggestions: vec![IrSuggestion {
                parts: vec![SugPart::Token {
                    no: 2,
                    case: Case::StartUpper,
                    transform: None,
                    text: None,
                    suppress_misspelled: false,
                }],
            }],
            priority: 0,
        };
        let matcher = IrMatcher::new(&[rule]);
        let analysis = analyze("dutch", &[("dutch", &[], &[])]);
        assert_eq!(replacements(&matcher, "dutch", &analysis), ["Dutch"]);
    }

    #[test]
    fn and_requires_all_constraints() {
        // <and>: token must be "run" AND tagged VB (not the noun "run").
        let rule = Rule {
            id: "AND".to_owned(),
            pattern: vec![Construct::And(vec![
                TokenPat {
                    text: Some("run".to_owned()),
                    ..Default::default()
                },
                TokenPat {
                    postag: Some("VB".to_owned()),
                    ..Default::default()
                },
            ])],
            antipatterns: vec![],
            message: String::new(),
            suggestions: vec![IrSuggestion {
                parts: vec![SugPart::Text("x".to_owned())],
            }],
            priority: 0,
        };
        let matcher = IrMatcher::new(&[rule]);
        // "run" tagged VB → matches; tagged NN → does not.
        assert_eq!(
            matcher
                .grammar_diagnostics("run", &analyze("run", &[("run", &["VB"], &[])]))
                .len(),
            1
        );
        let diags = matcher.grammar_diagnostics("run", &analyze("run", &[("run", &["NN"], &[])]));
        assert_eq!(diags, [], "expected no diagnostics, got {diags:?}");
    }

    /// A token whose text is the `\no` placeholder, as the converter writes it.
    fn back_ref(no: usize, case: Case) -> RefToken {
        RefToken {
            token: TokenPat {
                text: Some(format!("\\{no}")),
                ..Default::default()
            },
            back_ref: BackRef {
                no,
                case,
                transform: None,
                synth: None,
            },
        }
    }

    fn reference(token: RefToken) -> Construct {
        Construct::RefToken(Box::new(token))
    }

    /// A rule over `pattern` (suggesting "x") with the given antipatterns.
    fn ref_rule(pattern: Vec<Construct>, antipatterns: Vec<Vec<Construct>>) -> Rule {
        Rule {
            id: "REF".to_owned(),
            pattern,
            antipatterns,
            message: String::new(),
            suggestions: vec![IrSuggestion {
                parts: vec![SugPart::Text("x".to_owned())],
            }],
            priority: 0,
        }
    }

    /// How many diagnostics `matcher` reports for `words` (untagged, space separated).
    fn hits(matcher: &IrMatcher, words: &str) -> usize {
        let tagged: Vec<(&str, &[&str], &[&str])> =
            words.split(' ').map(|w| (w, &[][..], &[][..])).collect();
        matcher
            .grammar_diagnostics(words, &analyze(words, &tagged))
            .len()
    }

    #[test]
    fn include_skipped_appends_the_tokens_an_element_skipped_past() {
        // <token skip="-1">hoffe</token><token>geht</token> with
        // <match no="1" include_skipped="all"/> <match no="2"/> (and "following" for the second).
        let skipping = Construct::Token(TokenPat {
            text: Some("hoffe".to_owned()),
            skip: Some(-1),
            ..Default::default()
        });
        let token = |no| SugPart::Token {
            no,
            case: Case::Keep,
            transform: None,
            text: None,
            suppress_misspelled: false,
        };
        let skipped = |following| SugPart::Skipped { no: 1, following };
        let space = || SugPart::Text(" ".to_owned());
        let mut rule = ref_rule(vec![skipping, lit("geht")], vec![]);
        rule.suggestions = vec![
            IrSuggestion {
                parts: vec![token(1), skipped(false), space(), token(2)],
            },
            IrSuggestion {
                parts: vec![skipped(true), space(), token(2)],
            },
        ];
        let matcher = IrMatcher::new(&[rule]);
        let render = |words: &str| -> Vec<String> {
            let tagged: Vec<(&str, &[&str], &[&str])> =
                words.split(' ').map(|w| (w, &[][..], &[][..])).collect();
            matcher
                .grammar_diagnostics(words, &analyze(words, &tagged))
                .into_iter()
                .flat_map(|d| d.suggestions)
                .map(|s| s.replacement)
                .collect()
        };
        assert_eq!(
            render("ich hoffe Ihnen sehr geht"),
            ["hoffe Ihnen sehr geht", "Ihnen sehr geht"]
        );
        // Nothing skipped: "all" adds nothing, "following" leaves the match itself out.
        assert_eq!(render("ich hoffe geht"), ["hoffe geht", " geht"]);
    }

    #[test]
    fn an_unmatched_optional_with_include_skipped_still_takes_one_space_with_it() {
        // APPLY_TO (en grammar.xml): `\1 for <match no='3' include_skipped='all'/>
        // <match no='4' include_skipped='all'/> \5`, where elements 3 and 4 are optional.
        let optional = |word: &str| {
            Construct::Token(TokenPat {
                text: Some(word.to_owned()),
                min: Some(0),
                ..Default::default()
            })
        };
        let token = |no| SugPart::Token {
            no,
            case: Case::Keep,
            transform: None,
            text: None,
            suppress_misspelled: false,
        };
        let text = |t: &str| SugPart::Text(t.to_owned());
        let mut rule = ref_rule(
            vec![
                lit("apply"),
                lit("to"),
                optional("the"),
                optional("more"),
                lit("welfare"),
            ],
            vec![],
        );
        rule.suggestions = vec![IrSuggestion {
            parts: vec![
                token(1),
                text(" for "),
                token(3),
                SugPart::Skipped {
                    no: 3,
                    following: false,
                },
                text(" "),
                token(4),
                SugPart::Skipped {
                    no: 4,
                    following: false,
                },
                text(" "),
                token(5),
            ],
        }];
        let matcher = IrMatcher::new(&[rule]);
        let render = |words: &str| -> Vec<String> {
            let tagged: Vec<(&str, &[&str], &[&str])> =
                words.split(' ').map(|w| (w, &[][..], &[][..])).collect();
            matcher
                .grammar_diagnostics(words, &analyze(words, &tagged))
                .into_iter()
                .flat_map(|d| d.suggestions)
                .map(|s| s.replacement)
                .collect()
        };
        assert_eq!(render("you apply to welfare"), ["apply for welfare"]);
        assert_eq!(
            render("you apply to more welfare"),
            ["apply for more welfare"]
        );
    }

    #[test]
    fn a_token_reference_must_equal_the_referenced_token() {
        // <token>a</token><token><match no="0"/></token>: the second token repeats the first.
        let rule = ref_rule(vec![lit("a"), reference(back_ref(0, Case::Keep))], vec![]);
        let matcher = IrMatcher::new(&[rule]);
        // "a" is the first matched token and the placeholder reads its own text: "a a" matches.
        assert_eq!(hits(&matcher, "a a"), 1);
        assert_eq!(hits(&matcher, "a b"), 0);
    }

    #[test]
    fn the_reference_number_is_an_offset_from_the_first_matched_token() {
        // LT `PatternTokenMatcher.resolveReference`: `tokens[firstMatchToken + no]`, whatever lies
        // between. Here `a` has a `skip`, so the second pattern element can sit at token 1 or 2,
        // while `no="1"` always reads token 1.
        let skipping_a = Construct::Token(TokenPat {
            text: Some("a".to_owned()),
            skip: Some(1),
            ..Default::default()
        });
        let any = Construct::Token(TokenPat::default());
        let rule = ref_rule(
            vec![skipping_a, any, reference(back_ref(1, Case::Keep))],
            vec![],
        );
        let matcher = IrMatcher::new(&[rule]);
        assert_eq!(hits(&matcher, "a z z b"), 1);
        // The element after the wildcard repeats the wildcard's token only if both are token 1.
        assert_eq!(hits(&matcher, "a z b b"), 0);
    }

    #[test]
    fn a_reference_applies_case_conversion_and_regexp_replace() {
        let case_sensitive = |mut t: RefToken| {
            t.token.case_sensitive = true;
            reference(t)
        };
        let lower = ref_rule(
            vec![lit("Ein"), case_sensitive(back_ref(0, Case::Lower))],
            vec![],
        );
        let matcher = IrMatcher::new(&[lower]);
        assert_eq!(hits(&matcher, "Ein ein"), 1);
        assert_eq!(hits(&matcher, "Ein Ein"), 0);

        let mut stem = back_ref(0, Case::Keep);
        stem.back_ref.transform = Some(("(.)en$".to_owned(), "$1".to_owned()));
        let matcher = IrMatcher::new(&[ref_rule(vec![lit("gehen"), reference(stem)], vec![])]);
        assert_eq!(hits(&matcher, "gehen geh"), 1);
        assert_eq!(hits(&matcher, "gehen gehen"), 0);
    }

    #[test]
    fn a_negated_reference_matches_a_different_token() {
        let mut different = back_ref(0, Case::Keep);
        different.token.negate = true;
        let matcher = IrMatcher::new(&[ref_rule(vec![lit("a"), reference(different)], vec![])]);
        assert_eq!(hits(&matcher, "a b"), 1);
        assert_eq!(hits(&matcher, "a a"), 0);
    }

    #[test]
    fn an_antipattern_may_hold_a_reference() {
        // Before this, such an antipattern was dropped and could not suppress anything.
        let rule = ref_rule(
            vec![lit("dog")],
            vec![vec![lit("dog"), reference(back_ref(0, Case::Keep))]],
        );
        let matcher = IrMatcher::new(&[rule]);
        assert_eq!(hits(&matcher, "dog cat"), 1);
        assert_eq!(hits(&matcher, "dog dog"), 0);
    }

    #[test]
    fn a_reference_with_postag_compares_with_the_synthesized_forms() {
        // DOPPELTES_VERB: the second verb must be a form of the first one's lemma.
        let mut second = back_ref(0, Case::Keep);
        second.back_ref.synth = Some(rlt_ir::BackRefSynth {
            postag: "VER:.+".to_owned(),
            postag_regexp: true,
            postag_replace: None,
        });
        let synth: Arc<dyn Synthesizer> = Arc::new(Forms(vec![("essen", "VER:3:SIN", &["isst"])]));
        let analysis = analyze(
            "isst isst",
            &[
                ("isst", &["VER:3:SIN"], &["essen"]),
                ("isst", &["VER:3:SIN"], &["essen"]),
            ],
        );
        let first_verb = Construct::Token(TokenPat {
            postag: Some("VER:.+".to_owned()),
            postag_regexp: true,
            ..Default::default()
        });
        let matcher = IrMatcher::with_synthesizer(
            &[ref_rule(vec![first_verb, reference(second)], vec![])],
            Some(synth),
        );
        assert_eq!(matcher.grammar_diagnostics("isst isst", &analysis).len(), 1);
        // A different surface is not among the forms.
        let other = analyze(
            "isst isse",
            &[
                ("isst", &["VER:3:SIN"], &["essen"]),
                ("isse", &["VER:1:SIN"], &["essen"]),
            ],
        );
        assert_eq!(matcher.grammar_diagnostics("isst isse", &other), []);
    }

    #[test]
    fn an_empty_suggestion_deletes_the_marked_text() {
        // DOPPELTES_VERB: `<suggestion></suggestion>`. LT keeps it; an empty rendering from
        // references that match nothing is still no correction.
        let delete = Rule {
            id: "DEL".to_owned(),
            pattern: vec![Construct::MarkerStart, lit("dog"), Construct::MarkerEnd],
            antipatterns: vec![],
            message: String::new(),
            suggestions: vec![IrSuggestion { parts: vec![] }],
            priority: 0,
        };
        let matcher = IrMatcher::new(&[delete]);
        let analysis = analyze("dog", &[("dog", &[], &[])]);
        assert_eq!(replacements(&matcher, "dog", &analysis), [String::new()]);

        let optional = Rule {
            id: "OPT".to_owned(),
            pattern: vec![
                Construct::Token(TokenPat {
                    text: Some("cat".to_owned()),
                    min: Some(0),
                    ..Default::default()
                }),
                lit("dog"),
            ],
            antipatterns: vec![],
            message: String::new(),
            suggestions: vec![IrSuggestion {
                parts: vec![SugPart::Token {
                    no: 1,
                    case: Case::Keep,
                    transform: None,
                    text: None,
                    suppress_misspelled: false,
                }],
            }],
            priority: 0,
        };
        let matcher = IrMatcher::new(&[optional]);
        assert_eq!(replacements(&matcher, "dog", &analysis), [] as [String; 0]);
    }

    /// A back-reference behind an optional first element still gets the bounded work of
    /// `skip_patterns_do_bounded_work`: failures are remembered per first captured token.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "a work-bound test that runs the n^4 unmemoized search on purpose; hours under miri"
    )]
    fn back_reference_after_optional_first_element_does_bounded_work() {
        let skipping = |text: &str| {
            Construct::Token(TokenPat {
                text: Some(text.to_owned()),
                skip: Some(-1),
                ..Default::default()
            })
        };
        let pattern = vec![
            Construct::Token(TokenPat {
                text: Some("a".to_owned()),
                min: Some(0),
                ..Default::default()
            }),
            skipping("a"),
            skipping("a"),
            Construct::RefToken(Box::new(RefToken {
                token: TokenPat {
                    text: Some("\\0".to_owned()),
                    skip: Some(-1),
                    ..Default::default()
                },
                back_ref: BackRef {
                    no: 0,
                    case: Case::Keep,
                    transform: None,
                    synth: None,
                },
            })),
            lit("z"),
        ];
        let elements = compile_elements(&pattern).expect("compiles");
        let n = 60;
        let tokens = plain(&vec!["a"; n].join(" ")).tokens;
        let mut scratch = MatchScratch::default();
        for start in 0..n {
            scratch.reset(elements.len());
            assert_eq!(
                match_elements(&elements, &tokens, start, &mut scratch, None),
                None
            );
        }
        let reach: usize = elements.iter().map(|e| e.max + e.skip).sum();
        let bound = n * (elements.len() + 1) * (reach + 1) * (UNBOUNDED_CAP + 2);
        assert!(
            scratch.steps <= bound as u64,
            "{} steps, bound {bound}",
            scratch.steps
        );
    }

    #[test]
    fn a_trailing_optional_element_needs_a_token_as_in_lt() {
        // LT `matchFrom`: an optional last element that matches no token fails the attempt, it is
        // only skipped when a later element matches.
        let optional_last = |text: &str| {
            Construct::Token(TokenPat {
                text: Some(text.to_owned()),
                min: Some(0),
                ..Default::default()
            })
        };
        let trailing = IrMatcher::new(&[ref_rule(vec![lit("a"), optional_last("b")], vec![])]);
        assert_eq!(hits(&trailing, "a b"), 1);
        assert_eq!(hits(&trailing, "a c"), 0);
        let middle = IrMatcher::new(&[ref_rule(
            vec![lit("a"), optional_last("b"), lit("c")],
            vec![],
        )]);
        assert_eq!(hits(&middle, "a c"), 1);
    }

    #[test]
    fn an_exception_with_look_ahead_is_kept() {
        // en `<exception postag="JJ.*" regexp="yes">(?!just$).+</exception>`: every word but "just".
        let token = TokenPat {
            text: Some("really".to_owned()),
            exceptions: vec![ExceptionPat {
                text: Some("(?!just$).+".to_owned()),
                regexp: true,
                scope: ExceptionScope::Next,
                ..Default::default()
            }],
            ..Default::default()
        };
        let rule = ref_rule(vec![Construct::Token(token)], vec![]);
        let matcher = IrMatcher::new(&[rule]);
        // The exception holds for any next word except "just", so only "really just" fires.
        assert_eq!(hits(&matcher, "really just"), 1);
        assert_eq!(hits(&matcher, "really fine"), 0);
    }

    #[test]
    fn a_regexp_rule_may_use_look_behind_and_look_ahead() {
        // de EINHEIT_LEERZEICHEN in miniature: a number glued to its unit, but not after a letter.
        let rule = Rule {
            id: "UNIT".to_owned(),
            pattern: vec![Construct::Regexp {
                pattern: "(?<![A-Za-z0-9])([0-9]+)(kg)(?![a-z])".to_owned(),
                mark: None,
                case_sensitive: true,
            }],
            antipatterns: vec![],
            message: String::new(),
            suggestions: vec![IrSuggestion {
                parts: vec![
                    SugPart::Token {
                        no: 1,
                        case: Case::Keep,
                        transform: None,
                        text: None,
                        suppress_misspelled: false,
                    },
                    SugPart::Text(" ".to_owned()),
                    SugPart::Token {
                        no: 2,
                        case: Case::Keep,
                        transform: None,
                        text: None,
                        suppress_misspelled: false,
                    },
                ],
            }],
            priority: 0,
        };
        let matcher = IrMatcher::new(&[rule]);
        let analysis = |text: &str| plain(text);
        let fixed = |text: &str| replacements(&matcher, text, &analysis(text));
        assert_eq!(fixed("Er wiegt 70kg."), ["70 kg"]);
        assert_eq!(fixed("Er wiegt A70kg."), [] as [String; 0]);
        assert_eq!(fixed("Er wiegt 70kgx."), [] as [String; 0]);
    }

    /// An analysis whose tokens are `pieces`, found in `text` in order (so the gaps are the spaces).
    fn pieces(text: &str, pieces: &[&str]) -> Analysis {
        let mut at = 0;
        let tokens = pieces
            .iter()
            .map(|p| {
                let start = at + text[at..].find(p).expect("piece in text");
                at = start + p.len();
                Token {
                    text: (*p).to_owned(),
                    span: Span { start, end: at },
                    tags: vec![],
                    lemmas: vec![],
                    chunks: None,
                    immunized: false,
                    ignore_spelling: false,
                }
            })
            .collect();
        Analysis { tokens }
    }

    fn re_token(pattern: &str) -> Construct {
        Construct::Token(TokenPat {
            text: Some(pattern.to_owned()),
            regexp: true,
            case_sensitive: true,
            ..Default::default()
        })
    }

    fn filtered(
        class: &str,
        args: &str,
        pattern: Vec<Construct>,
        message: &str,
        parts: Vec<SugPart>,
    ) -> Rule {
        filtered_in(
            "org.languagetool.rules.de",
            class,
            args,
            pattern,
            message,
            parts,
        )
    }

    fn filtered_in(
        package: &str,
        class: &str,
        args: &str,
        pattern: Vec<Construct>,
        message: &str,
        parts: Vec<SugPart>,
    ) -> Rule {
        let mut pattern = pattern;
        pattern.push(Construct::Opaque {
            class: format!("{package}.{class}"),
            args: args.to_owned(),
        });
        Rule {
            id: class.to_owned(),
            pattern,
            antipatterns: vec![],
            message: message.to_owned(),
            suggestions: if parts.is_empty() {
                vec![]
            } else {
                vec![IrSuggestion { parts }]
            },
            priority: 0,
        }
    }

    fn on(y: i32, m: u8, d: u8) -> Arc<dyn Clock> {
        Arc::new(FixedClock(Date::new(y, m, d).expect("a date")))
    }

    /// `d.m.yyyy` as the five tokens the German date rules match.
    fn numeric_date(text: &str) -> Analysis {
        let parts: Vec<&str> = text.split_inclusive('.').collect();
        let mut pieces_vec = Vec::new();
        for part in parts {
            match part.strip_suffix('.') {
                Some(n) => {
                    pieces_vec.push(n);
                    pieces_vec.push(".");
                }
                None => pieces_vec.push(part),
            }
        }
        pieces(text, &pieces_vec)
    }

    fn date_pattern() -> Vec<Construct> {
        vec![
            re_token(r"\d\d?"),
            lit("."),
            re_token(r"\d\d?"),
            lit("."),
            re_token(r"\d\d\d\d"),
        ]
    }

    fn token_part(no: usize) -> SugPart {
        SugPart::Token {
            no,
            case: Case::Keep,
            transform: None,
            text: None,
            suppress_misspelled: false,
        }
    }

    #[test]
    fn future_date_filter_keeps_only_dates_after_today() {
        let rule = filtered(
            "FutureDateFilter",
            r"year:\5 month:\3 day:\1",
            date_pattern(),
            "future",
            vec![SugPart::Text("x".to_owned())],
        );
        let matcher = IrMatcher::new(&[rule]).with_clock(on(2026, 11, 23));
        let hits = |text: &str| matcher.grammar_diagnostics(text, &numeric_date(text)).len();
        assert_eq!(hits("7.8.2027"), 1);
        assert_eq!(hits("24.11.2026"), 1);
        assert_eq!(hits("23.11.2026"), 0, "today is not ahead");
        assert_eq!(hits("7.8.2025"), 0);
        assert_eq!(hits("31.2.2030"), 0, "no such date");
        // With no date to read, the rule does not run.
        let rule = filtered(
            "FutureDateFilter",
            r"year:\5 month:\3 day:\1",
            date_pattern(),
            "m",
            vec![SugPart::Text("x".to_owned())],
        );
        let none = IrMatcher::new(&[rule]).without_clock();
        assert_eq!(
            none.grammar_diagnostics("7.8.2027", &numeric_date("7.8.2027")),
            []
        );
    }

    #[test]
    fn new_year_filter_fills_the_real_year_in_january_only() {
        let parts = vec![
            token_part(1),
            SugPart::Text(".".to_owned()),
            token_part(3),
            SugPart::Text(".".to_owned()),
            SugPart::Text("{realYear}".to_owned()),
        ];
        let rule = filtered(
            "NewYearDateFilter",
            r"year:\5 month:\3 day:\1",
            date_pattern(),
            "Meinten Sie {year}?",
            parts,
        );
        let january = IrMatcher::new(std::slice::from_ref(&rule)).with_clock(on(2026, 1, 15));
        let text = "23.08.2025";
        let found = january.grammar_diagnostics(text, &numeric_date(text));
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].suggestions[0].replacement, "23.08.2026");
        assert_eq!(found[0].message, "Meinten Sie 2025?");
        // December of last year is left alone, and so is any other month or year.
        let december = "23.12.2025";
        assert_eq!(
            january.grammar_diagnostics(december, &numeric_date(december)),
            []
        );
        let later = "23.08.2024";
        assert_eq!(january.grammar_diagnostics(later, &numeric_date(later)), []);
        let november = IrMatcher::new(&[rule]).with_clock(on(2026, 11, 23));
        assert_eq!(november.grammar_diagnostics(text, &numeric_date(text)), []);
    }

    fn weekday_rule() -> Rule {
        filtered(
            "DateCheckFilter",
            "year:7 month:5 day:3 weekDay:1",
            vec![
                re_token("Sonntag|So|Samstag|Sa"),
                lit(","),
                re_token(r"\d\d?"),
                lit("."),
                re_token(r"\d\d?"),
                lit("."),
                re_token(r"\d\d\d\d"),
            ],
            r"Das Datum \3.\5.\7 fällt nicht auf einen {day}, sondern auf einen {realDay}.",
            vec![],
        )
    }

    /// The diagnostics for `text` cut into words and single punctuation marks.
    fn weekday_hits(matcher: &IrMatcher, text: &str) -> Vec<Diagnostic> {
        let mut words: Vec<&str> = Vec::new();
        let mut from = None;
        for (i, c) in text.char_indices() {
            if c.is_alphanumeric() {
                from.get_or_insert(i);
                continue;
            }
            if let Some(f) = from.take() {
                words.push(&text[f..i]);
            }
            if !c.is_whitespace() {
                words.push(&text[i..i + c.len_utf8()]);
            }
        }
        if let Some(f) = from {
            words.push(&text[f..]);
        }
        matcher.grammar_diagnostics(text, &pieces(text, &words))
    }

    #[test]
    fn date_check_filter_suggests_the_weekday_or_the_day() {
        // LT's own examples are written for 2014 (its tests run with that year): 23.08.2014 was a
        // Saturday.
        let matcher = IrMatcher::new(&[weekday_rule()]).with_clock(on(2014, 6, 1));
        let found = weekday_hits(&matcher, "Termin: Sonntag, 23.08.2014");
        assert_eq!(found.len(), 1, "{found:?}");
        let d = &found[0];
        assert_eq!(
            &"Termin: Sonntag, 23.08.2014"[d.span.start..d.span.end],
            "Sonntag, 23"
        );
        assert_eq!(
            d.message,
            "Das Datum 23.08.2014 fällt nicht auf einen Sonntag, sondern auf einen Samstag."
        );
        let replacements: Vec<&str> = d
            .suggestions
            .iter()
            .map(|s| s.replacement.as_str())
            .collect();
        assert_eq!(replacements, ["Samstag, 23", "Sonntag, 24"]);
        // An abbreviation keeps its form, and gets the dot after it that LT's `adjustSuggestion` adds.
        let found = weekday_hits(&matcher, "Termin: So, 23.08.2014");
        let replacements: Vec<&str> = found[0]
            .suggestions
            .iter()
            .map(|s| s.replacement.as_str())
            .collect();
        assert_eq!(replacements, ["Samstag, 23", "So., 24"]);
        // The right weekday, and a date that does not exist, are left alone.
        assert_eq!(weekday_hits(&matcher, "Termin: Samstag, 23.08.2014"), []);
        assert_eq!(weekday_hits(&matcher, "Termin: Sa, 33.08.2014"), []);
    }

    #[test]
    fn date_check_filter_suggests_the_current_year_when_the_weekday_fits_it() {
        // 23 August 2026 is a Sunday, so "Sonntag, 23.08.2014" is probably last decade's year.
        let matcher = IrMatcher::new(&[weekday_rule()]).with_clock(on(2026, 11, 23));
        let text = "Termin: Sonntag, 23.08.2014";
        let found = weekday_hits(&matcher, text);
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(&text[found[0].span.start..found[0].span.end], "2014");
        assert_eq!(
            found[0].message,
            "Dieses Datum stimmt nicht mit dem Tag überein. Meinten Sie \"2026\"?"
        );
        assert_eq!(found[0].suggestions[0].replacement, "2026");
    }

    const EN: &str = "org.languagetool.rules.en";

    fn en_weekday_rule() -> Rule {
        // `EN_DATE_WEEKDAY`, first rule (LT v6.8 `en/grammar.xml`): "Monday, 7 October 2014".
        filtered_in(
            EN,
            "DateCheckFilter",
            "year:5 month:4 day:3 weekDay:1",
            vec![
                re_token("Monday|Mon|Tuesday|Friday"),
                lit(","),
                re_token(r"\d\d?(st|nd|rd|th)?"),
                re_token("October|August"),
                re_token(r"\d\d\d\d"),
            ],
            r"The date \3 \4 \5 is not a {day}, but a {realDay}.",
            vec![],
        )
    }

    fn texts(found: &[Diagnostic]) -> Vec<&str> {
        found
            .iter()
            .flat_map(|d| d.suggestions.iter().map(|s| s.replacement.as_str()))
            .collect()
    }

    #[test]
    fn english_date_check_suggests_the_weekday_or_the_day_with_its_suffix() {
        // en `DateCheckFilter` (v6.8): the examples of `EN_DATE_WEEKDAY`, run on 2014 as LT's tests
        // do. 7 October 2014 was a Tuesday.
        let matcher = IrMatcher::new(&[en_weekday_rule()]).with_clock(on(2014, 6, 1));
        let text = "IGD Convention - Monday, 7th October 2014";
        let found = weekday_hits(&matcher, text);
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(&text[found[0].span.start..found[0].span.end], "Monday, 7th");
        assert_eq!(texts(&found), ["Tuesday, 7th", "Monday, 6th"]);
        assert_eq!(
            found[0].message,
            "The date 7th October 2014 is not a Monday, but a Tuesday."
        );
        // A numeric day stays numeric, and an abbreviation of the weekday is written out.
        let found = weekday_hits(&matcher, "IGD Convention - Mon, 7 October 2014");
        assert_eq!(texts(&found), ["Tuesday, 7", "Mon, 6"]);
        // The right weekday is left alone.
        assert_eq!(
            weekday_hits(&matcher, "IGD Convention - Tuesday, 7 October 2014"),
            []
        );
    }

    #[test]
    fn english_date_check_suggests_the_current_year_when_the_weekday_fits_it() {
        // "Friday, 15 August 2013": 15 August 2014 was a Friday (LT's example, correction "2014").
        let matcher = IrMatcher::new(&[en_weekday_rule()]).with_clock(on(2014, 6, 1));
        let text = "Friday, 15 August 2013";
        let found = weekday_hits(&matcher, text);
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(&text[found[0].span.start..found[0].span.end], "2013");
        assert_eq!(texts(&found), ["2014"]);
        assert_eq!(
            found[0].message,
            "This date is wrong. Did you mean \"2014\"?"
        );
    }

    #[test]
    fn spanish_date_check_and_new_year_filters() {
        const ES: &str = "org.languagetool.rules.es";
        let es_weekday_rule = filtered_in(
            ES,
            "DateCheckFilter",
            "year:7 month:5 day:3 weekDay:1",
            vec![
                re_token("lunes|martes|miércoles|jueves|viernes|sábado|domingo"),
                lit(","),
                re_token(r"\d\d?"),
                lit("de"),
                re_token(
                    "enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre",
                ),
                lit("de"),
                re_token(r"\d\d\d\d"),
            ],
            r"La fecha \3 de \5 de \7 no corresponde a {day}, sino a {realDay}.",
            vec![],
        );
        let matcher = IrMatcher::new(&[es_weekday_rule]).with_clock(on(2014, 6, 1));
        let found = weekday_hits(&matcher, "martes, 7 de octubre de 2013");
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(texts(&found), ["2014"]);
        assert_eq!(
            found[0].message,
            "Este fecha no es correcta. ¿Se refería al año \"2014\"?"
        );

        let wrong_day = weekday_hits(&matcher, "lunes, 7 de octubre de 2014");
        assert_eq!(texts(&wrong_day), ["martes, 7", "lunes, 6"]);
        assert_eq!(weekday_hits(&matcher, "martes, 7 de octubre de 2014"), []);

        let es_new_year = filtered_in(
            ES,
            "NewYearDateFilter",
            r"year:\5 month:\3 day:\1",
            vec![
                re_token(r"\d\d?"),
                lit("de"),
                re_token("enero|febrero|diciembre"),
                lit("de"),
                re_token(r"\d\d\d\d"),
            ],
            "¿Quería decir {realYear}?",
            vec![
                token_part(1),
                SugPart::Text(" de ".to_owned()),
                token_part(3),
            ],
        );
        let jan = IrMatcher::new(&[es_new_year]).with_clock(on(2026, 1, 10));
        assert_eq!(weekday_hits(&jan, "5 de enero de 2025").len(), 1);
        assert_eq!(weekday_hits(&jan, "5 de diciembre de 2025"), []);
    }

    #[test]
    fn ordinal_suffix_filter_replaces_the_suggestion_with_the_right_suffix() {
        // `ORDINAL_NUMBER_SUFFIX`: pattern `([0-9]*)(11|12|13)(st|nd|rd)`, suggestion `\1`.
        let rule = filtered_in(
            EN,
            "OrdinalSuffixFilter",
            "ignored:ignored",
            vec![re_token("([0-9]*)(11|12|13)(st|nd|rd)")],
            "The suffix does not match the ordinal number.",
            vec![token_part(1)],
        );
        let matcher = IrMatcher::new(&[rule]);
        let found = weekday_hits(&matcher, "This was my 11nd try.");
        assert_eq!(texts(&found), ["11th"]);
        assert_eq!(
            texts(&weekday_hits(&matcher, "This was my 111st try.")),
            ["111th"]
        );
        assert_eq!(weekday_hits(&matcher, "This was my 11th try."), []);
    }

    #[test]
    fn adverb_filter_suggests_adjective_and_noun() {
        // `A_RB_NN`: `adverb:\2 noun:\3`, no suggestion of its own.
        let rule = filtered_in(
            EN,
            "AdverbFilter",
            r"adverb:\2 noun:\3",
            vec![
                re_token("an?|the"),
                re_token(r"\w+ly|fast"),
                re_token(r"\w+"),
            ],
            "You used an adverb ('\\2') instead of an adjective.",
            vec![],
        );
        let matcher = IrMatcher::new(&[rule]);
        let text = "It's a really solution.";
        let found = weekday_hits(&matcher, text);
        assert_eq!(texts(&found), ["real solution"]);
        assert_eq!(
            found[0].message,
            "You used an adverb ('really') instead of an adjective."
        );
        // An adverb that is its own adjective, or is not in the table, gives no correction.
        assert_eq!(weekday_hits(&matcher, "It's a fast car."), []);
        assert_eq!(weekday_hits(&matcher, "It's a masterly style."), []);
    }

    #[test]
    fn underline_spaces_filter_takes_in_the_spaces_beside_the_match() {
        // `DASH_RULE` marks a dash; `underlineSpaces:both`.
        let rule = filtered_in(
            "org.languagetool.rules",
            "UnderlineSpacesFilter",
            "underlineSpaces:both",
            vec![Construct::MarkerStart, lit("-"), Construct::MarkerEnd],
            "Dash.",
            vec![SugPart::Text("\u{2013}".to_owned())],
        );
        let matcher = IrMatcher::new(&[rule]);
        let text = "one - two";
        let found = weekday_hits(&matcher, text);
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(&text[found[0].span.start..found[0].span.end], " - ");
        // No space beside it, nothing to take in.
        let text = "one-two";
        let found = weekday_hits(&matcher, text);
        assert_eq!(&text[found[0].span.start..found[0].span.end], "-");
    }

    #[test]
    fn date_check_filter_without_a_date_to_read_does_not_run() {
        let matcher = IrMatcher::new(&[weekday_rule()]).without_clock();
        assert_eq!(weekday_hits(&matcher, "Termin: Sonntag, 23.08.2014"), []);
    }

    #[test]
    fn regex_anti_pattern_filter_drops_matches_touching_an_antipattern() {
        // en CURRENCY: "5-10$" is a range, not a price written wrong.
        let rule = Rule {
            id: "CURRENCY".to_owned(),
            pattern: vec![
                Construct::Regexp {
                    pattern: r"([0-9]+)\$".to_owned(),
                    mark: None,
                    case_sensitive: true,
                },
                Construct::Opaque {
                    class: "org.languagetool.rules.patterns.RegexAntiPatternFilter".to_owned(),
                    args: r"antipatterns:[0-9][-–][0-9]{1,10}\$|zzz".to_owned(),
                },
            ],
            antipatterns: vec![],
            message: String::new(),
            suggestions: vec![IrSuggestion {
                parts: vec![SugPart::Text("x".to_owned())],
            }],
            priority: 0,
        };
        let matcher = IrMatcher::new(&[rule]);
        assert_eq!(hits(&matcher, "I have 5$ for you"), 1);
        assert_eq!(hits(&matcher, "I have 5-10$ for you"), 0);
    }

    #[test]
    fn tag_match_parser_and_leading_byte_guards() {
        let nn = parse_simple_tag_match("NN.*").expect("NN.*");
        assert!(matches!(nn, TagMatch::Prefix(_)));
        assert!(nn.matches("NN") && nn.matches("NNS") && !nn.matches("N"));

        let vb_ne = parse_simple_tag_match("VB.+").expect("VB.+");
        assert!(matches!(vb_ne, TagMatch::PrefixNonEmpty(_)));
        assert!(vb_ne.matches("VBZ") && !vb_ne.matches("VB"));

        let plu = parse_simple_tag_match(".*:PLU:.*").expect(".*:PLU:.*");
        assert!(matches!(plu, TagMatch::Contains(_)));
        assert!(plu.matches("SUB:NOM:PLU:FEM") && !plu.matches("SUB:NOM:SIN"));

        let vbp = parse_simple_tag_match("VBP?").expect("VBP?");
        assert!(vbp.matches("VB") && vbp.matches("VBP") && !vbp.matches("VBZ"));

        let dt_prp = parse_simple_tag_match(r"DT|PRP\$").expect("DT|PRP$");
        assert!(dt_prp.matches("DT") && dt_prp.matches("PRP$") && !dt_prp.matches("PRP"));

        let nnps = parse_simple_tag_match("NNP?S").expect("NNP?S");
        assert!(nnps.matches("NNS") && nnps.matches("NNPS") && !nnps.matches("NN"));

        let pref_alt = parse_simple_tag_match("NN.*|VB.*").expect("NN.*|VB.*");
        assert!(pref_alt.matches("NNP") && pref_alt.matches("VBZ") && !pref_alt.matches("JJ"));

        let grp_pref = parse_simple_tag_match("(?:NN|JJ).*").expect("(?:NN|JJ).*");
        assert!(grp_pref.matches("NNS") && grp_pref.matches("JJR") && !grp_pref.matches("VB"));

        let nn_vb_pref = parse_simple_tag_match("NN|VB.*").expect("NN|VB.*");
        assert!(matches!(nn_vb_pref, TagMatch::Mixed { .. }));
        assert!(
            nn_vb_pref.matches("NN")
                && nn_vb_pref.matches("VBZ")
                && !nn_vb_pref.matches("NNS")
                && !nn_vb_pref.matches("JJ")
        );
        assert!(parse_simple_tag_match("(NN|VB.*)|JJ.*").is_none());
        assert_eq!(infer_leading_ascii_byte("A?B"), None);
        assert_eq!(infer_leading_ascii_byte("A*B"), None);
        assert_eq!(infer_leading_ascii_byte("A{0,1}B"), None);
        assert_eq!(infer_leading_ascii_byte("A|B"), None);
        assert_eq!(infer_leading_ascii_byte("(a|b)|(c|d)"), None);
        assert_eq!(infer_leading_ascii_byte("^SUB:[A-Z]+$"), Some(b'S'));
        assert_eq!(infer_leading_ascii_byte("(?:VER:[0-9]+)"), Some(b'V'));
    }

    #[test]
    fn tag_match_mixed_and_expanded_word_sets_and_preds() {
        let mixed = parse_simple_tag_match("CC|DT|W.*").expect("mixed");
        assert!(matches!(mixed, TagMatch::Mixed { .. }));
        assert!(mixed.matches("CC") && mixed.matches("WRB") && !mixed.matches("NN"));

        let paren_mixed = parse_simple_tag_match("(JJ|NNS?|NN:.*)").expect("paren mixed");
        assert!(matches!(paren_mixed, TagMatch::Mixed { .. }));
        assert!(
            paren_mixed.matches("JJ")
                && paren_mixed.matches("NN")
                && paren_mixed.matches("NNS")
                && paren_mixed.matches("NN:UN")
                && !paren_mixed.matches("VB")
        );

        let check_ws = |raw: &str, cs: bool, yes: &[&str], no: &[&str]| {
            let tm = parse_simple_word_set(raw, cs).expect(raw);
            assert!(matches!(tm, TextMatch::WordSet { .. }), "{raw}");
            for &s in yes {
                assert!(tm.matches_subject(s), "{raw} should match {s}");
            }
            for &s in no {
                assert!(!tm.matches_subject(s), "{raw} should not match {s}");
            }
        };
        check_ws("[iI]n", false, &["in", "IN", "In"], &["on"]);
        check_ws("[aA]uf", true, &["auf", "Auf"], &["AUF"]);
        check_ws("an?", false, &["a", "an"], &["and"]);
        check_ws("s?he|it", false, &["he", "she", "it", "SHE"], &["her"]);
        check_ws(
            "the|an?|my|y?our",
            false,
            &["the", "a", "an", "my", "our", "your"],
            &["his"],
        );
        check_ws(r"und|\/|&", false, &["und", "/", "&"], &["oder"]);

        assert_eq!(
            parse_simple_text_pred(r"\d+", false),
            Some(TextPred::AllAsciiDigits)
        );
        assert!(matches_pred(TextPred::AllAsciiDigits, "123"));
        assert!(!matches_pred(TextPred::AllAsciiDigits, "12a"));
        assert_eq!(
            parse_simple_text_pred("[A-Z].+", true),
            Some(TextPred::StartsWithAsciiUpper { min_chars: 2 })
        );
        assert!(matches_pred(
            TextPred::StartsWithAsciiUpper { min_chars: 2 },
            "Ab"
        ));
        assert!(!matches_pred(
            TextPred::StartsWithAsciiUpper { min_chars: 2 },
            "A"
        ));
        assert_eq!(parse_simple_text_pred("[A-Z].+", false), None);

        let de_up = parse_simple_text_pred("[A-ZÄÖÜ].+", true).expect("de_up");
        assert!(matches_pred(de_up, "Über") && !matches_pred(de_up, "Ü"));
        let de_lo = parse_simple_text_pred("[a-zäöü].*", true).expect("de_lo");
        assert!(matches_pred(de_lo, "über") && !matches_pred(de_lo, "Über"));
        let title = parse_simple_text_pred("[A-Z][a-z]+", true).expect("title");
        assert!(
            matches_pred(title, "Word")
                && !matches_pred(title, "W")
                && !matches_pred(title, "WORD")
        );
    }

    #[test]
    fn word_set_matching_equivalence() {
        let ascii = compile_constraint(Some("cat|dog"), None, true, false, false)
            .expect("compiles")
            .0
            .expect("text");
        assert!(ascii.matches_subject("Cat") && ascii.matches_subject("dog"));
        assert!(!ascii.matches_subject("dogs"));

        let accented = compile_constraint(Some("(?:über|für)"), None, true, false, false)
            .expect("compiles")
            .0
            .expect("text");
        assert!(accented.matches_subject("Über") && accented.matches_subject("FÜR"));
        assert!(!accented.matches_subject("fuer"));

        let long_s_pair = compile_constraint(Some("see|so"), None, true, false, false)
            .expect("compiles")
            .0
            .expect("text");
        assert!(long_s_pair.matches_subject("ſee") && long_s_pair.matches_subject("SEE"));
        let long_s_one = compile_constraint(Some("see"), None, true, false, false)
            .expect("compiles")
            .0
            .expect("text");
        assert!(matches!(long_s_one, TextMatch::WordSet { .. }));
        assert!(long_s_one.matches_subject("ſee"));

        let cased = compile_constraint(Some("Foo|bar"), None, true, false, true)
            .expect("compiles")
            .0
            .expect("text");
        assert!(cased.matches_subject("Foo") && cased.matches_subject("bar"));
        assert!(!cased.matches_subject("foo") && !cased.matches_subject("Bar"));

        let big_list: Vec<String> = (1..=20).map(|i| format!("w{i:02}")).collect();
        let big_pat = big_list.join("|");
        let hashed = compile_constraint(Some(&big_pat), None, true, false, false)
            .expect("compiles")
            .0
            .expect("text");
        assert!(matches!(hashed, TextMatch::WordSet { set: Some(_), .. }));
        assert!(hashed.matches_subject("W01") && hashed.matches_subject("w20"));
        assert!(!hashed.matches_subject("w21"));

        let hashed_cs = compile_constraint(Some(&big_pat), None, true, false, true)
            .expect("compiles")
            .0
            .expect("text");
        assert!(hashed_cs.matches_subject("w01") && !hashed_cs.matches_subject("W01"));
    }

    #[test]
    fn strip_lookarounds_soundness_and_backref_bailout() {
        let stripped = strip_lookarounds(r"(?i)(?<!\d)\b(?:eur|usd)\s*\d+(?!\w)")
            .expect("lookaround strips cleanly");
        let re = Regex::new(&stripped).expect("compiles as linear regex");
        assert!(re.is_match("USD 50"));

        let in_class = strip_lookarounds(r"[(]\s*(?=foo)bar[)]").expect("class parens ignored");
        assert!(Regex::new(&in_class).expect("linear").is_match("(bar)"));

        assert_eq!(strip_lookarounds(r"(?i)(\w+)\s+\1"), None);
        assert_eq!(strip_lookarounds(r"(?=foo)?bar"), None);

        let r_look = Rule {
            id: "LOOK_RE".to_owned(),
            pattern: vec![Construct::Regexp {
                pattern: r"(?<!foo )\b(\d+)\s*°(?!C)".to_owned(),
                mark: None,
                case_sensitive: false,
            }],
            antipatterns: vec![],
            message: "space".to_owned(),
            suggestions: vec![IrSuggestion {
                parts: vec![SugPart::Text("$1 °".to_owned())],
            }],
            priority: 0,
        };
        let matcher = IrMatcher::new(&[r_look]);
        assert!(matcher.regexp_set.is_some());
        assert_eq!(matcher.regexp_fallback_indices, [] as [usize; 0]);
        assert_eq!(matcher.grammar_diagnostics("20°", &plain("20°")).len(), 1);
        assert_eq!(
            matcher.grammar_diagnostics("foo 20°", &plain("foo 20°")),
            [] as [Diagnostic; 0]
        );
    }

    #[test]
    fn multi_bucket_indexing() {
        let mk = |id: &str,
                  text: Option<&str>,
                  postag: Option<&str>,
                  regexp: bool,
                  inflected: bool,
                  tag1: &str| {
            let mut r = rule_of(
                id,
                vec![
                    Construct::Token(TokenPat {
                        text: text.map(str::to_owned),
                        postag: postag.map(str::to_owned),
                        postag_regexp: regexp,
                        inflected,
                        ..Default::default()
                    }),
                    Construct::Token(TokenPat {
                        postag: Some(tag1.to_owned()),
                        ..Default::default()
                    }),
                ],
            );
            r.suggestions = vec![IrSuggestion {
                parts: vec![SugPart::Text("fix".to_owned())],
            }];
            r
        };
        let matcher = IrMatcher::new(&[
            mk("W_BKT", Some("go"), Some("VB"), false, false, "RB"),
            mk("L_BKT", Some("be"), None, false, true, "RB"),
            mk("T_BKT", None, Some("VBP?"), true, false, "RB:SOON"),
            mk(
                "TB_BKT",
                None,
                Some("ADV:.*|ADJ:.*"),
                true,
                false,
                "RB:VERY",
            ),
        ]);
        assert!(
            matcher
                .by_word_at_offset
                .get("go")
                .is_some_and(|v| v.contains(&(0, 0)))
        );
        assert!(
            matcher
                .by_lemma_at_offset
                .get("be")
                .is_some_and(|v| v.contains(&(1, 0)))
        );
        assert!(
            matcher.by_first_tag.contains_key("VB") && matcher.by_first_tag.contains_key("VBP")
        );
        assert_ne!(
            matcher.by_first_tag_byte[usize::from(b'A')],
            [] as [usize; 0]
        );

        let text = "go now be here are here run soon fast very";
        let analysis = analyze(
            text,
            &[
                ("go", &["VB"], &["go"]),
                ("now", &["RB"], &["now"]),
                ("be", &["VB"], &[]),
                ("here", &["RB"], &["here"]),
                ("are", &["VBP"], &["be"]),
                ("here", &["RB"], &["here"]),
                ("run", &["VBP"], &["run"]),
                ("soon", &["RB:SOON"], &["soon"]),
                ("fast", &["ADV:TMP"], &["fast"]),
                ("very", &["RB:VERY"], &["very"]),
            ],
        );
        let codes: Vec<_> = matcher
            .grammar_diagnostics(text, &analysis)
            .into_iter()
            .map(|d| d.code)
            .collect();
        assert_eq!(codes, ["W_BKT", "L_BKT", "L_BKT", "T_BKT", "TB_BKT"]);
    }

    #[test]
    fn chunk_bucket_fallback_and_regexp_set() {
        use rlt_ir::ChunkPat;
        let mut r_chunk = rule_of(
            "C_BKT",
            vec![
                Construct::Token(TokenPat {
                    chunk: Some(Box::new(ChunkPat {
                        tag: "B-NP".to_owned(),
                        regexp: false,
                    })),
                    ..Default::default()
                }),
                Construct::Token(TokenPat {
                    postag: Some("NN".to_owned()),
                    ..Default::default()
                }),
            ],
        );
        r_chunk.suggestions = vec![IrSuggestion {
            parts: vec![SugPart::Text("fix".to_owned())],
        }];
        let r_re = Rule {
            id: "RE_RULE".to_owned(),
            pattern: vec![
                Construct::Regexp {
                    pattern: r"\bbad word\b".to_owned(),
                    mark: None,
                    case_sensitive: false,
                },
                Construct::Opaque {
                    class: "org.languagetool.rules.patterns.RegexAntiPatternFilter".to_owned(),
                    args: "antipatterns:foo bad".to_owned(),
                },
            ],
            antipatterns: vec![],
            message: "re".to_owned(),
            suggestions: vec![IrSuggestion {
                parts: vec![SugPart::Text("good word".to_owned())],
            }],
            priority: 0,
        };
        let matcher = IrMatcher::new(&[r_chunk, r_re]);
        assert!(
            matcher.by_first_chunk.contains_key("B-NP") && matcher.by_first_chunk_all.contains(&0)
        );
        assert!(matcher.regexp_set.is_some());

        let mut chunked = analyze(
            "the box bad word",
            &[
                ("the", &["DT"], &["the"]),
                ("box", &["NN"], &["box"]),
                ("bad", &["JJ"], &["bad"]),
                ("word", &["NN"], &["word"]),
            ],
        );
        for tok in &mut chunked.tokens {
            tok.chunks = Some(Vec::new());
        }
        chunked.tokens[0].chunks = Some(vec!["B-NP".to_owned()]);
        let codes: Vec<_> = matcher
            .grammar_diagnostics("the box bad word", &chunked)
            .into_iter()
            .map(|d| d.code)
            .collect();
        assert_eq!(codes, ["C_BKT", "RE_RULE"]);
        let unchunked = matcher.grammar_diagnostics(
            "x box",
            &analyze(
                "x box",
                &[("x", &["DT"], &["x"]), ("box", &["NN"], &["box"])],
            ),
        );
        assert!(unchunked.iter().any(|d| d.code == "C_BKT"));
    }

    #[test]
    fn offset_anchoring_and_order_tie_break() {
        let off1 = rule_of("OFF1", vec![lit("the"), lit("irregardless")]);
        let tie_a = Rule {
            id: "SAME_ID".to_owned(),
            pattern: vec![
                Construct::Token(TokenPat {
                    postag: Some("DT".into()),
                    ..Default::default()
                }),
                lit("widget"),
            ],
            antipatterns: vec![],
            message: "first msg".to_owned(),
            suggestions: vec![IrSuggestion {
                parts: vec![SugPart::Text("first".to_owned())],
            }],
            priority: 0,
        };
        let tie_b = Rule {
            id: "SAME_ID".to_owned(),
            pattern: vec![lit("the"), lit("widget")],
            antipatterns: vec![],
            message: "second msg".to_owned(),
            suggestions: vec![IrSuggestion {
                parts: vec![SugPart::Text("second".to_owned())],
            }],
            priority: 0,
        };
        let matcher = IrMatcher::new(&[off1, tie_a, tie_b]);
        assert!(
            matcher
                .by_word_at_offset
                .get("irregardless")
                .is_some_and(|v| v.contains(&(0, 1)))
        );
        let tied: Vec<_> = matcher
            .grammar_diagnostics(
                "the widget",
                &analyze(
                    "the widget",
                    &[("the", &["DT"], &["the"]), ("widget", &["NN"], &["widget"])],
                ),
            )
            .into_iter()
            .filter(|d| d.code == "SAME_ID")
            .collect();
        assert_eq!(tied.len(), 1);
        assert_eq!(tied[0].message, "first msg");
    }

    #[test]
    fn disambiguator_first_text_regex_caching() {
        let mk_num = |id: &str, unit: &str, add_tag: &str| DisambigRule {
            id: id.to_owned(),
            pattern: vec![
                Construct::Token(TokenPat {
                    text: Some(r"\d+-[a-z]+".to_owned()),
                    regexp: true,
                    ..Default::default()
                }),
                lit(unit),
            ],
            antipatterns: vec![],
            action: TagAction::Add {
                postags: vec![add_tag.to_owned()],
                lemmas: vec![],
            },
        };
        let dis = Disambiguator::new(&[
            mk_num("R_NUM_A", "meter", "TAG_A"),
            mk_num("R_NUM_B", "liter", "TAG_B"),
        ]);
        assert_eq!(dis.first_text_regexes.len(), 1);
        assert_eq!(dis.rules[0].first_text_re, Some((0, false, true)));
        assert_eq!(dis.rules[1].first_text_re, Some((0, false, true)));
        let mut tokens = analyze(
            "5-x meter 5-x liter",
            &[
                ("5-x", &[], &[]),
                ("meter", &["NN"], &["meter"]),
                ("5-x", &[], &[]),
                ("liter", &["NN"], &["liter"]),
            ],
        )
        .tokens;
        dis.disambiguate(&mut tokens);
        assert!(tokens[0].tags.contains(&"TAG_A".to_owned()));
        assert!(tokens[1].tags.contains(&"TAG_A".to_owned()));
        assert!(tokens[2].tags.contains(&"TAG_B".to_owned()));
        assert!(tokens[3].tags.contains(&"TAG_B".to_owned()));
    }

    #[test]
    fn optional_first_literal_token_still_matches_when_absent() {
        let opt_q = Construct::Token(TokenPat {
            text: Some("¿".to_owned()),
            min: Some(0),
            ..Default::default()
        });
        let matcher = IrMatcher::new(&[rule_of(
            "OPT_FIRST_LIT",
            vec![
                opt_q,
                Construct::MarkerStart,
                lit("como"),
                lit("estais"),
                Construct::MarkerEnd,
            ],
        )]);
        let with_q = matcher.grammar_diagnostics(
            "¿ Como estais",
            &analyze(
                "¿ Como estais",
                &[("¿", &[], &[]), ("Como", &[], &[]), ("estais", &[], &[])],
            ),
        );
        let without_q = matcher.grammar_diagnostics("Como estais", &plain("Como estais"));
        assert_eq!(with_q.len(), 1);
        assert_eq!(without_q.len(), 1);
    }

    #[test]
    fn nested_anchors_and_prefix_anchors_fall_back_to_regex() {
        assert!(parse_simple_word_set("a(^b)", false).is_none());
        assert!(parse_simple_word_set("(a$)b", false).is_none());
        assert!(parse_simple_tag_match("foo$.*").is_none());
        assert!(parse_simple_tag_match("a(^b)").is_none());
        assert!(matches!(
            parse_simple_word_set("^(?:foo|bar)$", false),
            Some(TextMatch::WordSet { .. })
        ));
        assert!(matches!(
            parse_simple_tag_match("^V.*$"),
            Some(TagMatch::Prefix(ref p)) if &**p == "V"
        ));
    }

    #[test]
    fn regexp_rule_capitalizes_suggestion_at_sentence_start() {
        let rule = Rule {
            id: "IN_PUNCTO".to_owned(),
            pattern: vec![Construct::Regexp {
                pattern: r"\bin puncto\b".to_owned(),
                mark: None,
                case_sensitive: false,
            }],
            antipatterns: vec![],
            message: String::new(),
            suggestions: vec![IrSuggestion {
                parts: vec![SugPart::Text("in puncto".to_owned())],
            }],
            priority: 0,
        };
        let matcher = IrMatcher::new(&[rule]);
        let tok = |text: &str, start: usize, end: usize| Token {
            text: text.to_owned(),
            span: Span { start, end },
            tags: Vec::new(),
            lemmas: Vec::new(),
            chunks: None,
            immunized: false,
            ignore_spelling: false,
        };
        // Sentence 1: match at start, uppercase ("In puncto") -> "In puncto".
        // Sentence 2: mid-sentence ("und in puncto") -> "in puncto".
        // Sentence 3: match at start, uppercase ("In puncto") -> "In puncto".
        let text = "In puncto hier. Und in puncto dort. In puncto ende.";
        let sent2_start = "In puncto hier. ".len();
        let sent3_start = "In puncto hier. Und in puncto dort. ".len();
        let analysis = Analysis {
            tokens: vec![
                tok("", 0, 0),
                tok("In", 0, 2),
                tok("", sent2_start, sent2_start),
                tok("Und", sent2_start, sent2_start + 3),
                tok("", sent3_start, sent3_start),
                tok("In", sent3_start, sent3_start + 2),
            ],
        };
        let reps: Vec<String> = matcher
            .grammar_diagnostics(text, &analysis)
            .into_iter()
            .flat_map(|d| d.suggestions)
            .map(|s| s.replacement)
            .collect();
        assert_eq!(reps, ["In puncto", "in puncto", "In puncto"]);
    }

    #[test]
    fn match_with_fixed_text_replaces_surface_and_preserves_case() {
        let koffer = Rule {
            id: "KOFFER".to_owned(),
            pattern: vec![
                Construct::MarkerStart,
                lit("zumindestens"),
                Construct::MarkerEnd,
            ],
            antipatterns: vec![],
            message: String::new(),
            suggestions: vec![IrSuggestion {
                parts: vec![SugPart::Token {
                    no: 1,
                    case: Case::Keep,
                    transform: None,
                    text: Some("zumindest".to_owned()),
                    suppress_misspelled: false,
                }],
            }],
            priority: 0,
        };
        let preserve = Rule {
            id: "PRESERVE".to_owned(),
            pattern: vec![
                Construct::MarkerStart,
                lit("heutzutage"),
                Construct::MarkerEnd,
            ],
            antipatterns: vec![],
            message: String::new(),
            suggestions: vec![IrSuggestion {
                parts: vec![SugPart::Token {
                    no: 1,
                    case: Case::Preserve,
                    transform: None,
                    text: Some("hierzulande".to_owned()),
                    suppress_misspelled: false,
                }],
            }],
            priority: 0,
        };
        let matcher = IrMatcher::new(&[koffer, preserve]);
        assert_eq!(
            replacements(&matcher, "zumindestens", &plain("zumindestens")),
            ["zumindest"]
        );
        assert_eq!(
            replacements(&matcher, "Heutzutage", &plain("Heutzutage")),
            ["Hierzulande"]
        );
    }

    #[test]
    fn or_checks_chunk_per_branch_and_first_exact_chunks_unions_all_branches() {
        let chunk = |tag: &str| {
            Some(Box::new(rlt_ir::ChunkPat {
                tag: tag.to_owned(),
                regexp: false,
            }))
        };
        let tok_chunk = |word: &str, c| TokenPat {
            text: Some(word.to_owned()),
            chunk: c,
            ..Default::default()
        };
        let partial_or = Elem {
            matcher: Matcher::Or(vec![
                compile_token(&tok_chunk("a", chunk("B-NP"))).expect("tok"),
                compile_token(&tok_chunk("b", None)).expect("tok"),
            ]),
            min: 1,
            max: 1,
            skip: 0,
            has_ref: false,
            has_next_exc: false,
        };
        assert_eq!(first_exact_chunks(&partial_or), None);

        let full_or = Elem {
            matcher: Matcher::Or(vec![
                compile_token(&tok_chunk("a", chunk("B-NP"))).expect("tok"),
                compile_token(&tok_chunk("b", chunk("I-NP"))).expect("tok"),
                compile_token(&tok_chunk("c", chunk("B-NP"))).expect("tok"),
            ]),
            min: 1,
            max: 1,
            skip: 0,
            has_ref: false,
            has_next_exc: false,
        };
        assert_eq!(
            first_exact_chunks(&full_or),
            Some(vec!["B-NP".into(), "I-NP".into()])
        );
    }

    #[test]
    fn antipattern_honors_marker_and_ignores_skipped_rule_tokens() {
        let antipattern = vec![
            lit("the"),
            Construct::MarkerStart,
            lit("dog"),
            Construct::MarkerEnd,
        ];
        // Antipattern `<marker>` determines overlap, not unmarked surrounding tokens.
        let on_unmarked = ref_rule(vec![lit("the")], vec![antipattern.clone()]);
        assert_eq!(hits(&IrMatcher::new(&[on_unmarked]), "the dog"), 1);

        let on_marked = ref_rule(vec![lit("dog")], vec![antipattern]);
        assert_eq!(hits(&IrMatcher::new(&[on_marked]), "the dog"), 0);

        // Rule skips middle token ("foo"); antipattern matches only "foo", so rule still fires.
        let skip_rule = Rule {
            id: "AP_SKIP".to_owned(),
            pattern: vec![
                Construct::Token(TokenPat {
                    text: Some("start".to_owned()),
                    skip: Some(-1),
                    ..Default::default()
                }),
                lit("end"),
            ],
            antipatterns: vec![vec![lit("foo")]],
            message: String::new(),
            suggestions: vec![IrSuggestion {
                parts: vec![SugPart::Text("fixed".to_owned())],
            }],
            priority: 0,
        };
        let m2 = IrMatcher::new(&[skip_rule]);
        assert_eq!(hits(&m2, "start foo end"), 1);
        assert_eq!(hits(&m2, "start end"), 1);
    }

    #[test]
    fn match_from_is_non_backtracking_and_blocks_min_zero_skip_with_next_exception() {
        // Non-backtracking skip: `a(skip=-1) b c` on `a b x a b c`: LT commits `b` at pos 1 and fails
        // on `x != c` without backtracking `skip`.
        let skip_a = Construct::Token(TokenPat {
            text: Some("a".to_owned()),
            skip: Some(-1),
            ..Default::default()
        });
        let matcher = IrMatcher::new(&[ref_rule(vec![skip_a, lit("b"), lit("c")], vec![])]);
        assert_eq!(hits(&matcher, "a b x b c"), 0);
        assert_eq!(hits(&matcher, "a x b c"), 1);

        // BE_PART_AGREEMENT_2 shape: `[adv (min=0, scope="next" exc="good")] + [participle]`.
        // On "is so good", `adv` matches "so" and has `scope="next"` triggered by "good" (`pos+1`),
        // which sets `prev_matched` even before/alongside lookahead so skipping `adv` is blocked too.
        let opt_adv = Construct::Token(TokenPat {
            text: Some("so".to_owned()),
            min: Some(0),
            exceptions: vec![ExceptionPat {
                text: Some("good".to_owned()),
                scope: ExceptionScope::Next,
                ..Default::default()
            }],
            ..Default::default()
        });
        let rule = ref_rule(vec![lit("is"), opt_adv, lit("good")], vec![]);
        let be_matcher = IrMatcher::new(&[rule]);
        assert_eq!(hits(&be_matcher, "is so good"), 0);
        assert_eq!(hits(&be_matcher, "is good"), 1);
    }

    #[test]
    fn suppress_misspelled_drops_unknown_non_synth_token_candidates() {
        struct KnownOnly(&'static [&'static str]);
        impl crate::Lexicon for KnownOnly {
            fn word_tags(&self, word: &str) -> Vec<String> {
                if self.0.contains(&word) {
                    vec!["NN".to_owned()]
                } else {
                    Vec::new()
                }
            }
            fn similar_words(&self, _word: &str) -> Option<Vec<String>> {
                None
            }
        }

        let rule = |suppress: bool| Rule {
            id: "SUPP_TOK".to_owned(),
            pattern: vec![
                Construct::MarkerStart,
                Construct::Token(TokenPat {
                    regexp: true,
                    text: Some("cats|blorps".to_owned()),
                    ..Default::default()
                }),
                Construct::MarkerEnd,
            ],
            antipatterns: vec![],
            message: String::new(),
            suggestions: vec![IrSuggestion {
                parts: vec![SugPart::Token {
                    no: 1,
                    case: Case::Keep,
                    transform: Some(("s$".to_owned(), String::new())),
                    text: None,
                    suppress_misspelled: suppress,
                }],
            }],
            priority: 0,
        };
        let lex: Arc<dyn crate::Lexicon> = Arc::new(KnownOnly(&["cat"]));
        let dropped = IrMatcher::new(&[rule(true)]).with_lexicon(Arc::clone(&lex));
        assert_eq!(replacements(&dropped, "cats", &plain("cats")), ["cat"]);
        assert_eq!(
            replacements(&dropped, "blorps", &plain("blorps")),
            [] as [String; 0]
        );

        let kept = IrMatcher::new(&[rule(false)]).with_lexicon(Arc::clone(&lex));
        assert_eq!(replacements(&kept, "blorps", &plain("blorps")), ["blorp"]);

        let re_rule = Rule {
            id: "SUPP_RE".to_owned(),
            pattern: vec![Construct::Regexp {
                pattern: r"\b(cats|blorps)\b".to_owned(),
                mark: None,
                case_sensitive: false,
            }],
            antipatterns: vec![],
            message: String::new(),
            suggestions: vec![IrSuggestion {
                parts: vec![SugPart::Token {
                    no: 1,
                    case: Case::Keep,
                    transform: Some(("s$".to_owned(), String::new())),
                    text: None,
                    suppress_misspelled: true,
                }],
            }],
            priority: 0,
        };
        let re_matcher = IrMatcher::new(&[re_rule]).with_lexicon(lex);
        assert_eq!(
            re_matcher.grammar_diagnostics("cats", &Analysis { tokens: vec![] })[0]
                .suggestions
                .iter()
                .map(|s| s.replacement.as_str())
                .collect::<Vec<_>>(),
            ["cat"]
        );
        assert_eq!(
            re_matcher.grammar_diagnostics("blorps", &Analysis { tokens: vec![] }),
            [] as [Diagnostic; 0]
        );
    }

    #[test]
    fn disambig_add_and_remove_maintain_unknown_tag() {
        use rlt_ir::{DisambigRule, TagAction, WdReading};

        let dis = Disambiguator::new(&[
            DisambigRule {
                id: "ADD_KNOWN".to_owned(),
                pattern: vec![lit("foo")],
                antipatterns: vec![],
                action: TagAction::Add {
                    postags: vec!["NN".to_owned()],
                    lemmas: vec!["foo".to_owned()],
                },
            },
            DisambigRule {
                id: "REM_ALL".to_owned(),
                pattern: vec![lit("bar")],
                antipatterns: vec![],
                action: TagAction::Remove {
                    postags: vec!["VB".to_owned()],
                    lemmas: vec![],
                    postag_regexp: false,
                },
            },
            DisambigRule {
                id: "ADD_PER_TOK".to_owned(),
                pattern: vec![lit("baz")],
                antipatterns: vec![],
                action: TagAction::AddPerToken {
                    readings: vec![WdReading {
                        pos: Some("JJ".to_owned()),
                        lemma: Some("baz".to_owned()),
                    }],
                },
            },
            DisambigRule {
                id: "REM_PER_TOK".to_owned(),
                pattern: vec![lit("qux")],
                antipatterns: vec![],
                action: TagAction::RemovePerToken {
                    readings: vec![WdReading {
                        pos: Some("RB".to_owned()),
                        lemma: None,
                    }],
                },
            },
        ]);

        let mut tokens = vec![
            Token {
                text: "foo".to_owned(),
                tags: vec!["UNKNOWN".to_owned(), "SENT_START".to_owned()],
                ..Default::default()
            },
            Token {
                text: "bar".to_owned(),
                tags: vec!["VB".to_owned(), "SENT_END".to_owned()],
                ..Default::default()
            },
            Token {
                text: "baz".to_owned(),
                tags: vec!["UNKNOWN".to_owned()],
                ..Default::default()
            },
            Token {
                text: "qux".to_owned(),
                tags: vec!["RB".to_owned()],
                ..Default::default()
            },
        ];
        dis.disambiguate(&mut tokens);
        assert_eq!(tokens[0].tags, ["SENT_START", "NN"]);
        assert_eq!(tokens[1].tags, ["SENT_END", "UNKNOWN"]);
        assert_eq!(tokens[2].tags, ["JJ"]);
        assert_eq!(tokens[3].tags, ["UNKNOWN"]);
    }

    #[test]
    fn antipattern_does_not_cross_sentence_boundary() {
        let mut ap_first = lit("ist");
        if let Construct::Token(ref mut tp) = ap_first {
            tp.skip = Some(5);
        }
        let ap = compile_antipattern(&[ap_first, lit("das"), lit("beste")])
            .expect("compile antipattern");
        let sent_start = |pos| Token {
            text: String::new(),
            span: Span {
                start: pos,
                end: pos,
            },
            tags: vec!["SENT_START".to_owned()],
            ..Default::default()
        };
        let w = |t: &str, s: usize| Token {
            text: t.to_owned(),
            span: Span {
                start: s,
                end: s + t.len(),
            },
            ..Default::default()
        };
        let mut scratch = MatchScratch::default();

        // Cross-sentence: "ist" is in sentence 1, "das beste" is in sentence 2 -> NOT suppressed.
        let cross = vec![
            sent_start(0),
            w("ist", 0),
            w("weg", 4),
            w(".", 7),
            sent_start(9),
            w("das", 9),
            w("beste", 13),
            w(".", 18),
        ];
        assert!(
            !antipatterns_suppress(
                std::slice::from_ref(&ap),
                &cross,
                5,
                7,
                &[Some((5, 7))],
                None,
                &mut scratch
            ),
            "antipattern must not cross SENT_START boundary"
        );

        // Same-sentence: "ist ... das beste" within sentence 1 -> suppressed.
        let same = vec![
            sent_start(0),
            w("ist", 0),
            w("doch", 4),
            w("das", 9),
            w("beste", 13),
            w(".", 18),
        ];
        assert!(
            antipatterns_suppress(
                std::slice::from_ref(&ap),
                &same,
                3,
                5,
                &[Some((3, 5))],
                None,
                &mut scratch
            ),
            "same-sentence antipattern must still suppress"
        );
    }

    #[test]
    fn leading_comma_suggestion_includes_preceding_space() {
        let rule = Rule {
            id: "COMMA_PERO".to_owned(),
            pattern: vec![lit("pero")],
            antipatterns: vec![],
            message: String::new(),
            suggestions: vec![IrSuggestion {
                parts: vec![SugPart::Text(", pero".to_owned())],
            }],
            priority: 0,
        };
        let matcher = IrMatcher::new(&[rule]);
        let w = |t: &str, s: usize| Token {
            text: t.to_owned(),
            span: Span {
                start: s,
                end: s + t.len(),
            },
            ..Default::default()
        };
        let sent_start = |pos| Token {
            text: String::new(),
            span: Span {
                start: pos,
                end: pos,
            },
            tags: vec!["SENT_START".to_owned()],
            ..Default::default()
        };
        let text = "algo pero no";
        let analysis = Analysis {
            tokens: vec![sent_start(0), w("algo", 0), w("pero", 5), w("no", 10)],
        };
        let diags = matcher.grammar_diagnostics(text, &analysis);
        assert_eq!(diags.len(), 1);
        assert_eq!(&text[diags[0].span.start..diags[0].span.end], " pero");
        assert_eq!(diags[0].suggestions[0].replacement, ", pero");

        // No whitespace before token (`(pero`) -> keep original span untouched.
        let tight_text = "(pero no";
        let tight = Analysis {
            tokens: vec![sent_start(0), w("(", 0), w("pero", 1), w("no", 6)],
        };
        let tight_diags = matcher.grammar_diagnostics(tight_text, &tight);
        assert_eq!(tight_diags.len(), 1);
        assert_eq!(
            &tight_text[tight_diags[0].span.start..tight_diags[0].span.end],
            "pero"
        );

        // Mixed `[", pero", " sino"]` (as in ES `YA_QUE`) -> shifts over space.
        let mixed_spaced = IrMatcher::new(&[Rule {
            id: "YA_QUE".to_owned(),
            pattern: vec![lit("pero")],
            antipatterns: vec![],
            message: String::new(),
            suggestions: vec![
                IrSuggestion {
                    parts: vec![SugPart::Text(", pero".to_owned())],
                },
                IrSuggestion {
                    parts: vec![SugPart::Text(" sino".to_owned())],
                },
            ],
            priority: 0,
        }]);
        let ms_diags = mixed_spaced.grammar_diagnostics(text, &analysis);
        assert_eq!(&text[ms_diags[0].span.start..ms_diags[0].span.end], " pero");

        // Mixed `[", pero", "sino"]` (bare word without space) -> keeps span untouched.
        let mixed_bare = IrMatcher::new(&[Rule {
            id: "MIXED_BARE".to_owned(),
            pattern: vec![lit("pero")],
            antipatterns: vec![],
            message: String::new(),
            suggestions: vec![
                IrSuggestion {
                    parts: vec![SugPart::Text(", pero".to_owned())],
                },
                IrSuggestion {
                    parts: vec![SugPart::Text("sino".to_owned())],
                },
            ],
            priority: 0,
        }]);
        let bare_diags = mixed_bare.grammar_diagnostics(text, &analysis);
        assert_eq!(
            &text[bare_diags[0].span.start..bare_diags[0].span.end],
            "pero"
        );
    }
}
