//! L4 — neural edit-tagger (GECToR-style), the last cascade stage.
//!
//! A GECToR tagger predicts, per input word, an **edit tag** (`$KEEP` / `$DELETE` / `$APPEND_x` /
//! `$REPLACE_x` / `$TRANSFORM_*`) plus a binary *detect* signal (is this token erroneous?). This
//! crate owns the **decoding** half — turning those per-word predictions into [`Diagnostic`]s with
//! byte spans and replacements — behind a backend-agnostic [`TagSource`] seam. The neural model that
//! actually produces the predictions (an `rten` int8 ONNX graph + a RoBERTa tokenizer) is a separate
//! [`TagSource`] implementation, kept out of the decoder so the edit logic is unit-testable without a
//! model and so the same decoder serves native and wasm.
//!
//! Decoding mirrors GECToR inference: a sentence-level *error gate* (skip everything unless some
//! token's error probability clears [`TaggerConfig::min_error_probability`]) and a per-word *keep
//! bias* ([`TaggerConfig::keep_confidence`] added to `$KEEP` before the edit wins) — the two knobs
//! that trade recall for the precision a writer-facing tool needs. As in GECToR, edits are applied
//! and the result tagged again, up to [`TaggerConfig::max_iterations`] passes or until nothing changes.

#![forbid(unsafe_code)]

mod infer;

pub use infer::{EnsembleTagSource, Meta, RtenTagSource, TaggerError};

use std::collections::HashMap;

use rlt_core::{Analysis, Diagnostic, GrammarChecker, Source, Span, Suggestion};

/// Grammarly's verb-form transform dictionary, keyed `"{word}_{from_tag}_{to_tag}"` → target form
/// (e.g. `"go_VB_VBZ"` → `"goes"`), used to apply `$TRANSFORM_VERB_*` tags.
#[derive(Debug, Clone, Default)]
pub struct VerbDict(HashMap<String, String>);

impl VerbDict {
    /// Parse `verb-form-vocab.txt` (`word1_word2:TAG1_TAG2` lines) into the decode map. First
    /// mapping for a key wins (matching gector's loader).
    #[must_use]
    pub fn parse(text: &str) -> Self {
        let mut map: HashMap<String, String> = HashMap::new();
        for line in text.lines() {
            let Some((words, tags)) = line.split_once(':') else {
                continue;
            };
            let Some((from_word, to_word)) = words.split_once('_') else {
                continue;
            };
            // decode key = "{word1}_{TAG1}_{TAG2}" = "{from_word}_{tags}".
            map.entry(format!("{from_word}_{}", tags.trim()))
                .or_insert_with(|| to_word.to_owned());
        }
        Self(map)
    }

    /// Resolve a `$TRANSFORM_VERB_{tags}` for `surface` (`tags` like `"VB_VBZ"`).
    fn apply(&self, surface: &str, tags: &str) -> Option<&str> {
        self.0.get(&format!("{surface}_{tags}")).map(String::as_str)
    }
}

/// A whitespace-delimited input word, as a byte range into the source text (GECToR operates on
/// space-tokenized words, not the engine's linguistic tokens).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WordSpan {
    /// Byte offset of the word's first byte.
    pub start: usize,
    /// Byte offset one past the word's last byte.
    pub end: usize,
}

/// The per-word prediction a [`TagSource`] yields, reduced to what decoding needs: the winning
/// non-keep edit (label index + its probability), the `$KEEP` probability, and the detect head's
/// error probability. Keeping this small (rather than a full ~5k-way distribution) lets the decoder
/// be tested with hand-written predictions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WordPred {
    /// Label index of the most probable **non-`$KEEP`** edit for this word.
    pub edit_label: usize,
    /// Probability mass on that edit.
    pub edit_prob: f32,
    /// Probability mass on `$KEEP` (no change).
    pub keep_prob: f32,
    /// Detect-head probability that this word is erroneous.
    pub error_prob: f32,
}

/// Produces a [`WordPred`] for each input word. The neural `rten` backend is one implementor; tests
/// use a scripted mock. `predict` must return one entry per word in `words` (order-aligned).
pub trait TagSource {
    /// Predict an edit/keep/error signal for every word in `words` (drawn from `text`).
    fn predict(&self, words: &[WordSpan], text: &str) -> Vec<WordPred>;

    /// Predict optional virtual start-token (`[CLS]`) prediction alongside per-word predictions
    /// in a single forward pass.
    fn predict_with_start(
        &self,
        words: &[WordSpan],
        text: &str,
    ) -> (Option<WordPred>, Vec<WordPred>) {
        (None, self.predict(words, text))
    }

    /// Optional `(total_passes, escalated_passes)` counter for cascading ensembles.
    fn cascade_stats(&self) -> Option<(u64, u64)> {
        None
    }
}

/// The edit-tag vocabulary (index → tag string), e.g. loaded from the artifact's `labels.json`.
#[derive(Debug, Clone)]
pub struct Labels {
    tags: Vec<String>,
}

impl Labels {
    /// Build from the ordered tag vocabulary (index = label id).
    #[must_use]
    pub fn new(tags: Vec<String>) -> Self {
        Self { tags }
    }

    /// The tag string for a label index, if in range.
    #[must_use]
    pub fn tag(&self, index: usize) -> Option<&str> {
        self.tags.get(index).map(String::as_str)
    }

    /// Parse the label at `index` into an [`Edit`]; unknown/unsupported tags decode to
    /// [`Edit::Unsupported`] so they are simply skipped rather than misapplied.
    #[must_use]
    pub fn edit(&self, index: usize) -> Edit {
        self.tag(index).map_or(Edit::Unsupported, parse_tag)
    }
}

/// A decoded GECToR edit. `$MERGE_*` (needs the following word) and padding/OOV tags decode to
/// [`Edit::Unsupported`] and are skipped; everything else is applied directly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Edit {
    /// `$KEEP` — leave the word unchanged.
    Keep,
    /// `$DELETE` — remove the word.
    Delete,
    /// `$APPEND_x` — insert token `x` after the word.
    Append(String),
    /// `$REPLACE_x` — replace the word with token `x`.
    Replace(String),
    /// `$TRANSFORM_CASE_*` — recase the word.
    Case(CaseOp),
    /// `$TRANSFORM_AGREEMENT_PLURAL` — append `s`.
    Pluralize,
    /// `$TRANSFORM_AGREEMENT_SINGULAR` — drop the trailing character.
    Singularize,
    /// `$TRANSFORM_SPLIT_HYPHEN` — replace hyphens with spaces.
    SplitHyphen,
    /// `$MERGE_SPACE` — concatenate this word with the following word.
    MergeSpace,
    /// `$MERGE_HYPHEN` — join this word with the following word using `-`.
    MergeHyphen,
    /// `$TRANSFORM_VERB_{from}_{to}` — verb-form change resolved via the [`VerbDict`] (the `tags`
    /// suffix, e.g. `"VB_VBZ"`).
    Verb(String),
    /// `$TRANSFORM_SUF_{old}_{new}` — replace a trailing suffix (`old` → `new`, no-op if the word
    /// does not end with `old`).
    Suffix {
        /// Existing trailing suffix to strip.
        old: String,
        /// Replacement suffix to append.
        new: String,
    },
    /// `$TRANSFORM_DIA_{n}{letter}...` — restore diacritics (Proofbird DE/ES/etc. models).
    Diacritics(String),
    /// A recognised-but-not-applied tag (`<PAD>`, `<OOV>`, …).
    Unsupported,
}

/// A `$TRANSFORM_CASE_*` operation (semantics match gector's `g_transform_processer`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaseOp {
    /// Lower-case the whole word.
    Lower,
    /// Upper-case the whole word.
    Upper,
    /// Capitalize: first char upper, the rest lower-cased (`$TRANSFORM_CASE_CAPITAL`).
    Capital,
    /// Keep the first char, capitalize the remainder (`$TRANSFORM_CASE_CAPITAL_1`).
    CapitalRest,
}

/// Parse a single GECToR tag string into an [`Edit`].
fn parse_tag(tag: &str) -> Edit {
    match tag {
        "$KEEP" => Edit::Keep,
        "$DELETE" => Edit::Delete,
        "$TRANSFORM_CASE_LOWER" => Edit::Case(CaseOp::Lower),
        "$TRANSFORM_CASE_UPPER" => Edit::Case(CaseOp::Upper),
        "$TRANSFORM_CASE_CAPITAL" => Edit::Case(CaseOp::Capital),
        "$TRANSFORM_CASE_CAPITAL_1" => Edit::Case(CaseOp::CapitalRest),
        "$TRANSFORM_AGREEMENT_PLURAL" => Edit::Pluralize,
        "$TRANSFORM_AGREEMENT_SINGULAR" => Edit::Singularize,
        "$TRANSFORM_SPLIT_HYPHEN" => Edit::SplitHyphen,
        "$MERGE_SPACE" => Edit::MergeSpace,
        "$MERGE_HYPHEN" => Edit::MergeHyphen,
        _ => {
            if let Some(t) = tag.strip_prefix("$APPEND_") {
                Edit::Append(t.to_owned())
            } else if let Some(t) = tag.strip_prefix("$REPLACE_") {
                Edit::Replace(t.to_owned())
            } else if let Some(tags) = tag.strip_prefix("$TRANSFORM_VERB_") {
                Edit::Verb(tags.to_owned())
            } else if let Some(body) = tag.strip_prefix("$TRANSFORM_SUF_") {
                if let Some((old, new)) = body.split_once('_') {
                    Edit::Suffix {
                        old: old.to_owned(),
                        new: new.to_owned(),
                    }
                } else {
                    Edit::Unsupported
                }
            } else if let Some(body) = tag.strip_prefix("$TRANSFORM_DIA_") {
                Edit::Diacritics(body.to_owned())
            } else {
                Edit::Unsupported
            }
        }
    }
}

/// Decoder knobs (GECToR inference parameters), tuned **after** quantization against the precision
/// target. Defaults bias toward precision (a writer hates false positives more than misses).
#[derive(Debug, Clone, Copy)]
pub struct TaggerConfig {
    /// Added to each word's `$KEEP` probability before an edit can win — higher = fewer edits.
    pub keep_confidence: f32,
    /// Confidence floor used as both the sentence gate (some word's detect error probability must
    /// reach this) and the token gate (an edit's own probability must reach this) — GECToR semantics.
    pub min_error_probability: f32,
    /// Optional override for the sentence-level detect gate (`error_prob`); falls back to
    /// [`Self::min_error_probability`].
    pub min_detect_prob: Option<f32>,
    /// Optional override for the per-token edit-probability gate (`edit_prob`); falls back to
    /// [`Self::min_error_probability`].
    pub min_edit_prob: Option<f32>,
    /// Optional per-token detect-head floor (`pred.error_prob`); `None` disables per-token gating.
    pub min_token_detect_prob: Option<f32>,
    /// Max refinement passes (GECToR re-tags its own output to catch cascading errors). 1 = single
    /// pass. Each pass re-runs inference, so this trades latency for recall.
    pub max_iterations: usize,
}

impl Default for TaggerConfig {
    fn default() -> Self {
        // Calibrated post-quantization on BEA-2019 dev (pipeline ERRANT sweep): this combo maximized
        // F0.5 (precision-leaning), which is what an additive, writer-facing layer wants.
        Self {
            keep_confidence: 0.2,
            min_error_probability: 0.66,
            min_detect_prob: None,
            min_edit_prob: None,
            min_token_detect_prob: None,
            max_iterations: 5,
        }
    }
}

/// The L4 tagger: a [`TagSource`] backend plus the label vocabulary and decoding config. Implements
/// [`GrammarChecker`] so it stacks onto the cascade via `rlt_core::WithGrammar`.
pub struct Tagger<S: TagSource> {
    source: S,
    labels: Labels,
    config: TaggerConfig,
    verb_dict: VerbDict,
    punctuation_split: bool,
    priority: i32,
}

impl<S: TagSource> Tagger<S> {
    /// Assemble a tagger from a prediction backend, its label vocabulary, and decoding config.
    /// `$TRANSFORM_VERB_*` tags are no-ops until a [`VerbDict`] is attached with [`Self::with_verb_dict`].
    pub fn new(source: S, labels: Labels, config: TaggerConfig) -> Self {
        Self {
            source,
            labels,
            config,
            verb_dict: VerbDict::default(),
            punctuation_split: false,
            priority: 0,
        }
    }

    /// Return the active decoder config (e.g. bundle defaults loaded from `gector-meta.json`).
    #[must_use]
    pub const fn config(&self) -> TaggerConfig {
        self.config
    }

    /// Borrow the underlying [`TagSource`] (e.g. to read ensemble cascade routing stats).
    #[must_use]
    pub const fn source(&self) -> &S {
        &self.source
    }

    /// Override the decoder thresholds/iteration limit.
    #[must_use]
    pub fn with_config(mut self, config: TaggerConfig) -> Self {
        self.config = config;
        self
    }

    /// Attach the verb-form dictionary so `$TRANSFORM_VERB_*` tags resolve.
    #[must_use]
    pub fn with_verb_dict(mut self, verb_dict: VerbDict) -> Self {
        self.verb_dict = verb_dict;
        self
    }

    /// Split punctuation into standalone tokens (Proofbird BERT/WordPiece layout) instead of
    /// whitespace-delimited words (gotutiyan RoBERTa layout).
    #[must_use]
    pub fn with_punctuation_split(mut self, enabled: bool) -> Self {
        self.punctuation_split = enabled;
        self
    }

    /// Set the diagnostic priority emitted for `Source::Neural` matches (default `0`).
    #[must_use]
    pub fn with_priority(mut self, priority: i32) -> Self {
        self.priority = priority;
        self
    }

    /// Iteratively correct `text` (re-tagging its own output, GECToR-style, until it converges or
    /// hits `max_iterations`), then diff the result against the original to emit span-accurate
    /// diagnostics into `text`.
    fn decode(&self, text: &str) -> Vec<Diagnostic> {
        let words = if self.punctuation_split {
            split_words_punct(text)
        } else {
            split_words(text)
        };
        if words.is_empty() {
            return Vec::new();
        }
        let original: Vec<String> = words
            .iter()
            .map(|w| text[w.start..w.end].to_owned())
            .collect();

        let mut tokens = original.clone();
        for _ in 0..self.config.max_iterations.max(1) {
            let (start_pred, preds) = self.predict_tokens(&tokens);
            let next = self.apply_edits(&tokens, start_pred, &preds);
            if next == tokens {
                break; // converged — no more corrections
            }
            tokens = next;
        }
        diff_to_diagnostics(
            text,
            &words,
            &original,
            &tokens,
            self.punctuation_split,
            self.priority,
        )
    }

    /// Predict over the current token sequence by reconstructing a synthetic text + spans the
    /// backend can tokenize (tokens never contain whitespace, so the split round-trips).
    fn predict_tokens(&self, tokens: &[String]) -> (Option<WordPred>, Vec<WordPred>) {
        if tokens.is_empty() {
            return (None, Vec::new());
        }
        let mut text = String::new();
        let mut words = Vec::with_capacity(tokens.len());
        for (i, tok) in tokens.iter().enumerate() {
            if i > 0 {
                text.push(' ');
            }
            let start = text.len();
            text.push_str(tok);
            words.push(WordSpan {
                start,
                end: text.len(),
            });
        }
        self.source.predict_with_start(&words, &text)
    }

    /// Apply one pass of edits to `tokens` (GECToR's `edit_src_by_tags`): gated per the config, with
    /// `$DELETE` dropping a token and append/replace/split producing one or more.
    fn apply_edits(
        &self,
        tokens: &[String],
        start_pred: Option<WordPred>,
        preds: &[WordPred],
    ) -> Vec<String> {
        // Sentence-level error gate: unless some token is confidently erroneous, change nothing.
        let min_detect = self
            .config
            .min_detect_prob
            .unwrap_or(self.config.min_error_probability);
        let min_edit = self
            .config
            .min_edit_prob
            .unwrap_or(self.config.min_error_probability);
        let min_tok_detect = self.config.min_token_detect_prob;
        let start_triggers = start_pred.is_some_and(|p| p.error_prob >= min_detect);
        if !start_triggers && !preds.iter().any(|p| p.error_prob >= min_detect) {
            return tokens.to_vec();
        }
        let mut out: Vec<String> = Vec::with_capacity(tokens.len());
        if let Some(sp) = start_pred {
            let keep = sp.edit_prob <= sp.keep_prob + self.config.keep_confidence
                || sp.edit_prob < min_edit
                || min_tok_detect.is_some_and(|f| sp.error_prob < f);
            if !keep && let Edit::Append(t) = self.labels.edit(sp.edit_label) {
                out.extend(t.split_whitespace().map(str::to_owned));
            }
        }
        let mut i = 0usize;
        while i < tokens.len().min(preds.len()) {
            let tok = &tokens[i];
            let pred = preds[i];
            // Keep unless the edit beats $KEEP by the margin AND clears the token confidence floor.
            let keep = pred.edit_prob <= pred.keep_prob + self.config.keep_confidence
                || pred.edit_prob < min_edit
                || min_tok_detect.is_some_and(|f| pred.error_prob < f);
            if keep {
                out.push(tok.clone());
                i += 1;
                continue;
            }
            match self.labels.edit(pred.edit_label) {
                Edit::Delete => {
                    if should_protect_from_delete(tokens, i) {
                        out.push(tok.clone());
                    }
                }
                Edit::Append(t) => {
                    out.push(tok.clone());
                    if !should_skip_duplicate_punct_append(tokens, i, &t) {
                        out.extend(t.split_whitespace().map(str::to_owned));
                    }
                }
                Edit::Replace(t) => {
                    if should_skip_split_artifact(tok, &t)
                        || should_skip_compound_punct_replace(tok, &t)
                    {
                        out.push(tok.clone());
                    } else {
                        out.extend(t.split_whitespace().map(str::to_owned));
                    }
                }
                Edit::Case(op) => out.push(apply_case(tok, op)),
                Edit::Pluralize => out.push(format!("{tok}s")),
                Edit::Singularize => {
                    let mut s = tok.clone();
                    s.pop();
                    out.push(s);
                }
                Edit::SplitHyphen => out.extend(tok.split('-').map(str::to_owned)),
                Edit::MergeSpace => {
                    if let Some(next) = tokens.get(i + 1) {
                        out.push(format!("{tok}{next}"));
                        i += 2;
                        continue;
                    }
                    out.push(tok.clone());
                }
                Edit::MergeHyphen => {
                    if let Some(next) = tokens.get(i + 1) {
                        out.push(format!("{tok}-{next}"));
                        i += 2;
                        continue;
                    }
                    out.push(tok.clone());
                }
                Edit::Verb(tags) => {
                    out.push(
                        self.verb_dict
                            .apply(tok, &tags)
                            .unwrap_or(tok.as_str())
                            .to_owned(),
                    );
                }
                Edit::Suffix { old, new } => {
                    if let Some(stem) = tok.strip_suffix(&old) {
                        out.push(format!("{stem}{new}"));
                    } else {
                        out.push(tok.clone());
                    }
                }
                Edit::Diacritics(body) => out.push(apply_diacritics(tok, &body)),
                Edit::Keep | Edit::Unsupported => out.push(tok.clone()),
            }
            i += 1;
        }
        out
    }
}

impl<S: TagSource> GrammarChecker for Tagger<S> {
    fn grammar_diagnostics(&self, text: &str, _analysis: &Analysis) -> Vec<Diagnostic> {
        self.decode(text)
    }
}

/// Join tokens into surface text; when `punctuation_split` is true, closing punctuation hugs the
/// preceding token and opening punctuation hugs the following token.
fn join_tokens(tokens: &[String], punctuation_split: bool) -> String {
    if !punctuation_split {
        return tokens.join(" ");
    }
    let mut out = String::new();
    let mut prev_opening = false;
    for (i, tok) in tokens.iter().enumerate() {
        let is_closing = is_closing_punct(tok);
        let is_opening = is_opening_punct(tok);
        if i > 0 && !is_closing && !prev_opening {
            out.push(' ');
        }
        out.push_str(tok);
        prev_opening = is_opening;
    }
    out
}

fn is_closing_punct(tok: &str) -> bool {
    matches!(
        tok,
        "." | "," | ";" | ":" | "!" | "?" | ")" | "]" | "}" | "%" | "»" | "”"
    )
}

fn is_opening_punct(tok: &str) -> bool {
    matches!(tok, "(" | "[" | "{" | "“" | "«" | "\"" | "¿" | "¡")
}

/// Diff the original words against the corrected token sequence and emit one diagnostic per edit
/// region, with byte spans into the original text. Insertions fold into the adjacent original word
/// so each suggestion is a self-contained span replacement.
fn diff_to_diagnostics(
    text: &str,
    words: &[WordSpan],
    original: &[String],
    corrected: &[String],
    punctuation_split: bool,
    priority: i32,
) -> Vec<Diagnostic> {
    use similar::{Algorithm, DiffOp, capture_diff_slices};

    let mut out = Vec::new();
    for op in capture_diff_slices(Algorithm::Myers, original, corrected) {
        match op {
            DiffOp::Equal { .. } => {}
            DiffOp::Delete {
                old_index, old_len, ..
            } => {
                if old_len == 0 {
                    continue;
                }
                let mut start = words[old_index].start;
                let mut end = words[old_index + old_len - 1].end;
                if punctuation_split {
                    let prev = text[..start].chars().next_back();
                    let next = text[end..].chars().next();
                    if next == Some(' ') && (start == 0 || prev.is_some_and(char::is_whitespace)) {
                        end += 1;
                    } else if prev == Some(' ') {
                        start -= 1;
                    }
                }
                push_edit_span(&mut out, text, start, end, String::new(), priority);
            }
            DiffOp::Replace {
                old_index,
                old_len,
                new_index,
                new_len,
            } => {
                if old_len == 0 {
                    continue;
                }
                let repl = join_tokens(
                    &corrected[new_index..new_index + new_len],
                    punctuation_split,
                );
                let start = words[old_index].start;
                let end = words[old_index + old_len - 1].end;
                push_edit_span(&mut out, text, start, end, repl, priority);
            }
            DiffOp::Insert {
                old_index,
                new_index,
                new_len,
            } => {
                let inserted_slice = &corrected[new_index..new_index + new_len];
                let inserted = join_tokens(inserted_slice, punctuation_split);
                if old_index == 0 {
                    let sep = if punctuation_split && is_opening_punct(&inserted) {
                        ""
                    } else {
                        " "
                    };
                    let repl = format!("{inserted}{sep}{}", original[0]);
                    push_edit_span(&mut out, text, words[0].start, words[0].end, repl, priority);
                } else {
                    let prev_tok = &original[old_index - 1];
                    let sep = if punctuation_split
                        && (is_closing_punct(&inserted) || is_opening_punct(prev_tok))
                    {
                        ""
                    } else {
                        " "
                    };
                    let repl = format!("{prev_tok}{sep}{inserted}");
                    push_edit_span(
                        &mut out,
                        text,
                        words[old_index - 1].start,
                        words[old_index - 1].end,
                        repl,
                        priority,
                    );
                }
            }
        }
    }
    out
}

/// Push a diagnostic for byte span `[start, end)` unless it is a no-op or a tokenizer split
/// artifact (e.g. `CO2 -> CO 2`, `2nd -> 2 nd`, `U.S. -> U. S.`, `haven't -> have n't`).
fn push_edit_span(
    out: &mut Vec<Diagnostic>,
    text: &str,
    start: usize,
    end: usize,
    replacement: String,
    priority: i32,
) {
    let Some(orig) = text.get(start..end) else {
        return;
    };
    if orig == replacement.as_str() || should_skip_split_artifact(orig, &replacement) {
        return;
    }
    out.push(Diagnostic {
        span: Span { start, end },
        code: "NEURAL".to_owned(),
        message: "Possible grammatical error.".to_owned(),
        suggestions: vec![Suggestion { replacement }],
        source: Source::Neural,
        priority,
    });
}

/// Suppress space-only tokenization splits emitted by GECToR models trained on PTB-tokenized
/// corpora (`CO2 -> CO 2`, `2nd -> 2 nd`, `U.S. -> U. S.`, `haven't -> have n't`). On full
/// BEA-2019 dev (`roberta-base-u8i8`), these three patterns were `1 TP / 30 FP` (`0/19` on
/// alnum, `0/5` on internal-dot abbreviations, `1/6` on exact `n't` splits). Real word-boundary
/// fixes like `alot -> a lot` and `.She -> . She` are preserved.
fn should_skip_split_artifact(orig: &str, repl: &str) -> bool {
    if !repl.contains(' ') || orig.contains(' ') {
        return false;
    }
    if !orig.bytes().eq(repl.bytes().filter(|&b| b != b' ')) {
        return false;
    }
    if orig.bytes().any(|b| b.is_ascii_digit()) {
        return true;
    }
    let mut chars = orig.chars();
    if chars.next().is_some() && chars.next_back().is_some() && chars.any(|c| c == '.') {
        return true;
    }
    let lower = orig.to_lowercase();
    (lower.ends_with("n't") || lower.ends_with("n\u{2019}t"))
        && (repl.ends_with(" n't") || repl.ends_with(" n\u{2019}t"))
}

/// Apply a `$TRANSFORM_CASE_*` op to a word surface (matching gector's semantics).
fn apply_case(surface: &str, op: CaseOp) -> String {
    match op {
        CaseOp::Lower => surface.to_lowercase(),
        CaseOp::Upper => surface.to_uppercase(),
        CaseOp::Capital => capitalize(surface),
        CaseOp::CapitalRest => {
            // Keep the first char, capitalize the remainder (`token[0] + token[1:].capitalize()`).
            let mut chars = surface.chars();
            chars.next().map_or_else(String::new, |first| {
                first.to_string() + &capitalize(chars.as_str())
            })
        }
    }
}

/// First character upper-cased, the rest lower-cased (Python `str.capitalize`).
fn capitalize(s: &str) -> String {
    let mut chars = s.chars();
    chars.next().map_or_else(String::new, |first| {
        first.to_uppercase().collect::<String>() + &chars.as_str().to_lowercase()
    })
}

/// Apply Proofbird's `$TRANSFORM_DIA_{n}{letter}...` tag: the `n`-th char (1-based) whose base
/// letter matches `letter`'s base letter becomes `letter`, preserving case. Leaves `word` unchanged
/// if `body` is malformed or out of range.
fn apply_diacritics(word: &str, body: &str) -> String {
    let mut items: Vec<(usize, char)> = Vec::new();
    let mut chars_iter = body.chars().peekable();
    while chars_iter.peek().is_some() {
        let mut digits = String::new();
        while let Some(&c) = chars_iter.peek() {
            if c.is_ascii_digit() {
                digits.push(c);
                chars_iter.next();
            } else {
                break;
            }
        }
        let Ok(n) = digits.parse::<usize>() else {
            return word.to_owned();
        };
        let Some(letter) = chars_iter.next() else {
            return word.to_owned();
        };
        if n == 0 {
            return word.to_owned();
        }
        items.push((n, letter));
    }
    if items.is_empty() {
        return word.to_owned();
    }
    let mut out: Vec<char> = word.chars().collect();
    for (n, letter) in items {
        let target_base = base_latin_lower(letter);
        let hits: Vec<usize> = out
            .iter()
            .enumerate()
            .filter_map(|(idx, &c)| (base_latin_lower(c) == target_base).then_some(idx))
            .collect();
        let Some(&at) = hits.get(n - 1) else {
            return word.to_owned();
        };
        if out[at].is_uppercase() {
            if let Some(up) = letter.to_uppercase().next() {
                out[at] = up;
            }
        } else {
            out[at] = letter;
        }
    }
    out.into_iter().collect()
}

fn base_latin_lower(c: char) -> char {
    match c.to_lowercase().next().unwrap_or(c) {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' => 'a',
        'è' | 'é' | 'ê' | 'ë' => 'e',
        'ì' | 'í' | 'î' | 'ï' => 'i',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' => 'o',
        'ù' | 'ú' | 'û' | 'ü' => 'u',
        'ý' | 'ÿ' => 'y',
        'ñ' => 'n',
        'ç' => 'c',
        other => other,
    }
}

/// Split `text` into whitespace-delimited words with their byte ranges (GECToR's pre-tokenization).
#[must_use]
pub fn split_words(text: &str) -> Vec<WordSpan> {
    let mut words = Vec::new();
    let mut start: Option<usize> = None;
    for (i, c) in text.char_indices() {
        if c.is_whitespace() {
            if let Some(s) = start.take() {
                words.push(WordSpan { start: s, end: i });
            }
        } else if start.is_none() {
            start = Some(i);
        }
    }
    if let Some(s) = start {
        words.push(WordSpan {
            start: s,
            end: text.len(),
        });
    }
    words
}

/// Split `text` into words (allowing one internal straight/curly apostrophe) and standalone
/// punctuation tokens — matching Proofbird's `WORD = \w+(?:'\w+)?|[^\w\s]` tokenizer.
#[must_use]
pub fn split_words_punct(text: &str) -> Vec<WordSpan> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut it = text.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        if c.is_whitespace() {
            continue;
        }
        if c.is_alphanumeric() || c == '_' {
            let start = i;
            let mut end = i + c.len_utf8();
            while let Some(&(j, nc)) = it.peek() {
                if nc.is_alphanumeric() || nc == '_' {
                    end = j + nc.len_utf8();
                    it.next();
                } else if (nc == '\'' || nc == '’')
                    && bytes
                        .get(j + nc.len_utf8()..)
                        .and_then(|s| std::str::from_utf8(s).ok())
                        .and_then(|s| s.chars().next())
                        .is_some_and(|ac| ac.is_alphanumeric() || ac == '_')
                {
                    // Single internal apostrophe followed by word char.
                    end = j + nc.len_utf8();
                    it.next();
                    while let Some(&(k, ac)) = it.peek() {
                        if ac.is_alphanumeric() || ac == '_' {
                            end = k + ac.len_utf8();
                            it.next();
                        } else {
                            break;
                        }
                    }
                    break;
                } else {
                    break;
                }
            }
            out.push(WordSpan { start, end });
        } else {
            out.push(WordSpan {
                start: i,
                end: i + c.len_utf8(),
            });
        }
    }
    out
}

/// Suppress replacing a hyphenated or slash-joined compound token with bare punctuation
/// (`two-loop -> "-"`, `tensor/scalar -> "/"`, `non-Gaussian -> "-"`). On `arxiv-clean` (999
/// sents), this single guard eliminates 26 of 189 L4 false positives.
fn should_skip_compound_punct_replace(orig: &str, repl: &str) -> bool {
    matches!(repl, "-" | "/") && (orig.contains('-') || orig.contains('/'))
}

/// Suppress duplicate punctuation appends across iterative decoding (`x -> "x - -"`) and
/// hyphen/punctuation appends directly before a token that already starts with that mark
/// (`x -formalism -> "x - -formalism"`). On `arxiv-clean` (999 sents), this eliminates 24 of
/// 189 L4 false positives.
fn should_skip_duplicate_punct_append(tokens: &[String], idx: usize, appended: &str) -> bool {
    if !matches!(appended, "-" | "," | ";" | ":" | "." | "?" | "!" | "/") {
        return false;
    }
    if tokens[idx] == appended {
        return true;
    }
    tokens.get(idx + 1).is_some_and(|n| n.starts_with(appended))
}

/// Guard against spurious `$DELETE` edits on numeric tokens (measurements, years, equation
/// indices), non-doubled EN/DE/ES cardinal number words, hyphenated compounds (e.g.
/// `self-consistent`, `non-negative`, `few-shot`), and `al.` in `et al.`.
fn should_protect_from_delete(tokens: &[String], idx: usize) -> bool {
    let tok = tokens[idx].as_str();
    if tok.chars().any(|c| c.is_ascii_digit()) {
        return true;
    }
    if tok.contains('-') && tok.chars().any(char::is_alphabetic) {
        return true;
    }
    if tok.eq_ignore_ascii_case("al.") && idx > 0 && tokens[idx - 1].eq_ignore_ascii_case("et") {
        return true;
    }
    // Proofbird `keep_repeated_names`: repeated capitalized words mid-sentence (`Baden Baden`,
    // `Lang Lang`) are proper names rather than doubled typos.
    if idx > 0
        && tok.chars().next().is_some_and(char::is_uppercase)
        && (tokens.get(idx - 1).is_some_and(|p| p == tok)
            || tokens.get(idx + 1).is_some_and(|n| n == tok))
    {
        return true;
    }
    let lower = tok.to_lowercase();
    if !is_cardinal_number_word(&lower) {
        return false;
    }
    let dup_prev = idx > 0 && tokens[idx - 1].eq_ignore_ascii_case(tok);
    let dup_next = tokens
        .get(idx + 1)
        .is_some_and(|n| n.eq_ignore_ascii_case(tok));
    !(dup_prev || dup_next)
}

fn is_cardinal_number_word(lower: &str) -> bool {
    matches!(
        lower,
        // English
        "two"
            | "three"
            | "four"
            | "five"
            | "six"
            | "seven"
            | "eight"
            | "nine"
            | "ten"
            | "eleven"
            | "twelve"
            | "twenty"
            | "thirty"
            | "forty"
            | "fifty"
            | "sixty"
            | "seventy"
            | "eighty"
            | "ninety"
            | "hundred"
            | "thousand"
            | "million"
            | "millions"
            | "billion"
            | "billions"
            // German
            | "zwei"
            | "drei"
            | "vier"
            | "fünf"
            | "sechs"
            | "sieben"
            | "acht"
            | "neun"
            | "zehn"
            | "elf"
            | "zwölf"
            | "zwanzig"
            | "dreißig"
            | "vierzig"
            | "fünfzig"
            | "sechzig"
            | "siebzig"
            | "achtzig"
            | "neunzig"
            | "hundert"
            | "tausend"
            | "millionen"
            | "milliarde"
            | "milliarden"
            // Spanish
            | "dos"
            | "tres"
            | "cuatro"
            | "cinco"
            | "seis"
            | "siete"
            | "ocho"
            | "nueve"
            | "diez"
            | "once"
            | "doce"
            | "veinte"
            | "treinta"
            | "cuarenta"
            | "cincuenta"
            | "sesenta"
            | "setenta"
            | "ochenta"
            | "noventa"
            | "cien"
            | "ciento"
            | "cientos"
            | "mil"
            | "millón"
            | "millones"
    )
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    /// A keep-everything prediction.
    const KEEP: WordPred = WordPred {
        edit_label: 0,
        edit_prob: 0.0,
        keep_prob: 1.0,
        error_prob: 0.0,
    };

    /// A scripted [`TagSource`]: returns the given predictions on the first pass, then all-keep so
    /// the iterative decoder converges (a real model keep-tags its already-corrected output).
    struct MockSource {
        preds: Vec<WordPred>,
        calls: Cell<usize>,
    }
    impl MockSource {
        fn new(preds: Vec<WordPred>) -> Self {
            Self {
                preds,
                calls: Cell::new(0),
            }
        }
    }
    impl TagSource for MockSource {
        fn predict(&self, words: &[WordSpan], _text: &str) -> Vec<WordPred> {
            let call = self.calls.get();
            self.calls.set(call + 1);
            if call == 0 && words.len() == self.preds.len() {
                self.preds.clone()
            } else {
                vec![KEEP; words.len()]
            }
        }
    }

    /// Vocabulary used across the decoder tests.
    fn labels() -> Labels {
        Labels::new(vec![
            "$KEEP".to_owned(),                         // 0
            "$DELETE".to_owned(),                       // 1
            "$REPLACE_believe".to_owned(),              // 2
            "$APPEND_the".to_owned(),                   // 3
            "$TRANSFORM_CASE_CAPITAL".to_owned(),       // 4
            "$TRANSFORM_VERB_VB_VBZ".to_owned(),        // 5 (needs the verb dict)
            "$TRANSFORM_AGREEMENT_PLURAL".to_owned(),   // 6
            "$TRANSFORM_AGREEMENT_SINGULAR".to_owned(), // 7
        ])
    }

    fn keep() -> WordPred {
        WordPred {
            edit_label: 0,
            edit_prob: 0.01,
            keep_prob: 0.99,
            error_prob: 0.0,
        }
    }

    fn edit(label: usize) -> WordPred {
        WordPred {
            edit_label: label,
            edit_prob: 0.95,
            keep_prob: 0.05,
            error_prob: 0.95,
        }
    }

    fn run(text: &str, preds: Vec<WordPred>, config: TaggerConfig) -> Vec<Diagnostic> {
        Tagger::new(MockSource::new(preds), labels(), config)
            .grammar_diagnostics(text, &Analysis::default())
    }

    #[test]
    fn splits_words_with_byte_spans() {
        let spans = split_words("  hi  world ");
        assert_eq!(
            spans,
            vec![
                WordSpan { start: 2, end: 4 },
                WordSpan { start: 6, end: 11 },
            ]
        );
    }

    #[test]
    fn replace_edit_yields_span_and_suggestion() {
        // "I beleive it" → replace word 1 with "believe".
        let text = "I beleive it";
        let diags = run(text, vec![keep(), edit(2), keep()], TaggerConfig::default());
        assert_eq!(diags.len(), 1, "{diags:?}");
        assert_eq!(&text[diags[0].span.start..diags[0].span.end], "beleive");
        assert_eq!(diags[0].suggestions[0].replacement, "believe");
        assert_eq!(diags[0].source, Source::Neural);
    }

    #[test]
    fn append_edit_expands_to_self_contained_suggestion() {
        // "in morning" → append "the" after "in" → "in the".
        let diags = run("in morning", vec![edit(3), keep()], TaggerConfig::default());
        assert_eq!(diags.len(), 1, "{diags:?}");
        assert_eq!(diags[0].suggestions[0].replacement, "in the");
    }

    #[test]
    fn delete_edit_suggests_empty_replacement() {
        let diags = run(
            "the the cat",
            vec![keep(), edit(1), keep()],
            TaggerConfig::default(),
        );
        assert_eq!(diags.len(), 1, "{diags:?}");
        assert_eq!(diags[0].suggestions[0].replacement, "");
    }

    #[test]
    fn case_transform_capitalizes() {
        let diags = run("i went", vec![edit(4), keep()], TaggerConfig::default());
        assert_eq!(diags.len(), 1, "{diags:?}");
        assert_eq!(diags[0].suggestions[0].replacement, "I");
    }

    #[test]
    fn verb_transform_without_dict_is_skipped() {
        // A $TRANSFORM_VERB tag with no verb dict attached can't resolve → no diagnostic.
        let diags = run("she run", vec![keep(), edit(5)], TaggerConfig::default());
        assert!(diags.is_empty(), "{diags:?}");
    }

    #[test]
    fn verb_transform_resolves_via_dict() {
        // "She go" → $TRANSFORM_VERB_VB_VBZ on "go" → "goes" via the verb dict.
        let vd = VerbDict::parse("go_goes:VB_VBZ\nrun_runs:VB_VBZ\n");
        let tagger = Tagger::new(
            MockSource::new(vec![keep(), edit(5)]),
            labels(),
            TaggerConfig::default(),
        )
        .with_verb_dict(vd);
        let diags = tagger.grammar_diagnostics("She go", &Analysis::default());
        assert_eq!(diags.len(), 1, "{diags:?}");
        assert_eq!(diags[0].suggestions[0].replacement, "goes");
    }

    #[test]
    fn agreement_transforms_apply() {
        // PLURAL appends 's'; SINGULAR drops the last char.
        let plural = run("one cat", vec![keep(), edit(6)], TaggerConfig::default());
        assert_eq!(plural[0].suggestions[0].replacement, "cats");
        let singular = run("two cats", vec![keep(), edit(7)], TaggerConfig::default());
        assert_eq!(singular[0].suggestions[0].replacement, "cat");
    }

    /// A [`TagSource`] scripted per pass (one prediction set per call), then all-keep.
    struct IterSource {
        scripts: Vec<Vec<WordPred>>,
        calls: Cell<usize>,
    }
    impl TagSource for IterSource {
        fn predict(&self, words: &[WordSpan], _text: &str) -> Vec<WordPred> {
            let call = self.calls.get();
            self.calls.set(call + 1);
            match self.scripts.get(call) {
                Some(s) if s.len() == words.len() => s.clone(),
                _ => vec![KEEP; words.len()],
            }
        }
    }

    #[test]
    fn iterative_refinement_applies_cascading_edits() {
        // Pass 1 capitalizes "i"; pass 2 — on the now-corrected sentence — fixes "beleive". The
        // unchanged "am" between them keeps the two edits as separate diagnostic regions.
        let source = IterSource {
            scripts: vec![
                vec![edit(4), keep(), keep()], // iter 1: $TRANSFORM_CASE_CAPITAL on "i" -> "I"
                vec![keep(), keep(), edit(2)], // iter 2: $REPLACE_believe on "beleive"
            ],
            calls: Cell::new(0),
        };
        let diags = Tagger::new(source, labels(), TaggerConfig::default())
            .grammar_diagnostics("i am beleive", &Analysis::default());
        assert_eq!(diags.len(), 2, "{diags:?}");
        assert_eq!(diags[0].suggestions[0].replacement, "I");
        assert_eq!(diags[1].suggestions[0].replacement, "believe");
    }

    #[test]
    fn keep_bias_suppresses_low_margin_edits() {
        // Edit barely beats keep; a keep_confidence margin suppresses it.
        let pred = WordPred {
            edit_label: 2,
            edit_prob: 0.55,
            keep_prob: 0.45,
            error_prob: 0.95,
        };
        let cfg = TaggerConfig {
            keep_confidence: 0.3,
            ..TaggerConfig::default()
        };
        let diags = run("I beleive it", vec![keep(), pred, keep()], cfg);
        assert_eq!(diags, [], "expected no diagnostics, got {diags:?}");
    }

    #[test]
    fn sentence_error_gate_blocks_when_no_word_is_erroneous() {
        // A confident edit, but the detect head says nothing is wrong → emit nothing.
        let pred = WordPred {
            edit_label: 2,
            edit_prob: 0.95,
            keep_prob: 0.05,
            error_prob: 0.1, // below min_error_probability
        };
        let diags = run(
            "I beleive it",
            vec![keep(), pred, keep()],
            TaggerConfig::default(),
        );
        assert_eq!(diags, [], "expected no diagnostics, got {diags:?}");
    }

    #[test]
    fn proofbird_suffix_diacritics_and_punct_split() {
        let labels = Labels::new(vec![
            "$KEEP".to_owned(),
            "$TRANSFORM_SUF_o_a".to_owned(),
            "$TRANSFORM_DIA_1ü".to_owned(),
            "$APPEND_,".to_owned(),
            "$DELETE".to_owned(),
        ]);
        assert_eq!(
            labels.edit(1),
            Edit::Suffix {
                old: "o".to_owned(),
                new: "a".to_owned()
            }
        );
        assert_eq!(labels.edit(2), Edit::Diacritics("1ü".to_owned()));
        assert_eq!(apply_diacritics("mude", "1ü"), "müde");
        assert_eq!(apply_diacritics("Mude", "1ü"), "Müde");
        assert_eq!(apply_diacritics("konnen", "1ö"), "können");
        assert_eq!(apply_diacritics("mude", "2ü"), "mude"); // out of range -> unchanged

        let spans = split_words_punct("Don't stop, please.");
        let toks: Vec<&str> = spans
            .iter()
            .map(|w| &"Don't stop, please."[w.start..w.end])
            .collect();
        assert_eq!(toks, vec!["Don't", "stop", ",", "please", "."]);

        let tagger = Tagger::new(
            MockSource::new(vec![
                WordPred {
                    edit_label: 2,
                    edit_prob: 0.9,
                    keep_prob: 0.1,
                    error_prob: 0.9,
                }, // Mude -> Müde
                WordPred {
                    edit_label: 3,
                    edit_prob: 0.9,
                    keep_prob: 0.1,
                    error_prob: 0.9,
                }, // und -> und,
                KEEP,
                KEEP,
                KEEP,
            ]),
            labels,
            TaggerConfig {
                keep_confidence: 0.0,
                min_error_probability: 0.5,
                max_iterations: 2,
                ..TaggerConfig::default()
            },
        )
        .with_punctuation_split(true)
        .with_priority(-10);
        let text = "Mude und ich gehe.";
        let diags = tagger.grammar_diagnostics(text, &Analysis::default());
        assert_eq!(diags.len(), 2, "{diags:?}");
        assert_eq!(&text[diags[0].span.start..diags[0].span.end], "Mude");
        assert_eq!(diags[0].suggestions[0].replacement, "Müde");
        assert_eq!(diags[0].priority, -10);
        assert_eq!(&text[diags[1].span.start..diags[1].span.end], "und");
        assert_eq!(diags[1].suggestions[0].replacement, "und,");
    }

    struct StartAppendSource {
        start: WordPred,
        called: Cell<bool>,
    }
    impl TagSource for StartAppendSource {
        fn predict(&self, words: &[WordSpan], _text: &str) -> Vec<WordPred> {
            vec![KEEP; words.len()]
        }
        fn predict_with_start(
            &self,
            words: &[WordSpan],
            _text: &str,
        ) -> (Option<WordPred>, Vec<WordPred>) {
            let sp = if self.called.replace(true) {
                None
            } else {
                Some(self.start)
            };
            (sp, vec![KEEP; words.len()])
        }
    }

    #[test]
    fn start_token_append_emits_leading_inverted_question_mark() {
        let labels = Labels::new(vec!["$KEEP".to_owned(), "$APPEND_¿".to_owned()]);
        let tagger = Tagger::new(
            StartAppendSource {
                start: WordPred {
                    edit_label: 1,
                    edit_prob: 0.95,
                    keep_prob: 0.05,
                    error_prob: 0.95,
                },
                called: Cell::new(false),
            },
            labels,
            TaggerConfig {
                keep_confidence: 0.0,
                min_error_probability: 0.5,
                max_iterations: 2,
                ..TaggerConfig::default()
            },
        )
        .with_punctuation_split(true);
        let text = "Cómo estás?";
        let diags = tagger.grammar_diagnostics(text, &Analysis::default());
        assert_eq!(diags.len(), 1, "{diags:?}");
        assert_eq!(&text[diags[0].span.start..diags[0].span.end], "Cómo");
        assert_eq!(diags[0].suggestions[0].replacement, "¿Cómo");
    }

    #[test]
    fn delete_guard_protects_digits_and_non_doubled_number_words() {
        let mk = |ss: &[&str]| ss.iter().map(|&s| s.to_owned()).collect::<Vec<_>>();
        assert!(should_protect_from_delete(&mk(&["in", "2024", "was"]), 1));
        assert!(should_protect_from_delete(&mk(&["118", "118"]), 1));
        assert!(should_protect_from_delete(
            &mk(&["son", "nueve", "días"]),
            1
        ));
        assert!(should_protect_from_delete(
            &mk(&["mit", "drei", "Daten"]),
            1
        ));
        assert!(should_protect_from_delete(&mk(&["has", "two", "cats"]), 1));
        assert!(!should_protect_from_delete(&mk(&["has", "two", "two"]), 1));
        assert!(!should_protect_from_delete(&mk(&["is", "very", "good"]), 1));
        assert!(should_protect_from_delete(
            &mk(&["the", "self-consistent", "model"]),
            1
        ));
        assert!(should_protect_from_delete(
            &mk(&["a", "non-negative", "number"]),
            1
        ));
        assert!(should_protect_from_delete(&mk(&["et", "al.", "(2024)"]), 1));
        assert!(!should_protect_from_delete(&mk(&["see", "al.", "below"]), 1));
        assert!(should_protect_from_delete(
            &mk(&["in", "Baden", "Baden", "today"]),
            2
        ));
        assert!(!should_protect_from_delete(&mk(&["the", "the", "cat"]), 1));
    }

    #[test]
    fn scientific_punct_and_append_guards_block_artifacts() {
        let mk = |ss: &[&str]| ss.iter().map(|&s| s.to_owned()).collect::<Vec<_>>();
        assert!(should_skip_compound_punct_replace("two-loop", "-"));
        assert!(should_skip_compound_punct_replace("tensor/scalar", "/"));
        assert!(!should_skip_compound_punct_replace("two-loop", "two loops"));
        assert!(!should_skip_compound_punct_replace("word", "-"));
        assert!(should_skip_duplicate_punct_append(&mk(&["x", "-formalism"]), 0, "-"));
        assert!(should_skip_duplicate_punct_append(&mk(&["x", "-", "ray"]), 1, "-"));
        assert!(!should_skip_duplicate_punct_append(&mk(&["well", "known"]), 0, "-"));
    }

    #[test]
    fn split_detect_edit_and_token_detect_thresholds_gate_independently() {
        let high_edit_low_det = WordPred {
            edit_label: 2,
            edit_prob: 0.70,
            keep_prob: 0.20,
            error_prob: 0.35,
        };
        let high_both = WordPred {
            edit_label: 2,
            edit_prob: 0.70,
            keep_prob: 0.20,
            error_prob: 0.85,
        };
        let cfg = TaggerConfig {
            keep_confidence: 0.1,
            min_error_probability: 0.9,
            min_detect_prob: Some(0.8),
            min_edit_prob: Some(0.6),
            min_token_detect_prob: Some(0.5),
            max_iterations: 1,
        };
        // Token 0 passes sentence + token detect and edit floor; token 2 fails min_token_detect_prob.
        let diags = run("beleive and beleive", vec![high_both, keep(), high_edit_low_det], cfg);
        assert_eq!(diags.len(), 1, "{diags:?}");
        assert_eq!(diags[0].span.start, 0);
    }

    #[test]
    fn split_artifact_guard_blocks_ptb_splits_and_keeps_real_fixes() {
        assert!(should_skip_split_artifact("CO2", "CO 2"));
        assert!(should_skip_split_artifact("2nd", "2 nd"));
        assert!(should_skip_split_artifact("12th", "12 th"));
        assert!(should_skip_split_artifact("U.S.", "U. S."));
        assert!(should_skip_split_artifact("U.K.", "U. K."));
        assert!(should_skip_split_artifact("haven't", "have n't"));
        assert!(should_skip_split_artifact("hasn\u{2019}t", "has n\u{2019}t"));
        // Real fixes must remain untouched.
        assert!(!should_skip_split_artifact("alot", "a lot"));
        assert!(!should_skip_split_artifact(".She", ". She"));
        assert!(!should_skip_split_artifact("haven't", "has n't"));
        assert!(!should_skip_split_artifact("CO2", "carbon dioxide"));
    }

    #[test]
    fn merge_space_and_merge_hyphen_combine_adjacent_tokens() {
        struct MergeSource;
        impl TagSource for MergeSource {
            fn predict(&self, words: &[WordSpan], _text: &str) -> Vec<WordPred> {
                let mut preds = vec![KEEP; words.len()];
                preds[0] = WordPred {
                    edit_label: 1,
                    edit_prob: 0.95,
                    keep_prob: 0.05,
                    error_prob: 0.95,
                };
                preds[3] = WordPred {
                    edit_label: 2,
                    edit_prob: 0.95,
                    keep_prob: 0.05,
                    error_prob: 0.95,
                };
                preds
            }
        }
        let labels = Labels::new(vec![
            "$KEEP".to_owned(),
            "$MERGE_SPACE".to_owned(),
            "$MERGE_HYPHEN".to_owned(),
        ]);
        let tagger = Tagger::new(
            MergeSource,
            labels,
            TaggerConfig {
                keep_confidence: 0.0,
                min_error_probability: 0.5,
                max_iterations: 1,
                ..TaggerConfig::default()
            },
        );
        let text = "data set for real time";
        let diags = tagger.grammar_diagnostics(text, &Analysis::default());
        assert_eq!(diags.len(), 2, "{diags:?}");
        assert_eq!(&text[diags[0].span.start..diags[0].span.end], "data set");
        assert_eq!(diags[0].suggestions[0].replacement, "dataset");
        assert_eq!(&text[diags[1].span.start..diags[1].span.end], "real time");
        assert_eq!(diags[1].suggestions[0].replacement, "real-time");
    }
}
