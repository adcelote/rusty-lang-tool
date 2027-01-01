//! The neural [`TagSource`]: runs the int8 GECToR ONNX graph in `rten` and reduces its per-subword
//! logits to the per-word [`WordPred`]s the decoder consumes.
//!
//! Contract (verified against the exported artifact): the words are encoded as one **pre-tokenized**
//! sequence with `"$START"` prepended; the model emits per-subword `logits_labels` `[1, seq, 5001]`
//! and `logits_d` `[1, seq, 2]`. Each word's prediction is read at its **first subword position**
//! (via the tokenizer's `word_ids`). `rten` has no i64 tensor input, so ids are passed as i32.

use std::path::Path;

use rten::{Model, ModelOptions, NodeId};
use rten_tensor::prelude::*;
use rten_tensor::{NdTensor, Tensor};
use serde::Deserialize;
use tokenizers::Tokenizer;

use crate::{Labels, TagSource, Tagger, TaggerConfig, VerbDict, WordPred, WordSpan};

/// The indices the Rust side must agree with the exported graph on (subset of `meta.json`).
#[derive(Debug, Clone, Deserialize)]
pub struct Meta {
    /// Label-logit index of `$KEEP`.
    pub keep_label_index: usize,
    /// Detect-head logit index of `$INCORRECT`.
    pub detect_incorrect_index: usize,
    /// The virtual start-of-sentence word prepended before encoding (when `prepend_start` is true).
    #[serde(default = "default_start_token")]
    pub start_token: String,
    /// Whether to prepend `start_token` as word 0 before encoding (`true` for gotutiyan RoBERTa
    /// models; `false` for Proofbird BERT/WordPiece models where `[CLS]` stands for `$START`).
    #[serde(default = "default_true")]
    pub prepend_start: bool,
    /// Optional model-calibrated `keep_confidence` override (falls back to `TaggerConfig::default()`).
    #[serde(default)]
    pub keep_confidence: Option<f32>,
    /// Optional model-calibrated `min_error_probability` override.
    #[serde(default)]
    pub min_error_probability: Option<f32>,
    /// Optional model-calibrated `max_iterations` override.
    #[serde(default)]
    pub max_iterations: Option<usize>,
}

impl Meta {
    /// Build a [`TaggerConfig`] applying any calibrated thresholds embedded in `meta.json`.
    #[must_use]
    pub fn tagger_config(&self) -> TaggerConfig {
        let mut cfg = TaggerConfig::default();
        if let Some(v) = self.keep_confidence {
            cfg.keep_confidence = v;
        }
        if let Some(v) = self.min_error_probability {
            cfg.min_error_probability = v;
        }
        if let Some(v) = self.max_iterations {
            cfg.max_iterations = v;
        }
        cfg
    }
}

fn default_start_token() -> String {
    "$START".to_owned()
}

const fn default_true() -> bool {
    true
}

/// Errors loading the L4 artifact tuple or running inference.
#[derive(Debug, thiserror::Error)]
pub enum TaggerError {
    /// An artifact file could not be read.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    /// `labels.json` / `meta.json` could not be parsed.
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    /// The model/tokenizer backend failed (load, tokenize, or inference).
    #[error("model backend: {0}")]
    Backend(String),
}

/// Wrap any backend (rten / tokenizers) error as a [`TaggerError::Backend`].
fn backend<E: std::fmt::Debug>(e: E) -> TaggerError {
    TaggerError::Backend(format!("{e:?}"))
}

/// A keep-everything fallback prediction (used when a word has no subword or inference fails).
const KEEP: WordPred = WordPred {
    edit_label: 0,
    edit_prob: 0.0,
    keep_prob: 1.0,
    error_prob: 0.0,
};

/// Cached ONNX graph I/O node ids resolved once at load time.
#[derive(Debug, Clone, Copy)]
struct GraphNodes {
    input_ids: NodeId,
    attention_mask: NodeId,
    logits_labels: NodeId,
    logits_d: NodeId,
}

/// An `rten`-backed GECToR tag predictor.
pub struct RtenTagSource {
    model: Model,
    tokenizer: Tokenizer,
    meta: Meta,
    nodes: Option<GraphNodes>,
}

impl RtenTagSource {
    /// Assemble from a loaded model, tokenizer, and the agreed indices.
    #[must_use]
    pub fn new(model: Model, mut tokenizer: Tokenizer, meta: Meta) -> Self {
        // Avoid running BERT/RoBERTa on dozens of trailing [PAD] tokens when a HuggingFace
        // tokenizer.json ships with fixed max_length padding baked in.
        tokenizer.with_padding(None);
        let nodes = (|| {
            Some(GraphNodes {
                input_ids: model.node_id("input_ids").ok()?,
                attention_mask: model.node_id("attention_mask").ok()?,
                logits_labels: model.node_id("logits_labels").ok()?,
                logits_d: model.node_id("logits_d").ok()?,
            })
        })();
        Self {
            model,
            tokenizer,
            meta,
            nodes,
        }
    }

    /// Run the graph and reduce to optional `[CLS]` start prediction + per-word predictions.
    fn infer_with_start(
        &self,
        words: &[WordSpan],
        text: &str,
    ) -> Result<(Option<WordPred>, Vec<WordPred>), TaggerError> {
        let nodes = self.nodes.ok_or_else(|| {
            TaggerError::Backend(
                "model missing required nodes (input_ids, attention_mask, logits_labels, logits_d)"
                    .to_owned(),
            )
        })?;
        // Optionally prepend "$START" as word 0 (gotutiyan); Proofbird uses [CLS] directly.
        let extra = usize::from(self.meta.prepend_start);
        let mut input: Vec<&str> = Vec::with_capacity(words.len() + extra);
        if self.meta.prepend_start {
            input.push(self.meta.start_token.as_str());
        }
        input.extend(words.iter().map(|w| &text[w.start..w.end]));

        let enc = self.tokenizer.encode(input, true).map_err(backend)?;
        // Token ids fit in i32 (vocab ~50k); rten has no i64 tensor input.
        let ids: Vec<i32> = enc
            .get_ids()
            .iter()
            .map(|&id| i32::try_from(id).unwrap_or(0))
            .collect();
        let mask: Vec<i32> = enc
            .get_attention_mask()
            .iter()
            .map(|&m| i32::try_from(m).unwrap_or(0))
            .collect();
        let n = ids.len();
        let word_ids = enc.get_word_ids();

        let input_ids = Tensor::from_data(&[1, n], ids);
        let attention_mask = Tensor::from_data(&[1, n], mask);
        let inputs = vec![
            (nodes.input_ids, input_ids.view().into()),
            (nodes.attention_mask, attention_mask.view().into()),
        ];
        let [labels, dtags] = self
            .model
            .run_n(inputs, [nodes.logits_labels, nodes.logits_d], None)
            .map_err(backend)?;
        let labels: NdTensor<f32, 3> = labels.try_into().map_err(backend)?;
        let dtags: NdTensor<f32, 3> = dtags.try_into().map_err(backend)?;

        let first_pos = first_subword_positions(word_ids, words.len() + extra);
        let start_pred = if self.meta.prepend_start {
            first_pos
                .first()
                .copied()
                .flatten()
                .map(|p| reduce_word(&labels, &dtags, p, &self.meta))
        } else {
            (n > 0).then(|| reduce_word(&labels, &dtags, 0, &self.meta))
        };
        let mut preds = Vec::with_capacity(words.len());
        for i in 0..words.len() {
            // Model word index = i + 1 when $START is prepended as word 0, else i.
            match first_pos.get(i + extra).copied().flatten() {
                Some(p) => preds.push(reduce_word(&labels, &dtags, p, &self.meta)),
                None => preds.push(KEEP),
            }
        }
        Ok((start_pred, preds))
    }

    fn infer(&self, words: &[WordSpan], text: &str) -> Result<Vec<WordPred>, TaggerError> {
        Ok(self.infer_with_start(words, text)?.1)
    }
}

impl TagSource for RtenTagSource {
    fn predict(&self, words: &[WordSpan], text: &str) -> Vec<WordPred> {
        // Fail closed: an inference error yields no L4 suggestions rather than crashing the cascade.
        self.infer(words, text)
            .unwrap_or_else(|_| vec![KEEP; words.len()])
    }

    fn predict_with_start(
        &self,
        words: &[WordSpan],
        text: &str,
    ) -> (Option<WordPred>, Vec<WordPred>) {
        self.infer_with_start(words, text)
            .unwrap_or_else(|_| (None, vec![KEEP; words.len()]))
    }
}

/// Reduce the label + detect logit rows at subword position `p` to a [`WordPred`] (softmax, keep
/// probability, best non-keep edit, detect error probability). Element-indexed to avoid depending on
/// tensor-slice surface details.
fn reduce_word(
    labels: &NdTensor<f32, 3>,
    dtags: &NdTensor<f32, 3>,
    p: usize,
    meta: &Meta,
) -> WordPred {
    let n_labels = labels.shape()[2];
    let max = (0..n_labels).fold(f32::NEG_INFINITY, |m, c| m.max(labels[[0, p, c]]));
    let mut sum = 0.0f32;
    let mut keep_exp = 0.0f32;
    let (mut best_label, mut best_exp) = (0usize, -1.0f32);
    for c in 0..n_labels {
        let e = (labels[[0, p, c]] - max).exp();
        sum += e;
        if c == meta.keep_label_index {
            keep_exp = e;
        } else if e > best_exp {
            best_exp = e;
            best_label = c;
        }
    }
    let (keep_prob, edit_prob) = if sum > 0.0 {
        (keep_exp / sum, best_exp.max(0.0) / sum)
    } else {
        (0.0, 0.0)
    };

    let n_d = dtags.shape()[2];
    let dmax = (0..n_d).fold(f32::NEG_INFINITY, |m, c| m.max(dtags[[0, p, c]]));
    let mut dsum = 0.0f32;
    let mut incorrect = 0.0f32;
    for c in 0..n_d {
        let e = (dtags[[0, p, c]] - dmax).exp();
        dsum += e;
        if c == meta.detect_incorrect_index {
            incorrect = e;
        }
    }
    let error_prob = if dsum > 0.0 { incorrect / dsum } else { 0.0 };

    WordPred {
        edit_label: best_label,
        edit_prob,
        keep_prob,
        error_prob,
    }
}

/// Map each word index `0..n_words` to the index of its first subword in `O(subwords)`.
fn first_subword_positions(word_ids: &[Option<u32>], n_words: usize) -> Vec<Option<usize>> {
    let mut pos = vec![None; n_words];
    for (p, &wid) in word_ids.iter().enumerate() {
        if let Some(w) = wid
            && let Some(slot) = pos.get_mut(w as usize)
            && slot.is_none()
        {
            *slot = Some(p);
        }
    }
    pos
}

/// Accumulate one row's temperature-scaled softmax (or log-softmax) label distribution directly
/// into `acc` (length = canonical `n_labels`), returning the detect head's `error_prob`.
#[allow(clippy::too_many_arguments)]
fn accumulate_row(
    labels: &NdTensor<f32, 3>,
    dtags: &NdTensor<f32, 3>,
    p: usize,
    meta: &Meta,
    temperature: f32,
    weight: f32,
    remap: Option<&[usize]>,
    log_prob: bool,
    acc: &mut [f32],
) -> f32 {
    let inv_t = if temperature > 0.0 && temperature.is_finite() {
        1.0 / temperature
    } else {
        1.0
    };
    let n_labels = labels.shape()[2];
    let max = (0..n_labels).fold(f32::NEG_INFINITY, |m, c| m.max(labels[[0, p, c]] * inv_t));
    let mut sum = 0.0f32;
    for c in 0..n_labels {
        sum += (labels[[0, p, c]] * inv_t - max).exp();
    }
    if sum > 0.0 {
        let log_sum = sum.ln();
        let inv_sum = 1.0 / sum;
        for c in 0..n_labels {
            let scaled = labels[[0, p, c]] * inv_t - max;
            let val = if log_prob {
                scaled - log_sum
            } else {
                scaled.exp() * inv_sum
            };
            let dst = remap.map_or(c, |m| m.get(c).copied().unwrap_or(usize::MAX));
            if let Some(slot) = acc.get_mut(dst) {
                *slot += weight * val;
            }
        }
    }

    let n_d = dtags.shape()[2];
    let dmax = (0..n_d).fold(f32::NEG_INFINITY, |m, c| m.max(dtags[[0, p, c]] * inv_t));
    let mut dsum = 0.0f32;
    let mut incorrect = 0.0f32;
    for c in 0..n_d {
        let e = (dtags[[0, p, c]] * inv_t - dmax).exp();
        dsum += e;
        if c == meta.detect_incorrect_index {
            incorrect = e;
        }
    }
    if dsum > 0.0 { incorrect / dsum } else { 0.0 }
}

impl RtenTagSource {
    /// Run the graph and accumulate temperature-scaled distributions directly into caller-owned
    /// flat buffers (`start_acc` len `n_labels`, `word_acc` len `words.len() * n_labels`).
    /// Returns `(had_start, start_error_prob)` and adds weighted detect probs into `word_err_acc`.
    #[allow(clippy::too_many_arguments)]
    fn accumulate_into(
        &self,
        words: &[WordSpan],
        text: &str,
        temperature: f32,
        weight: f32,
        remap: Option<&[usize]>,
        log_prob: bool,
        start_acc: &mut [f32],
        word_acc: &mut [f32],
        word_err_acc: &mut [f32],
    ) -> Result<Option<f32>, TaggerError> {
        let nodes = self.nodes.ok_or_else(|| {
            TaggerError::Backend(
                "model missing required nodes (input_ids, attention_mask, logits_labels, logits_d)"
                    .to_owned(),
            )
        })?;
        let extra = usize::from(self.meta.prepend_start);
        let mut input: Vec<&str> = Vec::with_capacity(words.len() + extra);
        if self.meta.prepend_start {
            input.push(self.meta.start_token.as_str());
        }
        input.extend(words.iter().map(|w| &text[w.start..w.end]));

        let enc = self.tokenizer.encode(input, true).map_err(backend)?;
        let ids: Vec<i32> = enc
            .get_ids()
            .iter()
            .map(|&id| i32::try_from(id).unwrap_or(0))
            .collect();
        let mask: Vec<i32> = enc
            .get_attention_mask()
            .iter()
            .map(|&m| i32::try_from(m).unwrap_or(0))
            .collect();
        let n = ids.len();
        let word_ids = enc.get_word_ids();

        let input_ids = Tensor::from_data(&[1, n], ids);
        let attention_mask = Tensor::from_data(&[1, n], mask);
        let inputs = vec![
            (nodes.input_ids, input_ids.view().into()),
            (nodes.attention_mask, attention_mask.view().into()),
        ];
        let [labels, dtags] = self
            .model
            .run_n(inputs, [nodes.logits_labels, nodes.logits_d], None)
            .map_err(backend)?;
        let labels: NdTensor<f32, 3> = labels.try_into().map_err(backend)?;
        let dtags: NdTensor<f32, 3> = dtags.try_into().map_err(backend)?;
        let n_canon = start_acc.len();

        let first_pos = first_subword_positions(word_ids, words.len() + extra);
        let start_pos = if self.meta.prepend_start {
            first_pos.first().copied().flatten()
        } else {
            (n > 0).then_some(0)
        };
        let start_err = start_pos.map(|p| {
            weight
                * accumulate_row(
                    &labels,
                    &dtags,
                    p,
                    &self.meta,
                    temperature,
                    weight,
                    remap,
                    log_prob,
                    start_acc,
                )
        });

        for i in 0..words.len() {
            let row = &mut word_acc[i * n_canon..(i + 1) * n_canon];
            if let Some(p) = first_pos.get(i + extra).copied().flatten() {
                let ep = accumulate_row(
                    &labels,
                    &dtags,
                    p,
                    &self.meta,
                    temperature,
                    weight,
                    remap,
                    log_prob,
                    row,
                );
                word_err_acc[i] += weight * ep;
            } else if !log_prob {
                let keep_dst = remap.map_or(self.meta.keep_label_index, |m| {
                    m.get(self.meta.keep_label_index)
                        .copied()
                        .unwrap_or(usize::MAX)
                });
                if let Some(slot) = row.get_mut(keep_dst) {
                    *slot += weight;
                }
            } else {
                // In log-prob mode, treat missing subword as log(1)=0 on $KEEP and strongly negative elsewhere.
                let keep_dst = remap.map_or(self.meta.keep_label_index, |m| {
                    m.get(self.meta.keep_label_index)
                        .copied()
                        .unwrap_or(usize::MAX)
                });
                for (c, slot) in row.iter_mut().enumerate() {
                    if c != keep_dst {
                        *slot += weight * -20.0;
                    }
                }
            }
        }
        Ok(start_err)
    }
}

/// Weighted probability-averaging (or log-prob-averaging) ensemble over multiple
/// [`RtenTagSource`] models. Members may have differently ordered (or partially overlapping)
/// `labels.json` vocabularies; each member's distribution is remapped onto the first member's
/// canonical tag order by exact tag string.
pub struct EnsembleTagSource {
    members: Vec<(f32, f32, RtenTagSource, Option<Vec<usize>>)>,
    keep_label_index: usize,
    n_labels: usize,
    log_prob_avg: bool,
    cascade_tau: Option<f32>,
    calls: std::sync::atomic::AtomicU64,
    escalations: std::sync::atomic::AtomicU64,
}

impl EnsembleTagSource {
    /// Build a weighted ensemble from `(weight, source, optional_label_remap)` tuples targeting
    /// a canonical vocabulary of size `n_labels` with `keep_label_index`.
    #[must_use]
    pub fn new(
        members: Vec<(f32, RtenTagSource, Option<Vec<usize>>)>,
        keep_label_index: usize,
        n_labels: usize,
    ) -> Self {
        let weighted = members
            .into_iter()
            .map(|(w, s, r)| (w, 1.0f32, s, r))
            .collect();
        Self {
            members: weighted,
            keep_label_index,
            n_labels,
            log_prob_avg: false,
            cascade_tau: None,
            calls: std::sync::atomic::AtomicU64::new(0),
            escalations: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Override per-member softmax temperatures (missing entries stay `1.0`).
    #[must_use]
    pub fn with_temperatures(mut self, temperatures: &[f32]) -> Self {
        for (i, member) in self.members.iter_mut().enumerate() {
            if let Some(&t) = temperatures.get(i) {
                member.1 = t;
            }
        }
        self
    }

    /// Average log-probabilities (geometric mean / product-of-experts) instead of probabilities.
    #[must_use]
    pub const fn with_log_prob_avg(mut self, enabled: bool) -> Self {
        self.log_prob_avg = enabled;
        self
    }

    /// Enable fast→slow cascade routing: run member 0 first and skip the remaining (heavier)
    /// members whenever `max(error_prob)` is strictly below `tau`.
    #[must_use]
    pub const fn with_cascade_tau(mut self, tau: Option<f32>) -> Self {
        self.cascade_tau = tau;
        self
    }

    /// Return `(total_passes, escalated_passes)` observed by this ensemble instance.
    #[must_use]
    pub fn cascade_stats(&self) -> (u64, u64) {
        use std::sync::atomic::Ordering;
        (
            self.calls.load(Ordering::Relaxed),
            self.escalations.load(Ordering::Relaxed),
        )
    }

    fn reduce_avg(&self, raw: &[f32], inv_w: f32, error_prob: f32) -> WordPred {
        if self.log_prob_avg {
            let max = raw.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v * inv_w));
            let mut sum = 0.0f32;
            let mut keep_exp = 0.0f32;
            let (mut best_label, mut best_exp) = (0usize, -1.0f32);
            for (c, &v) in raw.iter().enumerate() {
                let e = (v * inv_w - max).exp();
                sum += e;
                if c == self.keep_label_index {
                    keep_exp = e;
                } else if e > best_exp {
                    best_exp = e;
                    best_label = c;
                }
            }
            let (keep_prob, edit_prob) = if sum > 0.0 {
                (keep_exp / sum, best_exp.max(0.0) / sum)
            } else {
                (0.0, 0.0)
            };
            return WordPred {
                edit_label: best_label,
                edit_prob,
                keep_prob,
                error_prob,
            };
        }
        let keep_prob = raw
            .get(self.keep_label_index)
            .copied()
            .unwrap_or(0.0)
            * inv_w;
        let (mut best_label, mut edit_prob) = (0usize, -1.0f32);
        for (c, &v) in raw.iter().enumerate() {
            if c != self.keep_label_index && v > edit_prob {
                edit_prob = v;
                best_label = c;
            }
        }
        WordPred {
            edit_label: best_label,
            edit_prob: (edit_prob * inv_w).max(0.0),
            keep_prob,
            error_prob,
        }
    }
}

impl TagSource for EnsembleTagSource {
    fn predict(&self, words: &[WordSpan], text: &str) -> Vec<WordPred> {
        self.predict_with_start(words, text).1
    }

    fn cascade_stats(&self) -> Option<(u64, u64)> {
        Some(self.cascade_stats())
    }

    fn predict_with_start(
        &self,
        words: &[WordSpan],
        text: &str,
    ) -> (Option<WordPred>, Vec<WordPred>) {
        if self.members.is_empty() || self.n_labels == 0 {
            return (None, vec![KEEP; words.len()]);
        }
        self.calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut w_sum = 0.0f32;
        let mut start_w_sum = 0.0f32;
        let mut start_err_acc = 0.0f32;
        let mut start_acc = vec![0.0f32; self.n_labels];
        let mut word_acc = vec![0.0f32; words.len() * self.n_labels];
        let mut word_err_acc = vec![0.0f32; words.len()];

        let mut ran_first = false;
        let mut escalated = false;
        for (idx, (weight, temperature, member, remap)) in self.members.iter().enumerate() {
            if *weight <= 0.0 {
                continue;
            }
            if idx > 0 && ran_first && !escalated {
                escalated = true;
                self.escalations
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            if let Ok(se) = member.accumulate_into(
                words,
                text,
                *temperature,
                *weight,
                remap.as_deref(),
                self.log_prob_avg,
                &mut start_acc,
                &mut word_acc,
                &mut word_err_acc,
            ) {
                w_sum += *weight;
                if let Some(err) = se {
                    start_w_sum += *weight;
                    start_err_acc += err;
                }
                if idx == 0 && !ran_first {
                    ran_first = true;
                    if let Some(tau) = self.cascade_tau
                        && self.members.len() > 1
                    {
                        let inv0 = 1.0 / *weight;
                        let max_word_err = word_err_acc
                            .iter()
                            .copied()
                            .fold(0.0f32, f32::max)
                            * inv0;
                        let max_start_err = se.map_or(0.0, |e| e * inv0);
                        if max_word_err.max(max_start_err) < tau {
                            break;
                        }
                    }
                }
            }
        }
        if w_sum <= 0.0 {
            return (None, vec![KEEP; words.len()]);
        }
        let inv = 1.0 / w_sum;
        let start_pred = (start_w_sum > 0.0).then(|| {
            let s_inv = 1.0 / start_w_sum;
            self.reduce_avg(&start_acc, s_inv, start_err_acc * s_inv)
        });
        let preds = (0..words.len())
            .map(|i| {
                let row = &word_acc[i * self.n_labels..(i + 1) * self.n_labels];
                self.reduce_avg(row, inv, word_err_acc[i] * inv)
            })
            .collect();
        (start_pred, preds)
    }
}

fn load_model(bytes: Vec<u8>) -> Result<Model, TaggerError> {
    let mut opts = ModelOptions::with_all_ops();
    opts.prepack_weights(true);
    opts.load(bytes).map_err(backend)
}

impl Tagger<EnsembleTagSource> {
    /// Load a weighted probability-averaging ensemble from two or more L4 directories. Members
    /// with differently ordered `labels.json` files are automatically remapped onto the first
    /// member's canonical tag order by exact tag string.
    ///
    /// # Errors
    /// Returns [`TaggerError`] if no directories are given or loading any member fails.
    pub fn from_ensemble_dirs(dirs: &[&Path], weights: &[f32]) -> Result<Self, TaggerError> {
        Self::from_ensemble_dirs_with_options(dirs, weights, &[], false)
    }

    /// Load a weighted ensemble with optional per-member softmax temperatures and log-probability
    /// averaging (`true` = product-of-experts / geometric mean).
    ///
    /// # Errors
    /// Returns [`TaggerError`] if no directories are given or loading any member fails.
    pub fn from_ensemble_dirs_with_options(
        dirs: &[&Path],
        weights: &[f32],
        temperatures: &[f32],
        log_prob_avg: bool,
    ) -> Result<Self, TaggerError> {
        Self::from_ensemble_dirs_with_cascade(dirs, weights, temperatures, log_prob_avg, None)
    }

    /// Load a weighted ensemble with optional fast→slow cascade routing (`cascade_tau`).
    ///
    /// # Errors
    /// Returns [`TaggerError`] if no directories are given or loading any member fails.
    pub fn from_ensemble_dirs_with_cascade(
        dirs: &[&Path],
        weights: &[f32],
        temperatures: &[f32],
        log_prob_avg: bool,
        cascade_tau: Option<f32>,
    ) -> Result<Self, TaggerError> {
        if dirs.is_empty() {
            return Err(TaggerError::Backend("empty ensemble".to_owned()));
        }
        let mut ref_labels: Option<Vec<String>> = None;
        let mut ref_index: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();
        let mut ref_keep = 0usize;
        let mut verb_dict = VerbDict::default();
        let mut members = Vec::with_capacity(dirs.len());
        for (i, dir) in dirs.iter().enumerate() {
            let labels: Vec<String> =
                serde_json::from_slice(&std::fs::read(dir.join("labels.json"))?)?;
            let meta: Meta = serde_json::from_slice(&std::fs::read(dir.join("meta.json"))?)?;
            let remap = if let Some(expected) = &ref_labels {
                if expected == &labels {
                    None
                } else {
                    let map: Vec<usize> = labels
                        .iter()
                        .map(|t| ref_index.get(t).copied().unwrap_or(usize::MAX))
                        .collect();
                    Some(map)
                }
            } else {
                ref_keep = meta.keep_label_index;
                for (idx, tag) in labels.iter().enumerate() {
                    ref_index.insert(tag.clone(), idx);
                }
                ref_labels = Some(labels);
                let vd_bytes = std::fs::read(dir.join("verb-form-vocab.txt")).unwrap_or_default();
                verb_dict = VerbDict::parse(&String::from_utf8_lossy(&vd_bytes));
                None
            };
            let model = load_model(std::fs::read(dir.join("model.int8.onnx"))?)?;
            let tokenizer = Tokenizer::from_bytes(&std::fs::read(dir.join("tokenizer.json"))?)
                .map_err(backend)?;
            let w = weights.get(i).copied().unwrap_or(1.0);
            members.push((w, RtenTagSource::new(model, tokenizer, meta), remap));
        }
        let labels = ref_labels.unwrap_or_default();
        let n_labels = labels.len();
        let src = EnsembleTagSource::new(members, ref_keep, n_labels)
            .with_temperatures(temperatures)
            .with_log_prob_avg(log_prob_avg)
            .with_cascade_tau(cascade_tau);
        Ok(Tagger::new(src, Labels::new(labels), TaggerConfig::default()).with_verb_dict(verb_dict))
    }
}

impl Tagger<RtenTagSource> {
    /// Load the L4 artifact tuple from in-memory bytes — the wasm path (no filesystem). `verb_dict`
    /// may be empty (then `$TRANSFORM_VERB_*` tags are skipped).
    ///
    /// # Errors
    /// Returns [`TaggerError`] if the model/tokenizer is invalid or `labels`/`meta` won't parse.
    pub fn from_bytes(
        model: Vec<u8>,
        tokenizer_json: &[u8],
        labels_json: &[u8],
        meta_json: &[u8],
        verb_dict: &[u8],
    ) -> Result<Self, TaggerError> {
        let model = load_model(model)?;
        let tokenizer = Tokenizer::from_bytes(tokenizer_json).map_err(backend)?;
        let labels: Vec<String> = serde_json::from_slice(labels_json)?;
        let meta: Meta = serde_json::from_slice(meta_json)?;
        let config = meta.tagger_config();
        let verb_dict = VerbDict::parse(&String::from_utf8_lossy(verb_dict));
        Ok(Tagger::new(
            RtenTagSource::new(model, tokenizer, meta),
            Labels::new(labels),
            config,
        )
        .with_verb_dict(verb_dict))
    }

    /// Load the L4 artifact tuple from a directory — supports both the repo's `gotutiyan` layout
    /// (`model.int8.onnx` / `tokenizer.json` / `labels.json` / `meta.json`) and Proofbird's
    /// HuggingFace layout (`model.int8.onnx` / `tokenizer.json` / `config.json` / optional
    /// `gector-meta.json`). `verb-form-vocab.txt` is optional in both layouts.
    ///
    /// # Errors
    /// Returns [`TaggerError`] if any required artifact is missing or malformed.
    pub fn from_dir(dir: &Path) -> Result<Self, TaggerError> {
        if dir.join("meta.json").exists() {
            return Self::from_bytes(
                std::fs::read(dir.join("model.int8.onnx"))?,
                &std::fs::read(dir.join("tokenizer.json"))?,
                &std::fs::read(dir.join("labels.json"))?,
                &std::fs::read(dir.join("meta.json"))?,
                &std::fs::read(dir.join("verb-form-vocab.txt")).unwrap_or_default(),
            );
        }
        Self::from_proofbird_dir(dir)
    }

    /// Load a Proofbird ONNX GECToR bundle (`model.int8.onnx`, `tokenizer.json`, `config.json`,
    /// optional `gector-meta.json` and `verb-form-vocab.txt`). Uses `[CLS]` as `$START` and
    /// punctuation-aware pre-tokenization.
    ///
    /// # Errors
    /// Returns [`TaggerError`] if any required artifact is missing or malformed.
    pub fn from_proofbird_dir(dir: &Path) -> Result<Self, TaggerError> {
        let model_bytes = std::fs::read(dir.join("model.int8.onnx"))?;
        let tokenizer_bytes = std::fs::read(dir.join("tokenizer.json"))?;
        let config_bytes = std::fs::read(dir.join("config.json"))?;
        let gector_meta_bytes = std::fs::read(dir.join("gector-meta.json")).ok();
        let verb_dict_bytes = std::fs::read(dir.join("verb-form-vocab.txt")).unwrap_or_default();

        let (labels, meta, config) =
            parse_proofbird_config(&config_bytes, gector_meta_bytes.as_deref())?;
        let model = load_model(model_bytes)?;
        let tokenizer = Tokenizer::from_bytes(&tokenizer_bytes).map_err(backend)?;
        let verb_dict = VerbDict::parse(&String::from_utf8_lossy(&verb_dict_bytes));
        Ok(Tagger::new(
            RtenTagSource::new(model, tokenizer, meta),
            Labels::new(labels),
            config,
        )
        .with_verb_dict(verb_dict)
        .with_punctuation_split(true))
    }
}

#[derive(Deserialize)]
struct ProofbirdConfig {
    id2label: std::collections::BTreeMap<String, String>,
    d_id2label: std::collections::BTreeMap<String, String>,
    #[serde(default = "default_keep_label")]
    keep_label: String,
    #[serde(default = "default_incorrect_label")]
    incorrect_label: String,
}

fn default_keep_label() -> String {
    "$KEEP".to_owned()
}

fn default_incorrect_label() -> String {
    "$INCORRECT".to_owned()
}

#[derive(Deserialize)]
struct ProofbirdMetaFile {
    #[serde(default)]
    defaults: ProofbirdDefaults,
}

#[derive(Default, Deserialize)]
struct ProofbirdDefaults {
    keep_confidence: Option<f32>,
    min_error_prob: Option<f32>,
    n_iteration: Option<usize>,
}

fn parse_proofbird_config(
    config_json: &[u8],
    gector_meta_json: Option<&[u8]>,
) -> Result<(Vec<String>, Meta, TaggerConfig), TaggerError> {
    let cfg: ProofbirdConfig = serde_json::from_slice(config_json)?;
    let mut labels = vec![String::new(); cfg.id2label.len()];
    for (k, v) in cfg.id2label {
        let idx = k
            .parse::<usize>()
            .map_err(|e| TaggerError::Backend(format!("bad id2label key {k:?}: {e}")))?;
        if idx >= labels.len() {
            labels.resize(idx + 1, String::new());
        }
        labels[idx] = v;
    }
    let keep_label_index = labels
        .iter()
        .position(|t| t == &cfg.keep_label)
        .ok_or_else(|| TaggerError::Backend(format!("keep label {:?} missing", cfg.keep_label)))?;
    let detect_incorrect_index = cfg
        .d_id2label
        .iter()
        .find_map(|(k, v)| {
            (v == &cfg.incorrect_label)
                .then(|| k.parse::<usize>().ok())
                .flatten()
        })
        .ok_or_else(|| {
            TaggerError::Backend(format!("incorrect label {:?} missing", cfg.incorrect_label))
        })?;
    let defaults = match gector_meta_json {
        Some(bytes) => serde_json::from_slice::<ProofbirdMetaFile>(bytes)?.defaults,
        None => ProofbirdDefaults::default(),
    };
    let meta = Meta {
        keep_label_index,
        detect_incorrect_index,
        start_token: default_start_token(),
        prepend_start: false,
        keep_confidence: None,
        min_error_probability: None,
        max_iterations: None,
    };
    let tagger_cfg = TaggerConfig {
        keep_confidence: defaults.keep_confidence.unwrap_or(0.0),
        min_error_probability: defaults.min_error_prob.unwrap_or(0.0),
        max_iterations: defaults.n_iteration.unwrap_or(5),
        ..TaggerConfig::default()
    };
    Ok((labels, meta, tagger_cfg))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use rlt_core::{Analysis, GrammarChecker, Source};

    use super::*;

    fn artifact_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../resources/en/l4")
    }

    #[test]
    #[ignore = "needs resources/l4 artifact; produce it with the pipeline, run via xtask run-l4-oracle"]
    fn neural_correction_fires_end_to_end() {
        let dir = artifact_dir();
        if !dir.join("model.int8.onnx").exists() {
            eprintln!("skipping: no L4 artifact at {}", dir.display());
            return;
        }
        let tagger = Tagger::from_dir(&dir).expect("load L4 artifact");
        let text = "They was very happy .";
        let diags = tagger.grammar_diagnostics(text, &Analysis::default());
        // Subject-verb agreement "They was" -> "They were" clears the calibrated default threshold.
        assert!(
            diags.iter().any(|d| {
                d.source == Source::Neural
                    && text.get(d.span.start..d.span.end) == Some("was")
                    && d.suggestions.iter().any(|s| s.replacement == "were")
            }),
            "expected was->were neural correction, got {diags:?}"
        );
    }

    #[test]
    #[ignore = "needs local Proofbird INT8 ONNX models under /tmp/proofbird/{en,de,es}"]
    fn proofbird_models_load_and_correct_via_rten() {
        let cases = [
            ("/tmp/proofbird/en", "My brother have two cat.", "has"),
            ("/tmp/proofbird/de", "Er gehen nach Hause.", "geht"),
            ("/tmp/proofbird/es", "La casa es muy bonito.", "bonita"),
        ];
        for (path, text, expect_substr) in cases {
            let dir = Path::new(path);
            if !dir.join("model.int8.onnx").exists() {
                eprintln!("skipping missing {path}");
                continue;
            }
            let tagger = Tagger::from_dir(dir)
                .expect("load Proofbird model via rten")
                .with_config(TaggerConfig {
                    keep_confidence: 0.0,
                    min_error_probability: 0.0,
                    max_iterations: 3,
                    ..TaggerConfig::default()
                });
            let diags = tagger.grammar_diagnostics(text, &Analysis::default());
            eprintln!("{path}: {text:?} -> {diags:?}");
            assert!(
                diags.iter().any(|d| d
                    .suggestions
                    .iter()
                    .any(|s| s.replacement.contains(expect_substr))),
                "expected {expect_substr:?} in diagnostics for {path}: {diags:?}"
            );
        }
    }

    #[test]
    fn meta_tagger_config_defaults_and_overrides() {
        let legacy: Meta = serde_json::from_str(
            r#"{"keep_label_index": 0, "detect_incorrect_index": 1}"#,
        )
        .expect("parse legacy meta.json");
        let def = TaggerConfig::default();
        assert_eq!(legacy.tagger_config().keep_confidence, def.keep_confidence);
        assert_eq!(
            legacy.tagger_config().min_error_probability,
            def.min_error_probability
        );
        assert_eq!(legacy.tagger_config().max_iterations, def.max_iterations);

        let calibrated: Meta = serde_json::from_str(
            r#"{
                "keep_label_index": 0,
                "detect_incorrect_index": 1,
                "keep_confidence": 0.0,
                "min_error_probability": 0.60,
                "max_iterations": 3
            }"#,
        )
        .expect("parse calibrated meta.json");
        let cfg = calibrated.tagger_config();
        assert!((cfg.keep_confidence - 0.0).abs() < 1e-6);
        assert!((cfg.min_error_probability - 0.60).abs() < 1e-6);
        assert_eq!(cfg.max_iterations, 3);
    }
}
