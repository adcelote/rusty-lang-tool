//! Compact contextual bigram reranker for L1 spelling candidates.
//!
//! Reorders the top-5 spelling suggestions using left/right surface-word bigrams and unigram
//! backoff (`lb + rb + 0.25 * u - alpha * rank`). Uses quantized 1-byte log-scores so mobile
//! artifacts stay small while recovering real-word contextual choices (`weil mann arbeiten muss` ->
//! `man`, `thez are` -> `they`, `lejo de` -> `lejos`).

use std::collections::HashMap;

use rlt_ir::SpellLmModel;

use crate::{Diagnostic, Source};

/// Default rank-decay weight balancing dictionary edit/frequency rank against bigram context.
pub const DEFAULT_ALPHA: f32 = 1.0;

/// Maximum number of leading L1 candidates considered for reranking.
const MAX_RERANK_CANDS: usize = 5;

/// Runtime lookup table for contextual L1 spelling reranking.
#[derive(Debug, Clone, Default)]
pub struct SpellLm {
    vocab: HashMap<String, u32>,
    unigrams: Vec<u8>,
    /// Sorted by `(prev_idx, next_idx)` for zero-allocation binary search.
    bigrams: Vec<(u32, u32, u8)>,
}

impl SpellLm {
    /// Construct from a deserialized [`SpellLmModel`].
    #[must_use]
    pub fn new(mut model: SpellLmModel) -> Self {
        model.bigrams.sort_unstable_by_key(|&(a, b, _)| (a, b));
        let vocab = model
            .vocab
            .into_iter()
            .enumerate()
            .map(|(i, w)| (w, u32::try_from(i).unwrap_or(u32::MAX)))
            .collect();
        Self {
            vocab,
            unigrams: model.unigrams,
            bigrams: model.bigrams,
        }
    }

    /// Empty no-op model.
    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    /// Load from an `rkyv`-serialized [`SpellLmModel`].
    ///
    /// # Errors
    /// Returns an error if `bytes` cannot be decoded.
    pub fn from_rkyv_bytes(bytes: &[u8]) -> Result<Self, rkyv::rancor::Error> {
        Ok(Self::new(rlt_ir::deserialize_spell_lm(bytes)?))
    }

    /// Whether the model has no loaded vocabulary/bigrams.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.vocab.is_empty()
    }

    fn uni_score(&self, word_lower: &str) -> (Option<u32>, f32) {
        let Some(&id) = self.vocab.get(word_lower) else {
            return (None, 0.0);
        };
        let q = self.unigrams.get(id as usize).copied().unwrap_or(0);
        (Some(id), f32::from(q) * 0.1)
    }

    fn bi_score(&self, w1: u32, w2: u32) -> f32 {
        self.bigrams
            .binary_search_by_key(&(w1, w2), |&(a, b, _)| (a, b))
            .map_or(0.0, |idx| f32::from(self.bigrams[idx].2) * 0.1)
    }

    /// Rerank L1 spelling diagnostics' top suggestions in place using surrounding word context.
    pub fn rerank_diagnostics(&self, text: &str, diags: &mut [Diagnostic], alpha: f32) {
        if self.is_empty() {
            return;
        }
        for d in diags {
            if d.source != Source::Spelling || d.suggestions.len() < 2 {
                continue;
            }
            let prev_id = prev_word(text, d.span.start)
                .and_then(|w| self.vocab.get(&w.to_lowercase()).copied());
            let next_id = next_word(text, d.span.end)
                .and_then(|w| self.vocab.get(&w.to_lowercase()).copied());
            let orig = text.get(d.span.start..d.span.end).unwrap_or("");
            let orig_fold = fold_diacritics_lower(orig);
            let top1_fold = fold_diacritics_lower(&d.suggestions[0].replacement);
            // When L1's top-1 only restores/adjusts diacritics on the exact same base word
            // (e.g. `medicos` -> `médicos`, `nino` -> `niño`, `Turkin` -> `Türkin`), do not let
            // bigram context replace it with a different stem (`medios`, `sino`, `Turin`).
            let protect_diacritic = !orig.is_empty()
                && top1_fold == orig_fold
                && d.suggestions[0].replacement.to_lowercase() != orig.to_lowercase();
            let n = d.suggestions.len().min(MAX_RERANK_CANDS);
            let mut scored: Vec<(usize, f32)> = (0..n)
                .map(|rank| {
                    let cand = &d.suggestions[rank].replacement;
                    #[allow(clippy::cast_precision_loss)]
                    let rank_pen = alpha * (rank as f32);
                    if protect_diacritic && rank > 0 && fold_diacritics_lower(cand) != orig_fold {
                        return (rank, f32::NEG_INFINITY);
                    }
                    let sc = if cand.contains(' ') {
                        -rank_pen
                    } else {
                        let (cid, u) = self.uni_score(&cand.to_lowercase());
                        let lb = prev_id.zip(cid).map_or(0.0, |(p, c)| self.bi_score(p, c));
                        let rb = cid.zip(next_id).map_or(0.0, |(c, nx)| self.bi_score(c, nx));
                        lb + rb + 0.25 * u - rank_pen
                    };
                    (rank, sc)
                })
                .collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut reordered = Vec::with_capacity(d.suggestions.len());
            for (orig_idx, _) in scored {
                reordered.push(d.suggestions[orig_idx].clone());
            }
            for s in d.suggestions.iter().skip(n) {
                reordered.push(s.clone());
            }
            d.suggestions = reordered;
        }
    }
}

fn fold_diacritics_lower(s: &str) -> String {
    s.chars()
        .flat_map(char::to_lowercase)
        .map(|c| match c {
            'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' => 'a',
            'è' | 'é' | 'ê' | 'ë' => 'e',
            'ì' | 'í' | 'î' | 'ï' => 'i',
            'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' => 'o',
            'ù' | 'ú' | 'û' | 'ü' => 'u',
            'ý' | 'ÿ' => 'y',
            'ñ' => 'n',
            'ç' => 'c',
            other => other,
        })
        .collect()
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn prev_word(text: &str, byte_pos: usize) -> Option<&str> {
    let prefix = text.get(..byte_pos)?;
    let trimmed_end = prefix.trim_end_matches(|c: char| !is_word_char(c));
    if trimmed_end.is_empty() {
        return None;
    }
    let start = trimmed_end
        .rfind(|c: char| !is_word_char(c))
        .map_or(0, |idx| {
            let ch = trimmed_end[idx..].chars().next().unwrap_or(' ');
            idx + ch.len_utf8()
        });
    Some(&trimmed_end[start..])
}

fn next_word(text: &str, byte_pos: usize) -> Option<&str> {
    let suffix = text.get(byte_pos..)?;
    let trimmed_start = suffix.trim_start_matches(|c: char| !is_word_char(c));
    if trimmed_start.is_empty() {
        return None;
    }
    let end = trimmed_start
        .find(|c: char| !is_word_char(c))
        .unwrap_or(trimmed_start.len());
    Some(&trimmed_start[..end])
}

#[cfg(test)]
mod tests {
    use rlt_ir::{SpellLmModel, quantize_ngram_count};

    use super::*;
    use crate::{Span, Suggestion};

    #[test]
    fn reranks_l1_spelling_with_bigram_context() {
        let model = SpellLmModel {
            vocab: vec![
                "weil".to_owned(),
                "man".to_owned(),
                "mann".to_owned(),
                "arbeiten".to_owned(),
            ],
            unigrams: vec![
                quantize_ngram_count(1_000_000),
                quantize_ngram_count(2_000_000),
                quantize_ngram_count(500_000),
                quantize_ngram_count(500_000),
            ],
            bigrams: vec![
                (0, 1, quantize_ngram_count(500_000)), // weil man
                (1, 3, quantize_ngram_count(200_000)), // man arbeiten
                (0, 2, quantize_ngram_count(100)),     // weil mann (rare)
            ],
        };
        let lm = SpellLm::new(model);
        let text = "weil mann arbeiten muss.";
        let mut diags = vec![Diagnostic {
            span: Span { start: 5, end: 9 },
            code: "SPELL".to_owned(),
            message: String::new(),
            suggestions: vec![
                Suggestion {
                    replacement: "Mann".to_owned(),
                },
                Suggestion {
                    replacement: "man".to_owned(),
                },
            ],
            source: Source::Spelling,
            priority: 0,
        }];
        lm.rerank_diagnostics(text, &mut diags, DEFAULT_ALPHA);
        assert_eq!(diags[0].suggestions[0].replacement, "man");
        assert_eq!(diags[0].suggestions[1].replacement, "Mann");
    }

    #[test]
    fn protects_diacritic_only_top1_from_different_stem() {
        let model = SpellLmModel {
            vocab: vec![
                "los".to_owned(),
                "médicos".to_owned(),
                "medios".to_owned(),
                "dicen".to_owned(),
            ],
            unigrams: vec![
                quantize_ngram_count(1_000_000),
                quantize_ngram_count(50_000),
                quantize_ngram_count(500_000),
                quantize_ngram_count(200_000),
            ],
            bigrams: vec![
                (0, 1, quantize_ngram_count(1_000)),   // los médicos (rare)
                (0, 2, quantize_ngram_count(500_000)), // los medios (very common)
                (2, 3, quantize_ngram_count(200_000)), // medios dicen
            ],
        };
        let lm = SpellLm::new(model);
        let text = "los medicos dicen.";
        let mut diags = vec![Diagnostic {
            span: Span { start: 4, end: 11 },
            code: "SPELL".to_owned(),
            message: String::new(),
            suggestions: vec![
                Suggestion {
                    replacement: "médicos".to_owned(),
                },
                Suggestion {
                    replacement: "medios".to_owned(),
                },
            ],
            source: Source::Spelling,
            priority: 0,
        }];
        lm.rerank_diagnostics(text, &mut diags, DEFAULT_ALPHA);
        assert_eq!(diags[0].suggestions[0].replacement, "médicos");
        assert_eq!(diags[0].suggestions[1].replacement, "medios");
    }
}
