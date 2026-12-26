//! LanguageTool's `EnglishChunker` (LT 6.8, `org/languagetool/chunking/EnglishChunker.java`): runs
//! the OpenNLP pipeline on a sentence and maps the chunk tags back onto LanguageTool's tokens.

use crate::ChunkError;
use crate::artifact::{ChunkerData, FORMAT_VERSION, StrTable};
use crate::chunker::Chunker;
use crate::filter::{FilterInput, filter};
use crate::java::{self, JString};
use crate::maxent::GisModel;
use crate::postag::PosTagger;
use crate::tokenizer::Tokenizer;

/// One LanguageTool token of a sentence, as the chunker receives it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LtToken<'a> {
    /// The token text, whitespace tokens included, as LT's tagger returns it (after LT has removed
    /// ignored characters such as soft hyphens).
    pub text: &'a str,
    /// Whether one of the token's readings is tagged `NNS` at chunking time, which is before
    /// disambiguation (`EnglishChunkFilter.hasNounWithPluralReading`, EnglishChunkFilter.java:120-129).
    pub has_nns: bool,
}

/// Every stage of the chunker for one sentence, for testing and debugging.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Analysis<'c> {
    /// OpenNLP's tokens after `cleanZeroWidthWhitespaces` (unpaired surrogates shown as U+FFFD).
    pub onlp_tokens: Vec<String>,
    /// The POS tag of each OpenNLP token.
    pub pos_tags: Vec<&'c str>,
    /// The chunk tag `ChunkerME` gave each OpenNLP token.
    pub raw_chunks: Vec<&'c str>,
    /// The chunk tags of each OpenNLP token after `EnglishChunkFilter`.
    pub filtered: Vec<Vec<&'c str>>,
    /// The chunk tags of each LanguageTool token; empty where LT assigns none.
    pub lt_chunks: Vec<Vec<&'c str>>,
}

/// The English chunker: OpenNLP tokenizer, POS tagger and chunker plus LT's filter and alignment.
#[derive(Debug, Clone)]
pub struct EnglishChunker {
    tokenizer: Tokenizer,
    pos: PosTagger,
    chunker: Chunker,
}

impl EnglishChunker {
    /// Loads a `chunker.rkyv` artifact (any alignment).
    ///
    /// # Errors
    /// When the bytes are not a valid artifact of this format version.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ChunkError> {
        let data = crate::artifact::deserialize_chunker(bytes).map_err(ChunkError::Artifact)?;
        Self::from_data(data)
    }

    /// Builds the chunker from deserialized artifact data.
    ///
    /// # Errors
    /// When the data is of another format version or its models are inconsistent.
    pub fn from_data(data: ChunkerData) -> Result<Self, ChunkError> {
        if data.format != FORMAT_VERSION {
            return Err(ChunkError::Format {
                found: data.format,
                expected: FORMAT_VERSION,
            });
        }
        if data.tag_dict_tags.len() != data.tag_dict_words.len() {
            return Err(ChunkError::Artifact(
                "tag dictionary words and tags differ in length".into(),
            ));
        }
        let tokenizer = Tokenizer::new(
            GisModel::new(data.tokenizer)?,
            data.tokenizer_alnum_optimization,
        );
        let pos = PosTagger::new(
            GisModel::new(data.pos)?,
            data.pos_beam as usize,
            StrTable::new(data.tag_dict_words),
            data.tag_dict_tags,
        );
        let chunker = Chunker::new(GisModel::new(data.chunker)?, data.chunker_beam as usize);
        Ok(Self {
            tokenizer,
            pos,
            chunker,
        })
    }

    /// `EnglishChunker.tokenize` (EnglishChunker.java:113-117) followed by
    /// `cleanZeroWidthWhitespaces` (lines 97-110): the OpenNLP tokens of a sentence.
    #[must_use]
    pub fn tokenize(&self, sentence: &str) -> Vec<String> {
        self.tokenize16(sentence)
            .iter()
            .map(|t| java::lossy(t))
            .collect()
    }

    /// `POSTaggerME.tag`: the POS tag of each token, empty if the beam search fails.
    #[must_use]
    pub fn pos_tag(&self, tokens: &[&str]) -> Vec<&str> {
        let tokens: Vec<JString> = tokens.iter().map(|t| t.encode_utf16().collect()).collect();
        self.pos
            .tag(&tokens)
            .map(|tags| self.pos_names(&tags))
            .unwrap_or_default()
    }

    /// `ChunkerME.chunk`: the raw chunk tag of each token given its POS tag, empty if the beam
    /// search fails.
    #[must_use]
    pub fn chunk_raw(&self, tokens: &[&str], pos_tags: &[&str]) -> Vec<&str> {
        let tokens: Vec<JString> = tokens.iter().map(|t| t.encode_utf16().collect()).collect();
        let tags: Vec<JString> = pos_tags
            .iter()
            .map(|t| t.encode_utf16().collect())
            .collect();
        self.chunker
            .chunk(&tokens, &tags)
            .map(|c| self.chunk_names(&c))
            .unwrap_or_default()
    }

    /// The chunk tags LanguageTool assigns to each token of one sentence (empty where it assigns
    /// none): `EnglishChunker.addChunkTags` (EnglishChunker.java:77-81).
    ///
    /// `tokens` are the sentence's tokens as LT's tagger returns them, whitespace tokens included
    /// and without the sentence-start token, which LT adds only after chunking
    /// (JLanguageTool.java:1802-1811).
    #[must_use]
    pub fn chunk(&self, tokens: &[LtToken<'_>]) -> Vec<Vec<&str>> {
        self.analyze(tokens).lt_chunks
    }

    /// [`Self::chunk`] with every intermediate stage.
    #[must_use]
    pub fn analyze(&self, tokens: &[LtToken<'_>]) -> Analysis<'_> {
        // getSentence (lines 154-160), then the apostrophe OpenNLP expects (line 115).
        let sentence: String = tokens
            .iter()
            .map(|t| t.text)
            .collect::<String>()
            .replace('\u{2019}', "'");
        let onlp = self.tokenize16(&sentence);
        let pos = self.pos.tag(&onlp);
        let chunks = pos.as_ref().and_then(|pos| {
            let pos16: Vec<JString> = pos
                .iter()
                .map(|&t| {
                    self.pos
                        .model
                        .outcome(usize::from(t))
                        .encode_utf16()
                        .collect()
                })
                .collect();
            self.chunker.chunk(&onlp, &pos16)
        });
        let (Some(pos), Some(chunks)) = (pos, chunks) else {
            // Java's `bestSequence` returns null here and `tag`/`chunk` throw; LT then has no
            // chunk tags for the sentence.
            tracing::warn!(tokens = onlp.len(), "beam search found no sequence");
            return Analysis {
                onlp_tokens: onlp.iter().map(|t| java::lossy(t)).collect(),
                pos_tags: Vec::new(),
                raw_chunks: Vec::new(),
                filtered: Vec::new(),
                lt_chunks: vec![Vec::new(); tokens.len()],
            };
        };
        let raw = self.chunk_names(&chunks);
        let aligned = align(tokens, &onlp);
        let input: Vec<FilterInput<'_>> = raw
            .iter()
            .zip(&aligned)
            .map(|(&raw, lt)| FilterInput {
                raw,
                plural: lt.is_some_and(|i| tokens[i].has_nns),
            })
            .collect();
        let filtered = filter(&input);
        // assignChunksToReadings (lines 145-152).
        let mut lt_chunks = vec![Vec::new(); tokens.len()];
        for (tags, lt) in filtered.iter().zip(&aligned) {
            if let Some(i) = *lt {
                lt_chunks[i].clone_from(tags);
            }
        }
        Analysis {
            onlp_tokens: onlp.iter().map(|t| java::lossy(t)).collect(),
            pos_tags: self.pos_names(&pos),
            raw_chunks: raw,
            filtered,
            lt_chunks,
        }
    }

    fn tokenize16(&self, sentence: &str) -> Vec<JString> {
        let d: JString = sentence.encode_utf16().collect();
        let tokens: Vec<&[u16]> = self
            .tokenizer
            .tokenize_pos(&d)
            .into_iter()
            .map(|(s, e)| &d[s..e])
            .collect();
        clean_zero_width_whitespaces(&tokens)
    }

    fn pos_names(&self, tags: &[u16]) -> Vec<&str> {
        tags.iter()
            .map(|&t| self.pos.model.outcome(usize::from(t)))
            .collect()
    }

    fn chunk_names(&self, tags: &[u16]) -> Vec<&str> {
        tags.iter()
            .map(|&t| self.chunker.model.outcome(usize::from(t)))
            .collect()
    }
}

/// `cleanZeroWidthWhitespaces` (EnglishChunker.java:97-110): each token once per piece of
/// `token.split("﻿")`, as an empty token where the piece is empty. Java's `split` drops
/// trailing empty pieces, so a token that is only U+FEFF disappears, and one with U+FEFF inside
/// is kept twice, unchanged.
fn clean_zero_width_whitespaces(tokens: &[&[u16]]) -> Vec<JString> {
    const ZWNBSP: u16 = 0xFEFF;
    let mut clean = Vec::with_capacity(tokens.len());
    for &token in tokens {
        if !token.contains(&ZWNBSP) {
            clean.push(token.to_vec());
            continue;
        }
        let mut pieces: Vec<&[u16]> = token.split(|&c| c == ZWNBSP).collect();
        while pieces.last().is_some_and(|p| p.is_empty()) {
            pieces.pop();
        }
        for piece in pieces {
            clean.push(if piece.is_empty() {
                Vec::new()
            } else {
                token.to_vec()
            });
        }
    }
    clean
}

/// For each OpenNLP token, the LT token with exactly its span, if any:
/// `getTokensWithTokenReadings` with `getAnalyzedTokenReadingsFor` (EnglishChunker.java:129-143,
/// 166-183). Positions count UTF-16 code units with whitespace left out on both sides: LT
/// whitespace tokens are skipped, and OpenNLP tokens have none.
fn align(tokens: &[LtToken<'_>], onlp: &[JString]) -> Vec<Option<usize>> {
    let mut lt_spans: Vec<(usize, usize, usize)> = Vec::with_capacity(tokens.len());
    let mut pos = 0;
    for (i, t) in tokens.iter().enumerate() {
        let text: JString = t.text.encode_utf16().collect();
        if java::trims_to_empty(&text) || (text.len() == 1 && java::is_space_char(text[0])) {
            continue;
        }
        lt_spans.push((pos, pos + text.len(), i));
        pos += text.len();
    }
    let mut out = Vec::with_capacity(onlp.len());
    let mut pos = 0;
    for tok in onlp {
        let (start, end) = (pos, pos + tok.len());
        // Skipped tokens are never empty, so starts increase strictly and the first match is the
        // only one.
        let hit = lt_spans
            .binary_search_by_key(&start, |&(s, _, _)| s)
            .ok()
            .filter(|&k| lt_spans[k].1 == end)
            .map(|k| lt_spans[k].2);
        out.push(hit);
        pos = end;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn units(s: &str) -> JString {
        s.encode_utf16().collect()
    }

    fn lt<'a>(texts: &[&'a str]) -> Vec<LtToken<'a>> {
        texts
            .iter()
            .map(|&text| LtToken {
                text,
                has_nns: false,
            })
            .collect()
    }

    #[test]
    fn zero_width_spaces_follow_java_split() {
        let a = units("a");
        let only = units("\u{FEFF}");
        let inner = units("a\u{FEFF}b");
        let lead = units("\u{FEFF}a");
        let trail = units("a\u{FEFF}");
        let tokens: Vec<&[u16]> = vec![&a, &only, &inner, &lead, &trail];
        assert_eq!(
            clean_zero_width_whitespaces(&tokens),
            [a.clone(), inner.clone(), inner, Vec::new(), lead, trail]
        );
    }

    #[test]
    fn aligns_exact_spans_only() {
        // LT: "I" "'ll" " " "go" "\u{A0}" "150" "," "000"; OpenNLP: "I" "'" "ll" "go" "150,000".
        let tokens = lt(&["I", "'ll", " ", "go", "\u{A0}", "150", ",", "000"]);
        let onlp: Vec<JString> = ["I", "'", "ll", "go", "150,000"].map(units).to_vec();
        assert_eq!(align(&tokens, &onlp), [Some(0), None, None, Some(3), None]);
    }

    #[test]
    fn length_counts_utf16_code_units() {
        // "😀" is two code units on both sides, so "x" after it still aligns.
        let tokens = lt(&["\u{1F600}", " ", "x"]);
        let onlp: Vec<JString> = ["\u{1F600}", "x"].map(units).to_vec();
        assert_eq!(align(&tokens, &onlp), [Some(0), Some(2)]);
    }
}
