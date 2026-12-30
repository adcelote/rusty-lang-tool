//! The POS tagger: an FST mapping each (lower-cased) surface form to its morphological analyses.
//!
//! Artifact layout: an `fst::Map<word → entry index>` plus an rkyv side-table of analyses (the fst
//! can only store a `u64` value, so it stores an index into the table). A word's analyses are the
//! set of `(lemma, tag)` pairs LanguageTool's dictionary records for it — e.g. `left → {(leave,VBD),
//! (leave,VBN), (left,JJ), (left,NN)}`. The same artifact backs `is_known` (membership) and tagging.
//!
//! Lemmas and tags are **interned**: the side-table stores `(lemma_index, tag_index)` `u32` pairs into
//! two string tables, not the strings themselves. A rich morphology repeats the same few hundred tags
//! and a base lemma across all its inflections, so interning shrinks the artifact dramatically (German:
//! 5M analyses, ~239 MB → tens of MB) without changing the runtime API.
//!
//! The offline build (`build_artifact`) is fed by the P1 bootstrap (nlprule's tags) and, later, the
//! AGID/Moby dictionary build.

use std::collections::BTreeMap;

use fst::{Map, MapBuilder};
use rkyv::{Archive, Deserialize, Serialize};

use rlt_core::{Token, push_unique};

/// One morphological analysis of a word: its base form and POS tag (LT tagset).
#[derive(Debug, Clone, Archive, Serialize, Deserialize, serde::Serialize, serde::Deserialize)]
pub struct WordData {
    /// Base form.
    pub lemma: String,
    /// POS tag (LT/Penn tagset, e.g. `VBD`, `NN`, `PRP$`).
    pub tag: String,
}

/// The serialized tagger artifact: the fst bytes + interned lemma/tag tables + the per-word analysis
/// table of `(lemma_index, tag_index)` pairs.
#[derive(Debug, Archive, Serialize, Deserialize)]
struct TaggerData {
    /// Serialized `fst::Map` bytes: surface → index into `entries`.
    fst_bytes: Vec<u8>,
    /// Distinct lemmas; indexed by the first element of each `entries` pair.
    lemmas: Vec<String>,
    /// Distinct tags; indexed by the second element of each `entries` pair.
    tags: Vec<String>,
    /// `entries[i]` = the `(lemma_index, tag_index)` analyses for the word whose fst value is `i`.
    entries: Vec<Vec<(u32, u32)>>,
}

/// Magic header prefixing compact v2 tagger artifacts (`RLTG2\0\0\0`).
/// Artifacts without `RLTG2` or `RLTG3` fall back to the legacy v1 rkyv layout (`TaggerData`).
const V2_MAGIC: &[u8; 8] = b"RLTG2\0\0\0";

/// Magic header prefixing compact v3 tagger artifacts (`RLTG3\0\0\0`), usually wrapped inside
/// [`rlt_ir::GZIP_MAGIC`]. Extends v2 by also run-length grouping consecutive same-lemma pairs
/// inside `multi_pairs` into `(lemma_id, tagset_id)` entries referencing the shared `tagsets` table.
const V3_MAGIC: &[u8; 8] = b"RLTG3\0\0\0";

/// The compact v2/v3 serialized tagger artifact:
///
/// - **Single-lemma words** (94–99.5% of entries in DE/EN/ES) store `(lemma_id, tagset_id)`
///   directly in the `fst::Map` `u64` value as `((lemma_id as u64) << tagset_bits) | (tagset_id + 1)`.
///   Because neighboring surface forms in a minimized FST share prefixes and often share the same
///   `lemma_id`, the FST absorbs the high bits nearly for free and eliminates the per-word side-table.
/// - **Multi-lemma words** (≥ 2 distinct lemmas) store `(multi_idx << tagset_bits) | 0` in the FST:
///   in v2 `multi_pairs` holds raw `(lemma_id, tag_id)` pairs; in v3 it holds order-preserving
///   run-length `(lemma_id, tagset_id)` pairs referencing `tagset_offsets`/`tagset_tags`.
#[derive(Debug, Archive, Serialize, Deserialize)]
struct TaggerDataV2 {
    /// Serialized `fst::Map` bytes mapping surface form → packed entry value.
    fst_bytes: Vec<u8>,
    /// Concatenated UTF-8 lemma strings, indexed by `lemma_offsets`.
    lemma_bytes: Vec<u8>,
    /// CSR offsets into `lemma_bytes` (`lemmas.len() + 1` entries).
    lemma_offsets: Vec<u32>,
    /// Concatenated UTF-8 tag strings, indexed by `tag_offsets`.
    tag_bytes: Vec<u8>,
    /// CSR offsets into `tag_bytes` (`tags.len() + 1` entries).
    tag_offsets: Vec<u32>,
    /// CSR offsets into `tagset_tags` (`tagsets.len() + 1` entries).
    tagset_offsets: Vec<u32>,
    /// Interned ordered tag sequences (each element is a `tag_id` index into `tag_offsets`).
    tagset_tags: Vec<u32>,
    /// Bit width of the low tagset field in FST values (`tagset_id + 1`, with `0` marking multi).
    tagset_bits: u8,
    /// CSR offsets into `multi_pairs` (`multi_entries.len() + 1` entries).
    multi_offsets: Vec<u32>,
    /// Flattened pairs for words with ≥ 2 distinct lemmas: `(lemma_id, tag_id)` in v2, or
    /// `(lemma_id, tagset_id)` in v3 (always in exact original analysis order).
    multi_pairs: Vec<(u32, u32)>,
}

/// Errors loading or building the tagger.
#[derive(Debug, thiserror::Error)]
pub enum TaggerError {
    /// The rkyv side-table could not be deserialized.
    #[error("tagger artifact: {0}")]
    Rkyv(String),
    /// The fst bytes are not a valid finite-state map.
    #[error("tagger fst: {0}")]
    Fst(String),
    /// An analysis points past the lemma or tag table.
    #[error("tagger artifact: {0}")]
    Invalid(String),
}

/// Decoded side-table storage for [`Tagger`]: compact v2/v3 or legacy v1.
enum EntryStore {
    /// Legacy v1 CSR `(lemma_id, tag_id)` pairs indexed by the raw FST value.
    V1 {
        entry_offsets: Vec<u32>,
        entry_pairs: Vec<(u32, u32)>,
    },
    /// Compact v2/v3: single-lemma entries live directly in the FST value, referencing interned
    /// ordered `tagset` slices; multi-lemma entries live in `multi_*`.
    V2 {
        tagset_offsets: Vec<u32>,
        tagset_tags: Vec<u32>,
        tagset_bits: u8,
        tagset_mask: u64,
        multi_offsets: Vec<u32>,
        multi_pairs: Vec<(u32, u32)>,
        multi_uses_tagsets: bool,
    },
}

/// A loaded POS tagger, packed in flat CSR arrays to avoid per-word heap allocations.
pub struct Tagger {
    fst: Map<Vec<u8>>,
    lemma_data: String,
    lemma_offsets: Vec<u32>,
    tags: Vec<Box<str>>,
    store: EntryStore,
}

#[derive(Clone, Copy)]
enum DecodedEntry<'a> {
    Single { lemma_id: u32, tag_ids: &'a [u32] },
    Pairs(&'a [(u32, u32)]),
    MultiTagsets(&'a [(u32, u32)]),
}

impl Tagger {
    /// Load from the artifact bytes (native + wasm). Accepts gzip-wrapped or raw `RLTG3`, `RLTG2`,
    /// and legacy v1 artifacts.
    ///
    /// # Errors
    /// Returns [`TaggerError`] if the artifact or its embedded fst is malformed.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, TaggerError> {
        let decompressed =
            rlt_ir::unwrap_gzip(bytes).map_err(|e| TaggerError::Rkyv(e.to_string()))?;
        let inner = decompressed.as_deref().unwrap_or(bytes);
        if let Some(rest) = inner.strip_prefix(V3_MAGIC) {
            Self::from_bytes_v2_or_v3(rest, true)
        } else if let Some(rest) = inner.strip_prefix(V2_MAGIC) {
            Self::from_bytes_v2_or_v3(rest, false)
        } else {
            Self::from_bytes_v1(inner)
        }
    }

    fn from_bytes_v1(bytes: &[u8]) -> Result<Self, TaggerError> {
        let aligned_buf;
        let aligned = if bytes.as_ptr().align_offset(16) == 0 {
            bytes
        } else {
            aligned_buf = rlt_ir::align_bytes(bytes);
            &aligned_buf
        };
        // `aligned` is 16-byte aligned (verified above or copied via `rlt_ir::align_bytes`).
        // nosemgrep: use-rlt-ir-align-bytes
        let data = rkyv::access::<ArchivedTaggerData, rkyv::rancor::Error>(aligned)
            .map_err(|e| TaggerError::Rkyv(e.to_string()))?;
        let fst = Map::new(data.fst_bytes.as_slice().to_vec())
            .map_err(|e| TaggerError::Fst(e.to_string()))?;
        // `Map::new` checks only the header and footer; fst decodes nodes on lookup and panics on a
        // malformed one (an integer underflow in `Node::new` found by the `tagger_load` fuzz target).
        // Its CRC32 rejects any corrupted fst; about 0.1 ms on the 1 MB English fst (2026-11-23).
        // A crafted fst with a matching checksum can still panic fst on lookup: the manifest's
        // SHA-256 of every artifact is what keeps those out.
        fst.as_fst()
            .verify()
            .map_err(|e| TaggerError::Fst(format!("checksum: {e}")))?;

        let lemmas_bytes: usize = data.lemmas.iter().map(|s| s.len()).sum();
        let mut lemma_data = String::with_capacity(lemmas_bytes);
        let mut lemma_offsets = Vec::with_capacity(data.lemmas.len() + 1);
        lemma_offsets.push(0);
        for s in data.lemmas.iter() {
            lemma_data.push_str(s.as_str());
            let end = u32::try_from(lemma_data.len()).map_err(|_| {
                TaggerError::Invalid(format!(
                    "lemma byte table exceeds u32 ({})",
                    lemma_data.len()
                ))
            })?;
            lemma_offsets.push(end);
        }

        let tags: Vec<Box<str>> = data
            .tags
            .iter()
            .map(|s| Box::<str>::from(s.as_str()))
            .collect();
        let (lemmas_len, tags_len) = (data.lemmas.len(), tags.len());

        let total_pairs: usize = data.entries.iter().map(rkyv::vec::ArchivedVec::len).sum();
        let mut entry_offsets = Vec::with_capacity(data.entries.len() + 1);
        let mut entry_pairs = Vec::with_capacity(total_pairs);
        entry_offsets.push(0);
        for (i, analyses) in data.entries.iter().enumerate() {
            for pair in analyses.iter() {
                let li = pair.0.to_native();
                let ti = pair.1.to_native();
                // rkyv checks the layout, not that the indices point into the tables: an out-of-range
                // one would panic on every lookup of its word. Check them once here, so a bad artifact
                // fails to load instead.
                if li as usize >= lemmas_len || ti as usize >= tags_len {
                    return Err(TaggerError::Invalid(format!(
                        "entry {i} names lemma {li} and tag {ti}, but there are {lemmas_len} lemmas and {tags_len} tags"
                    )));
                }
                entry_pairs.push((li, ti));
            }
            let end = u32::try_from(entry_pairs.len()).map_err(|_| {
                TaggerError::Invalid(format!(
                    "entry pair table exceeds u32 ({})",
                    entry_pairs.len()
                ))
            })?;
            entry_offsets.push(end);
        }

        Ok(Self {
            fst,
            lemma_data,
            lemma_offsets,
            tags,
            store: EntryStore::V1 {
                entry_offsets,
                entry_pairs,
            },
        })
    }

    fn validate_offsets(
        offsets: &[rkyv::rend::u32_le],
        data_len: usize,
        name: &str,
    ) -> Result<Vec<u32>, TaggerError> {
        let mut out = Vec::with_capacity(offsets.len());
        let mut prev = 0u32;
        for (i, off) in offsets.iter().enumerate() {
            let v = off.to_native();
            if i == 0 && v != 0 {
                return Err(TaggerError::Invalid(format!("{name}[0] = {v}, expected 0")));
            }
            if v < prev || v as usize > data_len {
                return Err(TaggerError::Invalid(format!(
                    "{name}[{i}] = {v} out of order or past {data_len}"
                )));
            }
            prev = v;
            out.push(v);
        }
        if out.is_empty() {
            return Err(TaggerError::Invalid(format!("{name} is empty")));
        }
        if prev as usize != data_len {
            return Err(TaggerError::Invalid(format!(
                "{name} ends at {prev}, expected {data_len}"
            )));
        }
        Ok(out)
    }

    fn from_bytes_v2_or_v3(bytes: &[u8], multi_uses_tagsets: bool) -> Result<Self, TaggerError> {
        let aligned_buf;
        let aligned = if bytes.as_ptr().align_offset(16) == 0 {
            bytes
        } else {
            aligned_buf = rlt_ir::align_bytes(bytes);
            &aligned_buf
        };
        // `aligned` is 16-byte aligned (verified above or copied via `rlt_ir::align_bytes`).
        // nosemgrep: use-rlt-ir-align-bytes
        let data = rkyv::access::<ArchivedTaggerDataV2, rkyv::rancor::Error>(aligned)
            .map_err(|e| TaggerError::Rkyv(e.to_string()))?;
        let fst = Map::new(data.fst_bytes.as_slice().to_vec())
            .map_err(|e| TaggerError::Fst(e.to_string()))?;
        fst.as_fst()
            .verify()
            .map_err(|e| TaggerError::Fst(format!("checksum: {e}")))?;

        let lemma_raw = data.lemma_bytes.as_slice();
        let lemma_offsets = Self::validate_offsets(
            data.lemma_offsets.as_slice(),
            lemma_raw.len(),
            "lemma_offsets",
        )?;
        let lemma_data = String::from_utf8(lemma_raw.to_vec())
            .map_err(|e| TaggerError::Invalid(format!("lemma_bytes UTF-8: {e}")))?;
        for w in lemma_offsets.windows(2) {
            if lemma_data.get(w[0] as usize..w[1] as usize).is_none() {
                return Err(TaggerError::Invalid(
                    "lemma_offsets splits UTF-8 codepoint".to_owned(),
                ));
            }
        }
        let lemmas_len = lemma_offsets.len() - 1;

        let tag_raw = data.tag_bytes.as_slice();
        let tag_offsets =
            Self::validate_offsets(data.tag_offsets.as_slice(), tag_raw.len(), "tag_offsets")?;
        let tag_str = std::str::from_utf8(tag_raw)
            .map_err(|e| TaggerError::Invalid(format!("tag_bytes UTF-8: {e}")))?;
        let mut tags = Vec::with_capacity(tag_offsets.len() - 1);
        for w in tag_offsets.windows(2) {
            let s = tag_str
                .get(w[0] as usize..w[1] as usize)
                .ok_or_else(|| TaggerError::Invalid("tag_offsets splits UTF-8".to_owned()))?;
            tags.push(Box::<str>::from(s));
        }
        let tags_len = tags.len();

        let tagset_raw = data.tagset_tags.as_slice();
        let tagset_offsets = Self::validate_offsets(
            data.tagset_offsets.as_slice(),
            tagset_raw.len(),
            "tagset_offsets",
        )?;
        let mut tagset_tags = Vec::with_capacity(tagset_raw.len());
        for &ti in tagset_raw {
            let ti = ti.to_native();
            if ti as usize >= tags_len {
                return Err(TaggerError::Invalid(format!(
                    "tagset tag {ti} >= {tags_len} tags"
                )));
            }
            tagset_tags.push(ti);
        }

        let tagset_bits = data.tagset_bits;
        if tagset_bits == 0 || tagset_bits >= 64 {
            return Err(TaggerError::Invalid(format!(
                "invalid tagset_bits {tagset_bits}"
            )));
        }
        let tagset_mask = (1u64 << tagset_bits) - 1;

        let multi_raw = data.multi_pairs.as_slice();
        let multi_offsets = Self::validate_offsets(
            data.multi_offsets.as_slice(),
            multi_raw.len(),
            "multi_offsets",
        )?;
        let tagsets_len = tagset_offsets.len() - 1;
        let second_limit = if multi_uses_tagsets {
            tagsets_len
        } else {
            tags_len
        };
        let multi_pairs = Self::validate_pairs(multi_raw, lemmas_len, second_limit)?;

        Ok(Self {
            fst,
            lemma_data,
            lemma_offsets,
            tags,
            store: EntryStore::V2 {
                tagset_offsets,
                tagset_tags,
                tagset_bits,
                tagset_mask,
                multi_offsets,
                multi_pairs,
                multi_uses_tagsets,
            },
        })
    }

    fn validate_pairs(
        raw: &[rkyv::tuple::ArchivedTuple2<rkyv::rend::u32_le, rkyv::rend::u32_le>],
        lemmas_len: usize,
        second_limit: usize,
    ) -> Result<Vec<(u32, u32)>, TaggerError> {
        let mut out = Vec::with_capacity(raw.len());
        for pair in raw {
            let li = pair.0.to_native();
            let ti = pair.1.to_native();
            if li as usize >= lemmas_len || ti as usize >= second_limit {
                return Err(TaggerError::Invalid(format!(
                    "multi pair ({li}, {ti}) out of bounds ({lemmas_len} lemmas, {second_limit} limit)"
                )));
            }
            out.push((li, ti));
        }
        Ok(out)
    }

    #[inline]
    fn lemma(&self, li: u32) -> &str {
        let i = li as usize;
        let start = self.lemma_offsets[i] as usize;
        let end = self.lemma_offsets[i + 1] as usize;
        &self.lemma_data[start..end]
    }

    #[inline]
    fn decode_value(&self, val: u64) -> Option<DecodedEntry<'_>> {
        match &self.store {
            EntryStore::V1 {
                entry_offsets,
                entry_pairs,
            } => {
                let idx = usize::try_from(val).ok()?;
                let start = *entry_offsets.get(idx)? as usize;
                let end = *entry_offsets.get(idx + 1)? as usize;
                Some(DecodedEntry::Pairs(entry_pairs.get(start..end)?))
            }
            EntryStore::V2 {
                tagset_offsets,
                tagset_tags,
                tagset_bits,
                tagset_mask,
                multi_offsets,
                multi_pairs,
                multi_uses_tagsets,
            } => {
                let low = val & *tagset_mask;
                let high = val >> *tagset_bits;
                if low == 0 {
                    let idx = usize::try_from(high).ok()?;
                    let start = *multi_offsets.get(idx)? as usize;
                    let end = *multi_offsets.get(idx + 1)? as usize;
                    let slice = multi_pairs.get(start..end)?;
                    if *multi_uses_tagsets {
                        Some(DecodedEntry::MultiTagsets(slice))
                    } else {
                        Some(DecodedEntry::Pairs(slice))
                    }
                } else {
                    let lemma_id = u32::try_from(high).ok()?;
                    if (lemma_id as usize) + 1 >= self.lemma_offsets.len() {
                        return None;
                    }
                    let ts_idx = usize::try_from(low - 1).ok()?;
                    let start = *tagset_offsets.get(ts_idx)? as usize;
                    let end = *tagset_offsets.get(ts_idx + 1)? as usize;
                    Some(DecodedEntry::Single {
                        lemma_id,
                        tag_ids: tagset_tags.get(start..end)?,
                    })
                }
            }
        }
    }

    /// The FST value for `word` — exact match first, then a lower-cased fallback (so sentence-
    /// initial capitalization still resolves). `None` if the word is unknown.
    fn lookup_value(&self, word: &str) -> Option<u64> {
        self.fst
            .get(word.as_bytes())
            .or_else(|| self.fst.get(word.to_lowercase().as_bytes()))
    }

    fn tagset_slice(&self, ts_id: u32) -> &[u32] {
        let EntryStore::V2 {
            tagset_offsets,
            tagset_tags,
            ..
        } = &self.store
        else {
            return &[];
        };
        let i = ts_id as usize;
        let start = tagset_offsets[i] as usize;
        let end = tagset_offsets[i + 1] as usize;
        &tagset_tags[start..end]
    }

    fn push_entry(&self, entry: DecodedEntry<'_>, token: &mut Token) -> bool {
        match entry {
            DecodedEntry::Single { lemma_id, tag_ids } => {
                for &ti in tag_ids {
                    push_unique(&mut token.tags, &self.tags[ti as usize]);
                }
                if !tag_ids.is_empty() {
                    push_unique(&mut token.lemmas, self.lemma(lemma_id));
                }
                !tag_ids.is_empty()
            }
            DecodedEntry::Pairs(pairs) => {
                for &(li, ti) in pairs {
                    push_unique(&mut token.tags, &self.tags[ti as usize]);
                    push_unique(&mut token.lemmas, self.lemma(li));
                }
                !pairs.is_empty()
            }
            DecodedEntry::MultiTagsets(runs) => {
                let mut any = false;
                for &(li, ts_id) in runs {
                    let tag_ids = self.tagset_slice(ts_id);
                    for &ti in tag_ids {
                        push_unique(&mut token.tags, &self.tags[ti as usize]);
                    }
                    if !tag_ids.is_empty() {
                        push_unique(&mut token.lemmas, self.lemma(li));
                        any = true;
                    }
                }
                any
            }
        }
    }

    fn collect_entry(&self, entry: DecodedEntry<'_>) -> Vec<WordData> {
        match entry {
            DecodedEntry::Single { lemma_id, tag_ids } => {
                let lemma = self.lemma(lemma_id);
                tag_ids
                    .iter()
                    .map(|&ti| WordData {
                        lemma: lemma.to_owned(),
                        tag: self.tags[ti as usize].to_string(),
                    })
                    .collect()
            }
            DecodedEntry::Pairs(pairs) => pairs
                .iter()
                .map(|&(li, ti)| WordData {
                    lemma: self.lemma(li).to_owned(),
                    tag: self.tags[ti as usize].to_string(),
                })
                .collect(),
            DecodedEntry::MultiTagsets(runs) => {
                let mut out = Vec::new();
                for &(li, ts_id) in runs {
                    let lemma = self.lemma(li);
                    for &ti in self.tagset_slice(ts_id) {
                        out.push(WordData {
                            lemma: lemma.to_owned(),
                            tag: self.tags[ti as usize].to_string(),
                        });
                    }
                }
                out
            }
        }
    }

    /// The analyses for `word` as owned `(lemma, tag)` pairs (resolving the interned indices). `None`
    /// if unknown. Not the hot path — [`tag_token`](Self::tag_token) writes directly without allocating.
    #[must_use]
    pub fn analyses(&self, word: &str) -> Option<Vec<WordData>> {
        let entry = self.decode_value(self.lookup_value(word)?)?;
        Some(self.collect_entry(entry))
    }

    /// Whether `word` is in the lexicon (the L1 spelling membership oracle).
    #[must_use]
    pub fn is_known(&self, word: &str) -> bool {
        self.lookup_value(word).is_some()
    }

    /// Whether `word` itself, without the lower-case fallback, has an analysis.
    #[must_use]
    pub fn is_known_exact(&self, word: &str) -> bool {
        self.fst.get(word.as_bytes()).is_some()
    }

    /// The analyses of exactly `word` (no lower-case fallback), in dictionary order; empty if none.
    #[must_use]
    pub fn analyses_exact(&self, word: &str) -> Vec<WordData> {
        self.fst
            .get(word.as_bytes())
            .and_then(|v| self.decode_value(v))
            .map(|e| self.collect_entry(e))
            .unwrap_or_default()
    }

    /// Add the analyses of exactly `key` (no lower-case fallback) to `token`; whether it had any.
    pub fn tag_token_exact(&self, token: &mut Token, key: &str) -> bool {
        self.fst
            .get(key.as_bytes())
            .and_then(|v| self.decode_value(v))
            .is_some_and(|e| self.push_entry(e, token))
    }

    /// Fill `token.tags` and `token.lemmas` from its analyses (deduplicated, order-preserving —
    /// matching the vendored engine's behaviour). Resolves interned indices in place.
    pub fn tag_token(&self, token: &mut Token) {
        if let Some(entry) = self
            .lookup_value(&token.text)
            .and_then(|v| self.decode_value(v))
        {
            self.push_entry(entry, token);
        }
    }

    /// Tag `token` from the lexicon entry for `key` — the surface form after the engine's
    /// normalization (e.g. Arabic tashkeel stripped), so a vocalized word resolves to its unvocalized
    /// dict entry while `token.text`/`span` keep the original marked bytes.
    pub fn tag_token_as(&self, token: &mut Token, key: &str) {
        if let Some(entry) = self.lookup_value(key).and_then(|v| self.decode_value(v)) {
            self.push_entry(entry, token);
        }
    }
}

/// Build the tagger artifact from `(inflected, lemma, tag)` triples — LanguageTool's morfologik
/// dictionary format (as produced by `remap.awk` over AGID, plus the `added.txt`/`removed.txt`
/// supplements). Groups by the **case-sensitive** inflected surface (LT's dictionary is case-
/// sensitive — `US`/NNP vs `us`/PRP — and the engine's lookup supplies the lower-case fallback),
/// deduplicating repeated analyses while preserving first-seen order.
///
/// # Errors
/// Returns [`TaggerError`] if the fst cannot be built or the side-table cannot be serialized.
pub fn build_from_triples<I>(triples: I) -> Result<Vec<u8>, TaggerError>
where
    I: IntoIterator<Item = (String, String, String)>,
{
    let mut words: BTreeMap<String, Vec<WordData>> = BTreeMap::new();
    for (inflected, lemma, tag) in triples {
        if inflected.is_empty() || tag.is_empty() {
            continue;
        }
        let entry = words.entry(inflected).or_default();
        if !entry.iter().any(|w| w.lemma == lemma && w.tag == tag) {
            entry.push(WordData { lemma, tag });
        }
    }
    build_artifact(&words)
}

enum PendingEntry {
    Single { lemma_id: u32, raw_ts: usize },
    Multi(usize),
}

fn build_fst_v2(
    pending: Vec<(&[u8], PendingEntry)>,
    remap: &[usize],
    tagset_bits: u8,
) -> Result<Vec<u8>, TaggerError> {
    let mut builder = MapBuilder::memory();
    for (key, pe) in pending {
        let val = match pe {
            PendingEntry::Single { lemma_id, raw_ts } => {
                let ts_id = remap[raw_ts] as u64 + 1;
                let high = (u64::from(lemma_id))
                    .checked_shl(u32::from(tagset_bits))
                    .ok_or_else(|| {
                        TaggerError::Invalid("lemma_id overflows FST value".to_owned())
                    })?;
                if (high >> u32::from(tagset_bits)) != u64::from(lemma_id) {
                    return Err(TaggerError::Invalid(
                        "lemma_id overflows FST value bits".to_owned(),
                    ));
                }
                high | ts_id
            }
            PendingEntry::Multi(multi_idx) => {
                let idx = multi_idx as u64;
                let high = idx.checked_shl(u32::from(tagset_bits)).ok_or_else(|| {
                    TaggerError::Invalid("multi_idx overflows FST value".to_owned())
                })?;
                if (high >> u32::from(tagset_bits)) != idx {
                    return Err(TaggerError::Invalid(
                        "multi_idx overflows FST value bits".to_owned(),
                    ));
                }
                high
            }
        };
        builder
            .insert(key, val)
            .map_err(|e| TaggerError::Fst(e.to_string()))?;
    }
    builder
        .into_inner()
        .map_err(|e| TaggerError::Fst(e.to_string()))
}

fn push_interned_str(
    bytes: &mut Vec<u8>,
    offsets: &mut Vec<u32>,
    s: &str,
    kind: &str,
) -> Result<(), TaggerError> {
    bytes.extend_from_slice(s.as_bytes());
    let end = u32::try_from(bytes.len())
        .map_err(|_| TaggerError::Invalid(format!("{kind} byte table exceeds u32")))?;
    offsets.push(end);
    Ok(())
}

struct PackedTagsets {
    remap: Vec<usize>,
    offsets: Vec<u32>,
    tags: Vec<u32>,
    bits: u8,
}

fn sort_tagsets_by_freq(
    tagsets: &[Vec<u32>],
    tagset_counts: &[usize],
) -> Result<PackedTagsets, TaggerError> {
    let mut order: Vec<usize> = (0..tagsets.len()).collect();
    order.sort_by(|&a, &b| tagset_counts[b].cmp(&tagset_counts[a]).then(a.cmp(&b)));
    let mut remap: Vec<usize> = vec![0; tagsets.len()];
    let mut offsets: Vec<u32> = vec![0];
    let mut tags: Vec<u32> = Vec::new();
    for (new_id, &old_id) in order.iter().enumerate() {
        remap[old_id] = new_id;
        tags.extend_from_slice(&tagsets[old_id]);
        let end = u32::try_from(tags.len())
            .map_err(|_| TaggerError::Invalid("tagset table exceeds u32".to_owned()))?;
        offsets.push(end);
    }
    // Low field encodes `0` = multi, `1..=tagsets.len()` = single tagset.
    let bits =
        u8::try_from((u64::BITS - (tagsets.len() as u64).leading_zeros()).max(1)).expect("<= 64");
    if bits >= 64 {
        return Err(TaggerError::Invalid(format!(
            "too many distinct tagsets ({})",
            tagsets.len()
        )));
    }
    Ok(PackedTagsets {
        remap,
        offsets,
        tags,
        bits,
    })
}

fn push_multi_runs(
    entry: &[(u32, u32)],
    intern_tagset: &mut impl FnMut(Vec<u32>) -> usize,
    multi_offsets: &mut Vec<u32>,
    multi_pairs: &mut Vec<(u32, u32)>,
) -> Result<usize, TaggerError> {
    let multi_idx = multi_offsets.len() - 1;
    let mut i = 0;
    while i < entry.len() {
        let li = entry[i].0;
        let mut tseq = vec![entry[i].1];
        i += 1;
        while i < entry.len() && entry[i].0 == li {
            tseq.push(entry[i].1);
            i += 1;
        }
        let raw_ts = u32::try_from(intern_tagset(tseq))
            .map_err(|_| TaggerError::Invalid("tagset id exceeds u32".to_owned()))?;
        multi_pairs.push((li, raw_ts));
    }
    let end = u32::try_from(multi_pairs.len())
        .map_err(|_| TaggerError::Invalid("multi pair table exceeds u32".to_owned()))?;
    multi_offsets.push(end);
    Ok(multi_idx)
}

/// Build the tagger artifact bytes in the compact v3 (`RLTG3` + `RLGZ1`) format from a word →
/// analyses map (offline). The `BTreeMap` gives the sorted key order the fst requires; keys are
/// used verbatim (case-sensitive).
///
/// # Errors
/// Returns [`TaggerError`] if the fst cannot be built, an offset overflows `u32`, or the side-table
/// cannot be serialized.
///
/// # Panics
/// Panics if the dictionary interns more than `u32::MAX` (~4 billion) distinct lemmas or tags — far
/// beyond any real morphology (the largest, Russian, has ~7M triples).
pub fn build_artifact(words: &BTreeMap<String, Vec<WordData>>) -> Result<Vec<u8>, TaggerError> {
    use std::collections::HashMap;

    let mut lemma_ids: HashMap<&str, u32> = HashMap::new();
    let mut tag_ids: HashMap<&str, u32> = HashMap::new();
    let mut lemma_bytes: Vec<u8> = Vec::new();
    let mut lemma_offsets: Vec<u32> = vec![0];
    let mut tag_bytes: Vec<u8> = Vec::new();
    let mut tag_offsets: Vec<u32> = vec![0];

    let mut tagset_ids: HashMap<Vec<u32>, usize> = HashMap::new();
    let mut tagsets: Vec<Vec<u32>> = Vec::new();
    let mut tagset_counts: Vec<usize> = Vec::new();
    let mut multi_offsets: Vec<u32> = vec![0];
    let mut multi_pairs: Vec<(u32, u32)> = Vec::new();
    let mut pending: Vec<(&[u8], PendingEntry)> = Vec::with_capacity(words.len());

    for (word, analyses) in words {
        let mut entry: Vec<(u32, u32)> = Vec::with_capacity(analyses.len());
        let mut first_lemma: Option<u32> = None;
        let mut single_lemma = true;

        for wd in analyses {
            let li = if let Some(&id) = lemma_ids.get(wd.lemma.as_str()) {
                id
            } else {
                let id = u32::try_from(lemma_offsets.len() - 1).expect("< 4B lemmas");
                push_interned_str(&mut lemma_bytes, &mut lemma_offsets, &wd.lemma, "lemma")?;
                lemma_ids.insert(wd.lemma.as_str(), id);
                id
            };
            let ti = if let Some(&id) = tag_ids.get(wd.tag.as_str()) {
                id
            } else {
                let id = u32::try_from(tag_offsets.len() - 1).expect("< 4B tags");
                push_interned_str(&mut tag_bytes, &mut tag_offsets, &wd.tag, "tag")?;
                tag_ids.insert(wd.tag.as_str(), id);
                id
            };
            match first_lemma {
                None => first_lemma = Some(li),
                Some(fl) if fl != li => single_lemma = false,
                Some(_) => {}
            }
            entry.push((li, ti));
        }

        let mut intern_tagset = |tseq: Vec<u32>| -> usize {
            if let Some(&id) = tagset_ids.get(&tseq) {
                tagset_counts[id] += 1;
                id
            } else {
                let id = tagsets.len();
                tagsets.push(tseq.clone());
                tagset_counts.push(1);
                tagset_ids.insert(tseq, id);
                id
            }
        };

        let pe = if let (true, Some(lemma_id)) = (single_lemma, first_lemma) {
            let tseq: Vec<u32> = entry.iter().map(|&(_, ti)| ti).collect();
            let raw_ts = intern_tagset(tseq);
            PendingEntry::Single { lemma_id, raw_ts }
        } else {
            // Order-preserving run-length grouping of consecutive same-lemma pairs.
            let multi_idx = push_multi_runs(
                &entry,
                &mut intern_tagset,
                &mut multi_offsets,
                &mut multi_pairs,
            )?;
            PendingEntry::Multi(multi_idx)
        };
        pending.push((word.as_bytes(), pe));
    }

    let ts = sort_tagsets_by_freq(&tagsets, &tagset_counts)?;
    for pair in &mut multi_pairs {
        pair.1 = u32::try_from(ts.remap[pair.1 as usize])
            .map_err(|_| TaggerError::Invalid("remapped tagset id exceeds u32".to_owned()))?;
    }
    let fst_bytes = build_fst_v2(pending, &ts.remap, ts.bits)?;
    let data = TaggerDataV2 {
        fst_bytes,
        lemma_bytes,
        lemma_offsets,
        tag_bytes,
        tag_offsets,
        tagset_offsets: ts.offsets,
        tagset_tags: ts.tags,
        tagset_bits: ts.bits,
        multi_offsets,
        multi_pairs,
    };
    let payload = rkyv::to_bytes::<rkyv::rancor::Error>(&data)
        .map_err(|e| TaggerError::Rkyv(e.to_string()))?;
    let mut framed = Vec::with_capacity(V3_MAGIC.len() + payload.len());
    framed.extend_from_slice(V3_MAGIC);
    framed.extend_from_slice(&payload);
    rlt_ir::wrap_gzip(&framed).map_err(|e| TaggerError::Rkyv(e.to_string()))
}

#[cfg(test)]
fn build_artifact_v1(words: &BTreeMap<String, Vec<WordData>>) -> Result<Vec<u8>, TaggerError> {
    use std::collections::HashMap;

    let mut builder = MapBuilder::memory();
    let mut lemma_ids: HashMap<&str, u32> = HashMap::new();
    let mut tag_ids: HashMap<&str, u32> = HashMap::new();
    let mut lemmas: Vec<String> = Vec::new();
    let mut tags: Vec<String> = Vec::new();
    let mut entries: Vec<Vec<(u32, u32)>> = Vec::with_capacity(words.len());
    for (word, analyses) in words {
        builder
            .insert(word.as_bytes(), entries.len() as u64)
            .map_err(|e| TaggerError::Fst(e.to_string()))?;
        let mut entry = Vec::with_capacity(analyses.len());
        for wd in analyses {
            let li = *lemma_ids.entry(wd.lemma.as_str()).or_insert_with(|| {
                let id = u32::try_from(lemmas.len()).expect("< 4B lemmas");
                lemmas.push(wd.lemma.clone());
                id
            });
            let ti = *tag_ids.entry(wd.tag.as_str()).or_insert_with(|| {
                let id = u32::try_from(tags.len()).expect("< 4B tags");
                tags.push(wd.tag.clone());
                id
            });
            entry.push((li, ti));
        }
        entries.push(entry);
    }
    let fst_bytes = builder
        .into_inner()
        .map_err(|e| TaggerError::Fst(e.to_string()))?;
    let data = TaggerData {
        fst_bytes,
        lemmas,
        tags,
        entries,
    };
    rkyv::to_bytes::<rkyv::rancor::Error>(&data)
        .map(|b| b.to_vec())
        .map_err(|e| TaggerError::Rkyv(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wd(lemma: &str, tag: &str) -> WordData {
        WordData {
            lemma: lemma.to_owned(),
            tag: tag.to_owned(),
        }
    }

    #[test]
    fn rejects_an_fst_that_fails_its_checksum() {
        // Found by fuzzing: without the checksum this loads, and looking up a word panics inside
        // fst (`attempt to subtract with overflow`, fst 0.4.7 raw/node.rs:658).
        let crash = include_bytes!("testdata/tagger-fst-underflow.rkyv");
        let err = Tagger::from_bytes(crash).err().expect("rejected");
        assert!(matches!(err, TaggerError::Fst(_)), "{err}");

        let words: BTreeMap<String, Vec<WordData>> = ["walk", "walks", "walked", "talk", "talks"]
            .iter()
            .map(|w| ((*w).to_owned(), vec![wd("walk", "VB")]))
            .collect();
        // Legacy v1 checksum rejection.
        let good_v1 = build_artifact_v1(&words).expect("builds v1");
        let mut data_v1 =
            rkyv::from_bytes::<TaggerData, rkyv::rancor::Error>(&rlt_ir::align_bytes(&good_v1))
                .expect("reads v1");
        data_v1.fst_bytes[10] ^= 0x40;
        let bad_v1 = rkyv::to_bytes::<rkyv::rancor::Error>(&data_v1).expect("writes v1");
        let err = Tagger::from_bytes(&bad_v1).err().expect("rejected v1");
        assert!(matches!(err, TaggerError::Fst(_)), "{err}");

        // Compact v3 (RLTG3 + RLGZ1) checksum rejection.
        let good_v3 = build_artifact(&words).expect("builds v3");
        let inner_v3 = rlt_ir::unwrap_gzip(&good_v3).unwrap().unwrap();
        let mut data_v3 = rkyv::from_bytes::<TaggerDataV2, rkyv::rancor::Error>(
            &rlt_ir::align_bytes(&inner_v3[V3_MAGIC.len()..]),
        )
        .expect("reads v3");
        data_v3.fst_bytes[10] ^= 0x40;
        let payload = rkyv::to_bytes::<rkyv::rancor::Error>(&data_v3).expect("writes v3");
        let mut bad_v3 = V3_MAGIC.to_vec();
        bad_v3.extend_from_slice(&payload);
        let err = Tagger::from_bytes(&bad_v3).err().expect("rejected v3");
        assert!(matches!(err, TaggerError::Fst(_)), "{err}");
    }

    #[test]
    fn rejects_an_artifact_whose_analyses_point_past_the_tables() {
        let map = BTreeMap::from([
            ("walks".to_owned(), vec![wd("walk", "VBZ")]),
            (
                "left".to_owned(),
                vec![wd("leave", "VBD"), wd("left", "JJ")],
            ),
        ]);
        // Legacy v1 bounds check.
        let good_v1 = build_artifact_v1(&map).expect("builds v1");
        let mut data_v1 =
            rkyv::from_bytes::<TaggerData, rkyv::rancor::Error>(&rlt_ir::align_bytes(&good_v1))
                .expect("reads v1");
        data_v1.entries[0][0].1 = 7;
        let bad_v1 = rkyv::to_bytes::<rkyv::rancor::Error>(&data_v1).expect("writes v1");
        let err = Tagger::from_bytes(&bad_v1).err().expect("rejected v1");
        assert!(matches!(err, TaggerError::Invalid(_)), "{err}");
        assert!(Tagger::from_bytes(&good_v1).is_ok());

        // Compact v3 bounds checks (tagset tag + multi pair tagset id).
        let good_v3 = build_artifact(&map).expect("builds v3");
        assert!(Tagger::from_bytes(&good_v3).is_ok());
        let inner_v3 = rlt_ir::unwrap_gzip(&good_v3).unwrap().unwrap();

        let mut bad_ts = rkyv::from_bytes::<TaggerDataV2, rkyv::rancor::Error>(
            &rlt_ir::align_bytes(&inner_v3[V3_MAGIC.len()..]),
        )
        .expect("reads v3");
        bad_ts.tagset_tags[0] = 99;
        let mut buf = V3_MAGIC.to_vec();
        buf.extend_from_slice(&rkyv::to_bytes::<rkyv::rancor::Error>(&bad_ts).expect("writes"));
        assert!(matches!(
            Tagger::from_bytes(&buf).err().expect("rejected"),
            TaggerError::Invalid(_)
        ));

        let mut bad_multi = rkyv::from_bytes::<TaggerDataV2, rkyv::rancor::Error>(
            &rlt_ir::align_bytes(&inner_v3[V3_MAGIC.len()..]),
        )
        .expect("reads v3");
        bad_multi.multi_pairs[0].1 = 99;
        let mut buf = V3_MAGIC.to_vec();
        buf.extend_from_slice(&rkyv::to_bytes::<rkyv::rancor::Error>(&bad_multi).expect("writes"));
        assert!(matches!(
            Tagger::from_bytes(&buf).err().expect("rejected"),
            TaggerError::Invalid(_)
        ));
    }

    #[test]
    fn v2_matches_v1_for_single_multi_and_empty_entries() {
        let mut words = BTreeMap::new();
        words.insert("empty".to_owned(), vec![]);
        words.insert("cat".to_owned(), vec![wd("cat", "NN")]);
        words.insert(
            "haus".to_owned(),
            vec![wd("Haus", "SUB:NOM:SIN"), wd("Haus", "SUB:AKK:SIN")],
        );
        words.insert(
            "maus".to_owned(),
            vec![wd("Maus", "SUB:NOM:SIN"), wd("Maus", "SUB:AKK:SIN")],
        );
        words.insert(
            "left".to_owned(),
            vec![wd("leave", "VBD"), wd("leave", "VBN"), wd("left", "JJ")],
        );
        // Interleaved lemmas must preserve exact analysis order.
        words.insert(
            "mix".to_owned(),
            vec![
                wd("alpha", "T1"),
                wd("alpha", "T2"),
                wd("beta", "T3"),
                wd("alpha", "T4"),
            ],
        );
        let t1 = Tagger::from_bytes(&build_artifact_v1(&words).unwrap()).unwrap();
        let t2 = Tagger::from_bytes(&build_artifact(&words).unwrap()).unwrap();
        for key in words.keys() {
            let a1: Vec<_> = t1
                .analyses_exact(key)
                .into_iter()
                .map(|w| (w.lemma, w.tag))
                .collect();
            let a2: Vec<_> = t2
                .analyses_exact(key)
                .into_iter()
                .map(|w| (w.lemma, w.tag))
                .collect();
            assert_eq!(a1, a2, "mismatch for {key}");

            let mut tok1 = Token {
                text: key.clone(),
                ..Default::default()
            };
            let mut tok2 = tok1.clone();
            t1.tag_token(&mut tok1);
            t2.tag_token(&mut tok2);
            assert_eq!(tok1.tags, tok2.tags, "tags mismatch for {key}");
            assert_eq!(tok1.lemmas, tok2.lemmas, "lemmas mismatch for {key}");
        }
    }

    fn fixture() -> Tagger {
        // Keys lower-cased + sorted (BTreeMap handles the sort).
        let mut words = BTreeMap::new();
        words.insert("cat".to_owned(), vec![wd("cat", "NN")]);
        words.insert(
            "left".to_owned(),
            vec![wd("leave", "VBD"), wd("leave", "VBN"), wd("left", "JJ")],
        );
        let bytes = build_artifact(&words).expect("build");
        Tagger::from_bytes(&bytes).expect("load")
    }

    #[test]
    fn from_bytes_handles_unaligned_input() {
        // The artifact arrives as a `&[u8]` from a file / JS buffer whose allocation alignment we do
        // not control. Force a deliberately mis-aligned slice (offset by 1) and assert loading still
        // succeeds — rkyv's validated access requires the archive's alignment, so the loader must
        // re-align. (Miri surfaced this; production allocators over-align and hide it.)
        let mut words = BTreeMap::new();
        words.insert("cat".to_owned(), vec![wd("cat", "NN")]);
        let bytes = build_artifact(&words).expect("build");

        let mut offset = Vec::with_capacity(bytes.len() + 1);
        offset.push(0u8);
        offset.extend_from_slice(&bytes);
        let unaligned = &offset[1..]; // shifts the base pointer off any large alignment

        let tagger = Tagger::from_bytes(unaligned).expect("load from unaligned slice");
        assert_eq!(tagger.analyses("cat").unwrap()[0].tag, "NN");
    }

    #[test]
    fn looks_up_multiple_analyses() {
        let t = fixture();
        let left = t.analyses("left").expect("known");
        assert_eq!(left.len(), 3);
        assert_eq!(left[0].lemma, "leave");
    }

    #[test]
    fn lowercase_fallback_for_sentence_initial_caps() {
        assert!(fixture().is_known("Cat"));
        assert!(!fixture().is_known("Catt"));
    }

    #[test]
    fn builds_from_triples_grouping_and_deduping() {
        // Repeated (lemma,tag) collapse; distinct analyses accumulate; case is preserved as distinct
        // keys (US vs us); empty-tag rows are dropped.
        let triples = [
            ("left", "leave", "VBD"),
            ("left", "leave", "VBD"), // dup -> dropped
            ("left", "leave", "VBN"),
            ("left", "left", "JJ"),
            ("US", "US", "NNP"),
            ("us", "us", "PRP"),
            ("bad", "bad", ""), // empty tag -> skipped
        ]
        .into_iter()
        .map(|(i, l, t)| (i.to_owned(), l.to_owned(), t.to_owned()));
        let tagger = Tagger::from_bytes(&build_from_triples(triples).unwrap()).unwrap();

        let left = tagger.analyses("left").unwrap();
        assert_eq!(left.len(), 3, "deduped to leave/VBD, leave/VBN, left/JJ");
        // Case-sensitive keys keep US (NNP) and us (PRP) from colliding.
        assert_eq!(tagger.analyses("US").unwrap()[0].tag, "NNP");
        assert_eq!(tagger.analyses("us").unwrap()[0].tag, "PRP");
        assert!(tagger.analyses("bad").is_none(), "empty-tag row dropped");
    }

    #[test]
    fn tags_token_with_deduped_tags_and_lemmas() {
        let mut tok = Token {
            text: "left".to_owned(),
            ..Default::default()
        };
        fixture().tag_token(&mut tok);
        // leave appears twice (VBD, VBN) -> one lemma; left -> the JJ analysis.
        assert_eq!(tok.tags, vec!["VBD", "VBN", "JJ"]);
        assert_eq!(tok.lemmas, vec!["leave", "left"]);
    }
}
