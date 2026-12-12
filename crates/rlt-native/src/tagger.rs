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

/// A loaded POS tagger, packed in flat CSR arrays to avoid per-word heap allocations.
pub struct Tagger {
    fst: Map<Vec<u8>>,
    lemma_data: String,
    lemma_offsets: Vec<u32>,
    tags: Vec<Box<str>>,
    entry_offsets: Vec<u32>,
    entry_pairs: Vec<(u32, u32)>,
}

impl Tagger {
    /// Load from the rkyv artifact bytes (native + wasm).
    ///
    /// # Errors
    /// Returns [`TaggerError`] if the artifact or its embedded fst is malformed.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, TaggerError> {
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
            entry_offsets,
            entry_pairs,
        })
    }

    #[inline]
    fn lemma(&self, li: u32) -> &str {
        let i = li as usize;
        let start = self.lemma_offsets[i] as usize;
        let end = self.lemma_offsets[i + 1] as usize;
        &self.lemma_data[start..end]
    }

    #[inline]
    fn entry_slice(&self, idx: usize) -> Option<&[(u32, u32)]> {
        let start = *self.entry_offsets.get(idx)? as usize;
        let end = *self.entry_offsets.get(idx + 1)? as usize;
        self.entry_pairs.get(start..end)
    }

    /// The `entries` index for `word` — exact match first, then a lower-cased fallback (so sentence-
    /// initial capitalization still resolves). `None` if the word is unknown.
    fn index(&self, word: &str) -> Option<usize> {
        let idx = self
            .fst
            .get(word.as_bytes())
            .or_else(|| self.fst.get(word.to_lowercase().as_bytes()))?;
        usize::try_from(idx).ok()
    }

    /// The analyses for `word` as owned `(lemma, tag)` pairs (resolving the interned indices). `None`
    /// if unknown. Not the hot path — [`tag_token`](Self::tag_token) writes directly without allocating.
    #[must_use]
    pub fn analyses(&self, word: &str) -> Option<Vec<WordData>> {
        let entry = self.entry_slice(self.index(word)?)?;
        Some(
            entry
                .iter()
                .map(|&(li, ti)| WordData {
                    lemma: self.lemma(li).to_owned(),
                    tag: self.tags[ti as usize].to_string(),
                })
                .collect(),
        )
    }

    /// Whether `word` is in the lexicon (the L1 spelling membership oracle).
    #[must_use]
    pub fn is_known(&self, word: &str) -> bool {
        self.index(word).is_some()
    }

    /// Whether `word` itself, without the lower-case fallback, has an analysis.
    #[must_use]
    pub fn is_known_exact(&self, word: &str) -> bool {
        self.fst.get(word.as_bytes()).is_some()
    }

    /// Fill `token.tags` and `token.lemmas` from its analyses (deduplicated, order-preserving —
    /// matching the vendored engine's behaviour). Resolves interned indices in place.
    /// The entry of exactly `key` (no lower-case fallback).
    fn exact_entry(&self, key: &str) -> Option<&[(u32, u32)]> {
        let i = usize::try_from(self.fst.get(key.as_bytes())?).ok()?;
        self.entry_slice(i)
    }

    /// The analyses of exactly `word` (no lower-case fallback), in dictionary order; empty if none.
    #[must_use]
    pub fn analyses_exact(&self, word: &str) -> Vec<WordData> {
        self.exact_entry(word)
            .unwrap_or_default()
            .iter()
            .map(|&(li, ti)| WordData {
                lemma: self.lemma(li).to_owned(),
                tag: self.tags[ti as usize].to_string(),
            })
            .collect()
    }

    /// Add the analyses of exactly `key` (no lower-case fallback) to `token`; whether it had any.
    pub fn tag_token_exact(&self, token: &mut Token, key: &str) -> bool {
        let entry = self.exact_entry(key).unwrap_or_default();
        for &(li, ti) in entry {
            push_unique(&mut token.tags, &self.tags[ti as usize]);
            push_unique(&mut token.lemmas, self.lemma(li));
        }
        !entry.is_empty()
    }

    pub fn tag_token(&self, token: &mut Token) {
        if let Some(entry) = self.index(&token.text).and_then(|i| self.entry_slice(i)) {
            for &(li, ti) in entry {
                push_unique(&mut token.tags, &self.tags[ti as usize]);
                push_unique(&mut token.lemmas, self.lemma(li));
            }
        }
    }

    /// Tag `token` from the lexicon entry for `key` — the surface form after the engine's
    /// normalization (e.g. Arabic tashkeel stripped), so a vocalized word resolves to its unvocalized
    /// dict entry while `token.text`/`span` keep the original marked bytes.
    pub fn tag_token_as(&self, token: &mut Token, key: &str) {
        if let Some(entry) = self.index(key).and_then(|i| self.entry_slice(i)) {
            for &(li, ti) in entry {
                push_unique(&mut token.tags, &self.tags[ti as usize]);
                push_unique(&mut token.lemmas, self.lemma(li));
            }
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

/// Build the tagger artifact bytes from a word → analyses map (offline). The `BTreeMap` gives the
/// sorted key order the fst requires; keys are used verbatim (case-sensitive).
///
/// # Errors
/// Returns [`TaggerError`] if the fst cannot be built or the table cannot be serialized.
///
/// # Panics
/// Panics if the dictionary interns more than `u32::MAX` (~4 billion) distinct lemmas or tags — far
/// beyond any real morphology (the largest, Russian, has ~7M triples).
pub fn build_artifact(words: &BTreeMap<String, Vec<WordData>>) -> Result<Vec<u8>, TaggerError> {
    use std::collections::HashMap;

    // Intern lemmas + tags into tables keyed by string slices borrowed from `words` (which outlives the
    // build), so the side-table stores small `u32` indices instead of repeating the strings.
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
        let good = build_artifact(&words).expect("builds");
        let mut data =
            rkyv::from_bytes::<TaggerData, rkyv::rancor::Error>(&rlt_ir::align_bytes(&good))
                .expect("reads");
        data.fst_bytes[10] ^= 0x40;
        let bad = rkyv::to_bytes::<rkyv::rancor::Error>(&data).expect("writes");
        let err = Tagger::from_bytes(&bad).err().expect("rejected");
        assert!(matches!(err, TaggerError::Fst(_)), "{err}");
    }

    #[test]
    fn rejects_an_artifact_whose_analyses_point_past_the_tables() {
        let good = build_artifact(&BTreeMap::from([(
            "walks".to_owned(),
            vec![wd("walk", "VBZ")],
        )]))
        .expect("builds");
        let mut data =
            rkyv::from_bytes::<TaggerData, rkyv::rancor::Error>(&rlt_ir::align_bytes(&good))
                .expect("reads");
        data.entries[0][0].1 = 7;
        let bad = rkyv::to_bytes::<rkyv::rancor::Error>(&data).expect("writes");
        let err = Tagger::from_bytes(&bad).err().expect("rejected");
        assert!(matches!(err, TaggerError::Invalid(_)), "{err}");
        assert!(Tagger::from_bytes(&good).is_ok());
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
