//! The `chunker.rkyv` artifact: the three OpenNLP models and the POS tag dictionary.
//!
//! Strings are interned per table as one text blob plus end offsets, and weights are kept as the
//! `f64` the models store, so evaluation is bit-identical to OpenNLP's.

use std::hash::Hasher;

use hashbrown::HashTable;
use rkyv::{Archive, Deserialize, Serialize};
use rustc_hash::FxHasher;

/// Version of the artifact layout; bump on any change to these types.
pub const FORMAT_VERSION: u32 = 1;

/// A list of strings stored as one blob: string `i` is `text[ends[i - 1]..ends[i]]`.
#[derive(Archive, Serialize, Deserialize, Debug, Clone, Default, PartialEq, Eq)]
pub struct Interned {
    /// All strings, concatenated.
    pub text: String,
    /// Byte offset in `text` where each string ends.
    pub ends: Vec<u32>,
}

impl Interned {
    /// Interns `strings` in order.
    ///
    /// # Panics
    /// When the text passes 4 GiB.
    #[must_use]
    pub fn new<'a>(strings: impl IntoIterator<Item = &'a str>) -> Self {
        let mut out = Self::default();
        for s in strings {
            out.text.push_str(s);
            out.ends
                .push(u32::try_from(out.text.len()).expect("interned text under 4 GiB"));
        }
        out
    }

    /// Number of strings.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ends.len()
    }

    /// Whether there are no strings.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    /// String `i`.
    ///
    /// # Panics
    /// When `i` is out of range.
    #[must_use]
    pub fn get(&self, i: usize) -> &str {
        let start = if i == 0 { 0 } else { self.ends[i - 1] as usize };
        &self.text[start..self.ends[i] as usize]
    }
}

/// One maxent model as `GISModelReader.constructModel` reads it (GISModelReader.java:67-80).
#[derive(Archive, Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct GisData {
    /// Outcome names, by outcome id.
    pub outcomes: Interned,
    /// Predicate names, by predicate id.
    pub preds: Interned,
    /// Outcome patterns: the outcome ids each group of predicates has parameters for.
    pub patterns: Vec<Vec<u8>>,
    /// How many consecutive predicates (in id order) use each pattern.
    pub pattern_counts: Vec<u32>,
    /// Parameters of every predicate in id order, one per outcome of its pattern.
    pub params: Vec<f64>,
}

/// The whole chunker artifact.
#[derive(Archive, Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct ChunkerData {
    /// [`FORMAT_VERSION`] at build time.
    pub format: u32,
    /// `en-token.bin`'s `token.model`.
    pub tokenizer: GisData,
    /// The tokenizer manifest's `useAlphaNumericOptimization`.
    pub tokenizer_alnum_optimization: bool,
    /// `en-pos-maxent.bin`'s `pos.model`.
    pub pos: GisData,
    /// The POS beam size (manifest `BeamSize`, else `POSTaggerME.DEFAULT_BEAM_SIZE` = 3).
    pub pos_beam: u32,
    /// Words of `tags.tagdict` (case-sensitive).
    pub tag_dict_words: Interned,
    /// For each word, the POS outcome ids its dictionary entry allows.
    pub tag_dict_tags: Vec<Vec<u16>>,
    /// `en-chunker.bin`'s `chunker.model`.
    pub chunker: GisData,
    /// The chunker beam size (`ChunkerME.DEFAULT_BEAM_SIZE` = 10 unless the manifest sets one).
    pub chunker_beam: u32,
}

/// Magic header (inside the [`rlt_ir::GZIP_MAGIC`] envelope) marking symmetric `i16`-quantized
/// chunker artifacts (`RLCH2\0\0\0`). Artifacts without this prefix fall back to legacy `f64`
/// [`ChunkerData`].
const COMPACT_CHUNKER_MAGIC: &[u8; 8] = b"RLCH2\0\0\0";

#[derive(Archive, Serialize, Deserialize, Debug, Clone)]
struct GisDataQ16 {
    outcomes: Interned,
    preds: Interned,
    patterns: Vec<Vec<u8>>,
    pattern_counts: Vec<u32>,
    /// Symmetric quantization scale: `param ≈ (q as f64) * scale`.
    scale: f64,
    /// Quantized parameters in `[-32767, 32767]`.
    params_q16: Vec<i16>,
}

#[derive(Archive, Serialize, Deserialize, Debug, Clone)]
struct ChunkerDataQ16 {
    format: u32,
    tokenizer: GisDataQ16,
    tokenizer_alnum_optimization: bool,
    pos: GisDataQ16,
    pos_beam: u32,
    tag_dict_words: Interned,
    tag_dict_tags: Vec<Vec<u16>>,
    chunker: GisDataQ16,
    chunker_beam: u32,
}

#[allow(clippy::cast_possible_truncation)]
fn quantize_gis(g: &GisData) -> GisDataQ16 {
    let max_abs = g
        .params
        .iter()
        .copied()
        .map(f64::abs)
        .fold(0.0f64, f64::max);
    let scale = if max_abs > 0.0 {
        max_abs / 32767.0
    } else {
        1.0
    };
    let params_q16 = g
        .params
        .iter()
        .map(|&v| (v / scale).round().clamp(-32767.0, 32767.0) as i16)
        .collect();
    GisDataQ16 {
        outcomes: g.outcomes.clone(),
        preds: g.preds.clone(),
        patterns: g.patterns.clone(),
        pattern_counts: g.pattern_counts.clone(),
        scale,
        params_q16,
    }
}

fn dequantize_gis(q: GisDataQ16) -> Result<GisData, String> {
    if !q.scale.is_finite() || q.scale <= 0.0 {
        return Err(format!("invalid chunker scale {}", q.scale));
    }
    let params = q
        .params_q16
        .into_iter()
        .map(|v| f64::from(v) * q.scale)
        .collect();
    Ok(GisData {
        outcomes: q.outcomes,
        preds: q.preds,
        patterns: q.patterns,
        pattern_counts: q.pattern_counts,
        params,
    })
}

/// Serialize `data` with symmetric `i16` parameter quantization (`RLCH2`) inside an
/// [`rlt_ir::GZIP_MAGIC`] envelope.
///
/// # Errors
/// Returns an error message if serialization or gzip compression fails.
pub fn serialize_chunker_q16(data: &ChunkerData) -> Result<Vec<u8>, String> {
    let compact = ChunkerDataQ16 {
        format: data.format,
        tokenizer: quantize_gis(&data.tokenizer),
        tokenizer_alnum_optimization: data.tokenizer_alnum_optimization,
        pos: quantize_gis(&data.pos),
        pos_beam: data.pos_beam,
        tag_dict_words: data.tag_dict_words.clone(),
        tag_dict_tags: data.tag_dict_tags.clone(),
        chunker: quantize_gis(&data.chunker),
        chunker_beam: data.chunker_beam,
    };
    let payload = rkyv::to_bytes::<rkyv::rancor::Error>(&compact).map_err(|e| e.to_string())?;
    let mut framed = Vec::with_capacity(COMPACT_CHUNKER_MAGIC.len() + payload.len());
    framed.extend_from_slice(COMPACT_CHUNKER_MAGIC);
    framed.extend_from_slice(&payload);
    rlt_ir::wrap_gzip(&framed).map_err(|e| e.to_string())
}

/// Deserialize a chunker artifact, accepting gzipped `RLCH2` (`i16`), raw `RLCH2`, or legacy
/// uncompressed `f64` [`ChunkerData`].
pub(crate) fn deserialize_chunker(bytes: &[u8]) -> Result<ChunkerData, String> {
    let decompressed = rlt_ir::unwrap_gzip(bytes).map_err(|e| e.to_string())?;
    let inner = decompressed.as_deref().unwrap_or(bytes);
    if let Some(rest) = inner.strip_prefix(COMPACT_CHUNKER_MAGIC) {
        let q = rkyv::from_bytes::<ChunkerDataQ16, rkyv::rancor::Error>(&rlt_ir::align_bytes(rest))
            .map_err(|e| e.to_string())?;
        Ok(ChunkerData {
            format: q.format,
            tokenizer: dequantize_gis(q.tokenizer)?,
            tokenizer_alnum_optimization: q.tokenizer_alnum_optimization,
            pos: dequantize_gis(q.pos)?,
            pos_beam: q.pos_beam,
            tag_dict_words: q.tag_dict_words,
            tag_dict_tags: q.tag_dict_tags,
            chunker: dequantize_gis(q.chunker)?,
            chunker_beam: q.chunker_beam,
        })
    } else {
        rkyv::from_bytes::<ChunkerData, rkyv::rancor::Error>(&rlt_ir::align_bytes(inner))
            .map_err(|e| e.to_string())
    }
}

fn hash_units(units: impl Iterator<Item = u16>) -> u64 {
    let mut h = FxHasher::default();
    for u in units {
        h.write_u16(u);
    }
    h.finish()
}

/// Exact-match lookup from a Java string to the index of an interned string.
#[derive(Debug, Clone)]
pub(crate) struct StrTable {
    strings: Interned,
    table: HashTable<u32>,
}

impl StrTable {
    /// Indexes `strings`; a later duplicate shadows an earlier one.
    pub(crate) fn new(strings: Interned) -> Self {
        let mut table = HashTable::with_capacity(strings.len());
        for i in 0..strings.len() {
            let s = strings.get(i);
            let hash = hash_units(s.encode_utf16());
            let id = u32::try_from(i).expect("under 2^32 strings");
            match table.find_mut(hash, |&j: &u32| strings.get(j as usize) == s) {
                Some(slot) => *slot = id,
                None => {
                    table.insert_unique(hash, id, |&j: &u32| {
                        hash_units(strings.get(j as usize).encode_utf16())
                    });
                }
            }
        }
        Self { strings, table }
    }

    /// Index of the string equal to `key`; a key with unpaired surrogates matches nothing, as no
    /// interned string has them.
    pub(crate) fn get(&self, key: &[u16]) -> Option<u32> {
        let hash = hash_units(key.iter().copied());
        self.table
            .find(hash, |&j| {
                self.strings
                    .get(j as usize)
                    .encode_utf16()
                    .eq(key.iter().copied())
            })
            .copied()
    }
}
