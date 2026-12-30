//! Intermediate representation for LanguageTool rule constructs.
//!
//! This crate is the contract between the offline converter ([`rlt-convert`], which lowers LT's
//! `grammar.xml` / `disambiguation.xml` into these types) and the runtime ([`rlt-core`], which
//! walks them over a token graph). It is intentionally dependency-light: just the data shapes,
//! `serde` for debugging dumps, and `rkyv` for the zero-copy runtime artifact.
//!
//! # Design: the `Opaque` tail
//!
//! Every *known* LT construct is modelled as an explicit variant. The single [`Construct::Opaque`]
//! variant captures the `<filter class="…">` escape hatch (and any not-yet-supported construct),
//! so "what we cannot yet convert" is a *computed number* — the count of rules whose IR contains
//! an `Opaque` node — rather than a silent drop. The enums are `#[non_exhaustive]` and matched
//! exhaustively in the engine, so adding a construct is a compile error everywhere until handled.
//!
//! M1 lowers the rule *structure* (pattern → tokens/markers, filters → `Opaque`) and captures the
//! attributes needed for counting and serialization. The full token *matching semantics* (against
//! a tagged token graph) are built out in M4, driven by the example oracle.

#![forbid(unsafe_code)]

use rkyv::{Archive, Deserialize, Serialize};

/// A single compiled grammar rule: an ordered pattern plus the message/corrections it emits.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "arbitrary", derive(arbitrary::Arbitrary))]
pub struct Rule {
    /// Stable LT rule id (e.g. `"A_INFINITIVE"`); falls back to the enclosing group id for
    /// anonymous rules in a `<rulegroup>`. Used as the diagnostic's machine-readable code.
    pub id: String,
    /// The ordered sequence of pattern elements this rule matches against the token graph.
    pub pattern: Vec<Construct>,
    /// `<antipattern>`s: token sequences that, when one matches overlapping the rule's match,
    /// suppress the rule (LT's exception-by-context mechanism). Each is its own construct list.
    /// Includes the enclosing `<rulegroup>`'s antipatterns, which apply to every member rule.
    pub antipatterns: Vec<Vec<Construct>>,
    /// Human-readable message shown when the rule fires. Inline `<suggestion>`/`<match>` are lowered
    /// to `\N` token backreferences (the runtime substitutes the matched surface when rendering).
    pub message: String,
    /// Correction templates rendered against the matched tokens to produce replacements.
    pub suggestions: Vec<Suggestion>,
    /// LanguageTool's priority for the rule (`Language.getRulePriority`), plus
    /// `rlt_lang::PICKY_OFFSET` for a `picky` rule: of two overlapping matches, the one with the
    /// higher priority is reported (`CleanOverlappingFilter`).
    pub priority: i32,
}

/// Opens an inline `<suggestion>` in a [`Rule::message`]: `START k FALLBACK SEP text END`, where
/// `k` is the suggestion's index in [`Rule::suggestions`] and `text` is the `\N` rendering used when
/// that suggestion renders nothing. Private-use code points, which LT rule text never contains.
pub const MESSAGE_SUGGESTION_START: char = '\u{E000}';
/// Separates the index from the fallback text (see [`MESSAGE_SUGGESTION_START`]).
pub const MESSAGE_SUGGESTION_FALLBACK: char = '\u{E001}';
/// Closes an inline suggestion (see [`MESSAGE_SUGGESTION_START`]).
pub const MESSAGE_SUGGESTION_END: char = '\u{E002}';

/// A correction template: an ordered sequence of literal text and back-references to matched
/// tokens, rendered into a replacement string when the rule fires.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "arbitrary", derive(arbitrary::Arbitrary))]
pub struct Suggestion {
    /// The parts concatenated (after rendering token references) to form the replacement.
    pub parts: Vec<SugPart>,
}

/// One piece of a [`Suggestion`].
#[derive(Debug, Clone, Archive, Serialize, Deserialize, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "arbitrary", derive(arbitrary::Arbitrary))]
#[non_exhaustive]
pub enum SugPart {
    /// Literal text.
    Text(String),
    /// `<match no="N"/>` — copy the Nth matched pattern token's surface form (1-indexed over the
    /// pattern's tokens), applying `case` (and an optional regex substitution first).
    Token {
        /// 1-based index into the pattern's tokens.
        no: usize,
        /// Case transform applied to the copied surface.
        case: Case,
        /// `(regexp_match, regexp_replace)` applied to the copied surface before `case`, if any.
        transform: Option<(String, String)>,
        /// Fixed replacement text from `<match no="N">text</match>` (without `postag`): replaces
        /// the matched token's surface while still taking case (e.g. `case_conversion="preserve"`)
        /// from token `no` (LT `MatchState.java`).
        text: Option<String>,
        /// The enclosing `<message>` or `<suggestion>` sets `suppress_misspelled="yes"`
        /// (`Match.checksSpelling` in LT `PatternRuleHandler` / `MatchState.toFinalString`): drop
        /// this suggestion if the rendered candidate word has no POS tag.
        suppress_misspelled: bool,
    },
    /// `<match no="N" postag="…">`: inflected forms generated from the lemma(s) of the Nth matched
    /// token (or from `lemma`) and a target POS tag, by the language's synthesizer.
    ///
    /// One part can yield several forms, which become several suggestions. A matcher without a
    /// synthesizer renders it like LanguageTool without one: a `postag_replace` makes the suggestion
    /// unrenderable here, otherwise the matched surface is copied as for [`SugPart::Token`].
    Synth {
        /// 1-based index into the pattern's tokens.
        no: usize,
        /// Case transform applied to every synthesized form (relative to the matched surface).
        case: Case,
        /// `(regexp_match, regexp_replace)`: used only when no synthesizer is available, where the
        /// part degrades to a copy of the matched surface (LanguageTool ignores it when it
        /// synthesizes).
        transform: Option<(String, String)>,
        /// The `postag` attribute: the target tag, or a regex over the matched token's tags.
        postag: String,
        /// `postag_regexp="yes"`: `postag` is a regex.
        postag_regexp: bool,
        /// `postag_replace`: a (Java) replacement applied to each matching tag of the matched token
        /// to build the target tag.
        postag_replace: Option<String>,
        /// A fixed lemma from the element's text (`<match …>verfügen</match>`) to inflect instead of
        /// the matched token's own lemmas; `no` then only supplies the tags to match.
        lemma: Option<String>,
        /// The enclosing `<message>` or `<suggestion>` sets `suppress_misspelled`: a suggestion in
        /// which synthesis finds nothing is dropped rather than shown as `(word)`.
        suppress_misspelled: bool,
    },
    /// The tokens the Nth pattern element skipped past (`skip`) before the next element matched,
    /// each after a space where it has whitespace before it: what `include_skipped` on a
    /// `<match no="N">` appends to that match's forms (LT v6.8 `MatchState.java:92-103` and
    /// 294-305). `include_skipped="all"` is the match followed by this part;
    /// `include_skipped="following"` is this part alone, without the space before its first token
    /// (`MatchState.java:89-91` empties the match itself).
    Skipped {
        /// 1-based index into the pattern's tokens.
        no: usize,
        /// `include_skipped="following"`: no space before the first skipped token.
        following: bool,
    },
}

/// Case transform applied when rendering a [`SugPart::Token`] (LT `case_conversion`).
#[derive(
    Debug, Clone, Copy, Archive, Serialize, Deserialize, serde::Serialize, serde::Deserialize,
)]
#[cfg_attr(feature = "arbitrary", derive(arbitrary::Arbitrary))]
pub enum Case {
    /// Copy verbatim.
    Keep,
    /// Upper-case the whole token.
    Upper,
    /// Lower-case the whole token.
    Lower,
    /// Upper-case the first character only.
    StartUpper,
    /// Lower-case the first character only (`startlower`).
    StartLower,
    /// Lower-case the whole token, then upper-case its first character (`firstupper`).
    FirstUpper,
    /// Follow the matched token's case (`preserve`): all upper-case if it is, a capital first
    /// character if it has one, unchanged otherwise.
    Preserve,
}

impl Rule {
    /// Whether this rule depends on a `<filter>` (or otherwise unsupported) construct — i.e. its
    /// pattern contains an [`Construct::Opaque`] node anywhere.
    #[must_use]
    pub fn is_opaque(&self) -> bool {
        self.pattern.iter().any(Construct::is_opaque)
    }
}

/// Copy possibly-unaligned `bytes` into a 16-byte-aligned buffer.
///
/// rkyv's validated `from_bytes` requires the buffer to meet the archive's alignment, but a `&[u8]`
/// from `std::fs::read`, a JS/wasm buffer, or a sub-slice only guarantees byte alignment. Production
/// allocators over-align large buffers and hide this; a mis-aligned slice (or Miri's minimal-alignment
/// allocator) surfaces it as an "unaligned pointer" error. Every loader routes through here so loading
/// is correct regardless of the source allocation.
#[must_use]
pub fn align_bytes(bytes: &[u8]) -> rkyv::util::AlignedVec<16> {
    let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
    aligned.extend_from_slice(bytes);
    aligned
}

/// The grammar artifact: the rules, and their tokens' chunk constraints kept apart (see
/// [`TokenPat::chunk`]).
#[derive(Debug, Archive, Serialize, Deserialize)]
struct GrammarArtifact {
    rules: Vec<Rule>,
    chunks: ChunkTable,
}

/// The disambiguation artifact: multiwords, XML rules, and their tokens' chunk constraints kept apart.
#[derive(Debug, Archive, Serialize, Deserialize)]
struct DisambigArtifact {
    multiwords: Vec<MultiwordEntry>,
    rules: Vec<DisambigRule>,
    chunks: ChunkTable,
}

/// The chunk constraints of an artifact's tokens.
#[derive(Debug, Archive, Serialize, Deserialize)]
struct ChunkTable {
    at: Vec<ChunkAt>,
    /// The distinct constraints, which [`ChunkAt::chunk`] indexes (English has 157 for 4703 tokens).
    tags: Vec<ChunkPat>,
}

/// One token's chunk constraint: the rule's index, the token's in [`PatternTokens::tokens_mut`]
/// order, and the constraint's in [`ChunkTable::tags`].
#[derive(Debug, Archive, Serialize, Deserialize)]
struct ChunkAt {
    rule: u32,
    token: u32,
    chunk: u32,
}

/// A rule with a pattern and antipatterns, whose tokens' chunk constraints an artifact keeps apart.
trait PatternTokens {
    fn constructs_mut(&mut self) -> (&mut [Construct], &mut [Vec<Construct>]);

    /// Every token pattern of the rule, in a fixed order: the pattern, then each antipattern; a
    /// group's tokens in order.
    fn tokens_mut(&mut self) -> impl Iterator<Item = &mut TokenPat> {
        let (pattern, antipatterns) = self.constructs_mut();
        pattern
            .iter_mut()
            .chain(antipatterns.iter_mut().flatten())
            .flat_map(|c| -> Box<dyn Iterator<Item = &mut TokenPat> + '_> {
                match c {
                    Construct::Token(t) => Box::new(std::iter::once(t)),
                    Construct::RefToken(r) => Box::new(std::iter::once(&mut r.token)),
                    Construct::Or(ts) | Construct::And(ts) => Box::new(ts.iter_mut()),
                    _ => Box::new(std::iter::empty()),
                }
            })
    }
}

impl PatternTokens for Rule {
    fn constructs_mut(&mut self) -> (&mut [Construct], &mut [Vec<Construct>]) {
        (&mut self.pattern, &mut self.antipatterns)
    }
}

impl PatternTokens for DisambigRule {
    fn constructs_mut(&mut self) -> (&mut [Construct], &mut [Vec<Construct>]) {
        (&mut self.pattern, &mut self.antipatterns)
    }
}

/// Move every token's chunk constraint out of `rules` into a table.
fn take_chunks<R: PatternTokens>(rules: &mut [R]) -> Result<ChunkTable, rkyv::rancor::Error> {
    use rkyv::rancor::{Source, fail};
    let mut at = Vec::new();
    let mut tags: Vec<ChunkPat> = Vec::new();
    for (r, rule) in rules.iter_mut().enumerate() {
        for (t, token) in rule.tokens_mut().enumerate() {
            if let Some(chunk) = token.chunk.take() {
                let i = tags.iter().position(|c| *c == *chunk).unwrap_or_else(|| {
                    tags.push(*chunk);
                    tags.len() - 1
                });
                let (Ok(rule), Ok(token), Ok(chunk)) =
                    (u32::try_from(r), u32::try_from(t), u32::try_from(i))
                else {
                    fail!(<rkyv::rancor::Error as Source>::new(TooMany));
                };
                at.push(ChunkAt { rule, token, chunk });
            }
        }
    }
    Ok(ChunkTable { at, tags })
}

/// Put the chunk constraints of `table` back on the tokens of `rules`.
fn restore_chunks<R: PatternTokens>(
    rules: &mut [R],
    table: ChunkTable,
) -> Result<(), rkyv::rancor::Error> {
    use rkyv::rancor::{Source, fail};
    for ChunkAt { rule, token, chunk } in table.at {
        let tag = usize::try_from(chunk).ok().and_then(|c| table.tags.get(c));
        let slot = usize::try_from(rule)
            .ok()
            .and_then(|r| rules.get_mut(r))
            .and_then(|r| r.tokens_mut().nth(usize::try_from(token).ok()?));
        let (Some(slot), Some(tag)) = (slot, tag) else {
            fail!(<rkyv::rancor::Error as Source>::new(DanglingChunk));
        };
        slot.chunk = Some(Box::new(tag.clone()));
    }
    Ok(())
}

/// Magic header prefixing gzip-compressed RLT artifacts (`RLGZ\x01`).
/// Readers fall back to legacy uncompressed `rkyv` bytes when this prefix is absent.
pub const GZIP_MAGIC: &[u8; 5] = b"RLGZ\x01";

/// Maximum allowed decompressed payload size for [`unwrap_gzip`] (guards fuzz/untrusted inputs
/// against zip bombs).
const MAX_DECOMPRESSED_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Debug)]
struct GzipArtifactError(String);

impl core::fmt::Display for GzipArtifactError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "gzip artifact error: {}", self.0)
    }
}

impl core::error::Error for GzipArtifactError {}

/// Compress `payload` with gzip (level 6) and prefix [`GZIP_MAGIC`].
///
/// # Errors
/// Returns an I/O error if gzip encoding fails.
pub fn wrap_gzip(payload: &[u8]) -> Result<Vec<u8>, std::io::Error> {
    use std::io::Write;
    let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    enc.write_all(payload)?;
    let gz = enc.finish()?;
    let mut out = Vec::with_capacity(GZIP_MAGIC.len() + gz.len());
    out.extend_from_slice(GZIP_MAGIC);
    out.extend_from_slice(&gz);
    Ok(out)
}

/// If `bytes` begins with [`GZIP_MAGIC`], decompress and return `Ok(Some(raw))` (capped at
/// 256 MiB). Otherwise return `Ok(None)` so callers can fall back to legacy uncompressed bytes.
///
/// # Errors
/// Returns an I/O error if the gzip stream is malformed, truncated, or exceeds the size cap.
pub fn unwrap_gzip(bytes: &[u8]) -> Result<Option<Vec<u8>>, std::io::Error> {
    use std::io::Read;
    let Some(rest) = bytes.strip_prefix(GZIP_MAGIC) else {
        return Ok(None);
    };
    let dec = flate2::read::GzDecoder::new(rest);
    let mut out = Vec::new();
    let read = dec.take(MAX_DECOMPRESSED_BYTES + 1).read_to_end(&mut out)?;
    if read as u64 > MAX_DECOMPRESSED_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "compressed artifact exceeds 256 MiB cap",
        ));
    }
    Ok(Some(out))
}

fn wrap_gzip_aligned(bytes: &[u8]) -> Result<rkyv::util::AlignedVec, rkyv::rancor::Error> {
    let packed = wrap_gzip(bytes)
        .map_err(|e| <rkyv::rancor::Error as rkyv::rancor::Source>::new(GzipArtifactError(e.to_string())))?;
    let mut aligned = rkyv::util::AlignedVec::with_capacity(packed.len());
    aligned.extend_from_slice(&packed);
    Ok(aligned)
}

fn unwrap_gzip_rkyv(bytes: &[u8]) -> Result<Option<Vec<u8>>, rkyv::rancor::Error> {
    unwrap_gzip(bytes)
        .map_err(|e| <rkyv::rancor::Error as rkyv::rancor::Source>::new(GzipArtifactError(e.to_string())))
}

/// Serialize rules as the gzip-wrapped grammar artifact ([`GZIP_MAGIC`]) [`deserialize_rules`] reads.
///
/// # Errors
/// Returns an error if rkyv fails, compression fails, or there are more than `u32::MAX` rules or tokens in a rule.
pub fn serialize_rules(rules: &[Rule]) -> Result<rkyv::util::AlignedVec, rkyv::rancor::Error> {
    let mut rules = rules.to_vec();
    let chunks = take_chunks(&mut rules)?;
    let raw = rkyv::to_bytes::<rkyv::rancor::Error>(&GrammarArtifact { rules, chunks })?;
    wrap_gzip_aligned(&raw)
}

/// More rules or tokens than the artifact's `u32` indexes hold.
#[derive(Debug, thiserror::Error)]
#[error("more than u32::MAX rules or tokens in a rule")]
struct TooMany;

/// Deserialize the rules of a grammar artifact [`serialize_rules`] wrote (accepting both
/// [`GZIP_MAGIC`] and legacy uncompressed `rkyv`).
///
/// # Errors
/// Returns an error if `bytes` is not a valid grammar artifact, or a chunk constraint names a rule or
/// token that does not exist.
pub fn deserialize_rules(bytes: &[u8]) -> Result<Vec<Rule>, rkyv::rancor::Error> {
    let owned = unwrap_gzip_rkyv(bytes)?;
    let raw = owned.as_deref().unwrap_or(bytes);
    let GrammarArtifact { mut rules, chunks } =
        rkyv::from_bytes::<GrammarArtifact, rkyv::rancor::Error>(&align_bytes(raw))?;
    restore_chunks(&mut rules, chunks)?;
    Ok(rules)
}

/// A chunk constraint naming a rule or token the artifact does not have.
#[derive(Debug, thiserror::Error)]
#[error("a chunk constraint names a rule or token the grammar artifact does not have")]
struct DanglingChunk;

/// The L3 confusion-pair model: easily-confused word pairs plus the pruned n-gram counts used to
/// pick the contextually-more-probable member (real-word error detection, e.g. their/there).
#[derive(Debug, Clone, Archive, Serialize, Deserialize, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "arbitrary", derive(arbitrary::Arbitrary))]
pub struct ConfusionModel {
    /// Easily-confused word pairs (from LanguageTool's `confusion_sets.txt`).
    pub pairs: Vec<ConfusionPair>,
    /// Interned string table for the count tables below: every word (lower-cased) and POS tag is
    /// stored once here and referenced by its `u32` index elsewhere — the same side-table trick the
    /// tagger uses. Ordered by descending reference frequency, so the hottest tokens get the
    /// smallest indices (mostly-zero `u32`s ⇒ the artifact gzips well).
    pub vocab: Vec<String>,
    /// Unigram counts as `(word_idx, count)` — context-free backoff for confusion words.
    pub unigrams: Vec<(u32, u32)>,
    /// Bigram counts as `(w1_idx, w2_idx, count)`, pruned to those touching a confusion word.
    /// Sorted by `(w1_idx, w2_idx)` so a count can be found by binary search without a hash map.
    pub bigrams: Vec<(u32, u32, u32)>,
    /// Left-POS context as `(pos_idx, member_idx, count)`: summed count of bigrams whose left word
    /// has that primary POS and whose right word is the confusion member. Sorted; generalises
    /// sparse word bigrams.
    pub left_pos: Vec<(u32, u32, u32)>,
    /// Right-POS context as `(member_idx, pos_idx, count)`: summed count of bigrams whose left word
    /// is the member and whose right word has that primary POS. Sorted.
    pub right_pos: Vec<(u32, u32, u32)>,
}

/// One easily-confused pair. `symmetric` pairs are checked both ways; directional ones only `a→b`.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "arbitrary", derive(arbitrary::Arbitrary))]
pub struct ConfusionPair {
    /// The first (or, for directional pairs, the "from") word — lower-cased.
    pub a: String,
    /// The second (or "to") word — lower-cased.
    pub b: String,
    /// LanguageTool's confidence factor: how much more probable the alternative must be.
    pub factor: f32,
    /// Whether the pair is bidirectional (`a; b`) rather than directional (`a -> b`).
    pub symmetric: bool,
}

/// Compact contextual bigram language model for reranking L1 spelling suggestions.
/// Log-counts are quantized to `u8` via `round(10.0 * ln(1 + count)).min(255)`.
#[derive(Debug, Clone, Default, Archive, Serialize, Deserialize)]
pub struct SpellLmModel {
    /// Lower-cased vocabulary ordered by descending unigram/reference frequency.
    pub vocab: Vec<String>,
    /// Quantized unigram log-score `round(10 * ln(1 + count)).min(255)`, parallel to `vocab`.
    pub unigrams: Vec<u8>,
    /// Packed `(prev_idx, next_idx, log_score)`, sorted by `(prev_idx, next_idx)`.
    pub bigrams: Vec<(u32, u32, u8)>,
}

/// Quantize a raw n-gram count into a 1-byte log-score (`10 * ln(1 + count)`).
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub fn quantize_ngram_count(count: u64) -> u8 {
    let q = (10.0 * (count as f64).ln_1p()).round();
    q.clamp(0.0, 255.0) as u8
}

const SPELL_LM_MAGIC: &[u8; 4] = b"RLSL";
const SPELL_LM_VERSION: u8 = 1;

/// Serialize a [`SpellLmModel`] to the compact columnar delta+varint `RLSL1` format.
///
/// Replaces rkyv's padded 12-byte `(u32, u32, u8)` bigram structs with three homogeneous columns:
/// delta-varint `prev`, within-run delta-varint `next`, and raw `u8` quantized scores.
///
/// # Errors
/// Infallible in practice (signature preserved for existing callers).
pub fn serialize_spell_lm(model: &SpellLmModel) -> Result<Vec<u8>, rkyv::rancor::Error> {
    let mut out = Vec::new();
    out.extend_from_slice(SPELL_LM_MAGIC);
    out.push(SPELL_LM_VERSION);
    write_len(&mut out, model.vocab.len());
    for s in &model.vocab {
        write_str(&mut out, s);
    }
    write_len(&mut out, model.unigrams.len());
    out.extend_from_slice(&model.unigrams);
    write_len(&mut out, model.bigrams.len());
    let mut prev_a = 0u32;
    for &(a, _, _) in &model.bigrams {
        write_varint(&mut out, u64::from(a.wrapping_sub(prev_a)));
        prev_a = a;
    }
    for (i, &(a, b, _)) in model.bigrams.iter().enumerate() {
        if i > 0 && model.bigrams[i - 1].0 == a {
            write_varint(&mut out, u64::from(b.wrapping_sub(model.bigrams[i - 1].1)));
        } else {
            write_varint(&mut out, u64::from(b));
        }
    }
    for &(_, _, score) in &model.bigrams {
        out.push(score);
    }
    wrap_gzip(&out).map_err(|e| {
        <rkyv::rancor::Error as rkyv::rancor::Source>::new(GzipArtifactError(e.to_string()))
    })
}

fn decode_spell_lm_v1(bytes: &[u8]) -> Result<SpellLmModel, ConfusionDecodeError> {
    let mut r = Reader::new(bytes);
    if r.take(4)? != SPELL_LM_MAGIC || r.byte()? != SPELL_LM_VERSION {
        return Err(ConfusionDecodeError("bad spell-lm magic or version"));
    }
    let n_vocab = r.count()?;
    let mut vocab = Vec::with_capacity(r.cap(n_vocab));
    for _ in 0..n_vocab {
        vocab.push(r.string()?);
    }
    let n_uni = r.count()?;
    let unigrams = r.take(n_uni)?.to_vec();
    let n_bi = r.count()?;
    let mut col_a = Vec::with_capacity(r.cap(n_bi));
    let mut prev = 0u32;
    for _ in 0..n_bi {
        prev = prev.wrapping_add(r.u32v()?);
        col_a.push(prev);
    }
    let mut col_b: Vec<u32> = Vec::with_capacity(r.cap(n_bi));
    for i in 0..n_bi {
        let delta = r.u32v()?;
        let val = if i > 0 && col_a[i] == col_a[i - 1] {
            col_b[i - 1].wrapping_add(delta)
        } else {
            delta
        };
        col_b.push(val);
    }
    let scores = r.take(n_bi)?;
    let mut bigrams = Vec::with_capacity(r.cap(n_bi));
    for i in 0..n_bi {
        bigrams.push((col_a[i], col_b[i], scores[i]));
    }
    if r.remaining() != 0 {
        return Err(ConfusionDecodeError("trailing bytes in spell-lm"));
    }
    Ok(SpellLmModel {
        vocab,
        unigrams,
        bigrams,
    })
}

/// Deserialize a [`SpellLmModel`] from gzipped/raw `RLSL1` bytes (falling back to legacy `rkyv`).
///
/// # Errors
/// Returns an error if `bytes` is not a valid `RLSL1` or legacy archived [`SpellLmModel`].
pub fn deserialize_spell_lm(bytes: &[u8]) -> Result<SpellLmModel, rkyv::rancor::Error> {
    let owned = unwrap_gzip_rkyv(bytes)?;
    let inner = owned.as_deref().unwrap_or(bytes);
    if inner.starts_with(SPELL_LM_MAGIC) {
        decode_spell_lm_v1(inner).map_err(|e| {
            <rkyv::rancor::Error as rkyv::rancor::Source>::new(e)
        })
    } else {
        rkyv::from_bytes::<SpellLmModel, rkyv::rancor::Error>(&align_bytes(inner))
    }
}

// ── L3 confusion artifact codec ──────────────────────────────────────────────────────────────
//
// The confusion model is dominated by `bigrams` (≈170k `(u32,u32,u32)` triples for en); stored as
// rkyv's contiguous little-endian struct array it brotli'd at only ~2.9× (the worst of any artifact).
// rkyv buys nothing here at runtime — the loader fully deserializes into owned `Vec`s/`HashMap`s (see
// `ConfusionChecker::new`), never zero-copy `access` — so we use a compact custom encoding instead:
// columnar (struct-of-arrays) + delta on the sorted index columns + LEB128 varints throughout. That
// shrinks the brotli'd artifact ~22% (and proportionally more on the heavy-confusion languages).
//
// Format (little-endian, versioned): MAGIC, VERSION, then for each section a varint count followed by
// its columns. Sorted index columns are delta-encoded; counts are raw varints. The MAGIC lets a stale
// rkyv artifact (or fuzz garbage) be rejected cleanly instead of mis-parsed.

const CONFUSION_MAGIC: &[u8; 4] = b"RLTC";
const CONFUSION_VERSION: u8 = 1;

/// Malformed confusion artifact — wrapped into the `rkyv::rancor::Error` the public API already
/// returns, so callers are unchanged.
#[derive(Debug)]
struct ConfusionDecodeError(&'static str);

impl core::fmt::Display for ConfusionDecodeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "malformed confusion artifact: {}", self.0)
    }
}

impl core::error::Error for ConfusionDecodeError {}

/// Append `v` as an LEB128 unsigned varint.
fn write_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

fn write_len(out: &mut Vec<u8>, len: usize) {
    write_varint(out, len as u64);
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    write_len(out, s.len());
    out.extend_from_slice(s.as_bytes());
}

/// Encode a sorted `(idx, count)` array: idx column delta-encoded, count column raw — both varint.
fn write_unigrams(out: &mut Vec<u8>, rows: &[(u32, u32)]) {
    write_len(out, rows.len());
    let mut prev = 0u32;
    for &(idx, _) in rows {
        write_varint(out, u64::from(idx.wrapping_sub(prev)));
        prev = idx;
    }
    for &(_, count) in rows {
        write_varint(out, u64::from(count));
    }
}

/// Encode a `(a, b, count)` array sorted by `(a, b)`: column `a` delta-encoded; column `b`
/// delta-encoded *within* each equal-`a` run (it strictly increases there) and raw at run boundaries;
/// column `count` raw. Columnar so brotli sees three homogeneous streams.
fn write_triples(out: &mut Vec<u8>, rows: &[(u32, u32, u32)]) {
    write_len(out, rows.len());
    let mut prev_a = 0u32;
    for &(a, _, _) in rows {
        write_varint(out, u64::from(a.wrapping_sub(prev_a)));
        prev_a = a;
    }
    for (i, &(a, b, _)) in rows.iter().enumerate() {
        if i > 0 && rows[i - 1].0 == a {
            write_varint(out, u64::from(b.wrapping_sub(rows[i - 1].1)));
        } else {
            write_varint(out, u64::from(b));
        }
    }
    for &(_, _, count) in rows {
        write_varint(out, u64::from(count));
    }
}

/// Serialize a [`ConfusionModel`] to the compact columnar/varint artifact (see module note above).
#[must_use]
pub fn serialize_confusion(model: &ConfusionModel) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(CONFUSION_MAGIC);
    out.push(CONFUSION_VERSION);
    write_len(&mut out, model.pairs.len());
    for p in &model.pairs {
        write_str(&mut out, &p.a);
        write_str(&mut out, &p.b);
        out.extend_from_slice(&p.factor.to_le_bytes());
        out.push(u8::from(p.symmetric));
    }
    write_len(&mut out, model.vocab.len());
    for s in &model.vocab {
        write_str(&mut out, s);
    }
    write_unigrams(&mut out, &model.unigrams);
    write_triples(&mut out, &model.bigrams);
    write_triples(&mut out, &model.left_pos);
    write_triples(&mut out, &model.right_pos);
    wrap_gzip(&out).unwrap_or(out)
}

/// Bounds-checked cursor over the artifact bytes — every read returns `Err` rather than panicking, so
/// arbitrary/fuzz input fails gracefully.
struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn byte(&mut self) -> Result<u8, ConfusionDecodeError> {
        let b = *self
            .buf
            .get(self.pos)
            .ok_or(ConfusionDecodeError("unexpected end of input"))?;
        self.pos += 1;
        Ok(b)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], ConfusionDecodeError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(ConfusionDecodeError("length overflow"))?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or(ConfusionDecodeError("unexpected end of input"))?;
        self.pos = end;
        Ok(slice)
    }

    fn varint(&mut self) -> Result<u64, ConfusionDecodeError> {
        let mut result = 0u64;
        for i in 0..10u32 {
            let b = self.byte()?;
            result |= u64::from(b & 0x7f) << (7 * i);
            if b & 0x80 == 0 {
                return Ok(result);
            }
        }
        Err(ConfusionDecodeError("varint too long"))
    }

    fn u32v(&mut self) -> Result<u32, ConfusionDecodeError> {
        u32::try_from(self.varint()?).map_err(|_| ConfusionDecodeError("u32 out of range"))
    }

    /// A length, capped at `remaining()` so a corrupt huge count can't trigger a giant pre-allocation
    /// (each element consumes ≥1 byte, so the true count never exceeds the bytes left).
    fn count(&mut self) -> Result<usize, ConfusionDecodeError> {
        let n =
            usize::try_from(self.varint()?).map_err(|_| ConfusionDecodeError("count overflow"))?;
        Ok(n)
    }

    fn cap(&self, n: usize) -> usize {
        n.min(self.remaining())
    }

    fn f32(&mut self) -> Result<f32, ConfusionDecodeError> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn string(&mut self) -> Result<String, ConfusionDecodeError> {
        let n = self.count()?;
        let bytes = self.take(n)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| ConfusionDecodeError("invalid utf-8"))
    }
}

fn read_unigrams(r: &mut Reader<'_>) -> Result<Vec<(u32, u32)>, ConfusionDecodeError> {
    let n = r.count()?;
    let mut idx = Vec::with_capacity(r.cap(n));
    let mut prev = 0u32;
    for _ in 0..n {
        prev = prev.wrapping_add(r.u32v()?);
        idx.push(prev);
    }
    let mut out = Vec::with_capacity(r.cap(n));
    for &i in &idx {
        out.push((i, r.u32v()?));
    }
    Ok(out)
}

fn read_triples(reader: &mut Reader<'_>) -> Result<Vec<(u32, u32, u32)>, ConfusionDecodeError> {
    let n = reader.count()?;
    let mut col_a = Vec::with_capacity(reader.cap(n));
    let mut prev = 0u32;
    for _ in 0..n {
        prev = prev.wrapping_add(reader.u32v()?);
        col_a.push(prev);
    }
    let mut col_b: Vec<u32> = Vec::with_capacity(reader.cap(n));
    for i in 0..n {
        let delta = reader.u32v()?;
        let value = if i > 0 && col_a[i] == col_a[i - 1] {
            col_b[i - 1].wrapping_add(delta)
        } else {
            delta
        };
        col_b.push(value);
    }
    let mut out = Vec::with_capacity(reader.cap(n));
    for i in 0..n {
        out.push((col_a[i], col_b[i], reader.u32v()?));
    }
    Ok(out)
}

fn decode_confusion(bytes: &[u8]) -> Result<ConfusionModel, ConfusionDecodeError> {
    let mut r = Reader::new(bytes);
    if r.take(4)? != CONFUSION_MAGIC || r.byte()? != CONFUSION_VERSION {
        return Err(ConfusionDecodeError("bad magic or version"));
    }
    let n_pairs = r.count()?;
    let mut pairs = Vec::with_capacity(r.cap(n_pairs));
    for _ in 0..n_pairs {
        pairs.push(ConfusionPair {
            a: r.string()?,
            b: r.string()?,
            factor: r.f32()?,
            symmetric: r.byte()? != 0,
        });
    }
    let n_vocab = r.count()?;
    let mut vocab = Vec::with_capacity(r.cap(n_vocab));
    for _ in 0..n_vocab {
        vocab.push(r.string()?);
    }
    Ok(ConfusionModel {
        pairs,
        vocab,
        unigrams: read_unigrams(&mut r)?,
        bigrams: read_triples(&mut r)?,
        left_pos: read_triples(&mut r)?,
        right_pos: read_triples(&mut r)?,
    })
}

/// Deserialize a [`ConfusionModel`] from its compact columnar/varint artifact (see [`serialize_confusion`]).
///
/// # Errors
/// Returns an error if `bytes` is not a valid confusion artifact (bad magic/version, truncated, or
/// malformed) — never panics, so it is safe on untrusted input.
pub fn deserialize_confusion(bytes: &[u8]) -> Result<ConfusionModel, rkyv::rancor::Error> {
    let owned = unwrap_gzip_rkyv(bytes)?;
    let inner = owned.as_deref().unwrap_or(bytes);
    decode_confusion(inner).map_err(rkyv::rancor::Source::new)
}

/// One element of a rule's pattern. Known constructs get explicit variants; the `<filter>` escape
/// hatch and not-yet-lowered constructs land in [`Construct::Opaque`] (the coverage-metric tail).
#[derive(Debug, Clone, Archive, Serialize, Deserialize, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "arbitrary", derive(arbitrary::Arbitrary))]
#[non_exhaustive]
pub enum Construct {
    /// A `<token>` matcher.
    Token(TokenPat),
    /// A `<token>` whose text is another matched token's (`<match no>` inside the token).
    RefToken(Box<RefToken>),
    /// An `<or>` group: one token position that matches if **any** alternative matches.
    Or(Vec<TokenPat>),
    /// An `<and>` group: one token position that matches if **all** constraints hold on it.
    And(Vec<TokenPat>),
    /// Opening boundary of a `<marker>…</marker>` (the span a diagnostic applies to). Markers
    /// delimit a contiguous run, so a flat start/end pair represents them without recursion.
    MarkerStart,
    /// Closing boundary of a `<marker>`. See [`Construct::MarkerStart`].
    MarkerEnd,
    /// Opening boundary of a `<unify>…</unify>` feature-agreement block. All elements between this
    /// and [`Construct::UnifyEnd`] (except those inside [`Construct::UnifyIgnoreStart`]..
    /// [`Construct::UnifyIgnoreEnd`]) must agree on the listed features unless `negate` is true.
    UnifyStart {
        /// `negate="yes"`: the rule matches only when unification FAILS across the tokens.
        negate: bool,
        /// Features to unify, each carrying its equivalence `(type, TokenPat)` pairs.
        features: Vec<UnifyFeatureDef>,
    },
    /// Closing boundary of a `<unify>` block.
    UnifyEnd,
    /// Opening boundary of a `<unify-ignore>` neutral span inside `<unify>`.
    UnifyIgnoreStart,
    /// Closing boundary of a `<unify-ignore>` span.
    UnifyIgnoreEnd,
    /// A rule-level `<regexp>`: the whole rule matches a regex over the sentence text (rather than
    /// the token sequence). `mark` is the 1-based capture group delimiting the error span (the whole
    /// match when `None`); suggestions reference capture groups by `\N`.
    Regexp {
        /// The regular expression source.
        pattern: String,
        /// The capture group to mark as the error span (1-based), or the whole match.
        mark: Option<usize>,
        /// `case_sensitive="yes"`.
        case_sensitive: bool,
    },
    /// A structurally-recognized construct whose matching semantics are not yet lowered
    /// (`<phraseref>` to an undefined phrase). The `kind` is the LT element name,
    /// preserved so coverage gaps are named rather than silent.
    Unsupported {
        /// The LT element name this stands in for.
        kind: String,
    },
    /// The `<filter class="…" args="…">` escape hatch, or any construct deferred to a shim.
    /// Carrying the class + raw args keeps coverage countable and the rule shimmable later.
    Opaque {
        /// The Java filter class name (e.g. `"FindSuggestionsFilter"`).
        class: String,
        /// Raw, un-interpreted `args` attribute, preserved verbatim for a future shim.
        args: String,
    },
}

/// One `<feature id="…">` inside a [`Construct::UnifyStart`] block, carrying its resolved
/// `<equivalence>` token patterns from the grammar's top-level `<unification>` definitions.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "arbitrary", derive(arbitrary::Arbitrary))]
pub struct UnifyFeatureDef {
    /// Feature name (e.g. `"numero"`, `"genero"`).
    pub feature: String,
    /// `(type_name, TokenPat)` pairs to test for this feature.
    pub equivalences: Vec<(String, TokenPat)>,
}

impl Construct {
    /// Whether this construct is the `<filter>`/unsupported escape hatch.
    #[must_use]
    pub fn is_opaque(&self) -> bool {
        matches!(self, Construct::Opaque { .. })
    }
}

/// A `<token>` pattern matcher: the attributes that select which token(s) it matches.
#[derive(
    Debug, Clone, Default, Archive, Serialize, Deserialize, serde::Serialize, serde::Deserialize,
)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "fields mirror LT's token attributes 1:1"
)]
#[cfg_attr(feature = "arbitrary", derive(arbitrary::Arbitrary))]
pub struct TokenPat {
    /// The token's literal surface text, or — when [`regexp`](Self::regexp) is set — a regex over
    /// the surface form. `None` for tokens matched purely by POS tag.
    pub text: Option<String>,
    /// A part-of-speech constraint (LT tagset); a regex when [`postag_regexp`](Self::postag_regexp)
    /// is set, otherwise a literal tag.
    pub postag: Option<String>,
    /// `regexp="yes"`: [`text`](Self::text) is a regular expression, not a literal.
    pub regexp: bool,
    /// `postag_regexp="yes"`: [`postag`](Self::postag) is a regular expression, not a literal tag.
    pub postag_regexp: bool,
    /// `negate_pos="yes"`: the POS test is inverted (the token must have a reading whose tag does
    /// *not* match [`postag`](Self::postag)).
    pub negate_pos: bool,
    /// `negate="yes"`: the token matches when its text does *not* match [`text`](Self::text); the
    /// POS constraint still has to hold. A negated token without text matches nothing (as in LT).
    pub negate: bool,
    /// `inflected="yes"`: match any inflected form of [`text`](Self::text) as a lemma.
    pub inflected: bool,
    /// `min`: minimum number of consecutive tokens this element matches.
    pub min: Option<i32>,
    /// `max`: maximum number of consecutive tokens this element matches.
    pub max: Option<i32>,
    /// `skip`: how many tokens may be skipped before the next element must match.
    pub skip: Option<i32>,
    /// `case_sensitive="yes"`: match [`text`](Self::text) case-sensitively (default is insensitive).
    pub case_sensitive: bool,
    /// `spacebefore`: whether whitespace must (`Some(true)`) or must not (`Some(false)`) precede this
    /// token; `None` (LT's `ignore`, the default) places no constraint. Drives spacing rules like
    /// `ESPACIO_DESPUES_DE_PUNTO` — without it they fire on already-correct text and emit no-op fixes.
    pub space_before: Option<bool>,
    /// `<exception>` children: the token does *not* match if any exception matches it.
    pub exceptions: Vec<ExceptionPat>,
    /// `chunk` / `chunk_re`: a chunk tag the token must carry. Not archived with the token: few
    /// tokens have one, and a field on every token grew the English grammar artifact by 5 to 9 %.
    /// [`serialize_rules`] moves it to a side table and [`deserialize_rules`] puts it back.
    #[rkyv(with = rkyv::with::Skip)]
    pub chunk: Option<Box<ChunkPat>>,
}

/// A token's `chunk` (`regexp` false) or `chunk_re` (`regexp` true) attribute: LT's `ChunkTag`.
///
/// LT tests it against the token's chunk tags (`AbstractPatternRulePerformer.testAllReadings`, v6.8
/// lines 246-262): one of them equals [`tag`](Self::tag), or matches it in full as a regex, and the
/// outcome is inverted by the token's `negate`.
#[derive(
    Debug,
    Clone,
    Default,
    PartialEq,
    Eq,
    Archive,
    Serialize,
    Deserialize,
    serde::Serialize,
    serde::Deserialize,
)]
#[cfg_attr(feature = "arbitrary", derive(arbitrary::Arbitrary))]
pub struct ChunkPat {
    /// The chunk tag (`B-NP-singular`), or a regex over chunk tags.
    pub tag: String,
    /// `chunk_re`: [`tag`](Self::tag) is a regular expression.
    pub regexp: bool,
}

/// A `<token>` with a `<match no="N"/>` child: its [`text`](TokenPat::text) holds the placeholder
/// `\N` (LT's own spelling), which is replaced at match time by the text of another matched token.
///
/// A [`Construct`] of its own, behind a `Box`, so that the ordinary token (almost all of them) does
/// not pay for the field: as an inline `Option` on [`TokenPat`] it grew every artifact by 7 to 50 %.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "arbitrary", derive(arbitrary::Arbitrary))]
pub struct RefToken {
    /// The token's other constraints (POS, `inflected`, `negate`, exceptions, …).
    pub token: TokenPat,
    /// Where the text comes from.
    pub back_ref: BackRef,
}

/// A `<match no="N"/>` inside a pattern `<token>`: the token's text is built from the text of a token
/// matched earlier in the same sentence (LT `PatternToken.compile`, `MatchState.toTokenString`, v6.8).
///
/// `no` is **not** the 1-based pattern position that `<match>` uses in a suggestion: LT resolves it
/// as the offset of the sentence token from the first matched one (`PatternTokenMatcher.resolveReference`:
/// `firstMatchToken + no`), so `no="0"` is the first matched token and a `skip` or an optional element
/// in between shifts nothing.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "arbitrary", derive(arbitrary::Arbitrary))]
pub struct BackRef {
    /// The referenced token's offset from the first matched token (0 is that token itself).
    pub no: usize,
    /// `case_conversion`, applied to the referenced token's text.
    pub case: Case,
    /// `(regexp_match, regexp_replace)` applied to the referenced token's text before `case`.
    pub transform: Option<(String, String)>,
    /// `postag` (with `postag_regexp` and `postag_replace`): use the forms the synthesizer generates
    /// for the referenced token instead of its own text, joined with `|`.
    pub synth: Option<BackRefSynth>,
}

/// The `postag` part of a [`BackRef`], as on a suggestion's `<match postag="…">`.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "arbitrary", derive(arbitrary::Arbitrary))]
pub struct BackRefSynth {
    /// The target tag, or a regex over the referenced token's tags.
    pub postag: String,
    /// `postag_regexp="yes"`.
    pub postag_regexp: bool,
    /// `postag_replace`: a (Java) replacement building the target tag from each matching tag.
    pub postag_replace: Option<String>,
}

/// Which token an `<exception>` is checked against (LT's `scope` attribute).
#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    Archive,
    Serialize,
    Deserialize,
    serde::Serialize,
    serde::Deserialize,
)]
#[cfg_attr(feature = "arbitrary", derive(arbitrary::Arbitrary))]
pub enum ExceptionScope {
    /// The token the exception belongs to (default).
    #[default]
    Current,
    /// The token(s) following it: the immediately next token, and every token a `skip` passes over.
    Next,
    /// The token preceding it.
    Previous,
}

/// A `<token>`'s `<exception>`: a lighter token-like matcher that, when it matches the candidate,
/// disqualifies the enclosing token from matching.
#[derive(
    Debug, Clone, Default, Archive, Serialize, Deserialize, serde::Serialize, serde::Deserialize,
)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "fields mirror LT's exception attributes 1:1"
)]
#[cfg_attr(feature = "arbitrary", derive(arbitrary::Arbitrary))]
pub struct ExceptionPat {
    /// Literal surface text, or a regex when [`regexp`](Self::regexp) is set.
    pub text: Option<String>,
    /// A part-of-speech constraint; a regex when [`postag_regexp`](Self::postag_regexp) is set.
    pub postag: Option<String>,
    /// `regexp="yes"`: [`text`](Self::text) is a regular expression.
    pub regexp: bool,
    /// `postag_regexp="yes"`: [`postag`](Self::postag) is a regular expression, not a literal tag.
    pub postag_regexp: bool,
    /// `negate_pos="yes"`: the POS test is inverted.
    pub negate_pos: bool,
    /// `inflected="yes"`: match [`text`](Self::text) against the candidate's lemmas.
    pub inflected: bool,
    /// `negate="yes"`: the exception's text test is inverted; its POS constraint still has to hold.
    pub negate: bool,
    /// `case_sensitive="yes"`: match text case-sensitively.
    pub case_sensitive: bool,
    /// `scope`: which token the exception is checked against (`current`, `next` or `previous`).
    pub scope: ExceptionScope,
    /// `spacebefore`: whether whitespace must (`Some(true)`) or must not (`Some(false)`) precede the
    /// token the exception is checked against; `None` (LT's `ignore`, the default) places none.
    pub space_before: Option<bool>,
}

/// A disambiguation rule: a pattern (with an optional `<marker>` delimiting the affected tokens) plus
/// the tag action to apply to the marked tokens when it matches. Lowered from `disambiguation.xml`,
/// which uses the same pattern vocabulary as `grammar.xml`. Run after tagging, before the L2 matcher,
/// to narrow/fix the over-generated raw-lexicon tags the grammar rules then key on.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "arbitrary", derive(arbitrary::Arbitrary))]
pub struct DisambigRule {
    /// LT rule id (or enclosing group id), for debugging.
    pub id: String,
    /// The ordered pattern, with `MarkerStart`/`MarkerEnd` bounding the tokens the action mutates
    /// (the whole match when there is no marker).
    pub pattern: Vec<Construct>,
    /// `<antipattern>`s: if any matches overlapping the rule's match, the action is suppressed (LT's
    /// exception-by-context mechanism). Without these a disambig rule over-applies — mutating tags in
    /// contexts the antipattern was meant to carve out.
    pub antipatterns: Vec<Vec<Construct>>,
    /// What to do to the marked tokens' tags/lemmas on a match.
    pub action: TagAction,
}

/// A single `<wd pos=… lemma=…>` reading in a disambiguation action (applied 1-to-1 per marked
/// token when multiple `<wd>` children are present).
#[derive(
    Debug,
    Clone,
    PartialEq,
    Eq,
    Archive,
    Serialize,
    Deserialize,
    serde::Serialize,
    serde::Deserialize,
)]
#[cfg_attr(feature = "arbitrary", derive(arbitrary::Arbitrary))]
pub struct WdReading {
    /// Target part-of-speech tag (`pos="…"`), if specified.
    pub pos: Option<String>,
    /// Target lemma (`lemma="…"`), if specified.
    pub lemma: Option<String>,
}

/// An entry loaded from `multiwords.txt` for `MultiWordChunker`.
#[derive(
    Debug,
    Clone,
    PartialEq,
    Eq,
    Archive,
    Serialize,
    Deserialize,
    serde::Serialize,
    serde::Deserialize,
)]
#[cfg_attr(feature = "arbitrary", derive(arbitrary::Arbitrary))]
pub struct MultiwordEntry {
    /// Multi-token surface phrase (`status quo`, `time-lapse`, `Ahmed al-Sharaa`).
    pub phrase: String,
    /// Multiword POS tag assigned to constituent tokens.
    pub postag: String,
}

/// Combined disambiguation data (`multiwords.txt` entries and ordered `disambiguation.xml` rules).
#[derive(Debug, Clone, Archive, Serialize, Deserialize, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "arbitrary", derive(arbitrary::Arbitrary))]
pub struct DisambigBundle {
    /// `MultiWordChunker` lexicon entries (run before XML disambiguation rules).
    pub multiwords: Vec<MultiwordEntry>,
    /// Ordered `disambiguation.xml` rules.
    pub rules: Vec<DisambigRule>,
}

/// What a matched [`DisambigRule`] does to the marked tokens. Operates on the token's flattened,
/// deduplicated `tags`/`lemmas` lists (or per-token `<wd>` lists).
#[derive(Debug, Clone, Archive, Serialize, Deserialize, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "arbitrary", derive(arbitrary::Arbitrary))]
#[non_exhaustive]
pub enum TagAction {
    /// `action="replace"` (LT's default): replace the marked tokens' readings with these.
    Replace {
        /// Postags to set.
        postags: Vec<String>,
        /// Lemmas to set (empty = leave the surface-derived lemmas).
        lemmas: Vec<String>,
    },
    /// `action="replace"` with per-token `<wd>` elements applied 1-to-1 across the marked tokens.
    ReplacePerToken {
        /// Per-token readings matching the marked token span length.
        readings: Vec<WdReading>,
    },
    /// `action="add"`: add these as additional readings.
    Add {
        /// Postags to add.
        postags: Vec<String>,
        /// Lemmas to add.
        lemmas: Vec<String>,
    },
    /// `action="add"` with per-token `<wd>` elements applied 1-to-1 across the marked tokens.
    AddPerToken {
        /// Per-token readings matching the marked token span length.
        readings: Vec<WdReading>,
    },
    /// `action="remove"`: drop readings whose postag (or lemma) matches one of these.
    Remove {
        /// Postags to remove (regex patterns when `postag_regexp`).
        postags: Vec<String>,
        /// Lemmas to remove.
        lemmas: Vec<String>,
        /// Whether `postags` are regexes (`postag_regexp="yes"`).
        postag_regexp: bool,
    },
    /// `action="remove"` with per-token `<wd>` elements applied 1-to-1 across the marked tokens.
    RemovePerToken {
        /// Per-token readings matching the marked token span length.
        readings: Vec<WdReading>,
    },
    /// `action="filter"`: keep only the postags matching one of these patterns.
    Filter {
        /// Postag patterns to keep (regex when `postag_regexp`).
        postags: Vec<String>,
        /// Whether `postags` are regexes (`postag_regexp="yes"`).
        postag_regexp: bool,
    },
    /// `action="filterall"`: filter every marked token against its matching pattern element's POS.
    FilterAll,
    /// `action="unify"`: retain only the readings participating in valid `<unify>` equivalence sets.
    Unify,
    /// `action="immunize"`: mark the tokens so that no grammar-rule pattern token matches them and
    /// the spelling check passes over them (LT's `DisambiguationPatternRuleReplacer`, `IMMUNIZE`).
    Immunize,
    /// `action="ignore_spelling"`: shield marked tokens from L1 spell checking.
    IgnoreSpelling,
    /// `action="addchunk"`: attach chunk tags 1-to-1 across the marked tokens.
    AddChunk {
        /// Per-token chunk tags matching the marked token span length.
        chunks: Vec<String>,
    },
    /// `<match>` postag synthesis or unrecognized action — recognized but inert.
    Unsupported,
}

impl TagAction {
    /// Whether this action is recognized but not applied (the coverage tail).
    #[must_use]
    pub fn is_unsupported(&self) -> bool {
        matches!(self, TagAction::Unsupported)
    }
}

/// Serialize `multiwords` and disambiguation `rules` together into one artifact with their tokens'
/// chunk constraints in a side table (see [`TokenPat::chunk`]).
///
/// # Errors
/// Returns an error if rkyv fails, or there are more than `u32::MAX` rules or tokens in a rule.
pub fn serialize_disambig_bundle(
    rules: &[DisambigRule],
    multiwords: &[MultiwordEntry],
) -> Result<rkyv::util::AlignedVec, rkyv::rancor::Error> {
    let mut rules = rules.to_vec();
    let chunks = take_chunks(&mut rules)?;
    let raw = rkyv::to_bytes::<rkyv::rancor::Error>(&DisambigArtifact {
        multiwords: multiwords.to_vec(),
        rules,
        chunks,
    })?;
    wrap_gzip_aligned(&raw)
}

/// Deserialize [`DisambigBundle`] from an artifact [`serialize_disambig_bundle`] wrote (accepting
/// both [`GZIP_MAGIC`] and legacy uncompressed `rkyv`).
///
/// # Errors
/// Returns an error if `bytes` is not a valid disambiguation artifact, or a chunk constraint names a
/// rule or token that does not exist.
pub fn deserialize_disambig_bundle(bytes: &[u8]) -> Result<DisambigBundle, rkyv::rancor::Error> {
    let owned = unwrap_gzip_rkyv(bytes)?;
    let raw = owned.as_deref().unwrap_or(bytes);
    let DisambigArtifact {
        multiwords,
        mut rules,
        chunks,
    } = rkyv::from_bytes::<DisambigArtifact, rkyv::rancor::Error>(&align_bytes(raw))?;
    restore_chunks(&mut rules, chunks)?;
    Ok(DisambigBundle { multiwords, rules })
}

/// Serialize disambiguation rules as the artifact [`deserialize_disambig`] reads, with their tokens'
/// chunk constraints in a side table (see [`TokenPat::chunk`]).
///
/// # Errors
/// Returns an error if rkyv fails, or there are more than `u32::MAX` rules or tokens in a rule.
pub fn serialize_disambig(
    rules: &[DisambigRule],
) -> Result<rkyv::util::AlignedVec, rkyv::rancor::Error> {
    serialize_disambig_bundle(rules, &[])
}

/// Deserialize the rules of a disambiguation artifact [`serialize_disambig`] wrote.
///
/// # Errors
/// Returns an error if `bytes` is not a valid disambiguation artifact, or a chunk constraint names a
/// rule or token that does not exist.
pub fn deserialize_disambig(bytes: &[u8]) -> Result<Vec<DisambigRule>, rkyv::rancor::Error> {
    Ok(deserialize_disambig_bundle(bytes)?.rules)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rkyv_round_trips_rules() {
        let rules = vec![Rule {
            id: "TEST_RULE".to_owned(),
            pattern: vec![
                Construct::MarkerStart,
                Construct::Token(TokenPat {
                    text: Some("colour".to_owned()),
                    ..Default::default()
                }),
                Construct::MarkerEnd,
                Construct::Opaque {
                    class: "FindSuggestionsFilter".to_owned(),
                    args: "field:foo".to_owned(),
                },
            ],
            antipatterns: vec![vec![Construct::Token(TokenPat {
                text: Some("colour".to_owned()),
                ..Default::default()
            })]],
            message: "Use the American spelling.".to_owned(),
            suggestions: vec![Suggestion {
                parts: vec![SugPart::Text("color".to_owned())],
            }],
            priority: 0,
        }];

        let bytes = serialize_rules(&rules).expect("serialize");
        let back = deserialize_rules(&bytes).expect("deserialize");

        assert_eq!(back.len(), 1);
        assert_eq!(back[0].id, "TEST_RULE");
        assert!(back[0].is_opaque(), "filter rule must count as opaque");
    }

    /// Chunk constraints survive the artifact on the tokens they were on, in the pattern, inside a
    /// group and in an antipattern, and a dangling side-table entry is an error.
    #[test]
    fn chunk_constraints_round_trip_through_the_side_table() {
        let chunk = |tag: &str| {
            Some(Box::new(ChunkPat {
                tag: tag.to_owned(),
                regexp: true,
            }))
        };
        let tok = |c| TokenPat {
            chunk: c,
            ..Default::default()
        };
        let rule = |id: &str| Rule {
            id: id.to_owned(),
            pattern: vec![
                Construct::Token(tok(None)),
                Construct::Or(vec![tok(None), tok(chunk("B-VP"))]),
            ],
            antipatterns: vec![vec![Construct::Token(tok(chunk("E-NP.*")))]],
            message: String::new(),
            suggestions: vec![],
            priority: 0,
        };
        let rules = vec![rule("PLAIN"), rule("SECOND")];
        let back = deserialize_rules(&serialize_rules(&rules).expect("serialize")).expect("load");
        let tags = |r: &mut Rule| -> Vec<Option<String>> {
            r.tokens_mut()
                .map(|t| t.chunk.as_ref().map(|c| c.tag.clone()))
                .collect()
        };
        for mut r in back {
            assert_eq!(
                tags(&mut r),
                [
                    None,
                    None,
                    Some("B-VP".to_owned()),
                    Some("E-NP.*".to_owned())
                ]
            );
        }
        // The archive holds the constraints apart: a token-free rule list cannot take them.
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&GrammarArtifact {
            rules: vec![],
            chunks: ChunkTable {
                at: vec![ChunkAt {
                    rule: 0,
                    token: 0,
                    chunk: 0,
                }],
                tags: vec![ChunkPat::default()],
            },
        })
        .expect("serialize");
        assert!(deserialize_rules(&bytes).is_err());
    }

    #[test]
    fn disambiguation_chunk_constraints_round_trip_through_the_side_table() {
        let tok = |tag: Option<&str>| TokenPat {
            chunk: tag.map(|tag| {
                Box::new(ChunkPat {
                    tag: tag.to_owned(),
                    regexp: false,
                })
            }),
            ..Default::default()
        };
        let rules = vec![DisambigRule {
            id: "E_NP_VBP".to_owned(),
            pattern: vec![
                Construct::And(vec![tok(Some("E-NP-plural")), tok(None)]),
                Construct::Token(tok(None)),
            ],
            antipatterns: vec![vec![Construct::Token(tok(Some("B-VP")))]],
            action: TagAction::Unsupported,
        }];
        let mut back =
            deserialize_disambig(&serialize_disambig(&rules).expect("serialize")).expect("load");
        let tags: Vec<Option<String>> = back[0]
            .tokens_mut()
            .map(|t| t.chunk.as_ref().map(|c| c.tag.clone()))
            .collect();
        assert_eq!(
            tags,
            [
                Some("E-NP-plural".to_owned()),
                None,
                None,
                Some("B-VP".to_owned())
            ]
        );
    }

    #[test]
    fn disambig_bundle_round_trips_multiwords_chunks_and_actions() {
        let tok = |tag: Option<&str>| TokenPat {
            chunk: tag.map(|t| {
                Box::new(ChunkPat {
                    tag: t.to_owned(),
                    regexp: false,
                })
            }),
            ..Default::default()
        };
        let multiwords = vec![MultiwordEntry {
            phrase: "status quo".to_owned(),
            postag: "NN:UN".to_owned(),
        }];
        let rules = vec![
            DisambigRule {
                id: "R1".to_owned(),
                pattern: vec![Construct::Token(tok(Some("B-NP")))],
                antipatterns: vec![],
                action: TagAction::ReplacePerToken {
                    readings: vec![WdReading {
                        pos: Some("NN".to_owned()),
                        lemma: Some("x".to_owned()),
                    }],
                },
            },
            DisambigRule {
                id: "R2".to_owned(),
                pattern: vec![Construct::Token(tok(None))],
                antipatterns: vec![],
                action: TagAction::AddChunk {
                    chunks: vec!["GV".to_owned()],
                },
            },
        ];
        let bytes = serialize_disambig_bundle(&rules, &multiwords).expect("serialize");
        let bundle = deserialize_disambig_bundle(&bytes).expect("deserialize");
        assert_eq!(bundle.multiwords, multiwords);
        assert_eq!(bundle.rules.len(), 2);
        assert!(matches!(
            &bundle.rules[0].pattern[0],
            Construct::Token(t) if t.chunk.as_ref().is_some_and(|c| c.tag == "B-NP" && !c.regexp)
        ));
        assert!(matches!(
            &bundle.rules[0].action,
            TagAction::ReplacePerToken { readings } if readings.len() == 1
        ));
        assert!(matches!(
            &bundle.rules[1].action,
            TagAction::AddChunk { chunks } if chunks == &["GV".to_owned()]
        ));
    }

    fn sample_confusion() -> ConfusionModel {
        ConfusionModel {
            pairs: vec![
                ConfusionPair {
                    a: "their".to_owned(),
                    b: "there".to_owned(),
                    factor: 10.0,
                    symmetric: true,
                },
                ConfusionPair {
                    a: "affect".to_owned(),
                    b: "effect".to_owned(),
                    factor: 2.5,
                    symmetric: false,
                },
            ],
            vocab: vec!["the".to_owned(), "their".to_owned(), "there".to_owned()],
            unigrams: vec![(0, 9000), (1, 42), (2, 37)],
            // Sorted by (a, b); two share a=0 (exercises within-run b delta) and one starts a new run.
            bigrams: vec![(0, 1, 5), (0, 2, 8), (1, 2, 3)],
            left_pos: vec![(0, 0, 1), (0, 5, 2), (3, 1, 7)],
            right_pos: vec![(1, 4, 6)],
        }
    }

    fn assert_confusion_eq(a: &ConfusionModel, b: &ConfusionModel) {
        assert_eq!(a.vocab, b.vocab);
        assert_eq!(a.unigrams, b.unigrams);
        assert_eq!(a.bigrams, b.bigrams);
        assert_eq!(a.left_pos, b.left_pos);
        assert_eq!(a.right_pos, b.right_pos);
        assert_eq!(a.pairs.len(), b.pairs.len());
        for (x, y) in a.pairs.iter().zip(&b.pairs) {
            assert_eq!(
                (&x.a, &x.b, x.factor, x.symmetric),
                (&y.a, &y.b, y.factor, y.symmetric)
            );
        }
    }

    #[test]
    fn confusion_round_trips() {
        let model = sample_confusion();
        let bytes = serialize_confusion(&model);
        let back = deserialize_confusion(&bytes).expect("deserialize");
        assert_confusion_eq(&model, &back);
    }

    #[test]
    fn confusion_round_trips_empty() {
        let model = ConfusionModel {
            pairs: vec![],
            vocab: vec![],
            unigrams: vec![],
            bigrams: vec![],
            left_pos: vec![],
            right_pos: vec![],
        };
        let bytes = serialize_confusion(&model);
        assert_confusion_eq(&model, &deserialize_confusion(&bytes).expect("deserialize"));
    }

    #[test]
    fn confusion_rejects_garbage_without_panicking() {
        // Bad magic, truncation, and arbitrary bytes must all error cleanly (fuzz contract).
        assert!(deserialize_confusion(b"").is_err());
        assert!(deserialize_confusion(b"not-an-artifact").is_err());
        assert!(deserialize_confusion(b"RLTC\x01\xff\xff\xff").is_err());
        let good = serialize_confusion(&sample_confusion());
        for cut in 0..good.len() {
            // Every truncation of a valid artifact must error, never panic.
            let _ = deserialize_confusion(&good[..cut]);
        }
    }

    #[test]
    fn spell_lm_round_trips_and_reads_legacy_rkyv() {
        let model = SpellLmModel {
            vocab: vec!["the".into(), "cat".into(), "sat".into(), "mat".into()],
            unigrams: vec![200, 120, 90, 80],
            bigrams: vec![(0, 1, 150), (0, 3, 100), (1, 2, 110), (2, 0, 95)],
        };
        let compact = serialize_spell_lm(&model).expect("serialize RLSL1");
        assert!(compact.starts_with(GZIP_MAGIC));
        let inner = unwrap_gzip(&compact).expect("gunzip").expect("wrapped");
        assert!(inner.starts_with(SPELL_LM_MAGIC));
        let back = deserialize_spell_lm(&compact).expect("deserialize RLSL1");
        assert_eq!(back.vocab, model.vocab);
        assert_eq!(back.unigrams, model.unigrams);
        assert_eq!(back.bigrams, model.bigrams);

        // Legacy rkyv fallback.
        let legacy = rkyv::to_bytes::<rkyv::rancor::Error>(&model).expect("legacy rkyv");
        let back_legacy = deserialize_spell_lm(&legacy).expect("deserialize legacy");
        assert_eq!(back_legacy.vocab, model.vocab);
        assert_eq!(back_legacy.unigrams, model.unigrams);
        assert_eq!(back_legacy.bigrams, model.bigrams);

        // Truncation never panics.
        for cut in 0..compact.len() {
            assert!(deserialize_spell_lm(&compact[..cut]).is_err());
        }
    }
}
