//! The `spell.rkyv` artifact: LanguageTool's spelling resources for one language, as `cargo xtask
//! build-spell` extracts them from LT's jars.
//!
//! The artifact keeps the resource files as LanguageTool ships them, keyed by their path under
//! `org/languagetool/resource/`, so that every rule for reading them (comments, `#` tags, flag
//! expansion, line joining across concatenated files) runs in this crate as it does in Java. The one
//! derived table is German's verb forms: `LineExpander` expands `ab_reisen` lines through the German
//! synthesizer, whose dictionary is too large to ship for that alone, so `build-spell` stores the
//! forms each such verb has.

use rkyv::{Archive, Deserialize, Serialize};

/// Format version; bumped whenever [`SpellData`]'s layout or meaning changes.
pub const SPELL_FORMAT_VERSION: u32 = 1;

/// One resource file, byte for byte.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
pub struct ResourceFile {
    /// The path under `org/languagetool/resource/`, e.g. `en/hunspell/spelling.txt`.
    pub path: String,
    /// The file's bytes.
    pub bytes: Vec<u8>,
}

/// The verb forms `GermanSynthesizer.synthesizeForPosTags(verb, tag -> tag.startsWith("VER:"))`
/// returns for one verb.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
pub struct VerbForms {
    /// The verb (lemma).
    pub verb: String,
    /// Its distinct forms, sorted (`LineExpander` puts them in a `HashSet` first).
    pub forms: Vec<String>,
}

/// Everything one language's spelling verdicts need.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
pub struct SpellData {
    /// [`SPELL_FORMAT_VERSION`] at build time.
    pub version: u32,
    /// The language: `en` (LT's en-US speller) or `de` (de-DE).
    pub lang: String,
    /// The resource files the language reads.
    pub files: Vec<ResourceFile>,
    /// German verb forms for `LineExpander` (empty for English).
    pub verb_forms: Vec<VerbForms>,
}

impl SpellData {
    /// The bytes of the resource at `path`, if the artifact has it.
    #[must_use]
    pub fn file(&self, path: &str) -> Option<&[u8]> {
        self.files
            .iter()
            .find(|f| f.path == path)
            .map(|f| f.bytes.as_slice())
    }
}

#[derive(Debug)]
struct GzipSpellError(std::io::Error);

impl std::fmt::Display for GzipSpellError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "spell gzip error: {}", self.0)
    }
}

impl std::error::Error for GzipSpellError {}

/// Serialize `data` to gzip-wrapped artifact bytes ([`rlt_ir::GZIP_MAGIC`]).
///
/// # Errors
/// Returns rkyv's error if serialization or compression fails.
pub fn to_bytes(data: &SpellData) -> Result<Vec<u8>, rkyv::rancor::Error> {
    let raw = rkyv::to_bytes::<rkyv::rancor::Error>(data)?;
    rlt_ir::wrap_gzip(&raw)
        .map_err(|e| <rkyv::rancor::Error as rkyv::rancor::Source>::new(GzipSpellError(e)))
}

/// Deserialize and validate artifact bytes (accepting [`rlt_ir::GZIP_MAGIC`] and legacy
/// uncompressed `rkyv`, at any alignment).
pub(crate) fn from_bytes(bytes: &[u8]) -> Result<SpellData, rkyv::rancor::Error> {
    let owned = rlt_ir::unwrap_gzip(bytes)
        .map_err(|e| <rkyv::rancor::Error as rkyv::rancor::Source>::new(GzipSpellError(e)))?;
    let raw = owned.as_deref().unwrap_or(bytes);
    rkyv::from_bytes::<SpellData, rkyv::rancor::Error>(&rlt_ir::align_bytes(raw))
}
