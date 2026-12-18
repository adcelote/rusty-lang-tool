//! The artifact manifest, `web-artifacts.json`: the root of trust for every download.
//!
//! `cargo xtask web-manifest` writes it with these types, and the npm package reads the same JSON.
//! It records, per language, each artifact's compressed encodings with their SHA-256 and sizes.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{Error, ErrorKind, Result};

/// One compressed encoding of an artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Variant {
    /// Flat file name on the host (`en-tagger.rkyv.gz`).
    pub asset: String,
    /// Hex SHA-256 of the compressed bytes: checked after download, and the cache key.
    pub sha256: String,
    /// Compressed size in bytes.
    pub bytes: u64,
}

/// One artifact in every encoding published, plus its decompressed size.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Artifact {
    pub gzip: Variant,
    /// Present when a brotli encoding (about a third smaller) is published.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub brotli: Option<Variant>,
    /// Decompressed size in bytes.
    pub raw_bytes: u64,
}

/// One language's artifacts, keyed by file (`tagger.rkyv`, `grammar.rkyv`, …).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LanguageEntry {
    /// Display name (`English`).
    pub label: String,
    /// Sum of the gzip sizes of the language's files.
    pub total_bytes: u64,
    pub files: BTreeMap<String, Artifact>,
}

/// The manifest, in its current (v2) shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Manifest {
    pub schema_version: u32,
    /// The LanguageTool release the artifacts were built from.
    pub lt_version: String,
    /// Artifacts every language uses (`segment.srx`).
    pub shared: BTreeMap<String, Artifact>,
    pub languages: BTreeMap<String, LanguageEntry>,
}

/// The files a language needs, and the ones it may ship.
pub(crate) const REQUIRED_FILES: [&str; 2] = ["tagger.rkyv", "grammar.rkyv"];
pub(crate) const OPTIONAL_FILES: [&str; 5] = [
    "disambig.rkyv",
    "confusion.rkyv",
    "synth.rkyv",
    "compound-rule.txt",
    "spell.rkyv",
];
pub(crate) const SEGMENT_SRX: &str = "segment.srx";

/// A v1 entry: gzip only, with the variant fields inline.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ArtifactV1 {
    asset: String,
    sha256: String,
    bytes: u64,
    raw_bytes: u64,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawArtifact {
    V2(Artifact),
    V1(ArtifactV1),
}

impl From<RawArtifact> for Artifact {
    fn from(raw: RawArtifact) -> Self {
        match raw {
            RawArtifact::V2(a) => a,
            RawArtifact::V1(a) => Artifact {
                gzip: Variant {
                    asset: a.asset,
                    sha256: a.sha256,
                    bytes: a.bytes,
                },
                brotli: None,
                raw_bytes: a.raw_bytes,
            },
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawLanguage {
    label: String,
    total_bytes: u64,
    files: BTreeMap<String, RawArtifact>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawManifest {
    schema_version: u32,
    lt_version: String,
    shared: BTreeMap<String, RawArtifact>,
    languages: BTreeMap<String, RawLanguage>,
}

fn invalid(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::ManifestInvalid, message)
}

fn check_variant(v: &Variant, at: &str) -> Result<()> {
    let flat = !v.asset.is_empty()
        && v.asset
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'));
    if !flat {
        return Err(invalid(format!(
            "{at}: asset {:?} is not a flat file name",
            v.asset
        )));
    }
    let hex = v.sha256.len() == 64
        && v.sha256
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
    if !hex {
        return Err(invalid(format!(
            "{at}: sha256 {:?} is not a hex SHA-256",
            v.sha256
        )));
    }
    Ok(())
}

fn check_artifact(a: &Artifact, at: &str) -> Result<()> {
    check_variant(&a.gzip, at)?;
    a.brotli.as_ref().map_or(Ok(()), |b| check_variant(b, at))
}

fn check_language_code(code: &str) -> Result<()> {
    let (base, region) = code
        .split_once('-')
        .map_or((code, None), |(b, r)| (b, Some(r)));
    let base_ok = (2..=3).contains(&base.len()) && base.bytes().all(|b| b.is_ascii_lowercase());
    let region_ok = region
        .is_none_or(|r| (2..=4).contains(&r.len()) && r.bytes().all(|b| b.is_ascii_alphabetic()));
    if base_ok && region_ok {
        Ok(())
    } else {
        Err(invalid(format!("language code {code:?} is malformed")))
    }
}

impl Manifest {
    /// Parse and validate a manifest of either schema version, lifting v1 (gzip-only) entries.
    ///
    /// # Errors
    /// [`ErrorKind::ManifestInvalid`] when the JSON does not match the schema: an unknown version,
    /// a malformed hash, an asset name with a path, a language without a tagger or grammar.
    pub fn from_json(json: &[u8]) -> Result<Self> {
        let raw: RawManifest =
            serde_json::from_slice(json).map_err(|e| invalid(format!("not a manifest: {e}")))?;
        if !matches!(raw.schema_version, 1 | 2) {
            return Err(invalid(format!(
                "unknown schema version {}",
                raw.schema_version
            )));
        }
        let shared: BTreeMap<String, Artifact> =
            raw.shared.into_iter().map(|(k, v)| (k, v.into())).collect();
        let srx = shared
            .get(SEGMENT_SRX)
            .ok_or_else(|| invalid("shared.segment.srx is missing"))?;
        check_artifact(srx, "shared.segment.srx")?;
        let mut languages = BTreeMap::new();
        for (code, lang) in raw.languages {
            check_language_code(&code)?;
            let files: BTreeMap<String, Artifact> =
                lang.files.into_iter().map(|(k, v)| (k, v.into())).collect();
            for name in REQUIRED_FILES {
                if !files.contains_key(name) {
                    return Err(invalid(format!("languages.{code} has no {name}")));
                }
            }
            for (name, a) in &files {
                if !REQUIRED_FILES.contains(&name.as_str())
                    && !OPTIONAL_FILES.contains(&name.as_str())
                {
                    return Err(invalid(format!(
                        "languages.{code} has an unknown file {name}"
                    )));
                }
                check_artifact(a, &format!("languages.{code}.files.{name}"))?;
            }
            languages.insert(
                code,
                LanguageEntry {
                    label: lang.label,
                    total_bytes: lang.total_bytes,
                    files,
                },
            );
        }
        Ok(Self {
            schema_version: 2,
            lt_version: raw.lt_version,
            shared,
            languages,
        })
    }

    /// The languages, lightest first.
    #[must_use]
    pub fn language_infos(&self) -> Vec<LanguageInfo> {
        let mut out: Vec<LanguageInfo> = self
            .languages
            .iter()
            .map(|(code, l)| LanguageInfo {
                code: code.clone(),
                label: l.label.clone(),
                total_bytes: l.total_bytes,
                confusion: l.files.contains_key("confusion.rkyv"),
            })
            .collect();
        out.sort_by_key(|l| l.total_bytes);
        out
    }
}

/// What a UI needs to offer a language.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LanguageInfo {
    pub code: String,
    pub label: String,
    /// Compressed download size of all its files.
    pub total_bytes: u64,
    /// Whether it ships the L3 confusion model (real-word errors such as their/there).
    pub confusion: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sha(c: char) -> String {
        c.to_string().repeat(64)
    }

    fn v1() -> serde_json::Value {
        serde_json::json!({
            "schemaVersion": 1,
            "ltVersion": "v6.7",
            "shared": { "segment.srx": { "asset": "segment.srx.gz", "sha256": sha('a'), "bytes": 10, "rawBytes": 100 } },
            "languages": { "en": { "label": "English", "totalBytes": 30, "files": {
                "tagger.rkyv": { "asset": "en-tagger.rkyv.gz", "sha256": sha('b'), "bytes": 20, "rawBytes": 200 },
                "grammar.rkyv": { "asset": "en-grammar.rkyv.gz", "sha256": sha('c'), "bytes": 30, "rawBytes": 300 }
            } } }
        })
    }

    fn kind_of(v: &serde_json::Value) -> Option<ErrorKind> {
        Manifest::from_json(v.to_string().as_bytes())
            .err()
            .map(|e| e.kind())
    }

    #[test]
    fn lifts_v1_entries_to_gzip_variants() {
        let m = Manifest::from_json(v1().to_string().as_bytes()).expect("parses");
        assert_eq!(m.schema_version, 2);
        let tagger = &m.languages["en"].files["tagger.rkyv"];
        assert_eq!(tagger.gzip.asset, "en-tagger.rkyv.gz");
        assert_eq!(tagger.brotli, None);
        assert_eq!(tagger.raw_bytes, 200);
    }

    #[test]
    fn rejects_malformed_manifests() {
        let mut bad_version = v1();
        bad_version["schemaVersion"] = 3.into();
        let mut short_hash = v1();
        short_hash["shared"]["segment.srx"]["sha256"] = "ab".into();
        let mut path_asset = v1();
        path_asset["shared"]["segment.srx"]["asset"] = "../x.gz".into();
        let mut no_grammar = v1();
        no_grammar["languages"]["en"]["files"]
            .as_object_mut()
            .expect("object")
            .remove("grammar.rkyv");
        let mut bad_code = v1();
        let en = bad_code["languages"]["en"].clone();
        bad_code["languages"] = serde_json::json!({ "EN_us": en });
        for case in [bad_version, short_hash, path_asset, no_grammar, bad_code] {
            assert_eq!(kind_of(&case), Some(ErrorKind::ManifestInvalid), "{case}");
        }
        assert_eq!(
            Manifest::from_json(b"nope").err().map(|e| e.kind()),
            Some(ErrorKind::ManifestInvalid)
        );
    }

    #[test]
    fn lists_languages_lightest_first() {
        let m = Manifest::from_json(v1().to_string().as_bytes()).expect("parses");
        assert_eq!(
            m.language_infos(),
            vec![LanguageInfo {
                code: "en".into(),
                label: "English".into(),
                total_bytes: 30,
                confusion: false
            }]
        );
    }
}
