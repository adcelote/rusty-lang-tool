//! Building the artifact from the entries of OpenNLP 1.5 model packages (`en-*.bin`, zip archives).

use std::collections::{BTreeMap, HashMap};

use quick_xml::XmlVersion;
use quick_xml::events::Event;

use crate::artifact::{ChunkerData, FORMAT_VERSION, GisData, Interned};

/// Why a model package cannot be turned into the artifact.
#[derive(Debug, thiserror::Error)]
pub enum BuildError {
    /// The binary model ends early or holds malformed data.
    #[error("{entry}: {msg}")]
    Model {
        /// Package entry being read.
        entry: String,
        /// What went wrong.
        msg: String,
    },
    /// A package lacks an entry.
    #[error("missing entry {0}")]
    Missing(String),
    /// The package uses something this port does not implement.
    #[error("unsupported: {0}")]
    Unsupported(String),
    /// The tag dictionary is malformed.
    #[error("tag dictionary: {0}")]
    TagDict(String),
    /// The artifact could not be serialized.
    #[error("serialize: {0}")]
    Serialize(String),
}

/// The entries of one model package, by name.
pub type Package = BTreeMap<String, Vec<u8>>;

/// Reads Java `DataInputStream` primitives (big-endian, modified UTF-8 strings).
struct DataInput<'a> {
    bytes: &'a [u8],
    pos: usize,
    entry: &'a str,
}

impl<'a> DataInput<'a> {
    fn err(&self, msg: impl Into<String>) -> BuildError {
        BuildError::Model {
            entry: self.entry.to_owned(),
            msg: format!("at byte {}: {}", self.pos, msg.into()),
        }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], BuildError> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.bytes.len());
        let Some(end) = end else {
            return Err(self.err(format!("{n} bytes past the end")));
        };
        let out = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn read_int(&mut self) -> Result<i32, BuildError> {
        let b = self.take(4)?;
        Ok(i32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_count(&mut self) -> Result<usize, BuildError> {
        let n = self.read_int()?;
        usize::try_from(n).map_err(|_| self.err(format!("negative count {n}")))
    }

    fn read_double(&mut self) -> Result<f64, BuildError> {
        let b = self.take(8)?;
        Ok(f64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    /// `DataInputStream.readUTF`: a `u16` byte length, then modified UTF-8 (U+0000 as `C0 80`,
    /// supplementary characters as two 3-byte surrogates).
    fn read_utf(&mut self) -> Result<String, BuildError> {
        let len = self.take(2)?;
        let len = usize::from(u16::from_be_bytes([len[0], len[1]]));
        let bytes = self.take(len)?;
        let mut units = Vec::with_capacity(len);
        let mut i = 0;
        while i < bytes.len() {
            let b0 = u16::from(bytes[i]);
            let cont = |k: usize| {
                bytes
                    .get(i + k)
                    .map(|&b| u16::from(b))
                    .filter(|b| b & 0xC0 == 0x80)
            };
            if b0 & 0x80 == 0 {
                units.push(b0);
                i += 1;
            } else if b0 & 0xE0 == 0xC0 {
                let b1 = cont(1).ok_or_else(|| self.err("bad 2-byte sequence"))?;
                units.push(((b0 & 0x1F) << 6) | (b1 & 0x3F));
                i += 2;
            } else if b0 & 0xF0 == 0xE0 {
                let b1 = cont(1).ok_or_else(|| self.err("bad 3-byte sequence"))?;
                let b2 = cont(2).ok_or_else(|| self.err("bad 3-byte sequence"))?;
                units.push(((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F));
                i += 3;
            } else {
                return Err(self.err(format!("bad lead byte {b0:#x}")));
            }
        }
        // The port keeps strings as UTF-8; a model string with an unpaired surrogate would need
        // another representation, so it is refused rather than altered.
        String::from_utf16(&units).map_err(|_| self.err("string with an unpaired surrogate"))
    }
}

/// Reads a binary GIS model as `GenericModelReader` → `GISModelReader` do
/// (GenericModelReader.java:40-58, GISModelReader.java:67-87, AbstractModelReader.java:92-149).
///
/// # Errors
/// When the bytes are not a well-formed GIS model.
pub fn read_gis_model(entry: &str, bytes: &[u8]) -> Result<GisData, BuildError> {
    let mut r = DataInput {
        bytes,
        pos: 0,
        entry,
    };
    let kind = r.read_utf()?;
    if kind != "GIS" {
        return Err(BuildError::Unsupported(format!("{entry}: {kind} model")));
    }
    // Correction constant and its parameter, unused since OpenNLP 1.6 (GISModelReader.java:69-73).
    r.read_int()?;
    r.read_double()?;
    let n_outcomes = r.read_count()?;
    let outcomes: Vec<String> = (0..n_outcomes)
        .map(|_| r.read_utf())
        .collect::<Result<_, _>>()?;
    let n_patterns = r.read_count()?;
    let mut patterns = Vec::with_capacity(n_patterns);
    let mut pattern_counts = Vec::with_capacity(n_patterns);
    for _ in 0..n_patterns {
        // "count o1 o2 ...", split as `StringTokenizer(s, " ")` (AbstractModelReader.java:99-111).
        let line = r.read_utf()?;
        let mut ints = line
            .split(' ')
            .filter(|s| !s.is_empty())
            .map(str::parse::<i64>);
        let count = ints
            .next()
            .and_then(Result::ok)
            .and_then(|c| u32::try_from(c).ok())
            .ok_or_else(|| r.err(format!("bad pattern {line:?}")))?;
        let outs = ints
            .map(|o| {
                o.ok()
                    .and_then(|o| u8::try_from(o).ok())
                    .filter(|&o| usize::from(o) < n_outcomes)
            })
            .collect::<Option<Vec<u8>>>()
            .ok_or_else(|| r.err(format!("bad pattern {line:?}")))?;
        patterns.push(outs);
        pattern_counts.push(count);
    }
    let n_preds = r.read_count()?;
    let preds: Vec<String> = (0..n_preds)
        .map(|_| r.read_utf())
        .collect::<Result<_, _>>()?;
    let mut params = Vec::new();
    for (pattern, &count) in patterns.iter().zip(&pattern_counts) {
        for _ in 0..count {
            for _ in pattern {
                params.push(r.read_double()?);
            }
        }
    }
    if r.pos != bytes.len() {
        return Err(r.err(format!("{} trailing bytes", bytes.len() - r.pos)));
    }
    Ok(GisData {
        outcomes: Interned::new(outcomes.iter().map(String::as_str)),
        preds: Interned::new(preds.iter().map(String::as_str)),
        patterns,
        pattern_counts,
        params,
    })
}

/// Parses `manifest.properties` (plain `key=value` lines and `#` comments, as these models have).
fn manifest(pkg: &Package) -> Result<HashMap<String, String>, BuildError> {
    let bytes = pkg
        .get("manifest.properties")
        .ok_or_else(|| BuildError::Missing("manifest.properties".into()))?;
    let text = String::from_utf8_lossy(bytes);
    Ok(text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with('!'))
        .filter_map(|l| l.split_once('='))
        .map(|(k, v)| (k.trim().to_owned(), v.trim().to_owned()))
        .collect())
}

fn entry<'p>(pkg: &'p Package, name: &str) -> Result<&'p [u8], BuildError> {
    pkg.get(name)
        .map(Vec::as_slice)
        .ok_or_else(|| BuildError::Missing(name.into()))
}

/// Checks what the port assumes about a package: the expected component, a 1.5 model (so
/// `POSTaggerFactory` picks `DefaultPOSContextGenerator`, POSTaggerFactory.java:271-285), the
/// default factory, and none of the optional artifacts the port does not implement. Returns the
/// manifest's `BeamSize`, if set.
fn check_package(
    pkg: &Package,
    component: &str,
    unsupported_entries: &[&str],
) -> Result<Option<u32>, BuildError> {
    let m = manifest(pkg)?;
    let get = |k: &str| m.get(k).map(String::as_str);
    if get("Component-Name") != Some(component) {
        return Err(BuildError::Unsupported(format!(
            "Component-Name {:?}, expected {component}",
            get("Component-Name")
        )));
    }
    let version = get("OpenNLP-Version").unwrap_or("");
    if !version.starts_with("1.5.") {
        return Err(BuildError::Unsupported(format!(
            "{component} model of OpenNLP {version}"
        )));
    }
    for key in ["factory", "alphaNumericPattern"] {
        if let Some(v) = get(key) {
            return Err(BuildError::Unsupported(format!("{component}: {key}={v}")));
        }
    }
    for name in unsupported_entries {
        if pkg.contains_key(*name) {
            return Err(BuildError::Unsupported(format!(
                "{component}: entry {name}"
            )));
        }
    }
    get("BeamSize")
        .map(|b| {
            b.parse()
                .map_err(|_| BuildError::Unsupported(format!("BeamSize {b}")))
        })
        .transpose()
}

/// Reads `tags.tagdict` as `POSDictionary.create` with `DictionaryEntryPersistor` does
/// (POSDictionary.java:224-256, DictionaryEntryPersistor.java:85-140): each `<entry tags="…">`
/// holds one `<token>` whose text is `trim()`med; a later entry for the same word replaces an
/// earlier one. Returns the words with their tags, sorted by word.
///
/// # Errors
/// When the XML is malformed, an entry has other than one token, or the dictionary is
/// case-insensitive (which the port does not implement).
pub fn read_tag_dict(xml: &[u8]) -> Result<Vec<(String, Vec<String>)>, BuildError> {
    let err = |e: &dyn std::fmt::Display| BuildError::TagDict(e.to_string());
    let mut reader = quick_xml::Reader::from_reader(xml);
    let mut words: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut tags: Option<Vec<String>> = None;
    let mut tokens: Vec<String> = Vec::new();
    let mut in_token = false;
    let mut text = String::new();
    let mut buf = Vec::new();
    loop {
        match reader.read_event_into(&mut buf).map_err(|e| err(&e))? {
            Event::Start(e) | Event::Empty(e) => match e.local_name().as_ref() {
                "dictionary" => {
                    for a in e.attributes() {
                        let a = a.map_err(|e| err(&e))?;
                        if a.key.local_name().as_ref() == "case_sensitive" {
                            let v = a
                                .normalized_value(XmlVersion::Implicit1_0)
                                .map_err(|e| err(&e))?;
                            if !v.eq_ignore_ascii_case("true") {
                                return Err(BuildError::Unsupported(
                                    "case-insensitive tag dictionary".into(),
                                ));
                            }
                        }
                    }
                }
                "entry" => {
                    let mut t = None;
                    for a in e.attributes() {
                        let a = a.map_err(|e| err(&e))?;
                        if a.key.local_name().as_ref() == "tags" {
                            let v = a
                                .normalized_value(XmlVersion::Implicit1_0)
                                .map_err(|e| err(&e))?;
                            // `String.split(" ")` keeps inner empty pieces; they match no tag.
                            t = Some(v.split(' ').map(str::to_owned).collect());
                        }
                    }
                    tags = Some(t.ok_or_else(|| BuildError::TagDict("entry without tags".into()))?);
                    tokens.clear();
                }
                "token" => {
                    in_token = true;
                    text.clear();
                }
                _ => {}
            },
            Event::Text(t) if in_token => {
                text.push_str(&t.xml10_content());
            }
            Event::GeneralRef(r) if in_token => {
                if let Some(c) = r.resolve_char_ref().map_err(|e| err(&e))? {
                    text.push(c);
                } else {
                    let name: &str = &r;
                    let resolved = quick_xml::escape::resolve_predefined_entity(name)
                        .ok_or_else(|| BuildError::TagDict(format!("unknown entity &{name};")))?;
                    text.push_str(resolved);
                }
            }
            Event::CData(t) if in_token => {
                text.push_str(&t.xml10_content());
            }
            Event::End(e) => match e.local_name().as_ref() {
                "token" => {
                    // Java's `trim()` strips code points up to U+0020.
                    tokens.push(text.trim_matches(|c| c <= ' ').to_owned());
                    in_token = false;
                }
                "entry" => {
                    let t = tags.take().unwrap_or_default();
                    if tokens.len() != 1 {
                        return Err(BuildError::TagDict(format!(
                            "entry with {} tokens: {tokens:?}",
                            tokens.len()
                        )));
                    }
                    words.insert(tokens.pop().unwrap_or_default(), t);
                }
                _ => {}
            },
            Event::Eof => break,
            _ => {}
        }
        buf.clear();
    }
    Ok(words.into_iter().collect())
}

/// Builds the artifact from the three model packages LanguageTool's `EnglishChunker` loads
/// (`en-token.bin`, `en-pos-maxent.bin`, `en-chunker.bin`), and returns its bytes.
///
/// # Errors
/// When a package is malformed or uses something the port does not implement.
pub fn build_artifact(
    token: &Package,
    pos: &Package,
    chunk: &Package,
) -> Result<Vec<u8>, BuildError> {
    let data = build_data(token, pos, chunk)?;
    crate::artifact::serialize_chunker_q16(&data).map_err(BuildError::Serialize)
}

/// [`build_artifact`] without the serialization.
///
/// # Errors
/// As [`build_artifact`].
///
/// # Panics
/// When the POS model has more than 2^16 outcomes, which `read_gis_model` already refuses.
pub fn build_data(
    token: &Package,
    pos: &Package,
    chunk: &Package,
) -> Result<ChunkerData, BuildError> {
    // The tokenizer's beam size is not used; an abbreviation dictionary would add `pabb`.
    check_package(token, "TokenizerME", &["abbreviations.dictionary"])?;
    let alnum = manifest(token)?
        .get("useAlphaNumericOptimization")
        .map(|v| v.eq_ignore_ascii_case("true"))
        .ok_or_else(|| {
            BuildError::Unsupported("tokenizer without useAlphaNumericOptimization".into())
        })?;
    let pos_beam = check_package(
        pos,
        "POSTaggerME",
        &["ngram.dictionary", "generator.featuregen"],
    )?;
    let chunker_beam = check_package(chunk, "ChunkerME", &[])?;
    let tokenizer = read_gis_model("token.model", entry(token, "token.model")?)?;
    let pos_model = read_gis_model("pos.model", entry(pos, "pos.model")?)?;
    let chunker = read_gis_model("chunker.model", entry(chunk, "chunker.model")?)?;
    let dict = match pos.get("tags.tagdict") {
        Some(xml) => read_tag_dict(xml)?,
        None => Vec::new(),
    };
    let pos_outcomes: HashMap<&str, u16> = (0..pos_model.outcomes.len())
        .map(|o| {
            (
                pos_model.outcomes.get(o),
                u16::try_from(o).expect("under 2^16 POS tags"),
            )
        })
        .collect();
    // A dictionary tag that is no model outcome can never equal one, so dropping it keeps
    // `Arrays.asList(tags).contains(outcome)` (DefaultPOSSequenceValidator.java:37-38) unchanged.
    let tag_dict_tags = dict
        .iter()
        .map(|(_, tags)| {
            tags.iter()
                .filter_map(|t| pos_outcomes.get(t.as_str()).copied())
                .collect()
        })
        .collect();
    Ok(ChunkerData {
        format: FORMAT_VERSION,
        tokenizer,
        tokenizer_alnum_optimization: alnum,
        pos: pos_model,
        // POSModel.getPosSequenceModel (POSModel.java:140-153) and POSTaggerME.DEFAULT_BEAM_SIZE.
        pos_beam: pos_beam.unwrap_or(3),
        tag_dict_words: Interned::new(dict.iter().map(|(w, _)| w.as_str())),
        tag_dict_tags,
        chunker,
        // ChunkerModel.getChunkerSequenceModel (ChunkerModel.java:125-137) and
        // ChunkerME.DEFAULT_BEAM_SIZE.
        chunker_beam: chunker_beam.unwrap_or(10),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn utf(s: &str) -> Vec<u8> {
        let mut out = u16::try_from(s.len()).unwrap().to_be_bytes().to_vec();
        out.extend_from_slice(s.as_bytes());
        out
    }

    #[test]
    fn reads_a_tiny_gis_model() {
        let mut b = utf("GIS");
        b.extend(1i32.to_be_bytes());
        b.extend(0.0f64.to_be_bytes());
        b.extend(2i32.to_be_bytes());
        b.extend(utf("x"));
        b.extend(utf("y"));
        b.extend(2i32.to_be_bytes());
        b.extend(utf("1 0 1"));
        b.extend(utf("1 1"));
        b.extend(2i32.to_be_bytes());
        b.extend(utf("a"));
        b.extend(utf("b"));
        for p in [0.5f64, -0.25, 1.0] {
            b.extend(p.to_be_bytes());
        }
        let m = read_gis_model("t", &b).unwrap();
        assert_eq!(m.patterns, [vec![0, 1], vec![1]]);
        assert_eq!(m.pattern_counts, [1, 1]);
        assert_eq!(m.params, [0.5, -0.25, 1.0]);
        assert_eq!(m.preds.get(1), "b");
        b.push(0);
        assert!(
            read_gis_model("t", &b).is_err(),
            "trailing bytes are refused"
        );
    }

    #[test]
    fn decodes_modified_utf8() {
        // U+0000 as C0 80, U+00E9 in two bytes, U+1F600 as two 3-byte surrogates.
        let bytes = [
            0x00, 0x0A, 0xC0, 0x80, 0xC3, 0xA9, 0xED, 0xA0, 0xBD, 0xED, 0xB8, 0x80,
        ];
        let mut r = DataInput {
            bytes: &bytes,
            pos: 0,
            entry: "t",
        };
        assert_eq!(r.read_utf().unwrap(), "\u{0}\u{e9}\u{1F600}");
    }

    #[test]
    fn reads_the_tag_dictionary() {
        let xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<dictionary>
<entry tags="JJ VB">
<token>brave</token>
</entry>
<entry tags="NNP">
<token>AT&amp;T</token>
</entry>
<entry tags="NN">
<token>brave</token>
</entry>
</dictionary>"#;
        assert_eq!(
            read_tag_dict(xml).unwrap(),
            [
                ("AT&T".to_owned(), vec!["NNP".to_owned()]),
                ("brave".to_owned(), vec!["NN".to_owned()]),
            ]
        );
    }
}
