//! `cargo xtask build-spell --lang en|de|es`: the `rlt-spell` artifact (`resources/<lang>/spell.rkyv`).
//!
//! Copies the resource files `rlt_spell::resource_paths` names out of LT's jars in the Maven
//! runtime (the same jars the Java probe in `tools/spell-probe/` runs on), and for German adds the
//! verb forms `LineExpander` takes from `GermanSynthesizer`: the synthesizer is built from the
//! `german-pos-dict` jar's `german_synth.dict` and `german_tags.txt` plus `language-de`'s
//! `added.txt`, `removed.txt` and `do-not-synthesize.txt` (`BaseSynthesizer.java:82-112`), and
//! asked for every tag starting `VER:` (`LineExpander.java:38-41`).

use std::collections::HashMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use rlt_core::Synthesizer as _;

const RESOURCE: &str = "org/languagetool/resource/";

/// The jar entries of the runtime's LanguageTool jars, by entry path.
struct JarIndex {
    entries: HashMap<String, PathBuf>,
}

impl JarIndex {
    /// Index `language-*.jar`, `languagetool-core-*.jar` and `*-pos-dict-*.jar` in `runtime`.
    fn new(runtime: &Path) -> Result<Self> {
        let mut entries: HashMap<String, PathBuf> = HashMap::new();
        let mut jars: Vec<PathBuf> = std::fs::read_dir(runtime)
            .with_context(|| format!("reading {}", runtime.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.extension().is_some_and(|e| e == "jar")
                    && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                        n.starts_with("language-")
                            || n.starts_with("languagetool-core-")
                            || n.contains("-pos-dict-")
                    })
            })
            .collect();
        jars.sort();
        for jar in jars {
            let out = Command::new("unzip")
                .arg("-Z1")
                .arg(&jar)
                .output()
                .context("running `unzip` (is it installed?)")?;
            if !out.status.success() {
                bail!(
                    "listing {}: {}",
                    jar.display(),
                    String::from_utf8_lossy(&out.stderr)
                );
            }
            for name in String::from_utf8_lossy(&out.stdout).lines() {
                if let Some(old) = entries.insert(name.to_owned(), jar.clone()) {
                    if name.starts_with(RESOURCE) && !name.ends_with('/') {
                        bail!("{name} is in both {} and {}", old.display(), jar.display());
                    }
                }
            }
        }
        Ok(Self { entries })
    }

    /// The bytes of the resource at `path` (under `org/languagetool/resource/`).
    fn read(&self, path: &str) -> Result<Vec<u8>> {
        let member = format!("{RESOURCE}{path}");
        let jar = self
            .entries
            .get(&member)
            .with_context(|| format!("no runtime jar has {member}"))?;
        let out = Command::new("unzip")
            .arg("-p")
            .arg(jar)
            .arg(&member)
            .output()
            .context("running `unzip`")?;
        if !out.status.success() {
            bail!("extracting {member} from {}", jar.display());
        }
        Ok(out.stdout)
    }
}

/// Build and write `resources/<lang>/spell.rkyv`; returns its path.
pub(crate) fn build(lang: &str, runtime: Option<&Path>, lt_version: &str) -> Result<PathBuf> {
    let Some(paths) = rlt_spell::resource_paths(lang) else {
        bail!("no spelling port for {lang:?} (supported: en, de, es)");
    };
    let runtime = match runtime {
        Some(r) => r.to_path_buf(),
        None => crate::coverage::ensure_runtime(lt_version.trim_start_matches('v'), lang)?,
    };
    let jars = JarIndex::new(&runtime)?;
    let mut files = paths
        .iter()
        .map(|p| {
            Ok(rlt_spell::ResourceFile {
                path: (*p).to_owned(),
                bytes: jars.read(p)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    for p in rlt_spell::optional_resource_paths(lang) {
        if let Ok(bytes) = jars.read(p) {
            files.push(rlt_spell::ResourceFile {
                path: p.to_owned(),
                bytes,
            });
        }
    }
    let mut data = rlt_spell::SpellData {
        version: rlt_spell::SPELL_FORMAT_VERSION,
        lang: lang.to_owned(),
        files,
        verb_forms: Vec::new(),
    };
    if lang == "de" {
        data.verb_forms = german_verb_forms(&jars, &data)?;
    }
    let bytes = rlt_spell::to_bytes(&data).map_err(|e| anyhow::anyhow!("serializing: {e}"))?;
    // Loading it back runs every check the library makes (word-list syntax, verb forms, dictionary
    // formats), so a bad artifact fails here rather than in a consumer.
    rlt_spell::LtSpelling::from_bytes(&bytes)
        .map_err(|e| anyhow::anyhow!("the new artifact does not load: {e}"))?;
    let dir = PathBuf::from(format!("resources/{lang}"));
    std::fs::create_dir_all(&dir)?;
    let out = dir.join("spell.rkyv");
    std::fs::write(&out, &bytes).with_context(|| format!("writing {}", out.display()))?;
    let (gz, br) = compressed_sizes(&bytes)?;
    println!(
        "wrote {}: {} files, {} verbs with forms; {} bytes raw, {gz} gzip, {br} brotli",
        out.display(),
        data.files.len(),
        data.verb_forms.len(),
        bytes.len(),
    );
    Ok(out)
}

/// `GermanSynthesizer.INSTANCE.synthesizeForPosTags(verb, tag -> tag.startsWith("VER:"))` for every
/// verb a `prefix_verb` line names.
fn german_verb_forms(
    jars: &JarIndex,
    data: &rlt_spell::SpellData,
) -> Result<Vec<rlt_spell::VerbForms>> {
    let text = |p: &str| -> Result<String> { Ok(String::from_utf8(jars.read(p)?)?) };
    let manual = |p: &str| -> Result<Vec<rlt_native::ManualEntry>> {
        Ok(rlt_native::parse_manual_entries(&text(p)?, p)?)
    };
    let added = manual("de/added.txt")?;
    let mut removed = manual("de/removed.txt")?;
    removed.extend(manual("de/do-not-synthesize.txt")?);
    let synth_bytes = rlt_native::build_synth_artifact(&rlt_native::SynthSources {
        dict: jars.read("de/german_synth.dict")?,
        info: &text("de/german_synth.info")?,
        tags: &text("de/german_tags.txt")?,
        added: &added,
        removed: &removed,
    })
    .map_err(|e| anyhow::anyhow!("building the German synthesizer: {e}"))?;
    // `GermanSynthesizer.lookup` (lines 54-68): a form keeps its lemma's case class, except for
    // `mein` and `ich`; `synthesizeForPosTags` does not take the compound fallback of `synthesize`.
    let policy = rlt_lang::SynthPolicy {
        keep_case_class: true,
        case_exempt_lemmas: &["mein", "ich"],
        forbidden_forms: &[],
        drop_apostrophe_initial: false,
        compound_forms: false,
    };
    let synth = rlt_native::DictSynthesizer::from_bytes(&synth_bytes, policy)
        .map_err(|e| anyhow::anyhow!("loading the German synthesizer: {e}"))?;
    let ver = regex::Regex::new("^VER:.*$")?;
    let verbs = rlt_spell::german_prefixed_verbs(data)?;
    let mut out = Vec::with_capacity(verbs.len());
    for verb in verbs {
        let mut forms = synth.synthesize_matching(&verb, &ver);
        if forms.is_empty() {
            // Java throws here (`LineExpander.java:68-70`); LT 6.8's lists never trigger it.
            bail!("no VER: forms for {verb:?}");
        }
        forms.sort();
        forms.dedup();
        out.push(rlt_spell::VerbForms { verb, forms });
    }
    Ok(out)
}

/// The gzip (level 9) and brotli (quality 11) sizes of `bytes`.
fn compressed_sizes(bytes: &[u8]) -> Result<(usize, usize)> {
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
    gz.write_all(bytes)?;
    let gz = gz.finish()?.len();
    let mut br = Vec::new();
    brotli::BrotliCompress(
        &mut &bytes[..],
        &mut br,
        &brotli::enc::BrotliEncoderParams {
            quality: 11,
            lgwin: 22,
            ..Default::default()
        },
    )?;
    Ok((gz, br.len()))
}
