//! [`Checker`]: load languages and check text.

#[cfg(feature = "l4")]
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError, RwLock};

use rlt_core::Clock;

use crate::diagnostics::{CheckResult, Diagnostic};
use crate::error::{Error, ErrorKind, Result};
use crate::events::{CheckerEvent, EventSink, Progress};
use crate::manifest::{LanguageInfo, Manifest, OPTIONAL_FILES, REQUIRED_FILES, SEGMENT_SRX};
use crate::source::{ArtifactSource, CancelToken};
use crate::stack::{LanguageBytes, LanguageChecker, config};
use crate::store::{Codec, Store, default_backoff};

/// Where a manifest is read from; several are tried in order.
#[derive(Debug, Clone)]
enum ManifestFrom {
    Parsed(Box<Manifest>),
    Path(PathBuf),
    Url(String),
}

/// Configures a [`Checker`] that downloads artifacts listed in a manifest.
#[must_use]
pub struct CheckerBuilder {
    manifest: Vec<ManifestFrom>,
    sources: Vec<ArtifactSource>,
    languages: Option<Vec<String>>,
    codec: Codec,
    cache_dir: Option<PathBuf>,
    max_live: usize,
    max_text_len: usize,
    attempts: u32,
    events: Option<EventSink>,
    clock: Option<Arc<dyn Clock>>,
    backoff: fn(u32) -> std::time::Duration,
    #[cfg(feature = "l4")]
    l4_dirs: BTreeMap<String, PathBuf>,
}

/// Defaults shared by both ways of building a checker.
const MAX_LIVE: usize = 3;
const MAX_TEXT_LEN: usize = 1_000_000;

impl Default for CheckerBuilder {
    fn default() -> Self {
        Self {
            manifest: Vec::new(),
            sources: Vec::new(),
            languages: None,
            codec: Codec::Gzip,
            cache_dir: dirs::cache_dir().map(|d| d.join("rusty-lang-tool").join("artifacts")),
            max_live: MAX_LIVE,
            max_text_len: MAX_TEXT_LEN,
            attempts: 3,
            events: None,
            clock: None,
            backoff: default_backoff,
            #[cfg(feature = "l4")]
            l4_dirs: BTreeMap::new(),
        }
    }
}

impl CheckerBuilder {
    /// Use this parsed manifest.
    pub fn manifest(mut self, manifest: Manifest) -> Self {
        self.manifest.push(ManifestFrom::Parsed(Box::new(manifest)));
        self
    }

    /// Read the manifest from a file. Several manifest locations are tried in the order given.
    pub fn manifest_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.manifest.push(ManifestFrom::Path(path.into()));
        self
    }

    /// Download the manifest (needs the `http` feature). Whoever serves the manifest decides which
    /// bytes are trusted, so prefer a copy you ship or host yourself.
    pub fn manifest_url(mut self, url: impl Into<String>) -> Self {
        self.manifest.push(ManifestFrom::Url(url.into()));
        self
    }

    /// Add an artifact source; sources are tried in the order added, per file.
    pub fn source(mut self, source: ArtifactSource) -> Self {
        self.sources.push(source);
        self
    }

    /// Only these language codes may be loaded (default: every language in the manifest).
    pub fn languages<I, S>(mut self, codes: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.languages = Some(codes.into_iter().map(Into::into).collect());
        self
    }

    /// Download brotli encodings where published (default gzip).
    pub fn codec(mut self, codec: Codec) -> Self {
        self.codec = codec;
        self
    }

    /// Cache verified downloads in `dir` (default: `<platform cache dir>/rusty-lang-tool/artifacts`).
    pub fn cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(dir.into());
        self
    }

    /// Keep nothing between runs.
    pub fn no_cache(mut self) -> Self {
        self.cache_dir = None;
        self
    }

    /// How many built languages stay in memory for instant switching (default 3).
    pub fn max_live_languages(mut self, n: usize) -> Self {
        self.max_live = n;
        self
    }

    /// The longest text `check` takes, in bytes (default 1 000 000).
    pub fn max_text_len(mut self, bytes: usize) -> Self {
        self.max_text_len = bytes;
        self
    }

    /// Rounds over all sources per file before giving up (default 3).
    pub fn attempts(mut self, rounds: u32) -> Self {
        self.attempts = rounds;
        self
    }

    /// Today's date for rules that depend on it (LanguageTool's date filters); default the system
    /// clock. Pin it with [`FixedClock`](crate::FixedClock) for reproducible results.
    pub fn clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = Some(clock);
        self
    }

    /// Receive [`CheckerEvent`]s (possibly from download threads).
    pub fn on_event(mut self, f: impl Fn(&CheckerEvent) + Send + Sync + 'static) -> Self {
        self.events = Some(Arc::new(f));
        self
    }

    /// Attach a local L4 neural GECToR bundle directory (`model.int8.onnx`, `tokenizer.json`,
    /// `labels.json`/`meta.json` or Proofbird `config.json`) for `lang`.
    #[cfg(feature = "l4")]
    pub fn l4_dir(mut self, lang: impl Into<String>, dir: impl Into<PathBuf>) -> Self {
        self.l4_dirs.insert(lang.into(), dir.into());
        self
    }

    /// Validate the options and read the manifest.
    ///
    /// # Errors
    /// [`ErrorKind::InvalidOptions`], [`ErrorKind::ManifestUnavailable`],
    /// [`ErrorKind::ManifestInvalid`] or [`ErrorKind::UnknownLanguage`] (an allow-list entry the
    /// manifest lacks).
    pub fn build(self) -> Result<Checker> {
        let invalid = |m: &str| Err(Error::new(ErrorKind::InvalidOptions, m));
        if self.manifest.is_empty() {
            return invalid("no manifest location given");
        }
        if self.sources.is_empty() {
            return invalid("no artifact source given");
        }
        if self.max_live == 0 || self.max_text_len == 0 || self.attempts == 0 {
            return invalid("max_live_languages, max_text_len and attempts must be at least 1");
        }
        let manifest = resolve_manifest(&self.manifest)?;
        let languages = allowed(manifest.language_infos(), self.languages.as_deref())?;
        let events = self
            .events
            .unwrap_or_else(|| Arc::new(|_: &CheckerEvent| {}));
        let store = Store {
            manifest: Arc::new(manifest),
            sources: self.sources,
            attempts: self.attempts,
            cache_dir: self.cache_dir,
            codec: self.codec,
            events: events.clone(),
            backoff: self.backoff,
        };
        #[allow(unused_mut)]
        let mut checker = Checker::new(
            Provider::Store(store),
            languages,
            self.max_live,
            self.max_text_len,
            events,
        );
        #[cfg(feature = "l4")]
        {
            checker.l4_dirs = self.l4_dirs;
        }
        Ok(match self.clock {
            Some(clock) => checker.with_clock(clock),
            None => checker,
        })
    }
}

fn resolve_manifest(from: &[ManifestFrom]) -> Result<Manifest> {
    let mut failures = Vec::new();
    for m in from {
        let bytes = match m {
            ManifestFrom::Parsed(m) => return Ok((**m).clone()),
            ManifestFrom::Path(p) => std::fs::read(p).map_err(|e| format!("{}: {e}", p.display())),
            ManifestFrom::Url(u) => fetch_manifest(u),
        };
        match bytes {
            Ok(b) => return Manifest::from_json(&b),
            Err(e) => failures.push(e),
        }
    }
    Err(Error::new(
        ErrorKind::ManifestUnavailable,
        format!(
            "could not read the artifact manifest ({})",
            failures.join("; ")
        ),
    ))
}

#[cfg(feature = "http")]
fn fetch_manifest(url: &str) -> std::result::Result<Vec<u8>, String> {
    ArtifactSource::url(url).map_err(|e| e.message().to_owned())?;
    // A manifest is a few KB; 16 MB bounds a hostile answer.
    ureq::get(url)
        .call()
        .map_err(|e| format!("{url}: {e}"))?
        .into_body()
        .with_config()
        .limit(16 << 20)
        .read_to_vec()
        .map_err(|e| format!("{url}: {e}"))
}

#[cfg(not(feature = "http"))]
fn fetch_manifest(url: &str) -> std::result::Result<Vec<u8>, String> {
    Err(format!("{url}: built without the `http` feature"))
}

fn allowed(all: Vec<LanguageInfo>, only: Option<&[String]>) -> Result<Vec<LanguageInfo>> {
    let Some(only) = only else { return Ok(all) };
    if let Some(missing) = only.iter().find(|c| !all.iter().any(|l| &l.code == *c)) {
        return Err(Error::new(
            ErrorKind::UnknownLanguage,
            format!("{missing:?} is not in the manifest"),
        ));
    }
    Ok(all.into_iter().filter(|l| only.contains(&l.code)).collect())
}

/// Where a load gets its bytes.
enum Provider {
    Store(Store),
    /// A built `resources/` tree: `segment.srx` and `<code>/<file>.rkyv`, uncompressed.
    Resources(PathBuf),
}

impl Provider {
    fn bytes(
        &self,
        code: &str,
        cancel: &CancelToken,
        progress: &(dyn Fn(Progress) + Sync),
    ) -> Result<LanguageBytes> {
        match self {
            Self::Store(s) => s.language(code, cancel, progress),
            Self::Resources(dir) => read_resources(dir, code, progress),
        }
    }

    fn evict(&self, code: &str) {
        if let Self::Store(s) = self {
            s.evict(code);
        }
    }
}

fn read_resources(
    dir: &Path,
    code: &str,
    progress: &(dyn Fn(Progress) + Sync),
) -> Result<LanguageBytes> {
    let read = |path: PathBuf, required: bool| -> Result<Vec<u8>> {
        match std::fs::read(&path) {
            Ok(b) => Ok(b),
            Err(e) if !required && e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
            Err(e) => Err(Error::new(
                ErrorKind::ArtifactUnavailable,
                format!("{}: {e}", path.display()),
            )),
        }
    };
    let lang = dir.join(code);
    let srx = read(dir.join(SEGMENT_SRX), true)?;
    let bytes = LanguageBytes {
        segment_srx: String::from_utf8(srx)
            .map_err(|_| Error::new(ErrorKind::ArtifactInvalid, "segment.srx is not UTF-8"))?,
        tagger: read(lang.join("tagger.rkyv"), true)?,
        grammar: read(lang.join("grammar.rkyv"), true)?,
        disambig: read(lang.join("disambig.rkyv"), false)?,
        confusion: read(lang.join("confusion.rkyv"), false)?,
        // Only where the language configures a synthesizer, as the CLI and the web manifest do: a
        // built tree can hold a synth.rkyv the language does not use (en).
        synth: if config(code)?.synth.is_some() {
            read(lang.join("synth.rkyv"), false)?
        } else {
            Vec::new()
        },
        // Likewise only where the language has a compound rule ported.
        compound_rule: if config(code)?.compound_rule.is_some() {
            read(lang.join("compound-rule.txt"), false)?
        } else {
            Vec::new()
        },
        spell: read(lang.join("spell.rkyv"), false)?,
    };
    let total = [
        &bytes.tagger,
        &bytes.grammar,
        &bytes.disambig,
        &bytes.confusion,
        &bytes.synth,
        &bytes.compound_rule,
        &bytes.spell,
    ]
    .iter()
    .map(|b| b.len() as u64)
    .sum::<u64>()
        + bytes.segment_srx.len() as u64;
    progress(Progress {
        language: code.to_owned(),
        loaded: total,
        total,
    });
    Ok(bytes)
}

/// The languages a `resources/` tree holds: every configured language with a tagger and grammar.
fn resource_languages(dir: &Path) -> Vec<LanguageInfo> {
    let mut out: Vec<LanguageInfo> = rlt_lang::LANGUAGES
        .iter()
        .filter(|cfg| {
            REQUIRED_FILES
                .iter()
                .all(|f| dir.join(cfg.code).join(f).is_file())
        })
        .map(|cfg| {
            let size =
                |f: &str| std::fs::metadata(dir.join(cfg.code).join(f)).map_or(0, |m| m.len());
            let mut label = cfg.name.to_owned();
            if let Some(first) = label.get_mut(..1) {
                first.make_ascii_uppercase();
            }
            LanguageInfo {
                code: cfg.code.to_owned(),
                label,
                total_bytes: REQUIRED_FILES
                    .iter()
                    .chain(&OPTIONAL_FILES)
                    .map(|f| size(f))
                    .sum(),
                confusion: dir.join(cfg.code).join("confusion.rkyv").is_file(),
            }
        })
        .collect();
    out.sort_by_key(|l| l.total_bytes);
    out
}

/// Options for one [`Checker::load_with`].
#[derive(Default)]
pub struct LoadOptions<'a> {
    /// Cancel the load from another thread.
    pub cancel: Option<CancelToken>,
    /// Download progress (also called from download threads).
    pub on_progress: Option<&'a (dyn Fn(Progress) + Sync)>,
    /// Build again even if the language is in memory.
    pub rebuild: bool,
}

/// Loads languages and checks text. All methods take `&self`: share it in an `Arc` and check from
/// any thread; checks run concurrently.
pub struct Checker {
    provider: Provider,
    languages: Vec<LanguageInfo>,
    max_live: usize,
    max_text_len: usize,
    events: EventSink,
    /// Built languages, least recently used first.
    pool: Mutex<Vec<(String, Arc<LanguageChecker>)>>,
    active: RwLock<Option<(String, Arc<LanguageChecker>)>>,
    /// The token of the load in progress, cancelled when a newer load starts.
    current: Mutex<Option<CancelToken>>,
    /// Today's date for the date rules; `None`: the matcher's default (the system clock).
    clock: Option<Arc<dyn Clock>>,
    /// Per-language optional L4 neural GECToR bundle directories.
    #[cfg(feature = "l4")]
    l4_dirs: BTreeMap<String, PathBuf>,
}

impl Checker {
    /// Configure a checker that downloads from a manifest and sources.
    pub fn builder() -> CheckerBuilder {
        CheckerBuilder::default()
    }

    /// A checker over a built `resources/` tree (`segment.srx`, `<code>/tagger.rkyv`, …), as
    /// `cargo xtask build-lang` writes it. Nothing is downloaded or cached.
    ///
    /// # Errors
    /// [`ErrorKind::InvalidOptions`] when `dir` holds no language.
    pub fn from_resources(dir: impl Into<PathBuf>) -> Result<Self> {
        let dir = dir.into();
        let languages = resource_languages(&dir);
        if languages.is_empty() || !dir.join(SEGMENT_SRX).is_file() {
            return Err(Error::new(
                ErrorKind::InvalidOptions,
                format!(
                    "{} holds no built language (segment.srx and <code>/tagger.rkyv, grammar.rkyv)",
                    dir.display()
                ),
            ));
        }
        Ok(Self::new(
            Provider::Resources(dir),
            languages,
            MAX_LIVE,
            MAX_TEXT_LEN,
            Arc::new(|_: &CheckerEvent| {}),
        ))
    }

    fn new(
        provider: Provider,
        languages: Vec<LanguageInfo>,
        max_live: usize,
        max_text_len: usize,
        events: EventSink,
    ) -> Self {
        Self {
            provider,
            languages,
            max_live,
            max_text_len,
            events,
            pool: Mutex::new(Vec::new()),
            active: RwLock::new(None),
            current: Mutex::new(None),
            clock: None,
            #[cfg(feature = "l4")]
            l4_dirs: BTreeMap::new(),
        }
    }

    /// Use `clock` for today's date in languages built from now on (see
    /// [`CheckerBuilder::clock`]); for a checker from [`from_resources`](Self::from_resources).
    #[must_use]
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = Some(clock);
        self
    }

    /// Attach a local L4 neural GECToR bundle directory for `lang` (for a checker from
    /// [`from_resources`](Self::from_resources) or [`Checker::builder`]).
    #[cfg(feature = "l4")]
    #[must_use]
    pub fn with_l4_dir(mut self, lang: impl Into<String>, dir: impl Into<PathBuf>) -> Self {
        self.l4_dirs.insert(lang.into(), dir.into());
        self
    }

    /// The languages this checker may load, lightest first.
    #[must_use]
    pub fn languages(&self) -> &[LanguageInfo] {
        &self.languages
    }

    /// The manifest, for a checker built from one.
    #[must_use]
    pub fn manifest(&self) -> Option<&Manifest> {
        match &self.provider {
            Provider::Store(s) => Some(&s.manifest),
            Provider::Resources(_) => None,
        }
    }

    /// The language `check` uses.
    #[must_use]
    pub fn language(&self) -> Option<String> {
        self.active
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .map(|(c, _)| c.clone())
    }

    /// [`load_with`](Self::load_with) with default options.
    ///
    /// # Errors
    /// As [`load_with`](Self::load_with).
    pub fn load(&self, code: &str) -> Result<()> {
        self.load_with(code, &LoadOptions::default())
    }

    /// Download what is missing, build `code` and make it the active language. A newer load
    /// cancels this one. A build the engine rejects evicts the cached files and is tried once
    /// more from a fresh download.
    ///
    /// # Errors
    /// [`ErrorKind::UnknownLanguage`], [`ErrorKind::ArtifactUnavailable`],
    /// [`ErrorKind::ArtifactInvalid`] or [`ErrorKind::Cancelled`].
    pub fn load_with(&self, code: &str, opts: &LoadOptions<'_>) -> Result<()> {
        if !self.languages.iter().any(|l| l.code == code) {
            return Err(Error::new(
                ErrorKind::UnknownLanguage,
                format!("{code:?} is not available here"),
            ));
        }
        config(code)?;
        let own = CancelToken::new();
        let cancel = opts
            .cancel
            .as_ref()
            .map_or_else(|| own.clone(), |c| c.linked(&own));
        if let Some(prev) = self
            .current
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .replace(own)
        {
            prev.cancel();
        }
        if !opts.rebuild {
            let mut pool = self.pool.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(i) = pool.iter().position(|(c, _)| c == code) {
                let hit = pool.remove(i);
                pool.push(hit.clone());
                drop(pool);
                self.activate(hit);
                return Ok(());
            }
        }
        let no_progress = |_: Progress| {};
        let progress = opts.on_progress.unwrap_or(&no_progress);
        let built = match self.build(code, &cancel, progress) {
            Err(e)
                if e.kind() == ErrorKind::ArtifactInvalid
                    && matches!(self.provider, Provider::Store(_)) =>
            {
                tracing::warn!(language = code, error = %e, "evicting cached artifacts and downloading again");
                self.provider.evict(code);
                self.build(code, &cancel, progress)?
            }
            other => other?,
        };
        cancel.check()?;
        let entry = (code.to_owned(), Arc::new(built));
        {
            let mut pool = self.pool.lock().unwrap_or_else(PoisonError::into_inner);
            pool.retain(|(c, _)| c != code);
            pool.push(entry.clone());
            let excess = pool.len().saturating_sub(self.max_live);
            pool.drain(..excess);
        }
        self.activate(entry);
        Ok(())
    }

    fn build(
        &self,
        code: &str,
        cancel: &CancelToken,
        progress: &(dyn Fn(Progress) + Sync),
    ) -> Result<LanguageChecker> {
        let bytes = self.provider.bytes(code, cancel, progress)?;
        cancel.check()?;
        #[cfg(feature = "l4")]
        let auto_l4 = match &self.provider {
            Provider::Resources(dir) => {
                let candidate = dir.join(code).join("l4");
                candidate.join("model.int8.onnx").is_file().then_some(candidate)
            }
            Provider::Store(_) => None,
        };
        #[cfg(feature = "l4")]
        let l4_dir = self.l4_dirs.get(code).map(PathBuf::as_path).or(auto_l4.as_deref());
        LanguageChecker::build(
            code,
            &bytes,
            self.clock.as_ref(),
            #[cfg(feature = "l4")]
            l4_dir,
        )
    }

    fn activate(&self, entry: (String, Arc<LanguageChecker>)) {
        let code = entry.0.clone();
        *self.active.write().unwrap_or_else(PoisonError::into_inner) = Some(entry);
        (self.events)(&CheckerEvent::Loaded { language: code });
    }

    /// Check `text` with the active language.
    ///
    /// # Errors
    /// [`ErrorKind::InputTooLarge`] or [`ErrorKind::NotLoaded`].
    pub fn check(&self, text: &str) -> Result<CheckResult> {
        if text.len() > self.max_text_len {
            return Err(Error::new(
                ErrorKind::InputTooLarge,
                format!(
                    "text is {} bytes; the limit is {}",
                    text.len(),
                    self.max_text_len
                ),
            ));
        }
        let Some((language, stack)) = self
            .active
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
        else {
            return Err(Error::new(
                ErrorKind::NotLoaded,
                "load a language before checking",
            ));
        };
        let diagnostics = stack
            .check(text)
            .into_iter()
            .map(|d| Diagnostic::from_engine(text, d))
            .collect();
        Ok(CheckResult {
            text: text.to_owned(),
            language,
            diagnostics,
        })
    }

    /// Delete cached downloads of `code`, or of every language.
    pub fn clear_cache(&self, code: Option<&str>) {
        match code {
            Some(c) => self.provider.evict(c),
            None => self
                .languages
                .iter()
                .for_each(|l| self.provider.evict(&l.code)),
        }
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Checker>();
};
