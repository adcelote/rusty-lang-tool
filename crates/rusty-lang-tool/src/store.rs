//! Download, verify, decode and cache the artifacts of one manifest.
//!
//! Every file is checked against the manifest's SHA-256 before it is decoded, cached or handed to
//! the engine. Sources are tried in order per file, and a source that fails or serves wrong bytes
//! is skipped like one that is down. The disk cache holds the compressed, verified bytes under
//! their hash and re-checks the hash on every read, so a changed cache file is detected and fetched
//! again rather than trusted.

use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use sha2::{Digest, Sha256};

use crate::error::{Error, ErrorKind, Result};
use crate::events::{CheckerEvent, EventSink, Progress};
use crate::manifest::{Artifact, Manifest, OPTIONAL_FILES, SEGMENT_SRX, Variant};
use crate::source::{ArtifactSource, CancelToken};
use crate::stack::LanguageBytes;

/// Which compressed encoding to download.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Codec {
    /// Always published.
    #[default]
    Gzip,
    /// About a third smaller; falls back to gzip for files without a brotli encoding.
    Brotli,
}

pub(crate) struct Store {
    pub(crate) manifest: Arc<Manifest>,
    pub(crate) sources: Vec<ArtifactSource>,
    pub(crate) attempts: u32,
    pub(crate) cache_dir: Option<PathBuf>,
    pub(crate) codec: Codec,
    pub(crate) events: EventSink,
    /// Wait before round `n` (2, 3, …). Tests set it to zero.
    pub(crate) backoff: fn(u32) -> Duration,
}

pub(crate) fn default_backoff(round: u32) -> Duration {
    Duration::from_millis(250 * 2u64.pow(round.min(6)))
}

fn sha256_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    Sha256::digest(bytes)
        .iter()
        .fold(String::with_capacity(64), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        })
}

fn invalid(asset: &str, what: impl std::fmt::Display) -> Error {
    Error::new(ErrorKind::ArtifactInvalid, format!("{asset}: {what}"))
}

/// Read a decoder to the end, failing if it yields other than `raw_bytes` bytes.
fn read_exact_size(mut r: impl Read, raw_bytes: u64, asset: &str) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(usize::try_from(raw_bytes).unwrap_or(0));
    r.by_ref()
        .take(raw_bytes.saturating_add(1))
        .read_to_end(&mut out)
        .map_err(|e| invalid(asset, format!("does not decompress: {e}")))?;
    if out.len() as u64 == raw_bytes {
        Ok(out)
    } else {
        Err(invalid(
            asset,
            format!(
                "decompressed to {} bytes, the manifest says {raw_bytes}",
                out.len()
            ),
        ))
    }
}

impl Store {
    fn variant<'a>(&self, a: &'a Artifact) -> (&'a Variant, Codec) {
        match (&a.brotli, self.codec) {
            (Some(b), Codec::Brotli) => (b, Codec::Brotli),
            _ => (&a.gzip, Codec::Gzip),
        }
    }

    fn cache_path(&self, v: &Variant) -> Option<PathBuf> {
        self.cache_dir.as_ref().map(|d| d.join(&v.sha256))
    }

    fn cache_unavailable(&self, message: String) {
        (self.events)(&CheckerEvent::CacheUnavailable { message });
    }

    /// The cached compressed bytes of `v`, if present and still matching their hash.
    fn cached(&self, v: &Variant) -> Option<Vec<u8>> {
        let path = self.cache_path(v)?;
        let bytes = std::fs::read(&path).ok()?;
        if sha256_hex(&bytes) == v.sha256 {
            return Some(bytes);
        }
        tracing::warn!(path = %path.display(), "cached artifact does not match its hash; fetching again");
        let _ = std::fs::remove_file(&path);
        None
    }

    /// Write verified bytes to the cache: to a temporary file first, then renamed, so a reader
    /// never sees half a file.
    fn put(&self, v: &Variant, bytes: &[u8]) {
        let (Some(dir), Some(path)) = (&self.cache_dir, self.cache_path(v)) else {
            return;
        };
        let tmp = dir.join(format!("{}.{}.tmp", v.sha256, std::process::id()));
        let written = std::fs::create_dir_all(dir)
            .and_then(|()| std::fs::File::create(&tmp))
            .and_then(|mut f| f.write_all(bytes).and_then(|()| f.sync_all()))
            .and_then(|()| std::fs::rename(&tmp, &path));
        if let Err(e) = written {
            let _ = std::fs::remove_file(&tmp);
            self.cache_unavailable(format!("{}: {e}", path.display()));
        }
    }

    /// Drop the cached files (both encodings) of `code`.
    pub(crate) fn evict(&self, code: &str) {
        for a in self.artifacts(code).into_iter().flatten() {
            for v in std::iter::once(&a.gzip).chain(&a.brotli) {
                if let Some(p) = self.cache_path(v) {
                    let _ = std::fs::remove_file(p);
                }
            }
        }
    }

    /// The verified compressed bytes of `v`, from the first source that has them.
    fn fetch_verified(
        &self,
        v: &Variant,
        cancel: &CancelToken,
        progress: &dyn Fn(i64),
    ) -> Result<Vec<u8>> {
        let mut failures = Vec::new();
        for round in 1..=self.attempts {
            if round > 1 {
                let until = std::time::Instant::now() + (self.backoff)(round);
                while std::time::Instant::now() < until {
                    cancel.check()?;
                    std::thread::sleep(
                        Duration::from_millis(20).min(until - std::time::Instant::now()),
                    );
                }
            }
            for source in &self.sources {
                cancel.check()?;
                let got = AtomicU64::new(0);
                let result = source
                    .fetch(&v.asset, v.bytes, cancel, &|n| {
                        got.fetch_add(n, Ordering::Relaxed);
                        progress(i64::try_from(n).unwrap_or(i64::MAX));
                    })
                    .and_then(|bytes| {
                        if sha256_hex(&bytes) == v.sha256 {
                            Ok(bytes)
                        } else {
                            Err("SHA-256 does not match the manifest".into())
                        }
                    });
                match result {
                    Ok(bytes) => return Ok(bytes),
                    Err(message) => {
                        // Take back the bytes this attempt counted.
                        progress(-i64::try_from(got.load(Ordering::Relaxed)).unwrap_or(0));
                        cancel.check()?;
                        let where_ = source.locate(&v.asset);
                        (self.events)(&CheckerEvent::SourceFailed {
                            asset: v.asset.clone(),
                            source: where_.clone(),
                            message: message.clone(),
                        });
                        failures.push(format!("{where_}: {message}"));
                    }
                }
            }
        }
        let last = failures.len().saturating_sub(self.sources.len());
        Err(Error::new(
            ErrorKind::ArtifactUnavailable,
            format!(
                "could not get {} from any source ({})",
                v.asset,
                failures[last..].join("; ")
            ),
        ))
    }

    /// The decompressed bytes of one artifact.
    fn artifact(
        &self,
        a: &Artifact,
        cancel: &CancelToken,
        progress: &dyn Fn(i64),
    ) -> Result<Vec<u8>> {
        let (v, codec) = self.variant(a);
        let compressed = if let Some(bytes) = self.cached(v) {
            progress(i64::try_from(v.bytes).unwrap_or(i64::MAX));
            bytes
        } else {
            let bytes = self.fetch_verified(v, cancel, progress)?;
            self.put(v, &bytes);
            bytes
        };
        match codec {
            Codec::Gzip => read_exact_size(
                flate2::read::GzDecoder::new(&compressed[..]),
                a.raw_bytes,
                &v.asset,
            ),
            Codec::Brotli => read_exact_size(
                brotli_decompressor::Decompressor::new(&compressed[..], 1 << 16),
                a.raw_bytes,
                &v.asset,
            ),
        }
    }

    /// `[segment.srx, tagger, grammar, disambig, confusion, synth, compound rule]` for `code`, `None` where absent.
    fn artifacts(&self, code: &str) -> Vec<Option<&Artifact>> {
        let lang = self.manifest.languages.get(code);
        let file = |name: &str| lang.and_then(|l| l.files.get(name));
        let mut out = vec![
            self.manifest.shared.get(SEGMENT_SRX),
            file("tagger.rkyv"),
            file("grammar.rkyv"),
        ];
        out.extend(OPTIONAL_FILES.iter().map(|f| file(f)));
        out
    }

    /// Every artifact of `code`, downloaded in parallel. One failure cancels the other downloads.
    pub(crate) fn language(
        &self,
        code: &str,
        cancel: &CancelToken,
        on_progress: &(dyn Fn(Progress) + Sync),
    ) -> Result<LanguageBytes> {
        let refs = self.artifacts(code);
        let total: u64 = refs.iter().flatten().map(|a| self.variant(a).0.bytes).sum();
        let loaded = AtomicU64::new(0);
        let report = |delta: i64| {
            let now = if delta >= 0 {
                loaded.fetch_add(delta.unsigned_abs(), Ordering::Relaxed) + delta.unsigned_abs()
            } else {
                loaded
                    .fetch_sub(delta.unsigned_abs(), Ordering::Relaxed)
                    .saturating_sub(delta.unsigned_abs())
            };
            on_progress(Progress {
                language: code.to_owned(),
                loaded: now.min(total),
                total,
            });
        };
        report(0);
        let siblings = cancel.linked(&CancelToken::new());
        let results: Vec<Result<Vec<u8>>> = std::thread::scope(|s| {
            let handles: Vec<_> = refs
                .iter()
                .map(|r| {
                    let (siblings, report) = (&siblings, &report);
                    s.spawn(move || {
                        let Some(a) = r else { return Ok(Vec::new()) };
                        let out = self.artifact(a, siblings, report);
                        if out.is_err() {
                            siblings.cancel();
                        }
                        out
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(Error::new(
                            ErrorKind::ArtifactInvalid,
                            "a download thread panicked",
                        ))
                    })
                })
                .collect()
        });
        cancel.check()?;
        // Report the first real failure, not the cancellations it caused in the siblings.
        if let Some(err) = results
            .iter()
            .filter_map(|r| r.as_ref().err())
            .find(|e| e.kind() != ErrorKind::Cancelled)
        {
            return Err(err.clone());
        }
        let mut files = results
            .into_iter()
            .map(|r| r.map_err(|e| e.clone()))
            .collect::<Result<Vec<_>>>()?
            .into_iter();
        let mut next = || files.next().unwrap_or_default();
        let srx = next();
        Ok(LanguageBytes {
            segment_srx: String::from_utf8(srx)
                .map_err(|_| invalid(SEGMENT_SRX, "is not UTF-8"))?,
            tagger: next(),
            grammar: next(),
            disambig: next(),
            confusion: next(),
            synth: next(),
            compound_rule: next(),
            spell: next(),
        })
    }
}

#[cfg(test)]
#[path = "store_tests.rs"]
mod tests;
