//! LanguageTool's spelling and grammar rules as a native library.
//!
//! A [`Checker`] loads a language's artifacts, verifies them, builds the checking cascade
//! (segmentation and tagging, LanguageTool's grammar rules, real-word confusion, spelling) and
//! checks text. It mirrors the `rusty-lang-tool` npm package: the same manifest and artifacts,
//! the same mirror fallback and integrity checks, and the same error kinds.
//!
//! ```no_run
//! use rusty_lang_tool::{ArtifactSource, Checker};
//!
//! # fn main() -> rusty_lang_tool::Result<()> {
//! let checker = Checker::builder()
//!     .manifest_path("artifacts/web-artifacts.json")
//!     .source(ArtifactSource::Dir("artifacts".into()))
//!     .source(ArtifactSource::url("https://mirror.example.net/rlt/")?)
//!     .languages(["en", "de"])
//!     .build()?;
//! checker.load("en")?;
//! let result = checker.check("I should of checked there email.")?;
//! for d in &result.diagnostics {
//!     println!("{:?} {}: {:?}", &result.text[d.range.clone()], d.message, d.suggestions.first());
//! }
//! # Ok(())
//! # }
//! ```
//!
//! For a tree built by `cargo xtask build-lang`, [`Checker::from_resources`] reads the
//! uncompressed artifacts directly. The docs site's native API page (`/docs/using/native-api`)
//! describes the whole interface.

mod checker;
mod diagnostics;
mod error;
mod events;
mod fixes;
mod manifest;
mod source;
mod stack;
mod store;

pub use checker::{Checker, CheckerBuilder, LoadOptions};
pub use diagnostics::{CheckResult, Diagnostic, DiagnosticSource, Utf16Map};
pub use error::{Error, ErrorKind, Result};
pub use events::{CheckerEvent, Progress};
pub use fixes::{TextEdit, apply_edits, plan_fixes};
pub use manifest::{Artifact, LanguageEntry, LanguageInfo, Manifest, Variant};
/// The date seam of the matcher: what [`CheckerBuilder::clock`] takes.
pub use rlt_core::{Clock, Date, FixedClock, SystemClock};
#[cfg(feature = "l4")]
pub use rlt_tagger::{Tagger, TaggerConfig};
pub use source::{ArtifactSource, CancelToken};
pub use stack::LanguageBytes;
pub use store::Codec;
