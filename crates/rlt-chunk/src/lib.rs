//! A port of LanguageTool 6.8's English chunker.
//!
//! LanguageTool's `EnglishChunker` joins a sentence's tokens, runs Apache OpenNLP 1.9.4's
//! `TokenizerME`, `POSTaggerME` and `ChunkerME` with the 1.5 English models over it, marks noun
//! phrases singular or plural with `EnglishChunkFilter`, and gives each of its own tokens whose span
//! equals an OpenNLP token's that token's chunk tags. This crate reproduces each step, including the
//! floating-point order of the maxent evaluation and the tie-breaking of OpenNLP's beam search, so
//! the tags equal LanguageTool's.
//!
//! The models come from a `chunker.rkyv` artifact built by `cargo xtask build-chunker --lang en`.
//!
//! Not ported, because these three models (OpenNLP 1.5.0, no `factory` or `BeamSize` in their
//! manifests) never reach it; `build` refuses a model that would (file:line in opennlp-tools
//! 1.9.4):
//! - training: `TokenizerME.train` (TokenizerME.java:235-250), `POSTaggerME.train` and the
//!   dictionary builders (POSTaggerME.java:224-356), `ChunkerME.train` (ChunkerME.java:167-206);
//! - n-best and probability getters: `TokenizerME.getTokenProbabilities` (164-170),
//!   `POSTaggerME.tag(int, …)`, `topKSequences`, `probs`, `getOrderedTags` (151-222),
//!   `ChunkerME.chunkAsSpans`, `topKSequences`, `probs` (127-165);
//! - other model readers: plain-text and gzip files (AbstractModelReader.java:36-55), perceptron,
//!   QN and naive Bayes (GenericModelReader.java:43-54);
//! - `ConfigurablePOSContextGenerator` and feature-generator XML for 1.8+ POS models
//!   (POSTaggerFactory.java:142-183, 283), and the n-gram dictionary branch of
//!   `DefaultPOSContextGenerator` (DefaultPOSContextGenerator.java:151);
//! - the tokenizer's abbreviation dictionary (`pabb`, DefaultTokenContextGenerator.java:104-106)
//!   and the Portuguese alphanumeric pattern (tokenize/lang/Factory.java:40-42);
//! - case-insensitive tag dictionaries (POSDictionary.java:75-77, 245-253);
//! - `BeamSearch`'s context cache, which is off for these models (cache size 0,
//!   BeamSearch.java:68-70, 107-108; POSModel.java:152, ChunkerModel.java:137).

#![forbid(unsafe_code)]

mod artifact;
mod beam;
#[cfg(feature = "build")]
pub mod build;
mod chunker;
mod english;
mod fdlibm;
mod features;
pub mod filter;
mod java;
mod java_chars;
mod maxent;
mod postag;
mod tokenizer;

pub use artifact::{ChunkerData, FORMAT_VERSION, GisData, Interned, serialize_chunker_q16};
pub use english::{Analysis, EnglishChunker, LtToken};
pub use maxent::ModelError;

/// Why the chunker could not be loaded.
#[derive(Debug, thiserror::Error)]
pub enum ChunkError {
    /// The artifact bytes did not validate.
    #[error("chunker artifact: {0}")]
    Artifact(String),
    /// The artifact is of another format version.
    #[error("chunker artifact format {found}, expected {expected}; rebuild it")]
    Format {
        /// Version in the artifact.
        found: u32,
        /// Version this crate reads.
        expected: u32,
    },
    /// A model in the artifact is inconsistent.
    #[error("chunker model: {0}")]
    Model(#[from] ModelError),
}
