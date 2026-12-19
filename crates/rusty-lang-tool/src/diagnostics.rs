//! Check results, and the conversions an editor needs.
//!
//! Ranges are byte offsets into the checked UTF-8 text, so `&text[d.range.clone()]` is the flagged
//! text. Toolkits that index UTF-16 code units (Windows, Qt, the web) can convert with
//! [`Utf16Map`].

use std::ops::Range;

/// Which layer produced a diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DiagnosticSource {
    /// L1, dictionary spell check.
    Spelling,
    /// L2, LanguageTool's grammar rules.
    Grammar,
    /// L3, real-word errors from n-gram statistics (their/there).
    Statistical,
    /// L4, the neural edit tagger.
    Neural,
}

/// One issue in the checked text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    /// Byte range into the checked text, on character boundaries.
    pub range: Range<usize>,
    /// LanguageTool rule id (`A_INFINITIVE`), or `SPELL`.
    pub code: String,
    pub message: String,
    pub source: DiagnosticSource,
    /// Replacements, best first; may be empty.
    pub suggestions: Vec<String>,
}

/// The diagnostics for one text. Ranges are valid for `text` only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckResult {
    pub text: String,
    pub language: String,
    pub diagnostics: Vec<Diagnostic>,
}

impl Diagnostic {
    /// Convert an engine diagnostic for `text`, snapping its span onto character boundaries
    /// inside the text so slicing can never panic.
    pub(crate) fn from_engine(text: &str, d: rlt_core::Diagnostic) -> Self {
        let start = rlt_core::floor_char_boundary(text, d.span.start);
        let end = rlt_core::floor_char_boundary(text, d.span.end).max(start);
        Self {
            range: start..end,
            code: d.code,
            message: d.message,
            source: match d.source {
                rlt_core::Source::Spelling => DiagnosticSource::Spelling,
                rlt_core::Source::Grammar => DiagnosticSource::Grammar,
                rlt_core::Source::Statistical => DiagnosticSource::Statistical,
                rlt_core::Source::Neural => DiagnosticSource::Neural,
            },
            suggestions: d.suggestions.into_iter().map(|s| s.replacement).collect(),
        }
    }
}

/// Byte offsets of one text mapped to UTF-16 code-unit offsets.
///
/// Build it once per text and convert every range with it.
#[derive(Debug, Clone)]
pub struct Utf16Map {
    /// `(byte offset, utf16 offset)` at every character start, plus the end.
    points: Vec<(usize, usize)>,
}

impl Utf16Map {
    #[must_use]
    pub fn new(text: &str) -> Self {
        let mut points = Vec::with_capacity(text.len() + 1);
        let mut u16 = 0;
        for (b, c) in text.char_indices() {
            points.push((b, u16));
            u16 += c.len_utf16();
        }
        points.push((text.len(), u16));
        Self { points }
    }

    /// The UTF-16 offset of byte offset `byte`; inside a character it maps to the character start.
    #[must_use]
    pub fn offset(&self, byte: usize) -> usize {
        match self.points.binary_search_by_key(&byte, |p| p.0) {
            Ok(i) => self.points[i].1,
            Err(0) => 0,
            Err(i) => self.points[i - 1].1,
        }
    }

    /// `range` in UTF-16 code units.
    #[must_use]
    pub fn range(&self, range: &Range<usize>) -> Range<usize> {
        self.offset(range.start)..self.offset(range.end)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine(start: usize, end: usize) -> rlt_core::Diagnostic {
        rlt_core::Diagnostic {
            span: rlt_core::Span { start, end },
            code: "SPELL".into(),
            message: "m".into(),
            suggestions: vec![],
            source: rlt_core::Source::Spelling,
            priority: 0,
            details: None,
        }
    }

    #[test]
    fn snaps_spans_onto_character_boundaries_inside_the_text() {
        let text = "aé😀";
        // 'é' is bytes 1..3, '😀' 3..7.
        assert_eq!(Diagnostic::from_engine(text, engine(2, 5)).range, 1..3);
        assert_eq!(Diagnostic::from_engine(text, engine(5, 99)).range, 3..7);
        assert_eq!(Diagnostic::from_engine(text, engine(6, 2)).range, 3..3);
    }

    #[test]
    fn maps_bytes_to_utf16() {
        let text = "aé€😀b";
        let m = Utf16Map::new(text);
        assert_eq!(
            [0, 1, 3, 6, 10, 11].map(|b| m.offset(b)),
            [0, 1, 2, 3, 5, 6]
        );
        assert_eq!(m.range(&(6..10)), 3..5);
        assert_eq!(m.offset(8), 3);
    }

    proptest::proptest! {
        #[test]
        fn utf16_offsets_match_encode_utf16(text in "\\PC{0,40}") {
            let m = Utf16Map::new(&text);
            for (b, _) in text.char_indices().chain(std::iter::once((text.len(), ' '))) {
                proptest::prop_assert_eq!(m.offset(b), text[..b].encode_utf16().count());
            }
        }

        #[test]
        fn converted_ranges_always_slice(text in "\\PC{0,30}", a in 0usize..200, b in 0usize..200) {
            let d = Diagnostic::from_engine(&text, engine(a, b));
            proptest::prop_assert!(d.range.start <= d.range.end && d.range.end <= text.len());
            let _ = &text[d.range.clone()];
        }
    }
}
