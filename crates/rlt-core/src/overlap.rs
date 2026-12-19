//! LanguageTool's clean-up of overlapping matches: of two diagnostics that overlap, only one is
//! reported.
//!
//! Ported from LT v6.8, in the order `JLanguageTool.filterMatches` (`JLanguageTool.java:1191-1196`)
//! applies them: `SameRuleGroupFilter` (`languagetool-core/src/main/java/org/languagetool/rules/
//! SameRuleGroupFilter.java:36-62`), then `CleanOverlappingFilter` (`.../rules/
//! CleanOverlappingFilter.java:46-139` and `isPunctuationOnlyChange`, 148-196). Premium rules do not
//! exist here, so `hidePremiumMatches` is left out; a `picky` rule's lower priority is already in
//! [`Diagnostic::priority`] (see `rlt_lang::PICKY_OFFSET`).
//!
//! One difference: LT runs `picky` rules only at its picky level (`JLanguageTool.java:1228`), and
//! this port runs them always. So that the other matches stay as LT's default level reports them,
//! a picky match never wins over one that is not picky, which in LT only the punctuation-only
//! preference (lines 101-121) could make it do.
//!
//! Positions in LT are UTF-16 offsets; where a length or a distance is compared, it is measured in
//! UTF-16 units of the text here too.

use unicode_properties::{GeneralCategory, GeneralCategoryGroup, UnicodeGeneralCategory};

use crate::{Diagnostic, Span};

/// Rules whose punctuation-only fixes LT applies together (`Rule.java:80-96`).
const CORRECTED_ALL_AT_ONCE: &[&str] = &[
    "FALSCHES_ANFUEHRUNGSZEICHEN",
    "TYPOGRAFISCHE_ANFUEHRUNGSZEICHEN",
    "TYPOGRAFISCHE_ANFUEHRUNGSZEICHEN_CH",
    "TYPOGRAFISCHE_ANFUEHRUNGSZEICHEN_2",
    "TYPOGRAFISCHE_APOSTROPHE",
    "EN_QUOTES",
    "WRONG_APOSTROPHE",
    "PARAGRAF_LEERZEICHEN",
    "CONSISTENCYRULE_JE_F",
    "CONSISTENCYRULE_JE_M",
    "COMILLAS_TIPOGRAFICAS",
    "COMETES_TIPOGRAFIQUES",
    "TYPOGRAFISCHE_AANHALINGSTEKENS",
    "PT_SMART_QUOTES",
    "GL_SMART_QUOTES",
];

/// `diagnostics`, ordered by start position as [`crate::Checker::check`] leaves them (a stable
/// sort, as LT's `Collections.sort`), with the overlapping ones LT drops removed.
#[must_use]
pub fn clean_overlapping(text: &str, diagnostics: Vec<Diagnostic>) -> Vec<Diagnostic> {
    prefer_by_priority(text, same_rule_group(diagnostics))
}

/// `SameRuleGroupFilter`: a diagnostic touching or overlapping the kept one before it, with the same
/// rule id, is dropped (lines 36-55; `overlaps` counts touching spans).
fn same_rule_group(diagnostics: Vec<Diagnostic>) -> Vec<Diagnostic> {
    let mut kept: Vec<Diagnostic> = Vec::with_capacity(diagnostics.len());
    let mut last_kept: Option<usize> = None;
    for d in diagnostics {
        if let Some(k) = last_kept.map(|i| &kept[i])
            && k.code == d.code
            && k.span.start <= d.span.end
            && k.span.end >= d.span.start
        {
            continue;
        }
        last_kept = Some(kept.len());
        kept.push(d);
    }
    kept
}

/// `CleanOverlappingFilter.filter` (lines 46-139).
fn prefer_by_priority(text: &str, diagnostics: Vec<Diagnostic>) -> Vec<Diagnostic> {
    let mut clean = Vec::with_capacity(diagnostics.len());
    let mut iter = diagnostics.into_iter();
    let Some(mut prev) = iter.next() else {
        return clean;
    };
    for cur in iter {
        // Lines 81-85: juxtaposed matches are both kept.
        if cur.span.start >= prev.span.end && !is_duplicate_suggestion(text, &prev, &cur) {
            clean.push(std::mem::replace(&mut prev, cur));
            continue;
        }
        let mut cur_prio = cur.priority;
        let mut prev_prio = prev.priority;
        // Lines 101-121: of two punctuation-only fixes, prefer the one applied with the others.
        if is_punctuation_only_change(text, &cur) && is_punctuation_only_change(text, &prev) {
            let cur_all = CORRECTED_ALL_AT_ONCE.contains(&cur.code.as_str());
            let prev_all = CORRECTED_ALL_AT_ONCE.contains(&prev.code.as_str());
            if cur_all && !prev_all && cur_prio < prev_prio && !outranked_picky(&cur, &prev) {
                cur_prio = prev_prio.wrapping_add(1);
            } else if prev_all && !cur_all && prev_prio < cur_prio && !outranked_picky(&prev, &cur)
            {
                prev_prio = cur_prio.wrapping_add(1);
            }
        }
        // Lines 123-130: the longer match, then the later one.
        if cur_prio == prev_prio {
            cur_prio = utf16_len(text, cur.span);
            prev_prio = utf16_len(text, prev.span);
        }
        if cur_prio == prev_prio {
            cur_prio = cur_prio.wrapping_add(1);
        }
        if cur_prio > prev_prio {
            prev = cur;
        }
    }
    clean.push(prev);
    clean
}

/// Whether `a` is from a `picky` rule and `b` is not (see the module docs). A picky rule's
/// priority is `rlt_lang::PICKY_OFFSET` (about `i32::MIN`) plus its own, which LT keeps within a
/// few hundred of 0.
fn outranked_picky(a: &Diagnostic, b: &Diagnostic) -> bool {
    let picky = |d: &Diagnostic| d.priority < i32::MIN / 2;
    picky(a) && !picky(b)
}

/// Lines 61-78: two juxtaposed fixes that make the same change, which LT treats as overlapping.
fn is_duplicate_suggestion(text: &str, prev: &Diagnostic, cur: &Diagnostic) -> bool {
    let (Some(sug), Some(prev_sug)) = (cur.suggestions.first(), prev.suggestions.first()) else {
        return false;
    };
    let (sug, prev_sug) = (sug.replacement.as_str(), prev_sug.replacement.as_str());
    // Both add a comma at the same place.
    if cur.span.start == prev.span.end && prev_sug.ends_with(',') && sug.starts_with(", ") {
        return true;
    }
    // `getFromPos() == prev.getToPos() + 1`: one character between them.
    let one_apart = cur.span.start > prev.span.end
        && text
            .get(prev.span.end..cur.span.start)
            .is_some_and(|gap| gap.encode_utf16().count() == 1);
    // `indexOf(" ") > 0`: a space, and not at the start.
    let inner_space = |s: &str| s.find(' ').is_some_and(|i| i > 0);
    if one_apart && inner_space(sug) && inner_space(prev_sug) {
        let parts = java_split_space(sug);
        let prev_parts = java_split_space(prev_sug);
        return prev_parts.len() > 1 && parts.len() > 1 && prev_parts[1] == parts[0];
    }
    false
}

/// Java's `s.split(" ")`: trailing empty strings are removed.
fn java_split_space(s: &str) -> Vec<&str> {
    let mut parts: Vec<&str> = s.split(' ').collect();
    while parts.last().is_some_and(|p| p.is_empty()) {
        parts.pop();
    }
    parts
}

/// `isPunctuationOnlyChange` (lines 148-186): the first suggestion differs from the covered text
/// only in characters that are not letters or digits.
fn is_punctuation_only_change(text: &str, d: &Diagnostic) -> bool {
    let Some(replacement) = d.suggestions.first().map(|s| s.replacement.as_str()) else {
        return false;
    };
    let Some(original) = text.get(d.span.start..d.span.end).filter(|o| !o.is_empty()) else {
        return false;
    };
    replacement != original && letters_and_digits(original).eq(letters_and_digits(replacement))
}

/// `keepLettersAndDigits` (lines 188-196): Java's `Character.isLetterOrDigit` is category L or Nd.
fn letters_and_digits(s: &str) -> impl Iterator<Item = char> + '_ {
    s.chars().filter(|c| {
        c.general_category_group() == GeneralCategoryGroup::Letter
            || c.general_category() == GeneralCategory::DecimalNumber
    })
}

/// The span's length in UTF-16 units, as LT's `getToPos() - getFromPos()`.
fn utf16_len(text: &str, span: Span) -> i32 {
    text.get(span.start..span.end).map_or(0, |s| {
        i32::try_from(s.encode_utf16().count()).unwrap_or(i32::MAX)
    })
}

#[cfg(test)]
mod tests {
    use super::clean_overlapping;
    use crate::{Diagnostic, Source, Span, Suggestion};

    fn diag(code: &str, start: usize, end: usize, priority: i32, sug: &str) -> Diagnostic {
        Diagnostic {
            span: Span { start, end },
            code: code.to_owned(),
            message: String::new(),
            suggestions: vec![Suggestion {
                replacement: sug.to_owned(),
            }],
            source: Source::Grammar,
            priority,
            details: None,
        }
    }

    fn codes(text: &str, ds: Vec<Diagnostic>) -> Vec<String> {
        clean_overlapping(text, ds)
            .into_iter()
            .map(|d| d.code)
            .collect()
    }

    const TEXT: &str = "zum ersten UNESCO Weltkulturerbe ernannt";

    #[test]
    fn the_higher_priority_wins() {
        // DE_COMPOUNDS (10) over ZUM_FEM_NOMEN (0), whichever comes first.
        let compound = diag("DE_COMPOUNDS", 11, 32, 10, "UNESCO-Weltkulturerbe");
        let zum = diag(
            "ZUM_FEM_NOMEN",
            0,
            32,
            0,
            "zur ersten UNESCO-Weltkulturerbe",
        );
        assert_eq!(
            codes(TEXT, vec![zum.clone(), compound.clone()]),
            ["DE_COMPOUNDS"]
        );
        assert_eq!(codes(TEXT, vec![compound, zum]), ["DE_COMPOUNDS"]);
    }

    #[test]
    fn equal_priorities_keep_the_longer_then_the_later() {
        let short = diag("A", 0, 3, 0, "x");
        let long = diag("B", 0, 10, 0, "y");
        assert_eq!(codes(TEXT, vec![short.clone(), long.clone()]), ["B"]);
        assert_eq!(codes(TEXT, vec![long, short]), ["B"]);
        let first = diag("A", 0, 3, 0, "x");
        let second = diag("B", 1, 4, 0, "y");
        assert_eq!(codes(TEXT, vec![first, second]), ["B"]);
    }

    #[test]
    fn juxtaposed_matches_are_both_kept() {
        let a = diag("A", 0, 3, 0, "x");
        let b = diag("B", 3, 5, 5, "y");
        assert_eq!(codes(TEXT, vec![a, b]), ["A", "B"]);
    }

    #[test]
    fn the_same_rule_touching_is_dropped() {
        // SameRuleGroupFilter keeps the first; touching counts as overlapping there.
        let a = diag("A", 0, 3, 0, "x");
        let b = diag("A", 3, 5, 0, "y");
        assert_eq!(
            clean_overlapping(TEXT, vec![a, b])
                .iter()
                .map(|d| d.span.start)
                .collect::<Vec<_>>(),
            [0]
        );
    }

    #[test]
    fn juxtaposed_duplicate_suggestions_compete() {
        // Two matches one space apart whose suggestions share a word, as in
        // CleanOverlappingFilter.java:71-77: treated as overlapping, the longer one stays.
        let text = "ab cd ef";
        let a = diag("A", 0, 2, 0, "ab cd");
        let b = diag("B", 3, 8, 0, "cd ef");
        assert_eq!(codes(text, vec![a, b]), ["B"]);
        // Both add a comma at the same place (lines 67-69).
        let c = diag("C", 0, 2, 0, "ab,");
        let d = diag("D", 2, 5, 0, ", cd");
        assert_eq!(codes(text, vec![c, d]), ["D"]);
    }

    #[test]
    fn a_picky_all_at_once_rule_does_not_win_over_another() {
        // LT's default level does not run picky rules, so the other match stays.
        let text = "an's";
        let picky = diag("TYPOGRAFISCHE_APOSTROPHE", 2, 3, i32::MIN + 10_000, "’");
        let other = diag("ANS_OHNE_APOSTROPH", 0, 4, 1, "ans");
        assert_eq!(
            codes(text, vec![other.clone(), picky.clone()]),
            ["ANS_OHNE_APOSTROPH"]
        );
        assert_eq!(codes(text, vec![picky, other]), ["ANS_OHNE_APOSTROPH"]);
    }

    #[test]
    fn punctuation_only_fixes_prefer_the_all_at_once_rule() {
        let text = "\"Hallo\"";
        let quotes = diag("FALSCHES_ANFUEHRUNGSZEICHEN", 0, 7, -5, "„Hallo“");
        let other = diag("OTHER", 0, 7, 0, "»Hallo«");
        assert_eq!(
            codes(text, vec![other, quotes]),
            ["FALSCHES_ANFUEHRUNGSZEICHEN"]
        );
    }
}
