//! Compound-word splitting (German `Haus|tür`, `Arbeit|s|zimmer`).
//!
//! German concatenates words into compounds the morphological dictionary doesn't list. When a word is
//! out-of-lexicon, we try to split it into known constituents — longest-match left-to-right, allowing
//! linking morphemes (`-s-`, `-es-`, `-n-`, …) between parts. If it splits, the compound counts as
//! "known" (L1 spelling) and takes the **head** (last constituent)'s analyses — its POS / gender /
//! case, with the compound surface as the lemma — matching how LanguageTool tags compounds. The split
//! is dictionary-driven (the loaded [`Tagger`] is the known-word oracle), so it generalizes to any
//! compounding language that supplies [`rlt_lang::Compounding`].

use std::sync::Arc;

use rlt_core::capitalize_first;
use rlt_lang::Compounding;

use crate::tagger::{Tagger, WordData};

/// Recursion-depth cap (max constituents) — guards against pathological inputs.
const MAX_PARTS: usize = 8;

/// If out-of-lexicon `word` splits into ≥2 known constituents, return the head constituent's analyses
/// (tags kept; lemma replaced by the whole compound surface). `None` if it does not split.
pub(crate) fn analyze_compound(
    word: &str,
    tagger: &Tagger,
    rules: &Compounding,
) -> Option<Vec<WordData>> {
    let (lower, parts) = find_split(word, tagger, rules)?;
    let &(start, end) = if rules.head_is_last {
        parts.last()?
    } else {
        parts.first()?
    };
    let head = &lower[start..end];
    let analyses = head_analyses(tagger, head)?;
    Some(
        analyses
            .into_iter()
            .map(|wd| WordData {
                lemma: word.to_owned(),
                tag: wd.tag,
            })
            .collect(),
    )
}

/// Tag an out-of-lexicon dash-linked word by its last part, as LT's `GermanTagger` does (v6.8,
/// `GermanTagger.java`): `sanitizeWord` (lines 210-234) takes the part after the last `-` (or that
/// part's last compound constituent, capitalised when the word is) if the dictionary gives it a noun
/// or adjective reading first, or it is an adjective written capitalised; the readings of that part
/// then become the word's, each lemma prefixed with the rest of the word (`addStem`, lines 196-206;
/// "SSL-Zertifikat" is SUB with lemma "SSL-Zertifikat"). Failing that, a capitalised adjective is
/// looked up lower-cased (lines 465-468). `None` for a word without an inner `-`, one ending in `-`,
/// one starting with a digit (line 449), or one no part of which is known.
pub(crate) fn analyze_hyphenated(
    word: &str,
    tagger: &Tagger,
    rules: &Compounding,
) -> Option<Vec<WordData>> {
    if !word.contains('-') || word.ends_with('-') || word.starts_with(|c: char| c.is_ascii_digit())
    {
        return None;
    }
    let starts_upper = word.starts_with(char::is_uppercase);
    // GermanCompoundTokenizer's last constituent, capitalised when `capitalise` (our compound split
    // stands in for jwordsplitter's strict instance).
    let last_constituent = |w: &str, capitalise: bool| match find_split(w, tagger, rules) {
        Some((lower, parts)) => {
            let &(start, end) = parts.last().unwrap_or(&(0, lower.len()));
            let last = &lower[start..end];
            if capitalise {
                capitalize_first(last)
            } else {
                last.to_owned()
            }
        }
        None => w.to_owned(),
    };
    let matches_uppercase_adjective = |w: &str| {
        tagger
            .analyses_exact(&lowercase_first(w))
            .first()
            .is_some_and(|wd| wd.tag.starts_with("ADJ"))
    };
    // sanitizeWord.
    let after_dash = word
        .rsplit('-')
        .next()
        .filter(|p| !p.trim().is_empty())
        .unwrap_or(word);
    let last_part = last_constituent(after_dash, starts_upper);
    let sanitized = match tagger.analyses_exact(&last_part).first() {
        Some(wd) if ["SUB", "ADJ"].iter().any(|p| wd.tag.starts_with(p)) => last_part,
        Some(_) if matches_uppercase_adjective(&last_part) => last_part,
        _ => word.to_owned(),
    };
    let stem = word
        .len()
        .checked_sub(sanitized.len())
        .and_then(|n| word.get(..n))
        .unwrap_or("");
    let head = last_constituent(&sanitized, true);
    let mut readings: Vec<WordData> = tagger
        .analyses_exact(&head)
        .into_iter()
        .map(|wd| WordData {
            lemma: if !stem.is_empty() && !stem.ends_with('-') && wd.tag.starts_with("SUB") {
                format!("{stem}{}", wd.lemma.to_lowercase())
            } else {
                format!("{stem}{}", wd.lemma)
            },
            tag: wd.tag,
        })
        .collect();
    if readings.is_empty() && matches_uppercase_adjective(&head) {
        readings = tagger.analyses_exact(&lowercase_first(&head));
    }
    (!readings.is_empty()).then_some(readings)
}

/// The language's compound split over a shared dictionary, for the synthesizer's compound fallback
/// (where LT uses `GermanCompoundTokenizer.getStrictInstance()`, which our [`split`] stands in for
/// here as it does in the tagger).
#[derive(Clone)]
pub struct CompoundSplitter {
    tagger: Arc<Tagger>,
    rules: &'static Compounding,
}

impl CompoundSplitter {
    pub(crate) fn new(tagger: Arc<Tagger>, rules: &'static Compounding) -> Self {
        Self { tagger, rules }
    }

    /// `word` cut before its last constituent, in `word`'s own case, a linking morpheme staying on
    /// the first half as jwordsplitter leaves it ("Arbeitszimmer" is "Arbeits" + "zimmer"). `None`
    /// if `word` does not split into two or more known parts.
    #[must_use]
    pub fn split_last<'w>(&self, word: &'w str) -> Option<(&'w str, &'w str)> {
        let (lower, parts) = find_split(word, &self.tagger, self.rules)?;
        let &(start, end) = parts.last()?;
        let last = &lower[start..end];
        let at = word
            .char_indices()
            .rev()
            .nth(last.chars().count().checked_sub(1)?)?
            .0;
        let (first, tail) = word.split_at(at);
        (!first.is_empty() && tail.to_lowercase() == last).then_some((first, tail))
    }
}

/// `StringTools.lowercaseFirstChar`.
pub(crate) fn lowercase_first(s: &str) -> String {
    let mut chars = s.chars();
    chars
        .next()
        .map(|c| c.to_lowercase().chain(chars).collect())
        .unwrap_or_default()
}

/// Whether `word` splits into known constituents (used for L1 spelling — a compound is "known").
pub(crate) fn is_compound(word: &str, tagger: &Tagger, rules: &Compounding) -> bool {
    find_split(word, tagger, rules).is_some()
}

fn capitalize_first_into(part: &str, buf: &mut String) {
    buf.clear();
    let mut chars = part.chars();
    if let Some(c) = chars.next() {
        for uc in c.to_uppercase() {
            buf.push(uc);
        }
        buf.push_str(chars.as_str());
    }
}

/// A constituent is known if the dictionary has it as-is or capitalized (German nouns are capitalized
/// but appear lower-cased inside a compound). Input `part` is already lower-cased, so exact FST
/// probes suffice without triggering `Tagger::index`'s lower-case fallback.
fn known_part(tagger: &Tagger, part: &str, cap_buf: &mut String) -> bool {
    if tagger.is_known_exact(part) {
        return true;
    }
    capitalize_first_into(part, cap_buf);
    cap_buf != part && tagger.is_known_exact(cap_buf)
}

/// The head constituent's analyses (as-is or capitalized lookup).
fn head_analyses(tagger: &Tagger, part: &str) -> Option<Vec<WordData>> {
    let exact = tagger.analyses_exact(part);
    if !exact.is_empty() {
        return Some(exact);
    }
    let cap = capitalize_first(part);
    if cap != part {
        let cap_exact = tagger.analyses_exact(&cap);
        if !cap_exact.is_empty() {
            return Some(cap_exact);
        }
    }
    None
}

struct SplitState {
    failed_min_depth: Vec<u8>,
    cap_buf: String,
    parts: Vec<(usize, usize)>,
}

/// Longest-match left-to-right split of `word` into ≥2 known parts (+ optional linking morphemes).
fn find_split(
    word: &str,
    tagger: &Tagger,
    rules: &Compounding,
) -> Option<(String, Vec<(usize, usize)>)> {
    if word.len() < rules.min_part_len {
        return None;
    }
    // Match against the lower-cased form (`known_part` re-capitalizes per constituent); German is
    // case-sensitive but compounds lower-case their non-initial parts.
    let lower = word.to_lowercase();
    if lower.len() < rules.min_part_len * 2 {
        return None;
    }
    let mut state = SplitState {
        failed_min_depth: vec![u8::MAX; lower.len() + 1],
        cap_buf: String::new(),
        parts: Vec::with_capacity(MAX_PARTS),
    };
    if rec(&lower, 0, tagger, rules, 0, &mut state) && state.parts.len() >= 2 {
        Some((lower, state.parts))
    } else {
        None
    }
}

/// Recursive split of `&lower[offset..]` into known parts, memoized by `(offset, min_depth)`.
fn rec(
    lower: &str,
    offset: usize,
    tagger: &Tagger,
    rules: &Compounding,
    depth: usize,
    state: &mut SplitState,
) -> bool {
    if offset == lower.len() {
        return true;
    }
    if depth >= MAX_PARTS {
        return false;
    }
    let depth_u8 = u8::try_from(depth).unwrap_or(u8::MAX);
    if depth_u8 >= state.failed_min_depth[offset] {
        return false;
    }

    let s = &lower[offset..];
    let mut end = s.len();
    while end >= rules.min_part_len {
        let prefix = &s[..end];
        if known_part(tagger, prefix, &mut state.cap_buf) {
            state.parts.push((offset, offset + end));
            let rest = &s[end..];
            if rest.is_empty() {
                return true;
            }
            // The remainder may start with a linking morpheme; try each (and none).
            for link in std::iter::once("").chain(rules.linking.iter().copied()) {
                let Some(after) = rest.strip_prefix(link) else {
                    continue;
                };
                if after.is_empty() || after.len() < rules.min_part_len {
                    continue; // a linking morpheme alone (or too-short tail) cannot split further
                }
                let next_offset = offset + end + link.len();
                if rec(lower, next_offset, tagger, rules, depth + 1, state) {
                    return true;
                }
            }
            state.parts.pop();
        }
        let Some(ch) = s[..end].chars().next_back() else {
            break;
        };
        end -= ch.len_utf8();
    }

    state.failed_min_depth[offset] = state.failed_min_depth[offset].min(depth_u8);
    false
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::tagger::build_artifact;

    fn de_rules() -> Compounding {
        Compounding {
            linking: &["s", "es", "n", "en"],
            head_is_last: true,
            min_part_len: 3,
        }
    }

    fn tagger_of(words: &[(&str, &str, &str)]) -> Tagger {
        let mut map: BTreeMap<String, Vec<WordData>> = BTreeMap::new();
        for (w, lemma, tag) in words {
            map.entry((*w).to_owned()).or_default().push(WordData {
                lemma: (*lemma).to_owned(),
                tag: (*tag).to_owned(),
            });
        }
        Tagger::from_bytes(&build_artifact(&map).unwrap()).unwrap()
    }

    #[test]
    fn splits_known_compounds_and_tags_the_head() {
        let tagger = tagger_of(&[
            ("Haus", "Haus", "SUB:NOM:SIN:NEU"),
            ("Tür", "Tür", "SUB:NOM:SIN:FEM"),
            ("Arbeit", "Arbeit", "SUB:NOM:SIN:FEM"),
            ("Zimmer", "Zimmer", "SUB:NOM:SIN:NEU"),
        ]);
        let rules = de_rules();

        // Haustür = Haus + Tür → head Tür (feminine noun); lemma is the whole compound.
        let h = analyze_compound("Haustür", &tagger, &rules).expect("Haustür splits");
        assert_eq!(h[0].tag, "SUB:NOM:SIN:FEM");
        assert_eq!(h[0].lemma, "Haustür");

        // Arbeitszimmer = Arbeit + s + Zimmer → head Zimmer (neuter).
        let z = analyze_compound("Arbeitszimmer", &tagger, &rules).expect("Arbeitszimmer splits");
        assert_eq!(z[0].tag, "SUB:NOM:SIN:NEU");
        assert!(is_compound("Arbeitszimmer", &tagger, &rules));
    }

    #[test]
    fn rejects_non_compounds() {
        let tagger = tagger_of(&[("Haus", "Haus", "SUB:NOM:SIN:NEU")]);
        let rules = de_rules();
        assert!(analyze_compound("xyzzyfoo", &tagger, &rules).is_none());
        // A single known word is not a compound (needs ≥2 parts).
        assert!(!is_compound("Haus", &tagger, &rules));
    }

    /// Tags and lemmas of `analyze_hyphenated`, or `None`.
    fn hyphenated(word: &str, tagger: &Tagger) -> Option<Vec<(String, String)>> {
        analyze_hyphenated(word, tagger, &de_rules())
            .map(|v| v.into_iter().map(|wd| (wd.tag, wd.lemma)).collect())
    }

    #[test]
    fn dash_linked_words_take_their_last_part_s_readings() {
        let tagger = tagger_of(&[
            ("Zertifikat", "Zertifikat", "SUB:NOM:SIN:NEU"),
            ("Haus", "Haus", "SUB:NOM:SIN:NEU"),
            ("Tür", "Tür", "SUB:NOM:SIN:FEM"),
            ("laufen", "laufen", "VER:INF:NON"),
            ("rot", "rot", "ADJ:PRD:GRU"),
            ("Rot", "Rot", "SUB:NOM:SIN:NEU"),
        ]);
        let pair = |t: &str, l: &str| (t.to_owned(), l.to_owned());
        // The stem keeps its dash, so the noun lemma keeps its case (addStem).
        assert_eq!(
            hyphenated("SSL-Zertifikat", &tagger),
            Some(vec![pair("SUB:NOM:SIN:NEU", "SSL-Zertifikat")])
        );
        // The last part is itself a compound: its head is looked up, capitalised.
        assert_eq!(
            hyphenated("Test-Haustür", &tagger),
            Some(vec![pair("SUB:NOM:SIN:FEM", "Test-Haustür")])
        );
        // A last part read first as a verb is not used; nothing else is known.
        assert_eq!(hyphenated("Hin-laufen", &tagger), None);
        // Not dash-linked, ending in a dash, or starting with a digit: not this path.
        assert_eq!(hyphenated("Zertifikat", &tagger), None);
        assert_eq!(hyphenated("SSL-", &tagger), None);
        assert_eq!(hyphenated("3-Zertifikat", &tagger), None);
    }
}
