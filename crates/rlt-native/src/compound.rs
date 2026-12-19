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

/// Exceptions where an uppercase compound keeps a lowercase head lookup (`GermanTagger.java`).
const HEAD_LOWER_EXCEPTIONS: &[&str] = &["freie", "freier", "freien", "freies", "freiem"];

/// German separable verb prefixes (`GermanTagger.prefixesSeparableVerbs`, LT 6.8).
pub(crate) const DE_SEPARABLE_VERB_PREFIXES: &[&str] = &[
    "gegeneinander",
    "durcheinander",
    "nebeneinander",
    "übereinander",
    "aufeinander",
    "auseinander",
    "beieinander",
    "aneinander",
    "ineinander",
    "zueinander",
    "gegenüber",
    "beisammen",
    "hernieder",
    "rückwärts",
    "wiederauf",
    "wiederein",
    "wiederher",
    "zufrieden",
    "zwangsvor",
    "entgegen",
    "hinunter",
    "abhanden",
    "aufrecht",
    "aufwärts",
    "auswärts",
    "beiseite",
    "danieder",
    "drauflos",
    "einwärts",
    "herunter",
    "hindurch",
    "verrückt",
    "vorwärts",
    "zunichte",
    "zusammen",
    "zwangsum",
    "zwischen",
    "abseits",
    "abwärts",
    "entlang",
    "hinfort",
    "ähnlich",
    "daneben",
    "general",
    "herüber",
    "hierher",
    "hierhin",
    "hinüber",
    "schwarz",
    "trocken",
    "überein",
    "vorlieb",
    "vorüber",
    "wichtig",
    "zurecht",
    "zuwider",
    "hinweg",
    "allein",
    "besser",
    "daheim",
    "doppel",
    "feinst",
    "fertig",
    "herauf",
    "heraus",
    "herbei",
    "hinauf",
    "hinaus",
    "hinein",
    "kaputt",
    "kennen",
    "kürzer",
    "mittag",
    "nieder",
    "runter",
    "sicher",
    "sitzen",
    "voraus",
    "vorbei",
    "vorweg",
    "weiter",
    "wieder",
    "zugute",
    "zurück",
    "zwangs",
    "abend",
    "blank",
    "brust",
    "dahin",
    "davon",
    "drauf",
    "drein",
    "durch",
    "einig",
    "empor",
    "grund",
    "herum",
    "höher",
    "klein",
    "knapp",
    "krank",
    "krumm",
    "kugel",
    "näher",
    "neben",
    "offen",
    "preis",
    "rüber",
    "ruhig",
    "statt",
    "still",
    "übrig",
    "umher",
    "unter",
    "voran",
    "zweck",
    "acht",
    "drei",
    "fehl",
    "feil",
    "fort",
    "frei",
    "groß",
    "hand",
    "hart",
    "heim",
    "hier",
    "hoch",
    "klar",
    "lahm",
    "miss",
    "nach",
    "nahe",
    "quer",
    "rauf",
    "raus",
    "rein",
    "rück",
    "satt",
    "stoß",
    "teil",
    "über",
    "voll",
    "wach",
    "wahr",
    "warm",
    "wert",
    "wohl",
    "auf",
    "aus",
    "bei",
    "ehe",
    "ein",
    "eis",
    "end",
    "her",
    "hin",
    "los",
    "maß",
    "mit",
    "out",
    "ran",
    "rum",
    "tot",
    "vor",
    "weg",
    "weh",
    "ab",
    "an",
    "da",
    "um",
    "zu",
];

/// Split `word` before its lowercase `head_lower` tail in `word`'s own case.
fn split_prefix_and_tail<'w>(word: &'w str, head_lower: &str) -> Option<(&'w str, &'w str)> {
    let head_chars = head_lower.chars().count();
    let at = word.char_indices().rev().nth(head_chars.checked_sub(1)?)?.0;
    let (prefix, tail) = word.split_at(at);
    (!prefix.is_empty() && tail.to_lowercase() == head_lower).then_some((prefix, tail))
}

/// If out-of-lexicon `word` splits into ≥2 known constituents, return the head constituent's analyses
/// filtered and lemmatized as LT's `GermanTagger` does. `None` if it does not split or has no
/// surviving readings.
pub(crate) fn analyze_compound(
    word: &str,
    tagger: &Tagger,
    rules: &Compounding,
    at_first_pos: bool,
) -> Option<Vec<WordData>> {
    let (lower, parts) = find_split(word, tagger, rules)?;
    let &(start, end) = if rules.head_is_last {
        parts.last()?
    } else {
        parts.first()?
    };
    let head = &lower[start..end];
    let starts_upper = word.starts_with(char::is_uppercase);
    let analyses = head_analyses(tagger, head, starts_upper)?;
    let prefix = if rules.head_is_last {
        split_prefix_and_tail(word, head).map(|(p, _)| p)
    } else {
        None
    };
    let first_part = &lower[parts[0].0..parts[0].1];
    let first_with_link = parts.get(1).map_or(first_part, |&(s, _)| &lower[..s]);
    let is_sep_prefix = DE_SEPARABLE_VERB_PREFIXES.contains(&first_part)
        || DE_SEPARABLE_VERB_PREFIXES.contains(&first_with_link);

    let mut out = Vec::with_capacity(analyses.len());
    for wd in analyses {
        if wd.tag.starts_with("VER:IMP") {
            continue;
        }
        let lemma = prefix.map_or_else(
            || word.to_owned(),
            |p| format!("{p}{}", lowercase_first(&wd.lemma)),
        );
        if is_sep_prefix {
            let tag = if (wd.tag.starts_with("VER:1")
                || wd.tag.starts_with("VER:2")
                || wd.tag.starts_with("VER:3"))
                && (at_first_pos || !starts_upper)
                && !wd.tag.ends_with("NEB")
            {
                format!("{}:NEB", wd.tag)
            } else {
                wd.tag
            };
            out.push(WordData { lemma, tag });
        } else if !wd.tag.contains("VER") {
            out.push(WordData { lemma, tag: wd.tag });
        }
    }
    (!out.is_empty()).then_some(out)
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
    let last_constituent = |w: &str, capitalise: bool| {
        if tagger.is_known_exact(w) {
            return w.to_owned();
        }
        match find_split(w, tagger, rules) {
            Some((lower, parts)) => {
                let &(start, end) = parts.last().unwrap_or(&(0, lower.len()));
                let last = &lower[start..end];
                if capitalise || w.starts_with(char::is_uppercase) {
                    capitalize_first(last)
                } else {
                    last.to_owned()
                }
            }
            None => w.to_owned(),
        }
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
        split_prefix_and_tail(word, last)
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

/// The head constituent's analyses, matching `GermanTagger.tag` (lines 5226–5320): capitalized if the
/// whole compound starts uppercase (except `-freie*` adjectives), exact lowercase otherwise, with no
/// cross-case fallback.
fn head_analyses(tagger: &Tagger, part: &str, starts_upper: bool) -> Option<Vec<WordData>> {
    let exact = if starts_upper && !HEAD_LOWER_EXCEPTIONS.iter().any(|e| part.contains(e)) {
        tagger.analyses_exact(&capitalize_first(part))
    } else {
        tagger.analyses_exact(part)
    };
    (!exact.is_empty()).then_some(exact)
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
    // At depth 0 the compound needs ≥2 parts, so the first constituent cannot swallow the whole word
    // (or leave less than `min_part_len` bytes for the tail).
    let mut end = if depth == 0 {
        rlt_core::floor_char_boundary(s, s.len().saturating_sub(rules.min_part_len))
    } else {
        s.len()
    };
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

        // Haustür = Haus + Tür → head Tür (feminine noun); lemma uses prefix + lowercase(head.lemma).
        let h = analyze_compound("Haustür", &tagger, &rules, true).expect("Haustür splits");
        assert_eq!(h[0].tag, "SUB:NOM:SIN:FEM");
        assert_eq!(h[0].lemma, "Haustür");

        // Arbeitszimmer = Arbeit + s + Zimmer → head Zimmer (neuter).
        let z = analyze_compound("Arbeitszimmer", &tagger, &rules, false)
            .expect("Arbeitszimmer splits");
        assert_eq!(z[0].tag, "SUB:NOM:SIN:NEU");
        assert!(is_compound("Arbeitszimmer", &tagger, &rules));
    }

    #[test]
    fn rejects_non_compounds() {
        let tagger = tagger_of(&[("Haus", "Haus", "SUB:NOM:SIN:NEU")]);
        let rules = de_rules();
        assert!(analyze_compound("xyzzyfoo", &tagger, &rules, false).is_none());
        // A single known word is not a compound (needs ≥2 parts).
        assert!(!is_compound("Haus", &tagger, &rules));
    }

    #[test]
    fn splits_even_when_whole_word_is_known_lowercase() {
        let tagger = tagger_of(&[
            ("sonnenbaden", "sonnenbaden", "VER:INF:NON"),
            ("Sonne", "Sonne", "SUB:NOM:SIN:FEM"),
            ("Baden", "Baden", "SUB:NOM:SIN:NEU"),
            ("fassungslos", "fassungslos", "ADJ:PRD:GRU"),
            ("Fassung", "Fassung", "SUB:NOM:SIN:FEM"),
            ("Los", "Los", "SUB:NOM:SIN:NEU"),
        ]);
        let rules = de_rules();
        let sb = analyze_compound("Sonnenbaden", &tagger, &rules, false).expect("splits");
        assert_eq!(sb[0].tag, "SUB:NOM:SIN:NEU");
        assert_eq!(sb[0].lemma, "Sonnenbaden");

        let fl = analyze_compound("Fassungslos", &tagger, &rules, false).expect("splits");
        assert_eq!(fl[0].tag, "SUB:NOM:SIN:NEU");
        assert_eq!(fl[0].lemma, "Fassungslos");
    }

    #[test]
    fn exact_case_head_lookup_and_compound_lemmas() {
        let tagger = tagger_of(&[
            ("Regen", "Regen", "SUB:NOM:SIN:MAS"),
            ("Schirm", "Schirm", "SUB:NOM:SIN:MAS"),
            ("schirm", "schirmen", "VER:IMP:SIN:SFT"),
            ("Bund", "Bund", "SUB:NOM:SIN:MAS"),
            ("Amtes", "Amt", "SUB:GEN:SIN:NEU"),
            ("zwei", "zwei", "ZAL"),
            ("farbige", "farbig", "ADJ:AKK:SIN:FEM:GRU:DEF"),
            ("Wille", "Wille", "SUB:NOM:SIN:MAS"),
            ("borg", "borgen", "VER:IMP:SIN:SFT"),
            ("Alkohol", "Alkohol", "SUB:NOM:SIN:MAS"),
            ("freie", "frei", "ADJ:NOM:PLU:GRU"),
        ]);
        let rules = de_rules();

        // Capitalized Regenschirm only queries Schirm (noun), not lowercase schirm (verb).
        let rs = analyze_compound("Regenschirm", &tagger, &rules, false).expect("splits");
        assert_eq!(rs.len(), 1);
        assert_eq!(rs[0].tag, "SUB:NOM:SIN:MAS");

        // Capitalized Willenborg with only lowercase borg does not fall back to lowercase.
        assert!(analyze_compound("Willenborg", &tagger, &rules, false).is_none());

        // Compound lemma uses prefix + lowercase_first(head.lemma).
        let ba = analyze_compound("Bundesamtes", &tagger, &rules, false).expect("splits");
        assert_eq!(ba[0].lemma, "Bundesamt");
        assert_eq!(ba[0].tag, "SUB:GEN:SIN:NEU");

        let zf = analyze_compound("zweifarbige", &tagger, &rules, false).expect("splits");
        assert_eq!(zf[0].lemma, "zweifarbig");

        // -freie exception keeps lowercase adjective lookup even when compound is capitalized.
        let af = analyze_compound("Alkoholfreie", &tagger, &rules, false).expect("splits");
        assert_eq!(af[0].lemma, "Alkoholfrei");
        assert_eq!(af[0].tag, "ADJ:NOM:PLU:GRU");
    }

    #[test]
    fn compound_verb_filtering_respects_separable_prefixes() {
        let tagger = tagger_of(&[
            ("Zukunft", "Zukunft", "SUB:NOM:SIN:FEM"),
            ("weisende", "weisend", "PA1:NOM:PLU:FEM:GRU:SOL:VER"),
            ("weisende", "weisend", "ADJ:NOM:PLU:FEM"),
            ("vorbei", "vorbei", "ADV:TMP"),
            ("kommt", "kommen", "VER:3:SIN:PRÄ:NON"),
            ("kommt", "kommen", "VER:IMP:PLU:NON"),
        ]);
        let rules = de_rules();

        // Non-separable first part drops all readings containing `VER`.
        let zw = analyze_compound("zukunftsweisende", &tagger, &rules, false).expect("splits");
        assert_eq!(zw.len(), 1);
        assert_eq!(zw[0].tag, "ADJ:NOM:PLU:FEM");
        assert_eq!(zw[0].lemma, "zukunftsweisend");

        // Separable first part drops VER:IMP and appends `:NEB` to lowercase finite verbs.
        let vk = analyze_compound("vorbeikommt", &tagger, &rules, false).expect("splits");
        assert_eq!(vk.len(), 1);
        assert_eq!(vk[0].tag, "VER:3:SIN:PRÄ:NON:NEB");
        assert_eq!(vk[0].lemma, "vorbeikommen");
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
            ("Aufgabe", "Aufgabe", "SUB:NOM:SIN:FEM"),
            ("auf", "auf", "APPR"),
            ("Gabe", "Gabe", "SUB:NOM:SIN:FEM"),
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
        // Leading-dash exact-known nouns (`-Aufgabe`) stay whole rather than splitting into parts.
        assert_eq!(
            hyphenated("-Aufgabe", &tagger),
            Some(vec![pair("SUB:NOM:SIN:FEM", "-Aufgabe")])
        );
        // A last part read first as a verb is not used; nothing else is known.
        assert_eq!(hyphenated("Hin-laufen", &tagger), None);
        // Not dash-linked, ending in a dash, or starting with a digit: not this path.
        assert_eq!(hyphenated("Zertifikat", &tagger), None);
        assert_eq!(hyphenated("SSL-", &tagger), None);
        assert_eq!(hyphenated("3-Zertifikat", &tagger), None);
    }
}
