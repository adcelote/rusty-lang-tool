//! LanguageTool's rule for compounds written as separate words (`DE_COMPOUNDS`, `EN_COMPOUNDS`,
//! `ES_COMPOUNDS`).
//!
//! Ported from LT v6.8: `AbstractCompoundRule.match` and its helpers
//! (`languagetool-core/src/main/java/org/languagetool/rules/AbstractCompoundRule.java:107-289`),
//! `CompoundRuleData.loadCompoundFile` (`.../rules/CompoundRuleData.java:79-126`), immunization by
//! the rule's anti-patterns (`Rule.getSentenceWithImmunization`, `Rule.java:210-224`), and
//! `StringTools.toId` (`.../tools/StringTools.java:713-728`). The language's settings and
//! anti-patterns come from its `GermanCompoundRule` / `CompoundRule` class, by way of the caller.
//!
//! Tokens immunized by the language's disambiguation rules (`action="immunize"`) are passed over
//! like the ones its anti-patterns immunize.

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use rlt_ir::{Construct, TokenPat};

use super::{Elem, MatchScratch, compile_elements, match_elements, sentence_ranges};
use crate::string_tools::is_all_uppercase;
use crate::{Diagnostic, Lexicon, Source, Span, Suggestion, Token};

/// `AbstractCompoundRule.MAX_TERMS`: the most words a compound has.
const MAX_TERMS: usize = 5;

/// One token of an anti-pattern: case-insensitive regexes over its text and over its tags, each
/// matched whole, and how many tokens may come between it and the next.
#[derive(Debug, Clone)]
pub struct AntiToken {
    /// A regex the token's text must match, if any.
    pub text: Option<String>,
    /// A regex one of the token's tags must match, if any.
    pub postag: Option<String>,
    /// Up to this many tokens may come before the next token of the anti-pattern.
    pub skip: i32,
}

/// What a language's compound rule is made from.
pub struct CompoundRuleSpec {
    /// The rule id.
    pub id: String,
    /// The language code, for `StringTools.toId`.
    pub lang: String,
    /// The message for a hyphenated suggestion.
    pub with_hyphen: String,
    /// The message for a joined suggestion.
    pub without_hyphen: String,
    /// The message when both, or neither, are suggested.
    pub with_or_without_hyphen: String,
    /// Each compound reports its own id, `<id>_<COMPOUND>`.
    pub sub_rule_specific_ids: bool,
    /// The anti-patterns whose matches are immunized.
    pub anti_patterns: Vec<Vec<AntiToken>>,
    /// The priority of a reported id (`Language.getRulePriority`).
    pub priority: Arc<dyn Fn(&str) -> i32 + Send + Sync>,
}

/// The compound lists, as `CompoundRuleData` keeps them.
#[derive(Debug, Default)]
struct CompoundData {
    incorrect: HashSet<String>,
    joined: HashSet<String>,
    dash: HashSet<String>,
    joined_lower: HashSet<String>,
    has_digit_patterns: bool,
}

impl CompoundData {
    /// `loadCompoundFile` over the joined lists; an error where LT throws.
    fn parse(text: &str) -> Result<Self, String> {
        let mut data = Self::default();
        for line in text.lines() {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let line = line.split_once('#').map_or(line, |(l, _)| l).trim();
            // The set holds the incorrect spellings, without hyphens.
            let exp = line.replace('-', " ");
            // `validateLine` (lines 115-126).
            let parts = java_split_space(&exp).len();
            if parts == 1 {
                return Err(format!("not a compound: {line}"));
            }
            if parts > MAX_TERMS {
                return Err(format!("too many compound parts: {line}"));
            }
            if data.incorrect.contains(&exp.to_lowercase()) {
                return Err(format!("duplicated word: {line}"));
            }
            let mut chars = exp.chars();
            let marker = chars.next_back();
            let stripped = chars.as_str().to_owned();
            let entry = match marker {
                Some('+') => {
                    data.joined.insert(stripped.clone());
                    stripped
                }
                Some('*') => {
                    data.dash.insert(stripped.clone());
                    stripped
                }
                Some('?') => {
                    data.joined.insert(stripped.clone());
                    data.joined_lower.insert(stripped.clone());
                    stripped
                }
                Some('$') => {
                    data.joined.insert(stripped.clone());
                    data.dash.insert(stripped.clone());
                    data.joined_lower.insert(stripped.clone());
                    stripped
                }
                _ => {
                    data.joined.insert(exp.clone());
                    data.dash.insert(exp.clone());
                    exp
                }
            };
            data.has_digit_patterns |= entry.contains(r"\d");
            data.incorrect.insert(entry);
        }
        Ok(data)
    }
}

/// A language's compound rule, ready to run.
pub struct CompoundRule {
    spec: CompoundRuleSpec,
    data: CompoundData,
    anti_patterns: Vec<Vec<Elem>>,
}

impl std::fmt::Debug for CompoundRule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompoundRule")
            .field("id", &self.spec.id)
            .field("compounds", &self.data.incorrect.len())
            .finish_non_exhaustive()
    }
}

/// A token of the sentence as the rule sees it: LT's `AnalyzedTokenReadings` without whitespace,
/// or one of the empty tokens appended after the sentence.
#[derive(Clone, Copy)]
struct Seen<'a> {
    text: &'a str,
    start: usize,
    end: usize,
    whitespace_before: bool,
    sentence_start: bool,
}

impl CompoundRule {
    /// The rule over the compound lists `lists` (the language's files, joined).
    ///
    /// # Errors
    /// A list line LT rejects, or an anti-pattern that does not compile.
    pub fn new(spec: CompoundRuleSpec, lists: &str) -> Result<Self, String> {
        let data = CompoundData::parse(lists)?;
        let anti_patterns = crate::regex_cache::scoped(|| {
            spec.anti_patterns
                .iter()
                .map(|ap| {
                    let constructs: Vec<Construct> = ap
                        .iter()
                        .map(|t| {
                            Construct::Token(TokenPat {
                                text: t.text.clone(),
                                regexp: t.text.is_some(),
                                postag: t.postag.clone(),
                                postag_regexp: t.postag.is_some(),
                                skip: (t.skip != 0).then_some(t.skip),
                                ..TokenPat::default()
                            })
                        })
                        .collect();
                    compile_elements(&constructs)
                        .ok_or_else(|| format!("anti-pattern does not compile: {ap:?}"))
                })
                .collect::<Result<Vec<_>, _>>()
        })?;
        Ok(Self {
            spec,
            data,
            anti_patterns,
        })
    }

    /// The rule's matches in `text`; a sentence is the tokens from one empty start token to the
    /// next, as the matcher splits them.
    pub(crate) fn diagnostics(
        &self,
        text: &str,
        tokens: &[Token],
        lexicon: Option<&Arc<dyn Lexicon>>,
    ) -> Vec<Diagnostic> {
        let mut out = Vec::new();
        for sentence in sentence_ranges(tokens) {
            self.sentence_diagnostics(text, &tokens[sentence], lexicon, &mut out);
        }
        out
    }

    /// Tokens of `sentence` that a match of an anti-pattern covers (LT immunizes every token from
    /// the first matched to the last).
    fn immunized(&self, sentence: &[Token]) -> Vec<bool> {
        let mut immune = vec![false; sentence.len()];
        let mut scratch = MatchScratch::default();
        for ap in &self.anti_patterns {
            for from in 0..sentence.len() {
                scratch.reset(ap.len());
                if let Some(stop) = match_elements(ap, sentence, from, &mut scratch, None)
                    && stop > from
                {
                    immune[from..stop].fill(true);
                }
            }
        }
        immune
    }

    /// `AbstractCompoundRule.match` (lines 107-205) over one sentence.
    fn sentence_diagnostics(
        &self,
        text: &str,
        sentence: &[Token],
        lexicon: Option<&Arc<dyn Lexicon>>,
        out: &mut Vec<Diagnostic>,
    ) {
        let Some(first) = sentence.first() else {
            return;
        };
        let immune = self.immunized(sentence);
        let seen: Vec<Seen<'_>> = sentence
            .iter()
            .enumerate()
            .map(|(i, t)| Seen {
                text: &t.text,
                start: t.span.start,
                end: t.span.end,
                whitespace_before: i > 0 && t.span.start > sentence[i - 1].span.end,
                sentence_start: i == 0 && t.text.is_empty() && t.span.start == t.span.end,
            })
            .collect();
        let mut queue: VecDeque<Seen<'_>> = VecDeque::with_capacity(MAX_TERMS);
        let mut prev_start: Option<usize> = None;
        for i in 0..seen.len() + MAX_TERMS {
            // Lines 120-124: empty tokens after the sentence, so that matches at its end are found.
            let token = seen.get(i).copied().unwrap_or_else(|| {
                let at = queue.front().map_or(first.span.start, |t| t.start);
                Seen {
                    text: "",
                    start: at,
                    end: at,
                    whitespace_before: false,
                    sentence_start: false,
                }
            });
            if i == 0 {
                push_bounded(&mut queue, token);
                continue;
            }
            // Line 127: tokens a disambiguation rule or one of the rule's anti-patterns immunized.
            if immune.get(i).copied().unwrap_or(false)
                || sentence.get(i).is_some_and(|t| t.immunized)
            {
                continue;
            }
            if let Some(d) = self.check_queue(text, &queue, lexicon) {
                // Lines 185-190: one match per start position.
                if prev_start != Some(d.span.start) {
                    prev_start = Some(d.span.start);
                    out.push(d);
                }
            }
            push_bounded(&mut queue, token);
        }
    }

    /// The loop over the strings the queue spells (lines 138-197): the longest that is a listed
    /// compound decides.
    fn check_queue(
        &self,
        text: &str,
        queue: &VecDeque<Seen<'_>>,
        lexicon: Option<&Arc<dyn Lexicon>>,
    ) -> Option<Diagnostic> {
        let head = queue.front()?;
        let candidates = strings_to_check(queue);
        for (check, orig, last) in candidates.iter().rev() {
            let contains_digits = self.data.has_digit_patterns
                && java_split_space(check).iter().any(|p| is_numeric(p));
            let digits_pattern = contains_digits.then(|| ascii_digits_to_pattern(check));
            let digits_listed = digits_pattern
                .as_ref()
                .is_some_and(|p| self.data.incorrect.contains(p));
            if !self.data.incorrect.contains(check) && !digits_listed {
                continue;
            }
            let dash = self.data.dash.contains(check);
            if dash && !orig.contains(' ') {
                // Already joined.
                return None;
            }
            let mut replacement = Vec::new();
            let mut msg = None;
            if dash || digits_listed {
                replacement.push(orig.replace(' ', "-"));
                msg = Some(&self.spec.with_hyphen);
            }
            if is_not_all_uppercase(orig) && self.data.joined.contains(check) {
                let lower = self.data.joined_lower.iter().any(|s| check.contains(s));
                replacement.push(merge_compound(orig, lower));
                msg = Some(&self.spec.without_hyphen);
            }
            let parts = java_split_space(check);
            if parts.first().is_some_and(|p| p.encode_utf16().count() == 1) {
                replacement.clear();
                replacement.push(orig.replace(' ', "-"));
                msg = Some(&self.spec.with_hyphen);
            } else if replacement.is_empty() || replacement.len() == 2 {
                msg = Some(&self.spec.with_or_without_hyphen);
            }
            let original = text.get(head.start..last.end).unwrap_or_default();
            let replacement = filter_replacements(replacement, original, lexicon, &self.spec.lang);
            if replacement.is_empty() {
                return None;
            }
            let id = if self.spec.sub_rule_specific_ids {
                to_id(&format!("{}_{check}", self.spec.id), &self.spec.lang)
            } else {
                self.spec.id.clone()
            };
            return Some(Diagnostic {
                span: Span {
                    start: head.start,
                    end: last.end,
                },
                priority: (self.spec.priority)(&id),
                details: None,
                code: id,
                message: msg.cloned().unwrap_or_default(),
                suggestions: replacement
                    .into_iter()
                    .map(|replacement| Suggestion { replacement })
                    .collect(),
                source: Source::Grammar,
            });
        }
        None
    }
}

/// `addToQueue` (lines 279-284): the queue keeps the last [`MAX_TERMS`] tokens.
fn push_bounded<'a>(queue: &mut VecDeque<Seen<'a>>, t: Seen<'a>) {
    if queue.len() == MAX_TERMS {
        queue.pop_front();
    }
    queue.push_back(t);
}

/// `getStringToTokenMap` (lines 218-244): for each token of the queue from the second (or the first,
/// when it is not the sentence start), the normalized string from the queue's head to it, the
/// string as written, and the first token that spells it.
fn strings_to_check<'a>(queue: &VecDeque<Seen<'a>>) -> Vec<(String, String, Seen<'a>)> {
    let mut out: Vec<(String, String, Seen<'a>)> = Vec::new();
    let mut sb = String::new();
    let first_is_start = queue.front().is_some_and(|t| t.sentence_start);
    for (j, t) in queue.iter().enumerate() {
        if t.whitespace_before {
            sb.push(' ');
        }
        sb.push_str(t.text);
        if j >= 1 || !first_is_start {
            let mut check = normalize(&sb);
            // `sentenceStartsWithUpperCase` is true for both ported rules.
            if first_is_start {
                check = uncapitalize(&check);
            }
            let last = out
                .iter()
                .find(|(c, _, _)| *c == check)
                .map_or(*t, |(_, _, l)| *l);
            out.push((check, sb.trim().to_owned(), last));
        }
    }
    out
}

/// `normalize` (lines 246-252).
fn normalize(s: &str) -> String {
    let s = s.trim().replace(" - ", " ").replace('-', " ");
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// `isNotAllUppercase` (lines 254-264).
fn is_not_all_uppercase(s: &str) -> bool {
    java_split_space(s)
        .iter()
        .all(|p| *p == "-" || !is_all_uppercase(p))
}

/// `mergeCompound` (lines 266-277).
fn merge_compound(s: &str, uncapitalize_mid_words: bool) -> String {
    let joined = s.replace('-', " ");
    java_split_space(&joined)
        .iter()
        .enumerate()
        .map(|(k, p)| {
            if k > 0 && uncapitalize_mid_words {
                uncapitalize(p)
            } else {
                (*p).to_owned()
            }
        })
        .collect()
}

/// `filterReplacements` (lines 207-216): runs of dashes become one; a replacement is kept if it
/// changes the text and the rule's `isMisspelled` accepts it. LT's Spanish `CompoundRule`
/// overrides `isMisspelled` to ask `!SpanishTagger.tag(word).isTagged()` instead of the speller;
/// the default asks `Lexicon::is_misspelled` (accepting all when no spelling data is loaded).
fn filter_replacements(
    replacements: Vec<String>,
    original: &str,
    lexicon: Option<&Arc<dyn Lexicon>>,
    lang: &str,
) -> Vec<String> {
    replacements
        .into_iter()
        .map(|r| collapse_dashes(&r))
        .filter(|r| r != original)
        .filter(|r| {
            if lang == "es" {
                !lexicon.is_some_and(|l| l.word_tags(r).is_empty())
            } else {
                !lexicon.and_then(|l| l.is_misspelled(r)).unwrap_or(false)
            }
        })
        .collect()
}

/// `DASHES.matcher(s).replaceAll("-")`: `--+` becomes `-`.
fn collapse_dashes(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if c != '-' || !out.ends_with('-') {
            out.push(c);
        }
    }
    out
}

/// `DIGIT.matcher(s).replaceAll("\\\\d+")`: each run of ASCII digits (Java's `\d`) becomes `\d+`.
fn ascii_digits_to_pattern(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if c.is_ascii_digit() {
            if !out.ends_with(r"\d+") {
                out.push_str(r"\d+");
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// `StringUtils.isNumeric`: non-empty, and every character a Unicode decimal digit.
fn is_numeric(s: &str) -> bool {
    use unicode_properties::{GeneralCategory, UnicodeGeneralCategory};
    !s.is_empty()
        && s.chars()
            .all(|c| c.general_category() == GeneralCategory::DecimalNumber)
}

/// `StringUtils.uncapitalize`: the first character lower-cased (one character for one, as Java's
/// `Character.toLowerCase`).
fn uncapitalize(s: &str) -> String {
    let mut chars = s.chars();
    let Some(c) = chars.next() else {
        return String::new();
    };
    let mut lower = c.to_lowercase();
    let c = match (lower.next(), lower.next()) {
        (Some(l), None) => l,
        _ => c,
    };
    std::iter::once(c).chain(chars).collect()
}

/// Java's `s.split(" ")`: trailing empty strings are removed.
fn java_split_space(s: &str) -> Vec<&str> {
    let mut parts: Vec<&str> = s.split(' ').collect();
    while parts.last().is_some_and(|p| p.is_empty()) {
        parts.pop();
    }
    parts
}

/// `StringTools.toId` (`StringTools.java:713-728`): upper case, spaces to `_`, `'` to `_Q_`, German
/// umlauts spelled out, and every other character outside `A-Z`, `À-Ö`, `Ø-Þ` to `_`.
fn to_id(input: &str, lang: &str) -> String {
    let mut id = input
        .to_uppercase()
        .trim()
        .replace(' ', "_")
        .replace('\'', "_Q_");
    if lang == "de" {
        id = id.replace('Ä', "AE").replace('Ü', "UE").replace('Ö', "OE");
    }
    id.chars()
        .map(|c| {
            if c.is_ascii_uppercase()
                || ('\u{C0}'..='\u{D6}').contains(&c)
                || ('\u{D8}'..='\u{DE}').contains(&c)
            {
                c
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens(text: &str) -> Vec<Token> {
        let mut out = vec![Token {
            text: String::new(),
            span: Span { start: 0, end: 0 },
            tags: vec!["SENT_START".to_owned()],
            ..Token::default()
        }];
        let mut at = 0;
        for w in text.split(' ') {
            let start = text[at..].find(w).unwrap() + at;
            at = start + w.len();
            out.push(Token {
                text: w.to_owned(),
                span: Span { start, end: at },
                tags: Vec::new(),
                ..Token::default()
            });
        }
        out
    }

    fn rule(lists: &str, sub_ids: bool, anti: Vec<Vec<AntiToken>>) -> CompoundRule {
        CompoundRule::new(
            CompoundRuleSpec {
                id: if sub_ids {
                    "EN_COMPOUNDS"
                } else {
                    "DE_COMPOUNDS"
                }
                .to_owned(),
                lang: if sub_ids { "en" } else { "de" }.to_owned(),
                with_hyphen: "hyphen".to_owned(),
                without_hyphen: "joined".to_owned(),
                with_or_without_hyphen: "either".to_owned(),
                sub_rule_specific_ids: sub_ids,
                anti_patterns: anti,
                priority: Arc::new(|id| i32::from(id == "DE_COMPOUNDS") * 10),
            },
            lists,
        )
        .unwrap()
    }

    fn found(r: &CompoundRule, text: &str) -> Vec<(String, String, Vec<String>)> {
        r.diagnostics(text, &tokens(text), None)
            .into_iter()
            .map(|d| {
                (
                    d.code,
                    text[d.span.start..d.span.end].to_owned(),
                    d.suggestions.into_iter().map(|s| s.replacement).collect(),
                )
            })
            .collect()
    }

    #[test]
    fn list_markers_choose_the_suggestions() {
        // CompoundRuleData.java:91-110: `*` hyphen only, `+` joined only, none both.
        let r = rule(
            "UNESCO-Weltkulturerbe*\nSpam-Mail+\nHNO-Arzt\n",
            false,
            vec![],
        );
        assert_eq!(
            found(&r, "zum ersten UNESCO Weltkulturerbe ernannt"),
            [(
                "DE_COMPOUNDS".to_owned(),
                "UNESCO Weltkulturerbe".to_owned(),
                vec!["UNESCO-Weltkulturerbe".to_owned()]
            )]
        );
        assert_eq!(
            found(&r, "von den Spam Mails nicht"),
            Vec::<(String, String, Vec<String>)>::new(),
            "Spam Mails is not Spam Mail"
        );
        assert_eq!(
            found(&r, "viele Spam Mail heute")[0].2,
            ["SpamMail".to_owned()]
        );
        assert_eq!(
            found(&r, "zum HNO Arzt gehen")[0].2,
            ["HNO-Arzt".to_owned()],
            "an all upper-case part is not joined"
        );
        // Already hyphenated: nothing to say (line 158).
        assert_eq!(found(&r, "zum HNO-Arzt gehen").len(), 0);
    }

    #[test]
    fn the_first_word_of_a_sentence_is_lower_cased_for_the_lookup() {
        let r = rule("part-time\n", true, vec![]);
        let hits = found(&r, "Part time work");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, "EN_COMPOUNDS_PART_TIME");
        assert_eq!(hits[0].2, ["Part-time".to_owned(), "Parttime".to_owned()]);
    }

    #[test]
    fn digits_match_digit_patterns() {
        let r = rule(r"Kapitel-\d+*", false, vec![]);
        assert_eq!(
            found(&r, "siehe Kapitel 12 oben")[0].2,
            ["Kapitel-12".to_owned()]
        );
    }

    #[test]
    fn immunized_tokens_end_no_compound() {
        let anti = vec![vec![
            AntiToken {
                text: Some("an|um".to_owned()),
                postag: None,
                skip: 0,
            },
            AntiToken {
                text: Some("die".to_owned()),
                postag: None,
                skip: 0,
            },
            AntiToken {
                text: Some(r"\d+".to_owned()),
                postag: None,
                skip: 0,
            },
        ]];
        let r = rule("900-Meter\n", false, anti);
        assert_eq!(found(&r, "an die 900 Meter Kabel").len(), 0);
        assert_eq!(found(&r, "mit 900 Meter Kabel").len(), 1);
    }

    #[test]
    fn list_errors_are_lt_s() {
        assert!(CompoundData::parse("Haus\n").is_err());
        assert!(CompoundData::parse("a-b-c-d-e-f\n").is_err());
        assert!(CompoundData::parse("haus-tür\nHaus-Tür\n").is_err());
        assert!(CompoundData::parse("# comment\nHaus-Tür # trailing\n").is_ok());
    }

    #[test]
    fn ids_are_lt_s() {
        assert_eq!(
            to_id("EN_COMPOUNDS_part-time's", "en"),
            "EN_COMPOUNDS_PART_TIME_Q_S"
        );
        assert_eq!(to_id("X_Ärger", "de"), "X_AERGER");
        assert_eq!(sentence_ranges(&tokens("a b")).len(), 1);
    }

    struct EsTagLexicon;

    impl Lexicon for EsTagLexicon {
        fn word_tags(&self, word: &str) -> Vec<String> {
            match word {
                "Guinea-Conakri" | "sudoeste" => vec!["NC00000".to_owned()],
                _ => Vec::new(),
            }
        }
        fn is_known(&self, word: &str) -> bool {
            !self.word_tags(word).is_empty()
        }
        fn is_known_phrase(&self, _phrase: &str) -> bool {
            false
        }
        fn readings(&self, _word: &str) -> Vec<(String, String)> {
            Vec::new()
        }
        fn spell_alphabet(&self) -> &'static str {
            "abcdefghijklmnopqrstuvwxyzáéíóúüñ"
        }
        fn similar_words(&self, _word: &str) -> Option<Vec<String>> {
            None
        }
        fn is_misspelled(&self, _word: &str) -> Option<bool> {
            // Even when speller is silent/permissive, ES_COMPOUNDS must require `word_tags`.
            Some(false)
        }
    }

    #[test]
    fn es_compounds_uses_tagger_tags_not_speller() {
        let r = CompoundRule::new(
            CompoundRuleSpec {
                id: "ES_COMPOUNDS".to_owned(),
                lang: "es".to_owned(),
                with_hyphen: "hyphen".to_owned(),
                without_hyphen: "joined".to_owned(),
                with_or_without_hyphen: "either".to_owned(),
                sub_rule_specific_ids: true,
                anti_patterns: Vec::new(),
                priority: Arc::new(|_| 50),
            },
            "Guinea-Conakri*\nsud-oeste\nsur-oeste\n",
        )
        .unwrap();
        let lex: Arc<dyn Lexicon> = Arc::new(EsTagLexicon);
        let run = |text: &str| {
            r.diagnostics(text, &tokens(text), Some(&lex))
                .into_iter()
                .map(|d| {
                    (
                        d.code,
                        d.suggestions
                            .into_iter()
                            .map(|s| s.replacement)
                            .collect::<Vec<_>>(),
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(
            run("En Guinea Conakri hoy"),
            vec![(
                "ES_COMPOUNDS_GUINEA_CONAKRI".to_owned(),
                vec!["Guinea-Conakri".to_owned()]
            )]
        );
        // `sud-oeste` is untagged, so only `sudoeste` passes `SpanishTagger.tag().isTagged()`.
        assert_eq!(
            run("hacia el sud oeste"),
            vec![(
                "ES_COMPOUNDS_SUD_OESTE".to_owned(),
                vec!["sudoeste".to_owned()]
            )]
        );
        // Neither `sur-oeste` nor `suroeste` is tagged in `EsTagLexicon`.
        assert_eq!(
            run("hacia el sur oeste"),
            Vec::<(String, Vec<String>)>::new()
        );
    }
}
