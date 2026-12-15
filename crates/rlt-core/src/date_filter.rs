//! LanguageTool's rule filters: the German, English, and Spanish date filters (`FutureDateFilter`,
//! `DateCheckFilter`, `NewYearDateFilter`), the English suggestion/compound filters, and the
//! post-render filters in [`crate::rule_filters`].
//!
//! A rule's `<filter class="…" args="…"/>` runs after its pattern matched and may reject the match
//! or rewrite it (either before template rendering in [`PreFilter`] or after rendering in
//! [`PostFilter`]). The date filters are ported from LT v6.8
//! (`languagetool-core/.../rules/AbstractFutureDateFilter.java`, `AbstractNewYearDateFilter.java`,
//! `AbstractDateCheckWithSuggestionsFilter.java`, and
//! `languagetool-language-modules/{de,en,es}/.../rules/{de,en,es}/{FutureDateFilter,NewYearDateFilter,DateCheckFilter,DateFilterHelper}.java`).
//!
//! The date they compare with comes from a [`Clock`](crate::Clock); see [`crate::clock`]. LT's
//! test-only shortcut (`TestHackHelper.isJUnitTest`, a fixed 2014 date) is not reproduced.

use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};

use crate::clock::{Date, Weekday};
use std::sync::Arc;

use crate::find_suggestions::{FindSuggestionsArgs, Found};
use crate::insert_comma::InsertComma;
use crate::rule_filters::{PostFilter, PostFilterCtx, PostVerdict};
use crate::spelling_filters::{self, SuppressMisspelled};
use crate::{Lexicon, Span, Token};

/// The pre-render filter classes this matcher implements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    FutureDate,
    DateCheck,
    NewYear,
    OrdinalSuffix,
    Adverb,
    UnderlineSpaces,
    FindSuggestions,
    InsertComma,
    MultitokenSpeller,
    RemoveUnknownCompounds,
    PotentialCompound,
    SuppressMisspelled,
}

/// The language a date filter reads its month and weekday names in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lang {
    De,
    En,
    Es,
}

/// A rule's filter: either a pre-render filter or a post-render/lexicon filter.
#[derive(Debug, Clone)]
pub(crate) struct CompiledFilter(FilterInner);

#[derive(Debug, Clone)]
enum FilterInner {
    Pre(PreFilter),
    Post(PostFilter),
}

/// Pre-render filter state: its class, language, `args`, and optional compiled arguments.
#[derive(Debug, Clone)]
struct PreFilter {
    kind: Kind,
    lang: Lang,
    /// `key:value` pairs in order; a value `\N` refers to the Nth pattern element.
    args: Vec<(String, String)>,
    /// `FindSuggestionsFilter`'s arguments, compiled.
    find_suggestions: Option<FindSuggestionsArgs>,
}

/// What a filter decided about a match.
#[derive(Debug)]
pub(crate) enum Verdict {
    /// The match is dropped.
    Reject,
    /// The match stands; each `(placeholder, value)` is replaced in its message and suggestions.
    Keep(Vec<(&'static str, String)>),
    /// The match stands; its suggestions or span are edited afterwards.
    Rewrite(Rewrite),
    /// The match is replaced by this one.
    Replace(Replacement),
}

/// An edit a filter makes to a match that stands, once its suggestions are rendered.
#[derive(Debug)]
pub(crate) enum Rewrite {
    /// The first suggestion, as the ordinal number of its digits, is the only one.
    OrdinalSuffix,
    /// This is the only suggestion.
    Suggestion(String),
    /// The span grows by the whitespace character before and/or after it.
    UnderlineSpaces { before: bool, after: bool },
    /// The speller's suggestions fill the rule's (see [`crate::find_suggestions::finish`]).
    FindSuggestions(Found),
    /// The rendered suggestions are rewritten by where a comma belongs (see
    /// [`crate::insert_comma`]).
    InsertComma(InsertComma),
    /// These are the suggestions, in place of the rule's.
    Suggestions(Vec<String>),
    /// The rendered suggestions the spelling rule rejects are dropped (see
    /// [`crate::spelling_filters::SuppressMisspelled`]).
    SuppressMisspelled(SuppressMisspelled),
}

/// A match a filter built in place of the original.
#[derive(Debug)]
pub(crate) struct Replacement {
    /// The text range of the new match.
    pub(crate) span: Span,
    /// The new message; `None` keeps the rule's rendered message.
    pub(crate) message: Option<String>,
    /// `(placeholder, value)` replaced in the message.
    pub(crate) subst: Vec<(&'static str, String)>,
    /// The suggestions, which replace the rule's own.
    pub(crate) suggestions: Vec<String>,
}

/// The matched tokens a filter reads (LT's `patternTokens` and `tokenPositions`).
pub(crate) struct Matched<'a> {
    pub(crate) tokens: &'a [Token],
    /// The index of the last token each pattern element matched, running over the elements before
    /// it (an element that matched nothing repeats the one before, none yet is `None`), so
    /// `lasts[n - 1]` is what LT's `getSkipCorrectedReference(tokenPositions, n)` reads.
    pub(crate) lasts: Vec<Option<usize>>,
    pub(crate) today: Option<Date>,
    /// Word lookups outside the sentence, if the matcher has them.
    pub(crate) lexicon: Option<&'a Arc<dyn Lexicon>>,
    /// The match's tokens, `tokens[range]` (LT's `patternTokens`).
    pub(crate) range: std::ops::Range<usize>,
    /// The match's first marker token (the match's first token if it has no marker).
    pub(crate) marker_start: usize,
    /// The text the match underlines (LT `RuleMatch.getOriginalErrorStr`).
    pub(crate) underlined: &'a str,
}

impl Matched<'_> {
    /// Whether `tokens[i]` is a sentence's zero-width start token.
    fn is_sentence_start(&self, i: usize) -> bool {
        self.tokens
            .get(i)
            .is_some_and(|t| t.text.is_empty() && t.span.start == t.span.end)
    }

    /// The token the pattern element `n` (1-based) matched last.
    fn element(&self, n: usize) -> Option<&Token> {
        self.tokens.get(self.element_index(i64::try_from(n).ok()?)?)
    }

    /// The index of that token, for `n >= 1`; `None` for LT's "no such argument" (a negative one).
    fn element_index(&self, n: i64) -> Option<usize> {
        self.lasts
            .get(usize::try_from(n).ok()?.checked_sub(1)?)
            .copied()
            .flatten()
    }
}

impl CompiledFilter {
    /// Whether `class` requires a [`Synthesizer`](crate::Synthesizer) to compile.
    pub(crate) fn requires_synthesizer(class: &str) -> bool {
        PostFilter::requires_synthesizer(class)
    }

    /// The filter for a rule's `class` and `args`, or `None` if this matcher does not implement it.
    pub(crate) fn compile(class: &str, args: &str, synthesis: bool) -> Option<Self> {
        let parsed = args
            .split_whitespace()
            .map(|a| a.split_once(':').map(|(k, v)| (k.to_owned(), v.to_owned())))
            .collect::<Option<Vec<_>>>()?;
        let pre = match class {
            "org.languagetool.rules.de.FutureDateFilter" => Some((Kind::FutureDate, Lang::De)),
            "org.languagetool.rules.de.DateCheckFilter" => Some((Kind::DateCheck, Lang::De)),
            "org.languagetool.rules.de.NewYearDateFilter" => Some((Kind::NewYear, Lang::De)),
            "org.languagetool.rules.en.FutureDateFilter" => Some((Kind::FutureDate, Lang::En)),
            "org.languagetool.rules.en.DateCheckFilter" => Some((Kind::DateCheck, Lang::En)),
            "org.languagetool.rules.en.NewYearDateFilter" => Some((Kind::NewYear, Lang::En)),
            "org.languagetool.rules.es.DateCheckFilter" => Some((Kind::DateCheck, Lang::Es)),
            "org.languagetool.rules.es.NewYearDateFilter" => Some((Kind::NewYear, Lang::Es)),
            "org.languagetool.rules.en.OrdinalSuffixFilter" => {
                Some((Kind::OrdinalSuffix, Lang::En))
            }
            "org.languagetool.rules.en.AdverbFilter" => Some((Kind::Adverb, Lang::En)),
            "org.languagetool.rules.UnderlineSpacesFilter" => {
                Some((Kind::UnderlineSpaces, Lang::En))
            }
            "org.languagetool.rules.en.FindSuggestionsFilter" => {
                Some((Kind::FindSuggestions, Lang::En))
            }
            "org.languagetool.rules.de.InsertCommaFilter" => Some((Kind::InsertComma, Lang::De)),
            // Shared by en and de; no date tables are read, so the language does not matter.
            "org.languagetool.rules.spelling.multitoken.MultitokenSpellerFilter" => {
                Some((Kind::MultitokenSpeller, Lang::En))
            }
            "org.languagetool.rules.de.RemoveUnknownCompoundsFilter" => {
                Some((Kind::RemoveUnknownCompounds, Lang::De))
            }
            "org.languagetool.rules.de.PotentialCompoundFilter" => {
                Some((Kind::PotentialCompound, Lang::De))
            }
            "org.languagetool.rules.en.EnglishSuppressMisspelledSuggestionsFilter" => {
                Some((Kind::SuppressMisspelled, Lang::En))
            }
            _ => None,
        };
        if let Some((kind, lang)) = pre {
            let find_suggestions = match kind {
                Kind::FindSuggestions => Some(FindSuggestionsArgs::compile(&parsed)?),
                _ => None,
            };
            // `suppressMatch` is required (`getRequired`, line 47); `SuppressPostag` (line 48)
            // needs a tagger over the suggestions and is not ported, so a rule that sets it is
            // skipped.
            if kind == Kind::SuppressMisspelled
                && (!parsed.iter().any(|(k, _)| k == "suppressMatch")
                    || parsed.iter().any(|(k, _)| k == "SuppressPostag"))
            {
                return None;
            }
            return Some(Self(FilterInner::Pre(PreFilter {
                kind,
                lang,
                args: parsed,
                find_suggestions,
            })));
        }
        Some(Self(FilterInner::Post(PostFilter::compile(
            class, &parsed, synthesis,
        )?)))
    }

    /// Whether the filter builds the suggestions itself, so that a rule without any can run.
    pub(crate) fn supplies_suggestions(&self) -> bool {
        match &self.0 {
            FilterInner::Pre(pre) => pre.supplies_suggestions(),
            FilterInner::Post(post) => post.supplies_suggestions(),
        }
    }

    /// Run the pre-render filter on a match; post-render filters are deferred until after template rendering.
    pub(crate) fn evaluate(&self, m: &Matched<'_>) -> Verdict {
        match &self.0 {
            FilterInner::Pre(pre) => pre.evaluate(m),
            FilterInner::Post(_) => Verdict::Keep(Vec::new()),
        }
    }

    /// Whether this filter runs in the post-render phase rather than pre-render.
    pub(crate) fn is_post_render(&self) -> bool {
        matches!(self.0, FilterInner::Post(_))
    }

    /// Evaluate the post-render stage of this filter, if it is a post-render filter.
    pub(crate) fn evaluate_post(&self, ctx: PostFilterCtx<'_>) -> Option<PostVerdict> {
        match &self.0 {
            FilterInner::Post(post) => Some(post.evaluate(ctx)),
            FilterInner::Pre(_) => None,
        }
    }
}

impl PreFilter {
    fn supplies_suggestions(&self) -> bool {
        matches!(
            self.kind,
            Kind::DateCheck
                | Kind::Adverb
                | Kind::FindSuggestions
                | Kind::MultitokenSpeller
                | Kind::PotentialCompound
        )
    }

    fn evaluate(&self, m: &Matched<'_>) -> Verdict {
        let result = match self.kind {
            Kind::FutureDate => self.future_date(m),
            Kind::NewYear => self.new_year(m),
            Kind::DateCheck => self.date_check(m),
            Kind::OrdinalSuffix => Some(Verdict::Rewrite(Rewrite::OrdinalSuffix)),
            Kind::Adverb => self.adverb(m),
            Kind::UnderlineSpaces => self.underline_spaces(),
            Kind::FindSuggestions => self.find_suggestions(m),
            Kind::InsertComma => insert_comma(m),
            Kind::MultitokenSpeller => multitoken_speller(m),
            Kind::RemoveUnknownCompounds => self.remove_unknown_compounds(m),
            Kind::PotentialCompound => self.potential_compound(m),
            Kind::SuppressMisspelled => m.lexicon.map(|l| {
                Verdict::Rewrite(Rewrite::SuppressMisspelled(SuppressMisspelled::new(
                    Arc::clone(l),
                )))
            }),
        };
        // LT lets a malformed date crash only where it says so; elsewhere "another rule is
        // responsible". Either way no match is reported here.
        result.unwrap_or(Verdict::Reject)
    }

    /// An argument with `\N` resolved to the text of pattern element `N` (LT
    /// `RuleFilterEvaluator.getResolvedArguments`).
    fn resolved(&self, key: &str, m: &Matched<'_>) -> Option<String> {
        let (_, value) = self.args.iter().find(|(k, _)| k == key)?;
        match value.strip_prefix('\\') {
            Some(n) => Some(m.element(n.replace('\\', "").parse().ok()?)?.text.clone()),
            None => Some(value.clone()),
        }
    }

    fn raw(&self, key: &str) -> Option<&str> {
        self.args
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    /// The date `year`, `month` and `day` arguments name: `None` if one is missing or unreadable.
    /// `NewYearDateFilter` drops soft hyphens from the day and month first, the others do not.
    fn date(&self, m: &Matched<'_>, soft_hyphens: bool) -> Option<(i32, u8, u8)> {
        let text = |key| {
            let value = self.resolved(key, m)?;
            Some(if soft_hyphens {
                value.replace('\u{AD}', "")
            } else {
                value
            })
        };
        let year = text("year")?.parse().ok()?;
        let month = month_number(self.lang, &text("month")?)?;
        let day = u8::try_from(day_number(&text("day")?)?).ok()?;
        Some((year, month, day))
    }

    /// `AdverbFilter.acceptRuleMatch`: the suggestion is `adjective noun` for the adverb in the
    /// `adverb` argument and the word in `noun`.
    /// `FindSuggestionsFilter`: the speller's words for the token `wordFrom` names (see
    /// [`crate::find_suggestions`]). Rejected without a lexicon, as the rule cannot run then.
    fn find_suggestions(&self, m: &Matched<'_>) -> Option<Verdict> {
        let args = self.find_suggestions.as_ref()?;
        let i = args.word_index(&m.range, m.marker_start, |i| m.is_sentence_start(i))?;
        let found = args.find(&m.tokens[i].text, m.lexicon?.as_ref())?;
        Some(Verdict::Rewrite(Rewrite::FindSuggestions(found)))
    }

    /// `RemoveUnknownCompoundsFilter`: see [`spelling_filters::keeps_unknown_compound`].
    fn remove_unknown_compounds(&self, m: &Matched<'_>) -> Option<Verdict> {
        let keep = spelling_filters::keeps_unknown_compound(
            m.lexicon?.as_ref(),
            &self.resolved("part1", m)?,
            &self.resolved("part2", m)?,
        )?;
        Some(if keep {
            Verdict::Keep(Vec::new())
        } else {
            Verdict::Reject
        })
    }

    /// `PotentialCompoundFilter`: see [`spelling_filters::potential_compound`].
    fn potential_compound(&self, m: &Matched<'_>) -> Option<Verdict> {
        let suggestions = spelling_filters::potential_compound(
            m.lexicon?.as_ref(),
            &self.resolved("part1", m)?,
            &self.resolved("part2", m)?,
        )?;
        Some(Verdict::Rewrite(Rewrite::Suggestions(suggestions)))
    }

    fn adverb(&self, m: &Matched<'_>) -> Option<Verdict> {
        let adverb = self.resolved("adverb", m)?;
        let noun = self.resolved("noun", m)?;
        Some(
            match crate::suggestion_filter::adverb_suggestion(&adverb, &noun) {
                Some(suggestion) => Verdict::Rewrite(Rewrite::Suggestion(suggestion)),
                None => Verdict::Keep(Vec::new()),
            },
        )
    }

    /// `UnderlineSpacesFilter.acceptRuleMatch`: `underlineSpaces` is `before`, `after` or `both`.
    fn underline_spaces(&self) -> Option<Verdict> {
        let which = self.raw("underlineSpaces")?;
        Some(Verdict::Rewrite(Rewrite::UnderlineSpaces {
            before: matches!(which, "before" | "both"),
            after: matches!(which, "after" | "both"),
        }))
    }

    /// `AbstractFutureDateFilter.acceptRuleMatch`: keep a match whose date lies after today.
    fn future_date(&self, m: &Matched<'_>) -> Option<Verdict> {
        let (year, month, day) = self.date(m, false)?;
        let date = Date::new(year, month, day)?;
        // LT compares midnight of that date with the current instant, so today itself is not ahead.
        Some(if date > m.today? {
            Verdict::Keep(Vec::new())
        } else {
            Verdict::Reject
        })
    }

    /// `AbstractNewYearDateFilter.acceptRuleMatch`: in January, a date of last year that is not in
    /// December is probably meant for this year.
    fn new_year(&self, m: &Matched<'_>) -> Option<Verdict> {
        let (year, month, day) = self.date(m, true)?;
        Date::new(year, month, day)?;
        let today = m.today?;
        Some(
            if today.month == 1 && month != 12 && year + 1 == today.year {
                Verdict::Keep(vec![
                    ("{year}", year.to_string()),
                    ("{realYear}", today.year.to_string()),
                ])
            } else {
                Verdict::Reject
            },
        )
    }

    /// The token a pattern-element argument (`weekDay:1`) points at: `Some(None)` where the argument
    /// is absent or negative, `None` where it is not a number.
    #[allow(
        clippy::option_option,
        reason = "the two kinds of absence differ: a missing optional argument is fine, a broken one is not"
    )]
    fn element(&self, m: &Matched<'_>, key: &str, default: &str) -> Option<Option<usize>> {
        let n = self.raw(key).unwrap_or(default).parse::<i64>().ok()?;
        Some(m.element_index(n))
    }

    /// The tokens and strings a weekday check reads, from its `weekDay`, `date` or `day`, `month`
    /// and `year` arguments.
    fn operands(&self, m: &Matched<'_>) -> Option<Operands> {
        let week_pos = self.element(m, "weekDay", "")??;
        let week_text = m.tokens[week_pos].text.replace('\u{AD}', "");
        if let Some(at) = self.element(m, "date", "-1")? {
            // `yyyy-mm-dd` in one token.
            let mut parts = m.tokens[at].text.split('-');
            let (year, month, day) = (parts.next()?, parts.next()?, parts.next()?);
            return Some(Operands {
                week_pos,
                week_text,
                day_pos: at,
                year_pos: Some(at),
                day_text: day.to_owned(),
                month_text: month.to_owned(),
                year_text: Some(year.to_owned()),
                full_date: true,
            });
        }
        let day_pos = self.element(m, "day", "")??;
        let month_pos = self.element(m, "month", "")??;
        let year_pos = self.element(m, "year", "-1")?;
        Some(Operands {
            week_pos,
            week_text,
            day_pos,
            year_pos,
            day_text: m.tokens[day_pos].text.clone(),
            month_text: m.tokens[month_pos].text.clone(),
            year_text: year_pos.map(|at| m.tokens[at].text.clone()),
            full_date: false,
        })
    }

    /// `AbstractDateCheckWithSuggestionsFilter.acceptRuleMatch`: a weekday that does not belong to
    /// the date written next to it, with suggestions that change the weekday, the day or the year.
    fn date_check(&self, m: &Matched<'_>) -> Option<Verdict> {
        let o = self.operands(m)?;
        let claimed = self.lang.weekday(&o.week_text)?;
        let day = u8::try_from(day_number(&o.day_text)?).ok()?;
        let month = month_number(self.lang, &o.month_text)?;
        let year: i32 = match &o.year_text {
            Some(y) => y.parse().ok()?,
            None => m.today?.year,
        };
        let weekday_in = |year| Date { year, month, day }.weekday();
        let real = weekday_in(year)?;
        if real == claimed {
            return Some(Verdict::Reject);
        }
        let this_year = m.today?.year;
        // The weekday would fit this year's date: suggest the year.
        if weekday_in(this_year) == Some(claimed) {
            let at = o.year_pos?;
            let suggestion = if o.full_date {
                format!("{this_year}-{}-{}", o.month_text, o.day_text)
            } else {
                this_year.to_string()
            };
            return Some(Verdict::Replace(Replacement {
                span: token_span(m, at, at),
                message: Some(self.lang.wrong_year_message(this_year)),
                subst: Vec::new(),
                suggestions: vec![suggestion],
            }));
        }
        let (start, end) = (o.week_pos.min(o.day_pos), o.week_pos.max(o.day_pos));
        // The tokens from `start` to `end`, with the one at `replace_at` written as `with`.
        let rebuild = |replace_at: usize, with: &str| {
            let mut out = String::new();
            for j in start..=end {
                if j > start && has_space_before(m.tokens, j) {
                    out.push(' ');
                }
                out.push_str(if j == replace_at {
                    with
                } else {
                    &m.tokens[j].text
                });
            }
            self.lang.adjust_suggestion(out)
        };
        // Change the weekday...
        let mut suggestions = vec![rebuild(
            o.week_pos,
            &preserve_case(self.lang.weekday_name(real), &o.week_text),
        )];
        // ...or the day of the month, to the nearest one that fits the weekday.
        if let Some(new_day) = new_day_of_month(i64::from(day), month, year, claimed) {
            let written = if o.full_date {
                format!(
                    "{}-{}-{new_day}",
                    o.year_text.as_deref().unwrap_or_default(),
                    o.month_text
                )
            } else {
                self.lang.day_like_original(new_day, &o.day_text)
            };
            suggestions.push(rebuild(o.day_pos, &written));
        }
        Some(Verdict::Replace(Replacement {
            span: token_span(m, start, end),
            message: None,
            subst: vec![
                ("{realDay}", self.lang.weekday_name(real).to_owned()),
                ("{day}", self.lang.weekday_name(claimed).to_owned()),
                ("{currentYear}", this_year.to_string()),
            ],
            suggestions,
        }))
    }
}

/// What a weekday check reads from the match.
struct Operands {
    week_pos: usize,
    week_text: String,
    day_pos: usize,
    /// The token holding the year, if the pattern has one.
    year_pos: Option<usize>,
    day_text: String,
    month_text: String,
    year_text: Option<String>,
    /// The date is one `yyyy-mm-dd` token.
    full_date: bool,
}

/// The text range of tokens `from..=to`.
fn token_span(m: &Matched<'_>, from: usize, to: usize) -> Span {
    Span {
        start: m.tokens[from].span.start,
        end: m.tokens[to].span.end,
    }
}

/// Whether whitespace precedes `tokens[k]` (LT `isWhitespaceBefore`).
fn has_space_before(tokens: &[Token], k: usize) -> bool {
    k > 0 && tokens[k].span.start > tokens[k - 1].span.end
}

/// `findNewDayOfMonth`: the nearest other day, up to six away and below the 32nd, that falls on
/// `claimed`; the earlier one wins at equal distance.
fn new_day_of_month(day: i64, month: u8, year: i32, claimed: Weekday) -> Option<i64> {
    let on = |d: i64| {
        let day = u8::try_from(d).ok()?;
        Date { year, month, day }
            .weekday()
            .filter(|w| *w == claimed)
    };
    (1..7).find_map(|difference| {
        let lower = day - difference;
        let upper = day + difference;
        if lower > 0 && on(lower).is_some() {
            return Some(lower);
        }
        (upper < 32 && on(upper).is_some()).then_some(upper)
    })
}

/// The day of the month at the start of `text` (`(\d+).*`), 0 where there is none (the German
/// filter has no spelled-out days).
fn day_number(text: &str) -> Option<i64> {
    let digits: String = text.chars().take_while(char::is_ascii_digit).collect();
    if digits.is_empty() {
        return Some(0);
    }
    digits.parse().ok()
}

/// A month given as a number (`StringUtils.isNumeric`) or by its name or abbreviation.
fn month_number(lang: Lang, text: &str) -> Option<u8> {
    if !text.is_empty() && text.chars().all(|c| c.is_ascii_digit()) {
        return text.parse().ok();
    }
    lang.month(&trim_special(text))
}

/// `StringTools.trimSpecialCharacters`: drop everything but letters, digits, punctuation and
/// spaces (soft hyphens and other format characters).
fn trim_special(text: &str) -> String {
    text.chars()
        .filter(|c| {
            c.is_whitespace()
                || c.is_alphanumeric()
                || c.general_category_group() == GeneralCategoryGroup::Punctuation
                || c.is_ascii_punctuation()
        })
        .collect()
}

/// The first of `table`'s prefixes that `text` starts with (LT's `if (day.startsWith(..)) return ..`
/// chains: the order of the table is the order of the checks).
fn by_prefix<T: Copy>(text: &str, table: &[(&str, T)]) -> Option<T> {
    table
        .iter()
        .find(|(prefix, _)| text.starts_with(prefix))
        .map(|(_, v)| *v)
}

impl Lang {
    /// `DateFilterHelper.getDayOfWeek(String)`: the weekday a name or abbreviation starts with.
    fn weekday(self, text: &str) -> Option<Weekday> {
        let day = trim_special(text).to_lowercase();
        match self {
            // de `DateFilterHelper`: `sonnabend` is checked before `so`.
            Self::De => by_prefix(
                &day,
                &[
                    ("sonnabend", Weekday::Saturday),
                    ("so", Weekday::Sunday),
                    ("mo", Weekday::Monday),
                    ("di", Weekday::Tuesday),
                    ("mi", Weekday::Wednesday),
                    ("do", Weekday::Thursday),
                    ("fr", Weekday::Friday),
                    ("sa", Weekday::Saturday),
                ],
            ),
            // en `DateFilterHelper`, lines 38-44.
            Self::En => by_prefix(
                &day,
                &[
                    ("su", Weekday::Sunday),
                    ("mo", Weekday::Monday),
                    ("tu", Weekday::Tuesday),
                    ("we", Weekday::Wednesday),
                    ("th", Weekday::Thursday),
                    ("fr", Weekday::Friday),
                    ("sa", Weekday::Saturday),
                ],
            ),
            // es `DateFilterHelper.getDayOfWeek(String)`
            Self::Es => match day.as_str() {
                "do" | "domingo" => Some(Weekday::Sunday),
                "lu" | "lunes" => Some(Weekday::Monday),
                "ma" | "martes" => Some(Weekday::Tuesday),
                "mi" | "miércoles" => Some(Weekday::Wednesday),
                "ju" | "jueves" => Some(Weekday::Thursday),
                "vi" | "viernes" => Some(Weekday::Friday),
                "sa" | "sábado" => Some(Weekday::Saturday),
                _ => None,
            },
        }
    }

    /// `DateFilterHelper.getMonth`: the month a name or abbreviation starts with.
    fn month(self, mon: &str) -> Option<u8> {
        let mon = mon.to_lowercase();
        match self {
            Self::De => by_prefix(
                &mon,
                &[
                    ("jän", 1),
                    ("jan", 1),
                    ("feb", 2),
                    ("mär", 3),
                    ("apr", 4),
                    ("mai", 5),
                    ("jun", 6),
                    ("jul", 7),
                    ("aug", 8),
                    ("sep", 9),
                    ("okt", 10),
                    ("nov", 11),
                    ("dez", 12),
                ],
            ),
            // en `DateFilterHelper`, lines 55-66.
            Self::En => by_prefix(
                &mon,
                &[
                    ("jan", 1),
                    ("feb", 2),
                    ("mar", 3),
                    ("apr", 4),
                    ("may", 5),
                    ("jun", 6),
                    ("jul", 7),
                    ("aug", 8),
                    ("sep", 9),
                    ("oct", 10),
                    ("nov", 11),
                    ("dec", 12),
                ],
            ),
            // es `DateFilterHelper.getMonth`
            Self::Es => {
                if mon.starts_with("en") {
                    Some(1)
                } else if mon.starts_with("fe") {
                    Some(2)
                } else if mon.starts_with("mar") || mon.starts_with("mzo") {
                    Some(3)
                } else if mon.starts_with("ab") {
                    Some(4)
                } else if mon.starts_with("may") || mon.starts_with("my") {
                    Some(5)
                } else if mon.starts_with("jun") || mon == "jn" {
                    Some(6)
                } else if mon.starts_with("jul") || mon == "jl" {
                    Some(7)
                } else if mon.starts_with("ag") {
                    Some(8)
                } else if mon.starts_with("se") {
                    Some(9)
                } else if mon.starts_with("oc") {
                    Some(10)
                } else if mon.starts_with("no") {
                    Some(11)
                } else if mon.starts_with("di") {
                    Some(12)
                } else {
                    None
                }
            }
        }
    }

    /// The long weekday name (`Calendar.getDisplayName(DAY_OF_WEEK, LONG, Locale.GERMAN | UK)`).
    fn weekday_name(self, day: Weekday) -> &'static str {
        match (self, day) {
            (Self::De, Weekday::Sunday) => "Sonntag",
            (Self::De, Weekday::Monday) => "Montag",
            (Self::De, Weekday::Tuesday) => "Dienstag",
            (Self::De, Weekday::Wednesday) => "Mittwoch",
            (Self::De, Weekday::Thursday) => "Donnerstag",
            (Self::De, Weekday::Friday) => "Freitag",
            (Self::De, Weekday::Saturday) => "Samstag",
            (Self::En, Weekday::Sunday) => "Sunday",
            (Self::En, Weekday::Monday) => "Monday",
            (Self::En, Weekday::Tuesday) => "Tuesday",
            (Self::En, Weekday::Wednesday) => "Wednesday",
            (Self::En, Weekday::Thursday) => "Thursday",
            (Self::En, Weekday::Friday) => "Friday",
            (Self::En, Weekday::Saturday) => "Saturday",
            (Self::Es, Weekday::Sunday) => "domingo",
            (Self::Es, Weekday::Monday) => "lunes",
            (Self::Es, Weekday::Tuesday) => "martes",
            (Self::Es, Weekday::Wednesday) => "miércoles",
            (Self::Es, Weekday::Thursday) => "jueves",
            (Self::Es, Weekday::Friday) => "viernes",
            (Self::Es, Weekday::Saturday) => "sábado",
        }
    }

    /// `getErrorMessageWrongYear()` with `{currentYear}` filled in.
    fn wrong_year_message(self, year: i32) -> String {
        match self {
            Self::De => {
                format!("Dieses Datum stimmt nicht mit dem Tag überein. Meinten Sie \"{year}\"?")
            }
            // en `DateCheckFilter.java:42`.
            Self::En => format!("This date is wrong. Did you mean \"{year}\"?"),
            Self::Es => {
                format!("Este fecha no es correcta. ¿Se refería al año \"{year}\"?")
            }
        }
    }

    /// `getDayStrLikeOriginal(day, original)`: German writes the number as it is; English adds
    /// the ordinal suffix unless `original` is numeric (en `DateCheckFilter.java:63-80`).
    fn day_like_original(self, day: i64, original: &str) -> String {
        match self {
            Self::De | Self::Es => day.to_string(),
            Self::En if is_numeric(original) => day.to_string(),
            Self::En => format!("{day}{}", ordinal_suffix(day)),
        }
    }

    /// `adjustSuggestion`: the German "So." versus "Sonntag" take different commas; English and
    /// Spanish leave the suggestion as it is.
    fn adjust_suggestion(self, sugg: String) -> String {
        match self {
            Self::De => adjust_german_suggestion(&sugg),
            Self::En | Self::Es => sugg,
        }
    }
}

/// `StringTools.isNumeric`: `^[\d\s\.,]*\d$` (Java's `\d` is ASCII).
fn is_numeric(text: &str) -> bool {
    text.chars().next_back().is_some_and(|c| c.is_ascii_digit())
        && text
            .chars()
            .all(|c| c.is_ascii_digit() || c.is_whitespace() || c == '.' || c == ',')
}

/// The suffix of the ordinal number `n` (11 to 13 take `th`), as en `DateCheckFilter.java:67-79`.
fn ordinal_suffix(n: i64) -> &'static str {
    if (11..=13).contains(&n) {
        return "th";
    }
    match n % 10 {
        1 => "st",
        2 => "nd",
        3 => "rd",
        _ => "th",
    }
}

/// `StringTools.preserveCase(input, model)`: capitalised like a capitalised `model`, upper-case
/// like an upper-case one, else as is.
fn preserve_case(input: &str, model: &str) -> String {
    let mut chars = model.chars();
    let Some(first) = chars.next() else {
        return input.to_owned();
    };
    let capitalized = first.is_uppercase() && chars.all(|c| !c.is_alphabetic() || c.is_lowercase());
    if capitalized {
        return crate::capitalize_first(&input.to_lowercase());
    }
    if model
        .chars()
        .all(|c| !(c.is_alphabetic() && c.is_lowercase()))
    {
        return input.to_uppercase();
    }
    input.to_owned()
}

/// `DateCheckFilter.adjustSuggestion` (de): "So." versus "Sonntag" take different commas.
fn adjust_german_suggestion(sugg: &str) -> String {
    let dot_comma = sugg.find(".,");
    if let Some(p) = dot_comma {
        let p = sugg[..p].chars().count();
        if p > 5 && p < 12 {
            return sugg.replace(".,", ",");
        }
    }
    if let Some(p) = sugg.find(',') {
        let p = sugg[..p].chars().count();
        if dot_comma.is_none() && p > 0 && p < 5 {
            return sugg.replace(',', ".,");
        }
    }
    sugg.to_owned()
}

/// `InsertCommaFilter`: what the filter reads about the match, kept for after rendering (see
/// [`crate::insert_comma`]). Rejected without a lexicon, as the rule cannot run then.
/// `MultitokenSpellerFilter`: see [`spelling_filters::multitoken`]. LT's `patternTokenPos` is the
/// match's first token, counted from its sentence's start token.
fn multitoken_speller(m: &Matched<'_>) -> Option<Verdict> {
    let start = m.range.start;
    let sentence = (0..=start).rev().find(|&i| m.is_sentence_start(i))?;
    let texts: Vec<&str> = m.tokens[sentence..=start]
        .iter()
        .map(|t| t.text.as_str())
        .collect();
    let first = spelling_filters::starts_sentence_words(&texts, start - sentence);
    let suggestions = spelling_filters::multitoken(m.lexicon?.as_ref(), m.underlined, first)?;
    Some(if suggestions.is_empty() {
        Verdict::Reject
    } else {
        Verdict::Rewrite(Rewrite::Suggestions(suggestions))
    })
}

fn insert_comma(m: &Matched<'_>) -> Option<Verdict> {
    let lexicon = Arc::clone(m.lexicon?);
    let start = m.range.start;
    // `patternTokenPos`: the match's first token, counted from its sentence's start token.
    let sentence = (0..=start).rev().find(|&i| m.is_sentence_start(i))?;
    let has = |t: Option<&Token>, prefix: &str| {
        t.is_some_and(|t| t.tags.iter().any(|tag| tag.starts_with(prefix)))
    };
    // For a one-token match LT's `patternTokens[1]` (`InsertCommaFilter.java:86`) throws, and
    // only when a four-word suggestion reaches that test; here that test is false instead.
    let second = (start + 1 < m.range.end).then(|| m.tokens[start + 1].text.clone());
    Some(Verdict::Rewrite(Rewrite::InsertComma(InsertComma::new(
        lexicon,
        start - sentence,
        has(m.tokens.get(sentence + 1), "ADV:"),
        has(m.tokens.get(start), "VER:"),
        second,
    ))))
}
