//! Post-render and lexicon-backed LanguageTool rule filters ported from LT v6.8.
//!
//! Runs after pattern matching and template rendering ([`crate::matcher`]) for the rule filters
//! not already handled in the pre-render pass ([`crate::date_filter`]):
//! - `AdaptSuggestionsFilter`
//! - `AddCommasFilter`
//! - `ValidWordFilter` (`de`)
//! - `SpanishSuppressMisspelledSuggestionsFilter` (`es`)
//! - `NumberInWordFilter` (`en`, `de`, `es`)
//! - `AdvancedSynthesizerFilter` (`de`, `es`)
//! - `ConfusionCheckFilter` (`es`)
//! - `FindSuggestionsFilter` (`es`)
//! - `PostponedAdjectiveConcordanceFilter` (`es`)

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use regex::Regex;
use unicode_properties::{GeneralCategory, GeneralCategoryGroup, UnicodeGeneralCategory};

use crate::string_tools::{is_all_uppercase, is_capitalized_word};
use crate::{Lexicon, Span, Synthesizer, Token, capitalize_first, fold_case, push_unique};

/// Raw LT Spanish confusion pairs table (`word;correction;postag`).
const ES_CONFUSION_PAIRS: &str = include_str!("../data/es_confusion_pairs.txt");

/// Maximum suggestions returned by `FindSuggestionsFilter` (`MAX_SUGGESTIONS = 10`).
const MAX_FIND_SUGGESTIONS: usize = 10;
/// Maximum candidates collected before truncation in `FindSuggestionsFilter`.
const MAX_FIND_CANDIDATES: usize = 20;
/// Maximum edit-1 suggestions in `NumberInWordFilter`.
const MAX_NUMBER_WORD_SUGGESTIONS: usize = 5;

/// Language selector for `AdvancedSynthesizerFilter`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FilterLang {
    De,
    Es,
}

/// Compiled representation of a post-render LT `<filter>`.
#[derive(Debug, Clone)]
pub(crate) enum PostFilter {
    AdaptSuggestions,
    AddCommas {
        suggest_semicolon: bool,
    },
    ValidWord {
        word1: String,
        word2: String,
    },
    SuppressMisspelled {
        suppress_match: bool,
        suppress_postag: Option<Arc<Regex>>,
    },
    NumberInWord {
        word: String,
    },
    AdvancedSynthesizer {
        lang: FilterLang,
        lemma_from: String,
        lemma_select: Arc<Regex>,
        postag_from: String,
        postag_select: Arc<Regex>,
        new_lemma: String,
        postag_replace: Option<String>,
    },
    ConfusionCheck {
        form: String,
        postag: Arc<Regex>,
        gender_number_from: Option<usize>,
    },
    FindSuggestions {
        word_from: String,
        desired_postag: Arc<Regex>,
        priority_postag: Option<Arc<Regex>>,
        remove_suggestions_re: Option<Arc<Regex>>,
        suppress_match: bool,
        is_diacritics: bool,
    },
    PostponedAdjectiveConcordance {
        add_comma: bool,
    },
}

/// Match, sentence, and external-oracle context handed to [`PostFilter::evaluate`].
pub(crate) struct PostFilterCtx<'a> {
    pub(crate) text: &'a str,
    pub(crate) tokens: &'a [Token],
    pub(crate) sentence_start: usize,
    pub(crate) sentence_end: usize,
    pub(crate) match_start: usize,
    pub(crate) match_end: usize,
    pub(crate) lasts: &'a [Option<usize>],
    pub(crate) span: Span,
    pub(crate) message: String,
    pub(crate) suggestions: Vec<String>,
    pub(crate) synthesizer: Option<&'a dyn Synthesizer>,
    pub(crate) lexicon: Option<&'a dyn Lexicon>,
}

/// Outcome of running a [`PostFilter`].
#[derive(Debug)]
pub(crate) enum PostVerdict {
    Reject,
    Keep {
        span: Span,
        message: String,
        suggestions: Vec<String>,
        allow_empty_suggestions: bool,
    },
}

impl PostFilter {
    /// Compile a post-render filter from its LT Java `class` and `args`, or `None` if unsupported
    /// or invalid.
    pub(crate) fn compile(class: &str, args: &[(String, String)], synthesis: bool) -> Option<Self> {
        let arg = |key: &str| args.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str());
        match class {
            "org.languagetool.rules.AdaptSuggestionsFilter" => Some(Self::AdaptSuggestions),
            "org.languagetool.rules.AddCommasFilter" => Some(Self::AddCommas {
                suggest_semicolon: arg("suggestSemicolon")
                    .is_some_and(|v| v.eq_ignore_ascii_case("true")),
            }),
            "org.languagetool.rules.de.ValidWordFilter" => Some(Self::ValidWord {
                word1: arg("word1")?.to_owned(),
                word2: arg("word2")?.to_owned(),
            }),
            "org.languagetool.rules.es.SpanishSuppressMisspelledSuggestionsFilter" => {
                let suppress_match = !arg("suppressMatch")
                    .unwrap_or("true")
                    .eq_ignore_ascii_case("false");
                let suppress_postag = match arg("SuppressPostag") {
                    Some(p) => Some(compile_full(p)?),
                    None => None,
                };
                Some(Self::SuppressMisspelled {
                    suppress_match,
                    suppress_postag,
                })
            }
            "org.languagetool.rules.en.EnglishNumberInWordFilter"
            | "org.languagetool.rules.de.GermanNumberInWordFilter"
            | "org.languagetool.rules.es.SpanishNumberInWordFilter" => Some(Self::NumberInWord {
                word: arg("word")?.to_owned(),
            }),
            "org.languagetool.rules.es.AdvancedSynthesizerFilter" => {
                if !synthesis {
                    return None;
                }
                Self::compile_adv_synth(FilterLang::Es, args)
            }
            "org.languagetool.rules.de.AdvancedSynthesizerFilter" => {
                if !synthesis {
                    return None;
                }
                Self::compile_adv_synth(FilterLang::De, args)
            }
            "org.languagetool.rules.es.ConfusionCheckFilter" => {
                let gender_number_from = match arg("gendernumberFrom") {
                    Some(v) => Some(v.parse().ok()?),
                    None => None,
                };
                Some(Self::ConfusionCheck {
                    form: arg("form")?.to_owned(),
                    postag: compile_full(arg("postag")?)?,
                    gender_number_from,
                })
            }
            "org.languagetool.rules.es.FindSuggestionsFilter" => {
                Self::compile_find_suggestions(args)
            }
            "org.languagetool.rules.es.PostponedAdjectiveConcordanceFilter" => {
                if !synthesis {
                    return None;
                }
                Some(Self::PostponedAdjectiveConcordance {
                    add_comma: arg("addComma").is_some_and(|v| v.eq_ignore_ascii_case("true")),
                })
            }
            _ => None,
        }
    }

    fn compile_adv_synth(lang: FilterLang, args: &[(String, String)]) -> Option<Self> {
        let arg = |key: &str| args.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str());
        Some(Self::AdvancedSynthesizer {
            lang,
            lemma_from: arg("lemmaFrom")?.to_owned(),
            lemma_select: compile_full_dotall(arg("lemmaSelect")?)?,
            postag_from: arg("postagFrom")?.to_owned(),
            postag_select: compile_full_dotall(arg("postagSelect")?)?,
            new_lemma: arg("newLemma").unwrap_or("").to_owned(),
            postag_replace: arg("postagReplace").map(str::to_owned),
        })
    }

    fn compile_find_suggestions(args: &[(String, String)]) -> Option<Self> {
        let arg = |key: &str| args.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str());
        let priority_postag = match arg("priorityPostag") {
            Some(p) => Some(compile_full(p)?),
            None => None,
        };
        let remove_suggestions_re = match arg("removeSuggestionsRegexp") {
            Some(p) => Some(compile_full(p)?),
            None => None,
        };
        Some(Self::FindSuggestions {
            word_from: arg("wordFrom")?.to_owned(),
            desired_postag: compile_full(arg("desiredPostag")?)?,
            priority_postag,
            remove_suggestions_re,
            suppress_match: arg("suppressMatch").is_some_and(|v| v.eq_ignore_ascii_case("true")),
            is_diacritics: arg("Mode") == Some("diacritics"),
        })
    }

    /// Whether rules using this filter can compile without explicit `<suggestion>` templates.
    pub(crate) fn supplies_suggestions(&self) -> bool {
        matches!(
            self,
            Self::AddCommas { .. }
                | Self::NumberInWord { .. }
                | Self::AdvancedSynthesizer { .. }
                | Self::FindSuggestions { .. }
                | Self::PostponedAdjectiveConcordance { .. }
        )
    }

    /// Whether rules using this filter require a [`Synthesizer`] to compile.
    pub(crate) fn requires_synthesizer(class: &str) -> bool {
        matches!(
            class,
            "org.languagetool.rules.es.AdvancedSynthesizerFilter"
                | "org.languagetool.rules.de.AdvancedSynthesizerFilter"
                | "org.languagetool.rules.es.PostponedAdjectiveConcordanceFilter"
        )
    }

    /// Run this filter against the rendered match context.
    pub(crate) fn evaluate(&self, ctx: PostFilterCtx<'_>) -> PostVerdict {
        match self {
            Self::AdaptSuggestions => eval_adapt_suggestions(ctx),
            Self::AddCommas { suggest_semicolon } => eval_add_commas(ctx, *suggest_semicolon),
            Self::ValidWord { word1, word2 } => eval_valid_word(ctx, word1, word2),
            Self::SuppressMisspelled {
                suppress_match,
                suppress_postag,
            } => eval_suppress_misspelled(ctx, *suppress_match, suppress_postag.as_deref()),
            Self::NumberInWord { word } => eval_number_in_word(ctx, word),
            Self::AdvancedSynthesizer {
                lang,
                lemma_from,
                lemma_select,
                postag_from,
                postag_select,
                new_lemma,
                postag_replace,
            } => eval_advanced_synthesizer(
                ctx,
                *lang,
                lemma_from,
                lemma_select,
                postag_from,
                postag_select,
                new_lemma,
                postag_replace.as_deref(),
            ),
            Self::ConfusionCheck {
                form,
                postag,
                gender_number_from,
            } => eval_confusion_check(ctx, form, postag, *gender_number_from),
            Self::FindSuggestions {
                word_from,
                desired_postag,
                priority_postag,
                remove_suggestions_re,
                suppress_match,
                is_diacritics,
            } => eval_find_suggestions(
                ctx,
                word_from,
                desired_postag,
                priority_postag.as_deref(),
                remove_suggestions_re.as_deref(),
                *suppress_match,
                *is_diacritics,
            ),
            Self::PostponedAdjectiveConcordance { add_comma } => {
                eval_postponed_adj_concordance(ctx, *add_comma)
            }
        }
    }
}

fn compile_full(pattern: &str) -> Option<Arc<Regex>> {
    let translated = crate::java_regex::translate(pattern);
    crate::regex_cache::compile(&format!("^(?:{translated})$"))
}

fn compile_full_dotall(pattern: &str) -> Option<Arc<Regex>> {
    let translated = crate::java_regex::translate(pattern);
    crate::regex_cache::compile(&format!("(?s)^(?:{translated})$"))
}

fn resolve_arg<'a>(raw: &'a str, tokens: &'a [Token], lasts: &[Option<usize>]) -> Option<&'a str> {
    if let Some(rest) = raw.strip_prefix('\\') {
        let n: usize = rest.replace('\\', "").parse().ok()?;
        let idx = lasts.get(n.checked_sub(1)?).copied().flatten()?;
        tokens.get(idx).map(|t| t.text.as_str())
    } else {
        Some(raw)
    }
}

/// `RuleFilter.getPosition`: resolves `"marker"`, `"marker+N"`, `"marker-N"`, or 1-based index
/// into the matched slice `pat_toks`, returning the 0-based index.
fn resolve_position(spec: &str, pat_toks: &[Token], span: Span) -> Option<usize> {
    let pos_1_based: isize = if let Some(offset_str) = spec.strip_prefix("marker") {
        let is_sent_start = |t: &Token| {
            t.tags.iter().any(|tag| tag == "SENT_START")
                || (t.text.is_empty() && t.span.start == t.span.end)
        };
        let i = pat_toks
            .iter()
            .position(|t| !is_sent_start(t) && t.span.start >= span.start)
            .unwrap_or(pat_toks.len());
        let base = isize::try_from(i).ok()? + 1;
        if offset_str.is_empty() {
            base
        } else {
            let offset: isize = offset_str.parse().ok()?;
            base + offset
        }
    } else {
        spec.parse().ok()?
    };
    let idx = usize::try_from(pos_1_based).ok()?.checked_sub(1)?;
    (idx < pat_toks.len()).then_some(idx)
}

fn keep_unchanged(ctx: PostFilterCtx<'_>) -> PostVerdict {
    PostVerdict::Keep {
        span: ctx.span,
        message: ctx.message,
        suggestions: ctx.suggestions,
        allow_empty_suggestions: false,
    }
}

fn adapt_spanish_suggestion(s: &str) -> String {
    static ES_CONTRACTIONS: OnceLock<Option<Arc<Regex>>> = OnceLock::new();
    let re = ES_CONTRACTIONS
        .get_or_init(|| {
            let translated = crate::java_regex::translate(r"\b([Aa]|[Dd]e) e(l)\b");
            crate::regex_cache::compile(&translated)
        })
        .as_deref();
    match re {
        Some(re) => re.replace_all(s, "${1}${2}").into_owned(),
        None => s.to_owned(),
    }
}

fn eval_adapt_suggestions(mut ctx: PostFilterCtx<'_>) -> PostVerdict {
    for s in &mut ctx.suggestions {
        *s = adapt_spanish_suggestion(s);
    }
    keep_unchanged(ctx)
}

fn is_punct_or_symbol(s: &str) -> bool {
    !s.is_empty()
        && s.chars().all(|c| {
            matches!(
                c.general_category_group(),
                GeneralCategoryGroup::Punctuation | GeneralCategoryGroup::Symbol
            )
        })
}

fn is_opening_quote(s: &str) -> bool {
    matches!(s, "«" | "“" | "\"" | "‘" | "'" | "„" | "¿" | "¡")
}

fn has_space_before(tokens: &[Token], idx: usize) -> bool {
    idx > 0 && tokens[idx].span.start > tokens[idx - 1].span.end
}

fn expand_leading_space(text: &str, sent: &[Token], idx: usize) -> usize {
    let start = sent[idx].span.start;
    if has_space_before(sent, idx) {
        if let Some(prev) = text.get(..start).and_then(|head| head.chars().next_back()) {
            return start - prev.len_utf8();
        }
    }
    start
}

fn eval_add_commas(ctx: PostFilterCtx<'_>, suggest_semicolon: bool) -> PostVerdict {
    let sent = &ctx.tokens[ctx.sentence_start..ctx.sentence_end];
    let first_tok = usize::from(
        sent.first()
            .is_some_and(|t| t.text.is_empty() && t.span.start == t.span.end),
    );
    let Some(idx_start) = (first_tok..sent.len()).find(|&i| sent[i].span.start >= ctx.span.start)
    else {
        return PostVerdict::Reject;
    };
    let Some(idx_end) = (idx_start..sent.len()).find(|&i| sent[i].span.end >= ctx.span.end) else {
        return PostVerdict::Reject;
    };

    let comma_before = idx_start == first_tok
        || is_punct_or_symbol(&sent[idx_start - 1].text)
        || is_capitalized_word(&sent[idx_start].text);
    let comma_after = idx_end + 1 < sent.len()
        && is_punct_or_symbol(&sent[idx_end + 1].text)
        && (!has_space_before(sent, idx_end + 1) || !is_opening_quote(&sent[idx_end + 1].text));

    if comma_before && comma_after {
        return PostVerdict::Reject;
    }

    let matched = ctx
        .text
        .get(ctx.span.start..ctx.span.end)
        .unwrap_or_default();
    let (span, suggestions) =
        if suggest_semicolon && idx_start > 0 && sent[idx_start - 1].text == "," && !comma_after {
            (
                Span {
                    start: sent[idx_start - 1].span.start,
                    end: sent[idx_end].span.end,
                },
                vec![format!("; {matched},"), format!(", {matched},")],
            )
        } else if comma_before && !comma_after {
            (
                Span {
                    start: sent[idx_end].span.start,
                    end: ctx.span.end,
                },
                vec![format!("{},", sent[idx_end].text)],
            )
        } else if !comma_before && comma_after {
            (
                Span {
                    start: expand_leading_space(ctx.text, sent, idx_start),
                    end: sent[idx_start].span.end,
                },
                vec![format!(", {}", sent[idx_start].text)],
            )
        } else {
            (
                Span {
                    start: expand_leading_space(ctx.text, sent, idx_start),
                    end: sent[idx_end].span.end,
                },
                vec![format!(", {matched},")],
            )
        };

    PostVerdict::Keep {
        span,
        message: ctx.message,
        suggestions,
        allow_empty_suggestions: false,
    }
}

fn eval_valid_word(ctx: PostFilterCtx<'_>, word1_arg: &str, word2_arg: &str) -> PostVerdict {
    let Some(lexicon) = ctx.lexicon else {
        return PostVerdict::Reject;
    };
    let Some(word1) = resolve_arg(word1_arg, ctx.tokens, ctx.lasts) else {
        return PostVerdict::Reject;
    };
    let Some(word2) = resolve_arg(word2_arg, ctx.tokens, ctx.lasts) else {
        return PostVerdict::Reject;
    };
    let joined_exact = format!("{word1}{word2}");
    let joined_lower = format!("{word1}{}", word2.to_lowercase());
    if lexicon.is_known(&joined_exact) || lexicon.is_known(&joined_lower) {
        PostVerdict::Reject
    } else {
        keep_unchanged(ctx)
    }
}

fn eval_suppress_misspelled(
    ctx: PostFilterCtx<'_>,
    suppress_match: bool,
    suppress_postag: Option<&Regex>,
) -> PostVerdict {
    let Some(lexicon) = ctx.lexicon else {
        return keep_unchanged(ctx);
    };
    let mut kept = Vec::with_capacity(ctx.suggestions.len());
    for sug in ctx.suggestions {
        match lexicon.is_phrase_misspelled(&sug) {
            Some(true) => continue,
            Some(false) => {}
            None => {
                if !lexicon.is_known_phrase(&sug) {
                    continue;
                }
            }
        }
        if let Some(re) = suppress_postag {
            if lexicon.word_tags(&sug).iter().any(|t| re.is_match(t)) {
                continue;
            }
        }
        kept.push(sug);
    }
    if kept.is_empty() && suppress_match {
        return PostVerdict::Reject;
    }
    PostVerdict::Keep {
        span: ctx.span,
        message: ctx.message,
        suggestions: kept,
        allow_empty_suggestions: !suppress_match,
    }
}

fn eval_number_in_word(ctx: PostFilterCtx<'_>, word_arg: &str) -> PostVerdict {
    let Some(lexicon) = ctx.lexicon else {
        return PostVerdict::Reject;
    };
    let Some(word) = resolve_arg(word_arg, ctx.tokens, ctx.lasts) else {
        return PostVerdict::Reject;
    };
    let zero_to_o = word.replace('0', "o");
    let no_digits: String = word.chars().filter(|c| !c.is_ascii_digit()).collect();
    let mut suggestions = Vec::new();
    if zero_to_o != word && lexicon.is_known(&zero_to_o) {
        suggestions.push(zero_to_o);
    }
    if !no_digits.is_empty() && lexicon.is_known(&no_digits) {
        suggestions.push(no_digits.clone());
    }
    if suggestions.is_empty() && !no_digits.is_empty() {
        let alphabet: Vec<char> = lexicon.spell_alphabet().chars().collect();
        for cand in crate::spell::edits1(&no_digits.to_lowercase(), &alphabet) {
            if lexicon.is_known(&cand) {
                suggestions.push(crate::recase(&no_digits, &cand));
                if suggestions.len() >= MAX_NUMBER_WORD_SUGGESTIONS {
                    break;
                }
            }
        }
    }
    if suggestions.is_empty() {
        PostVerdict::Reject
    } else {
        PostVerdict::Keep {
            span: ctx.span,
            message: ctx.message,
            suggestions,
            allow_empty_suggestions: false,
        }
    }
}

fn get_composite_postag(
    lemma_select: &Regex,
    postag_select: &Regex,
    lemma_tag: &str,
    postag_tag: &str,
    postag_replace: &str,
) -> String {
    let Some(m1) = lemma_select.captures(lemma_tag) else {
        return postag_replace.to_owned();
    };
    let Some(m2) = postag_select.captures(postag_tag) else {
        return postag_replace.to_owned();
    };
    let mut out = postag_replace.to_owned();
    for i in (1..m1.len()).rev() {
        if let Some(g) = m1.get(i) {
            out = out.replace(&format!("\\a{i}"), g.as_str());
        }
    }
    for i in (1..m2.len()).rev() {
        if let Some(g) = m2.get(i) {
            out = out.replace(&format!("\\b{i}"), g.as_str());
        }
    }
    out
}

#[allow(
    clippy::too_many_arguments,
    reason = "all compiled fields of AdvancedSynthesizerFilter"
)]
fn eval_advanced_synthesizer(
    ctx: PostFilterCtx<'_>,
    lang: FilterLang,
    lemma_from: &str,
    lemma_select: &Regex,
    postag_from: &str,
    postag_select: &Regex,
    new_lemma: &str,
    postag_replace: Option<&str>,
) -> PostVerdict {
    let Some(synthesizer) = ctx.synthesizer else {
        return keep_unchanged(ctx);
    };
    let pat_toks = &ctx.tokens[ctx.match_start..ctx.match_end];
    let Some(postag_idx) = resolve_position(postag_from, pat_toks, ctx.span) else {
        return PostVerdict::Reject;
    };
    let Some(lemma_idx) = resolve_position(lemma_from, pat_toks, ctx.span) else {
        return PostVerdict::Reject;
    };

    let lemma_tok = &pat_toks[lemma_idx];
    let postag_tok = &pat_toks[postag_idx];
    let lemma_tag = lemma_tok
        .tags
        .iter()
        .map(String::as_str)
        .find(|t| lemma_select.is_match(t))
        .or_else(|| lemma_tok.tags.first().map(String::as_str))
        .unwrap_or("UNKNOWN");
    let Some(postag_tag) = postag_tok
        .tags
        .iter()
        .map(String::as_str)
        .find(|t| postag_select.is_match(t))
        .or_else(|| postag_tok.tags.first().map(String::as_str))
    else {
        return PostVerdict::Reject;
    };

    let resolved_lemma = if !new_lemma.is_empty() && !new_lemma.starts_with('_') {
        Some(new_lemma.to_owned())
    } else if lemma_tok.lemmas.len() == 1 {
        Some(lemma_tok.lemmas[0].clone())
    } else if let Some(lexicon) = ctx.lexicon {
        let readings = lexicon.readings(&lemma_tok.text);
        readings
            .iter()
            .find(|(l, t)| lemma_tok.lemmas.contains(l) && lemma_select.is_match(t))
            .or_else(|| readings.iter().find(|(_, t)| lemma_select.is_match(t)))
            .map(|(l, _)| l.clone())
            .or_else(|| lemma_tok.lemmas.first().cloned())
    } else {
        lemma_tok.lemmas.first().cloned()
    };
    let Some(lemma) = resolved_lemma else {
        return PostVerdict::Reject;
    };

    let target_postag = match postag_replace {
        Some(rep) => get_composite_postag(lemma_select, postag_select, lemma_tag, postag_tag, rep),
        None => postag_tag.to_owned(),
    };
    let Some(target_re) = compile_full(&target_postag) else {
        return keep_unchanged(ctx);
    };
    let forms = synthesizer.synthesize_matching(&lemma, &target_re);
    if forms.is_empty() {
        return keep_unchanged(ctx);
    }

    let new_suggestions = format_adv_synth_suggestions(&ctx.suggestions, &forms, lemma_tok, lang);
    PostVerdict::Keep {
        span: ctx.span,
        message: ctx.message,
        suggestions: new_suggestions,
        allow_empty_suggestions: false,
    }
}

fn format_adv_synth_suggestions(
    orig_suggestions: &[String],
    forms: &[String],
    lemma_tok: &Token,
    lang: FilterLang,
) -> Vec<String> {
    let is_cap = is_capitalized_word(&lemma_tok.text);
    let is_upper = is_all_uppercase(&lemma_tok.text);
    let mut new_suggestions = Vec::new();
    let mut placeholder_used = false;
    for orig in orig_suggestions {
        let has_placeholder = orig.contains("{suggestion}")
            || orig.contains("{Suggestion}")
            || orig.contains("{SUGGESTION}");
        if !has_placeholder {
            continue;
        }
        placeholder_used = true;
        for form in forms {
            let mut f = form.clone();
            if is_cap {
                f = capitalize_first(&f);
            }
            if is_upper {
                f = f.to_uppercase();
            }
            let replaced = orig
                .replace("{suggestion}", &f)
                .replace("{Suggestion}", &capitalize_first(&f))
                .replace("{SUGGESTION}", &f.to_uppercase());
            push_unique(&mut new_suggestions, &replaced);
        }
    }
    if !placeholder_used {
        for form in forms {
            push_unique(&mut new_suggestions, form);
        }
    }
    if lang == FilterLang::Es {
        for s in &mut new_suggestions {
            *s = adapt_spanish_suggestion(s);
        }
    }
    new_suggestions
}

type ConfusionEntry = (&'static str, Vec<&'static str>);

fn confusion_pairs() -> &'static HashMap<&'static str, ConfusionEntry> {
    static PAIRS: OnceLock<HashMap<&'static str, ConfusionEntry>> = OnceLock::new();
    PAIRS.get_or_init(|| {
        let mut map: HashMap<&'static str, ConfusionEntry> = HashMap::new();
        for raw in ES_CONFUSION_PAIRS.lines() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut parts = line.split(';');
            let (Some(word), Some(correction), Some(postag), None) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            map.entry(word)
                .and_modify(|entry| entry.1.push(postag))
                .or_insert_with(|| (correction, vec![postag]));
        }
        map
    })
}

fn has_diacritics(s: &str) -> bool {
    remove_diacritics(s) != s
}

fn strip_diacritic(c: char) -> Option<char> {
    Some(match c {
        'á' | 'à' | 'â' | 'ä' | 'ã' | 'å' => 'a',
        'Á' | 'À' | 'Â' | 'Ä' | 'Ã' | 'Å' => 'A',
        'é' | 'è' | 'ê' | 'ë' => 'e',
        'É' | 'È' | 'Ê' | 'Ë' => 'E',
        'í' | 'ì' | 'î' | 'ï' => 'i',
        'Í' | 'Ì' | 'Î' | 'Ï' => 'I',
        'ó' | 'ò' | 'ô' | 'ö' | 'õ' | 'ø' => 'o',
        'Ó' | 'Ò' | 'Ô' | 'Ö' | 'Õ' | 'Ø' => 'O',
        'ú' | 'ù' | 'û' | 'ü' => 'u',
        'Ú' | 'Ù' | 'Û' | 'Ü' => 'U',
        'ñ' => 'n',
        'Ñ' => 'N',
        'ç' => 'c',
        'Ç' => 'C',
        'ý' | 'ÿ' => 'y',
        'Ý' => 'Y',
        _ => return None,
    })
}

fn remove_diacritics(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if c.general_category() == GeneralCategory::NonspacingMark {
            continue;
        }
        out.push(strip_diacritic(c).unwrap_or(c));
    }
    out
}

fn desired_confusion_gn(tok: &Token) -> Option<&'static Regex> {
    struct GnPatterns {
        tok_ms: Arc<Regex>,
        tok_mp: Arc<Regex>,
        tok_fs: Arc<Regex>,
        tok_fp: Arc<Regex>,
        tok_cp: Arc<Regex>,
        tok_cs: Arc<Regex>,
        out_ms: Arc<Regex>,
        out_mp: Arc<Regex>,
        out_fs: Arc<Regex>,
        out_fp: Arc<Regex>,
        out_cp: Arc<Regex>,
        out_cs: Arc<Regex>,
    }
    static GN: OnceLock<GnPatterns> = OnceLock::new();
    let gn = GN.get_or_init(|| GnPatterns {
        tok_ms: compile_full(r"[NAPD].+MS.*|V.P..SM").expect("valid GN regex"),
        tok_mp: compile_full(r"[NAPD].+MP.*|V.P..PM").expect("valid GN regex"),
        tok_fs: compile_full(r"[NAPD].+FS.*|V.P..SF").expect("valid GN regex"),
        tok_fp: compile_full(r"[NAPD].+FP.*|V.P..PF").expect("valid GN regex"),
        tok_cp: compile_full(r"[NAPD].+CP.*|V.P..P.").expect("valid GN regex"),
        tok_cs: compile_full(r"[NAPD].+CS.*|V.P..S.").expect("valid GN regex"),
        out_ms: compile_full(r"NC[MC][SN]000|A..[MC][SN].|V.P..SM").expect("valid GN out"),
        out_mp: compile_full(r"NC[MC][PN]000|A..[MC][PN].|V.P..PM").expect("valid GN out"),
        out_fs: compile_full(r"NC[FC][SN]000|A..[FC][SN].|V.P..SF").expect("valid GN out"),
        out_fp: compile_full(r"NC[FC][PN]000|A..[FC][PN].|V.P..PF").expect("valid GN out"),
        out_cp: compile_full(r"NC[MFC][PN]000|A..[MFC][PN].|V.P..P.").expect("valid GN out"),
        out_cs: compile_full(r"NC[MFC][SN]000|A..[MFC][SN].|V.P..S.").expect("valid GN out"),
    });
    let has = |re: &Regex| tok.tags.iter().any(|t| re.is_match(t));
    if has(&gn.tok_ms) {
        Some(&*gn.out_ms)
    } else if has(&gn.tok_mp) {
        Some(&*gn.out_mp)
    } else if has(&gn.tok_fs) {
        Some(&*gn.out_fs)
    } else if has(&gn.tok_fp) {
        Some(&*gn.out_fp)
    } else if has(&gn.tok_cp) {
        Some(&*gn.out_cp)
    } else if has(&gn.tok_cs) {
        Some(&*gn.out_cs)
    } else {
        None
    }
}

fn eval_confusion_check(
    ctx: PostFilterCtx<'_>,
    form_arg: &str,
    postag: &Regex,
    gender_number_from: Option<usize>,
) -> PostVerdict {
    let Some(form) = resolve_arg(form_arg, ctx.tokens, ctx.lasts) else {
        return PostVerdict::Reject;
    };
    let all_upper = is_all_uppercase(form);
    let cap = is_capitalized_word(form);
    let lower = form.to_lowercase();

    let pat_toks = &ctx.tokens[ctx.match_start..ctx.match_end];
    let desired_gn = if let Some(gn_from) = gender_number_from {
        let Some(gn_tok) = gn_from.checked_sub(1).and_then(|i| pat_toks.get(i)) else {
            return PostVerdict::Reject;
        };
        let Some(gn_re) = desired_confusion_gn(gn_tok) else {
            return PostVerdict::Reject;
        };
        Some(gn_re)
    } else {
        None
    };

    let Some(&(correction, ref entry_tags)) = confusion_pairs().get(lower.as_str()) else {
        return PostVerdict::Reject;
    };
    if !entry_tags.iter().any(|t| postag.is_match(t)) {
        return PostVerdict::Reject;
    }
    if let Some(gn_re) = desired_gn {
        let Some(first_tag) = entry_tags.first() else {
            return PostVerdict::Reject;
        };
        if !gn_re.is_match(first_tag) {
            return PostVerdict::Reject;
        }
    }

    let message = if !has_diacritics(correction) || has_diacritics(&lower) {
        ctx.message
            .replace("se escribe con tilde", "se escribe de otra manera")
    } else {
        ctx.message
    };

    let mut rep = correction.to_owned();
    if all_upper {
        rep = rep.to_uppercase();
    }
    if cap {
        rep = capitalize_first(&rep);
    }
    let sugg = ctx.suggestions.first().map_or_else(
        || rep.clone(),
        |tmpl| {
            tmpl.replace("{suggestion}", &rep)
                .replace("{Suggestion}", &capitalize_first(&rep))
                .replace("{SUGGESTION}", &rep.to_uppercase())
        },
    );

    PostVerdict::Keep {
        span: ctx.span,
        message,
        suggestions: vec![sugg],
        allow_empty_suggestions: false,
    }
}

fn equal_without_diacritics(a: &str, b: &str) -> bool {
    fold_case(&remove_diacritics(a)).eq(fold_case(&remove_diacritics(b)))
}

/// Generate Spanish accent/tilde variants of `lower`: unaccented base, single acute vowels, `u->ü`,
/// single `n->ñ`, and `n->ñ` + one acute vowel.
fn diacritic_variants(lower: &str) -> Vec<String> {
    let base = remove_diacritics(lower);
    let chars: Vec<char> = base.chars().collect();
    let mut out = Vec::new();
    push_unique(&mut out, &base);
    let alt_for = |c: char| -> Option<&'static [char]> {
        Some(match c {
            'a' => &['á', 'à'],
            'e' => &['é', 'è'],
            'i' => &['í', 'ì'],
            'o' => &['ó', 'ò'],
            'u' => &['ú', 'ü'],
            'n' => &['ñ'],
            _ => return None,
        })
    };
    for (i, &c) in chars.iter().enumerate() {
        if let Some(alts) = alt_for(c) {
            for &a in alts {
                let mut v = chars.clone();
                v[i] = a;
                let cand: String = v.iter().collect();
                push_unique(&mut out, &cand);
            }
        }
    }
    for (ni, &nc) in chars.iter().enumerate() {
        if nc != 'n' {
            continue;
        }
        for (vi, &vc) in chars.iter().enumerate() {
            if let Some(acute) = match vc {
                'a' => Some('á'),
                'e' => Some('é'),
                'i' => Some('í'),
                'o' => Some('ó'),
                'u' => Some('ú'),
                _ => None,
            } {
                let mut v = chars.clone();
                v[ni] = 'ñ';
                v[vi] = acute;
                let cand: String = v.iter().collect();
                push_unique(&mut out, &cand);
            }
        }
    }
    out
}

fn find_es_candidates(wrong_word: &str, is_diacritics: bool, lexicon: &dyn Lexicon) -> Vec<String> {
    let lower = wrong_word.to_lowercase();
    if is_diacritics {
        return diacritic_variants(&lower)
            .into_iter()
            .filter(|c| c != wrong_word)
            .collect();
    }

    let mut out = Vec::new();
    for v in diacritic_variants(&lower) {
        push_unique(&mut out, &v);
    }

    if let Some(similar) = lexicon.similar_words(&lower) {
        for cand in similar {
            push_unique(&mut out, &cand);
        }
    }

    let alphabet: Vec<char> = lexicon.spell_alphabet().chars().collect();
    for c in crate::spell::edits1(&lower, &alphabet) {
        if lexicon.is_known(&c) {
            push_unique(&mut out, &c);
        } else {
            let cap = capitalize_first(&c);
            if lexicon.is_known(&cap) {
                push_unique(&mut out, &cap);
            }
        }
    }

    // Common 2-char Spanish digraph swaps not covered in one single-char edit.
    for (from, to) in [("ll", "y"), ("y", "ll"), ("qu", "c"), ("c", "qu")] {
        for (idx, _) in lower.match_indices(from) {
            let mut swapped = String::with_capacity(lower.len());
            swapped.push_str(&lower[..idx]);
            swapped.push_str(to);
            swapped.push_str(&lower[idx + from.len()..]);
            if lexicon.is_known(&swapped) {
                push_unique(&mut out, &swapped);
            }
        }
    }

    // Apostrophe/backtick expressions (`L’Alcoia` -> `L'Alcoià`, `O’neill` -> `O'Neill`).
    let normalized_quote = lower.replace(['’', '´', '`'], "'");
    if normalized_quote != lower {
        for v in diacritic_variants(&normalized_quote) {
            push_unique(&mut out, &v);
        }
    }
    if let Some((prefix, tail)) = normalized_quote.split_once('\'') {
        if !prefix.is_empty() && !tail.is_empty() {
            for cand_tail in diacritic_variants(tail)
                .into_iter()
                .chain(crate::spell::edits1(tail, &alphabet))
            {
                let combined_lower = format!("{prefix}'{cand_tail}");
                let combined_title = format!("{prefix}'{}", capitalize_first(&cand_tail));
                let combined_both_cap = format!(
                    "{}'{}",
                    capitalize_first(prefix),
                    capitalize_first(&cand_tail)
                );
                for variant in [combined_lower, combined_title, combined_both_cap] {
                    if lexicon.is_known(&variant) {
                        push_unique(&mut out, &variant);
                    }
                }
            }
        }
    }

    out
}

#[allow(
    clippy::too_many_arguments,
    reason = "all compiled fields of Spanish FindSuggestionsFilter"
)]
fn eval_find_suggestions(
    ctx: PostFilterCtx<'_>,
    word_from: &str,
    desired_postag: &Regex,
    priority_postag: Option<&Regex>,
    remove_suggestions_re: Option<&Regex>,
    suppress_match: bool,
    is_diacritics: bool,
) -> PostVerdict {
    let Some(lexicon) = ctx.lexicon else {
        return PostVerdict::Reject;
    };
    let pat_toks = &ctx.tokens[ctx.match_start..ctx.match_end];
    let wrong_word = if word_from == "inmarker" {
        ctx.text
            .get(ctx.span.start..ctx.span.end)
            .unwrap_or_default()
            .replace(' ', "")
    } else if let Some(idx) = resolve_position(word_from, pat_toks, ctx.span) {
        pat_toks[idx].text.clone()
    } else {
        return PostVerdict::Reject;
    };

    if is_diacritics
        && lexicon
            .word_tags(&wrong_word)
            .iter()
            .any(|t| desired_postag.is_match(t))
    {
        return PostVerdict::Reject;
    }

    let is_cap = is_capitalized_word(&wrong_word);
    let is_upper = is_all_uppercase(&wrong_word);

    let candidates = find_es_candidates(&wrong_word, is_diacritics, lexicon);
    let mut found: Vec<String> = Vec::new();
    let mut priority_pos = 0;

    for cand in candidates {
        if found.len() >= MAX_FIND_CANDIDATES {
            break;
        }
        if cand == wrong_word {
            continue;
        }
        if is_diacritics && !equal_without_diacritics(&cand, &wrong_word) {
            continue;
        }
        if remove_suggestions_re.is_some_and(|re| re.is_match(&cand)) {
            continue;
        }
        let tags = lexicon.word_tags(&cand);
        if !tags.iter().any(|t| desired_postag.is_match(t)) {
            continue;
        }
        if found.contains(&cand) || found.contains(&cand.to_lowercase()) {
            continue;
        }
        let mut display = cand;
        if is_upper {
            display = display.to_uppercase();
        }
        if is_cap {
            display = capitalize_first(&display);
        }
        if priority_postag.is_some_and(|re| tags.iter().any(|t| re.is_match(t))) {
            found.insert(priority_pos, display);
            priority_pos += 1;
        } else {
            found.push(display);
        }
    }

    let has_non_placeholder = ctx
        .suggestions
        .iter()
        .any(|s| !s.to_lowercase().contains("{suggestion}"));
    if is_diacritics && found.is_empty() && !has_non_placeholder {
        return PostVerdict::Reject;
    }
    if suppress_match && found.is_empty() && !has_non_placeholder {
        return PostVerdict::Reject;
    }

    let out = format_find_suggestions(
        &ctx.suggestions,
        found,
        ctx.text
            .get(ctx.span.start..ctx.span.end)
            .unwrap_or_default(),
    );

    if out.is_empty() {
        PostVerdict::Reject
    } else {
        PostVerdict::Keep {
            span: ctx.span,
            message: ctx.message,
            suggestions: out,
            allow_empty_suggestions: false,
        }
    }
}

fn format_find_suggestions(
    orig_suggestions: &[String],
    found: Vec<String>,
    orig_error: &str,
) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut placeholder_used = false;
    for orig in orig_suggestions {
        let has_placeholder = orig.contains("{suggestion}")
            || orig.contains("{Suggestion}")
            || orig.contains("{SUGGESTION}");
        if has_placeholder {
            placeholder_used = true;
            for cand in &found {
                if out.len() >= MAX_FIND_SUGGESTIONS {
                    break;
                }
                let formatted = if orig.contains("{suggestion}") {
                    if out.contains(cand) {
                        continue;
                    }
                    orig.replace("{suggestion}", cand)
                } else if orig.contains("{Suggestion}") {
                    let cap_cand = capitalize_first(cand);
                    if out.contains(&cap_cand) {
                        continue;
                    }
                    orig.replace("{Suggestion}", &cap_cand)
                } else {
                    let up_cand = cand.to_uppercase();
                    if out.contains(&up_cand) {
                        continue;
                    }
                    orig.replace("{SUGGESTION}", &up_cand)
                };
                push_unique(&mut out, &formatted);
            }
        } else {
            push_unique(&mut out, orig);
        }
    }

    if !placeholder_used {
        for cand in found {
            if out.len() >= MAX_FIND_SUGGESTIONS {
                break;
            }
            push_unique(&mut out, &cand);
        }
    }

    out.retain(|s| s != orig_error);
    out
}

const PAF_MAX_LEVELS: usize = 4;
const SEEN_MS: u8 = 1 << 0;
const SEEN_FS: u8 = 1 << 1;
const SEEN_MP: u8 = 1 << 2;
const SEEN_FP: u8 = 1 << 3;

struct PafPatterns {
    nom: Arc<Regex>,
    nom_ms: Arc<Regex>,
    nom_fs: Arc<Regex>,
    nom_mp: Arc<Regex>,
    nom_mn: Arc<Regex>,
    nom_fp: Arc<Regex>,
    nom_cs: Arc<Regex>,
    nom_cp: Arc<Regex>,
    nom_det: Arc<Regex>,
    gn_any: Arc<Regex>,
    gn_dis_ms: Arc<Regex>,
    gn_dis_fs: Arc<Regex>,
    gn_dis_mp: Arc<Regex>,
    gn_dis_fp: Arc<Regex>,
    gn_dis_cs: Arc<Regex>,
    gn_dis_cp: Arc<Regex>,
    det: Arc<Regex>,
    det_cs: Arc<Regex>,
    det_ms: Arc<Regex>,
    det_fs: Arc<Regex>,
    det_mp: Arc<Regex>,
    det_fp: Arc<Regex>,
    gn_ms: Arc<Regex>,
    gn_fs: Arc<Regex>,
    gn_mp: Arc<Regex>,
    gn_fp: Arc<Regex>,
    gn_cp: Arc<Regex>,
    gn_cs: Arc<Regex>,
    adjectiu: Arc<Regex>,
    adjectiu_ms: Arc<Regex>,
    adjectiu_fs: Arc<Regex>,
    adjectiu_mp: Arc<Regex>,
    adjectiu_fp: Arc<Regex>,
    adjectiu_cp: Arc<Regex>,
    adjectiu_cs: Arc<Regex>,
    adjectiu_s: Arc<Regex>,
    adjectiu_p: Arc<Regex>,
    adverbi: Arc<Regex>,
    conjuncio: Arc<Regex>,
    puntuacio: Arc<Regex>,
    loc_adv: Arc<Regex>,
    adverbis_acceptats: Arc<Regex>,
    coordinacio_ioni: Arc<Regex>,
    keep_count: Arc<Regex>,
    keep_count2: Arc<Regex>,
    stop_count: Arc<Regex>,
    preposicions: Arc<Regex>,
    preposicio_canvi_nivell: Arc<Regex>,
    verb: Arc<Regex>,
    gv: Arc<Regex>,
    synth_cp: Arc<Regex>,
    synth_cs: Arc<Regex>,
    synth_p: Arc<Regex>,
    synth_ms: Arc<Regex>,
    synth_fs: Arc<Regex>,
    synth_mp: Arc<Regex>,
    synth_fp: Arc<Regex>,
}

fn paf_patterns() -> &'static PafPatterns {
    static PATS: OnceLock<PafPatterns> = OnceLock::new();
    PATS.get_or_init(|| {
        let c = |pat: &str| compile_full(pat).expect("valid static PAF regex");
        PafPatterns {
            nom: c("N.*"),
            nom_ms: c("N.MS.*|PI0MS000"),
            nom_fs: c("N.FS.*|PI0FS000"),
            nom_mp: c("N.MP.*"),
            nom_mn: c("N.MN.*"),
            nom_fp: c("N.FP.*"),
            nom_cs: c("N.CS.*"),
            nom_cp: c("N.CP.*"),
            nom_det: c("N.*|D[NDA0I].*|PI0[MF]S000"),
            gn_any: c("_GN_.*"),
            gn_dis_ms: c("_GN_MS"),
            gn_dis_fs: c("_GN_FS"),
            gn_dis_mp: c("_GN_MP"),
            gn_dis_fp: c("_GN_FP"),
            gn_dis_cs: c("_GN_[MF]S"),
            gn_dis_cp: c("_GN_[MF]P"),
            det: c("D[NDA0IP].*"),
            det_cs: c("D[NDA0IP]0CS0"),
            det_ms: c("D[NDA0IP]0MS0"),
            det_fs: c("D[NDA0IP]0FS0"),
            det_mp: c("D[NDA0IP]0MP0"),
            det_fp: c("D[NDA0IP]0FP0"),
            gn_ms: c("N.[MC][SN].*|A..[MC][SN].*|V.P..SM.?|PX.MS.*|D[NDA0I]0MS0|PI0MS000"),
            gn_fs: c("N.[FC][SN].*|A..[FC][SN].*|V.P..SF.?|PX.FS.*|D[NDA0I]0FS0|PI0FS000"),
            gn_mp: c("N.[MC][PN].*|A..[MC][PN].*|V.P..PM.?|PX.MP.*|D[NDA0I]0MP0"),
            gn_fp: c("N.[FC][PN].*|A..[FC][PN].*|V.P..PF.?|PX.FP.*|D[NDA0I]0FP0"),
            gn_cp: c("N.[FMC][PN].*|A..[FMC][PN].*|D[NDA0I]0[FM]P0"),
            gn_cs: c("N.[FMC][SN].*|A..[FMC][SN].*|D[NDA0I]0[FM]S0|PI0[MFC]S000"),
            adjectiu: c("AQ.*|V.P.*|PX.*|.*LOC_ADJ.*"),
            adjectiu_ms: c("A..[MC][SN].*|V.P..SM.?|PX.MS.*"),
            adjectiu_fs: c("A..[FC][SN].*|V.P..SF.?|PX.FS.*"),
            adjectiu_mp: c("A..[MC][PN].*|V.P..PM.?|PX.MP.*"),
            adjectiu_fp: c("A..[FC][PN].*|V.P..PF.?|PX.FP.*"),
            adjectiu_cp: c("A..C[PN].*"),
            adjectiu_cs: c("A..C[SN].*"),
            adjectiu_s: c("A...[SN].*|V.P..S..?|PX..S.*"),
            adjectiu_p: c("A...[PN].*|V.P..P..?|PX..P.*"),
            adverbi: c("R.|.*LOC_ADV.*"),
            conjuncio: c("C.|.*LOC_CONJ.*"),
            puntuacio: c("_PUNCT"),
            loc_adv: c(".*LOC_ADV.*"),
            adverbis_acceptats: c("RG_before"),
            coordinacio_ioni: c("y|e|o|u|ni"),
            keep_count: c("A.*|N.*|D[NAIDP].*|SPS.*|SP:DA|.*LOC_ADV.*|V.P.*|_PUNCT.*|.*LOC_ADJ.*|PX.*|PI0.S000|UNKNOWN|V.N.{4}"),
            keep_count2: c(",|y|e|o|ni|u"),
            stop_count: c(";|lo"),
            preposicions: c("SP.*"),
            preposicio_canvi_nivell: c("de|del|en|sobre|a|entre|por|con|sin|contra|para"),
            verb: c("V.[^P].*|_GV_"),
            gv: c("_GV_"),
            synth_cp: c("A..CP."),
            synth_cs: c("A..CS."),
            synth_p: c("A...P.|V.P..P.|PX..P.*"),
            synth_ms: c("A..MS.|V.P..SM|PX.MS.*"),
            synth_fs: c("A..FS.|V.P..SF|PX.FS.*"),
            synth_mp: c("A..MP.|V.P..PM|PX.MP.*"),
            synth_fp: c("A..FP.|V.P..PF|PX.FP.*"),
        }
    })
}

fn paf_match_postag(tok: &Token, re: &Regex) -> bool {
    if tok.tags.is_empty() {
        re.is_match("UNKNOWN")
    } else {
        tok.tags.iter().any(|t| re.is_match(t))
    }
}

#[derive(Default)]
struct PafApparitions {
    adverb: bool,
    conjunction: bool,
    punctuation: bool,
}

impl PafApparitions {
    fn reset(&mut self) {
        self.adverb = false;
        self.conjunction = false;
        self.punctuation = false;
    }

    fn keep_counting(&self, tok: &Token, p: &PafPatterns) -> bool {
        let seen = u8::from(self.adverb) + u8::from(self.conjunction) + u8::from(self.punctuation);
        if seen >= 2 || (self.punctuation && paf_match_postag(tok, &p.puntuacio)) {
            return false;
        }
        (paf_match_postag(tok, &p.keep_count)
            || p.keep_count2.is_match(&tok.text)
            || paf_match_postag(tok, &p.adverbis_acceptats))
            && !p.stop_count.is_match(&tok.text)
            && (!paf_match_postag(tok, &p.gv) || paf_match_postag(tok, &p.gn_any))
    }

    fn update(&mut self, tok: &Token, p: &PafPatterns) {
        if paf_match_postag(tok, &p.nom) || paf_match_postag(tok, &p.adjectiu) {
            self.reset();
            return;
        }
        self.adverb |= paf_match_postag(tok, &p.adverbi);
        self.conjunction |= paf_match_postag(tok, &p.conjuncio);
        self.punctuation |= paf_match_postag(tok, &p.puntuacio) || tok.text == ",";
    }
}

#[derive(Default)]
struct PafCounts {
    nom: [i32; PAF_MAX_LEVELS],
    ms: [i32; PAF_MAX_LEVELS],
    fs: [i32; PAF_MAX_LEVELS],
    mp: [i32; PAF_MAX_LEVELS],
    mn: [i32; PAF_MAX_LEVELS],
    fp: [i32; PAF_MAX_LEVELS],
    cs: [i32; PAF_MAX_LEVELS],
    cp: [i32; PAF_MAX_LEVELS],
    dms: [i32; PAF_MAX_LEVELS],
    dfs: [i32; PAF_MAX_LEVELS],
    dmp: [i32; PAF_MAX_LEVELS],
    dfp: [i32; PAF_MAX_LEVELS],
    gn: [i32; PAF_MAX_LEVELS],
    det: [i32; PAF_MAX_LEVELS],
    level: usize,
    seen_mask: u8,
}

struct PafLevelVerdict {
    is_plural: bool,
    more_than_one_noun: bool,
    level: usize,
}

fn paf_record_nominal(
    c: &mut PafCounts,
    sent: &[Token],
    idx: usize,
    prev_is_noun: &mut bool,
    p: &PafPatterns,
) {
    let t = &sent[idx];
    let lvl = c.level;
    if !*prev_is_noun {
        if paf_match_postag(t, &p.nom)
            || (idx > 1
                && !paf_match_postag(t, &p.nom)
                && paf_match_postag(t, &p.adjectiu)
                && paf_match_postag(&sent[idx - 1], &p.det))
        {
            if paf_match_postag(t, &p.gn_dis_ms) {
                c.ms[lvl] += 1;
                c.seen_mask |= SEEN_MS;
            }
            if paf_match_postag(t, &p.gn_dis_fs) {
                c.fs[lvl] += 1;
                c.seen_mask |= SEEN_FS;
            }
            if paf_match_postag(t, &p.gn_dis_mp) {
                c.mp[lvl] += 1;
                c.seen_mask |= SEEN_MP;
            }
            if paf_match_postag(t, &p.gn_dis_fp) {
                c.fp[lvl] += 1;
                c.seen_mask |= SEEN_FP;
            }
        }
        if !paf_match_postag(t, &p.gn_any) {
            if paf_match_postag(t, &p.nom_ms) {
                c.ms[lvl] += 1;
                c.seen_mask |= SEEN_MS;
            } else if paf_match_postag(t, &p.nom_fs) {
                c.fs[lvl] += 1;
                c.seen_mask |= SEEN_FS;
            } else if paf_match_postag(t, &p.nom_mp) {
                c.mp[lvl] += 1;
                c.seen_mask |= SEEN_MP;
            } else if paf_match_postag(t, &p.nom_mn) {
                c.mn[lvl] += 1;
                c.seen_mask |= SEEN_MS | SEEN_MP;
            } else if paf_match_postag(t, &p.nom_fp) {
                c.fp[lvl] += 1;
                c.seen_mask |= SEEN_FP;
            } else if paf_match_postag(t, &p.nom_cs) {
                c.cs[lvl] += 1;
                c.seen_mask |= SEEN_MS | SEEN_FS;
            } else if paf_match_postag(t, &p.nom_cp) {
                c.cp[lvl] += 1;
                c.seen_mask |= SEEN_MP | SEEN_FP;
            }
        }
    }
    if paf_match_postag(t, &p.nom) {
        c.nom[lvl] += 1;
        *prev_is_noun = true;
    } else {
        *prev_is_noun = false;
    }
}

fn paf_scan_backward(sent: &[Token], pos: usize, p: &PafPatterns) -> PafCounts {
    let mut c = PafCounts::default();
    let mut prev_is_noun = false;
    let mut app = PafApparitions::default();
    let mut i = 1usize;

    while pos > i && app.keep_counting(&sent[pos - i], p) && c.level < PAF_MAX_LEVELS {
        let idx = pos - i;
        let t = &sent[idx];
        let lvl = c.level;
        paf_record_nominal(&mut c, sent, idx, &mut prev_is_noun, p);
        if paf_match_postag(t, &p.det_cs) {
            if paf_match_postag(&sent[idx + 1], &p.nom_ms) {
                c.dms[lvl] += 1;
                c.seen_mask |= SEEN_MS;
            }
            if paf_match_postag(&sent[idx + 1], &p.nom_fs) {
                c.dfs[lvl] += 1;
                c.seen_mask |= SEEN_FS;
            }
        }
        if !paf_match_postag(t, &p.adverbi) {
            if paf_match_postag(t, &p.det_ms) {
                c.dms[lvl] += 1;
                c.seen_mask |= SEEN_MS;
            }
            if paf_match_postag(t, &p.det_fs) {
                c.dfs[lvl] += 1;
                c.seen_mask |= SEEN_FS;
            }
            if paf_match_postag(t, &p.det_mp) {
                c.dmp[lvl] += 1;
                c.seen_mask |= SEEN_MP;
            }
            if paf_match_postag(t, &p.det_fp) {
                c.dfp[lvl] += 1;
                c.seen_mask |= SEEN_FP;
            }
        }
        if p.preposicio_canvi_nivell.is_match(&t.text)
            && !p.coordinacio_ioni.is_match(&sent[idx - 1].text)
            && !paf_match_postag(&sent[idx + 1], &p.adverbi)
        {
            c.level += 1;
        }
        if c.level > 0 && p.coordinacio_ioni.is_match(&t.text) {
            for j in 1..4usize {
                if idx <= j {
                    break;
                }
                let tj = &sent[idx - j];
                if !(paf_match_postag(tj, &p.keep_count)
                    || p.keep_count2.is_match(&tj.text)
                    || paf_match_postag(tj, &p.adverbis_acceptats))
                    || p.stop_count.is_match(&tj.text)
                {
                    break;
                }
                if paf_match_postag(tj, &p.preposicions) {
                    i += j;
                    break;
                }
            }
        }
        app.update(&sent[pos - i], p);
        i += 1;
    }
    c
}

fn paf_analyze_levels(
    c: &mut PafCounts,
    sent: &[Token],
    pos: usize,
    p: &PafPatterns,
) -> Option<PafLevelVerdict> {
    let level = (c.level + 1).min(PAF_MAX_LEVELS);
    c.level = level;
    let adj_tok = &sent[pos];
    let target_masc_pl = paf_match_postag(adj_tok, &p.adjectiu_mp);
    let target_fem_pl = paf_match_postag(adj_tok, &p.adjectiu_fp);

    let mut total_gn = 0;
    let mut total_det = 0;
    let mut is_plural = true;
    let mut more_than_one_noun = false;

    for k in 0..level {
        c.gn[k] = c.ms[k] + c.fs[k] + c.mp[k] + c.fp[k] + c.cs[k] + c.cp[k] + c.mn[k];
        c.det[k] = c.dms[k] + c.dfs[k] + c.dmp[k] + c.dfp[k];
        total_gn += c.gn[k];
        total_det += c.det[k];

        if target_masc_pl
            && (c.gn[k] > 1 || c.det[k] > 1)
            && (c.ms[k] + c.mn[k] + c.mp[k] + c.cs[k] + c.cp[k] + c.dms[k] + c.dmp[k]) > 0
            && (c.fs[k] + c.fp[k]) <= c.nom[k]
        {
            return None;
        }
        if target_fem_pl && (c.gn[k] > 1 || c.det[k] > 1) {
            let masc = c.ms[k] + c.mp[k] + c.mn[k] + c.dms[k] + c.dmp[k];
            if masc == 0 || (c.nom[k] > 0 && (c.fs[k] + c.fp[k]) >= c.nom[k]) {
                return None;
            }
        }
        if c.gn[k] + c.det[k] > 0 {
            is_plural = is_plural && c.det[k] > 1;
            more_than_one_noun = more_than_one_noun || c.gn[k] > 1;
        }
    }

    is_plural =
        is_plural || (pos > 2 && (c.mp[0] + c.fp[0] + c.cp[0] > 0) && sent[pos - 2].text == ",");
    if total_gn == 0 && total_det == 0 {
        return None;
    }
    Some(PafLevelVerdict {
        is_plural,
        more_than_one_noun,
        level,
    })
}

fn paf_select_patterns(
    adj_tok: &Token,
    p: &'static PafPatterns,
) -> Option<(&'static Regex, &'static Regex, &'static Regex)> {
    if paf_match_postag(adj_tok, &p.adjectiu_cs) {
        Some((&p.gn_cs, &p.gn_dis_cs, &p.adjectiu_s))
    } else if paf_match_postag(adj_tok, &p.adjectiu_cp) {
        Some((&p.gn_cp, &p.gn_dis_cp, &p.adjectiu_p))
    } else if paf_match_postag(adj_tok, &p.adjectiu_ms) {
        Some((&p.gn_ms, &p.gn_dis_ms, &p.adjectiu_ms))
    } else if paf_match_postag(adj_tok, &p.adjectiu_fs) {
        Some((&p.gn_fs, &p.gn_dis_fs, &p.adjectiu_fs))
    } else if paf_match_postag(adj_tok, &p.adjectiu_mp) {
        Some((&p.gn_mp, &p.gn_dis_mp, &p.adjectiu_mp))
    } else if paf_match_postag(adj_tok, &p.adjectiu_fp) {
        Some((&p.gn_fp, &p.gn_dis_fp, &p.adjectiu_fp))
    } else {
        None
    }
}

fn paf_passes_context_guards(
    sent: &[Token],
    pos: usize,
    pats: (&Regex, &Regex, &Regex),
    verdict: &PafLevelVerdict,
    p: &PafPatterns,
) -> bool {
    let (pat_gn, pat_gn_dis, pat_adj) = pats;

    // Pass 4: reject if nearest nominal/determiner agrees with the postponed adjective.
    let mut i = 1usize;
    let mut keep_going = true;
    while pos > i && keep_going {
        let t = &sent[pos - i];
        if paf_match_postag(t, &p.nom_det) && paf_match_postag(t, pat_gn_dis) {
            return false;
        }
        if !paf_match_postag(t, &p.gn_any) && paf_match_postag(t, pat_gn) {
            return false;
        }
        keep_going = !paf_match_postag(t, &p.nom_det);
        i += 1;
    }

    // Pass 5: immediate predecessor must be a disagreeing noun/adjective or pre-adverbial modifier.
    let prev1 = &sent[pos - 1];
    let immediate_ok = (paf_match_postag(prev1, &p.nom) && !paf_match_postag(prev1, pat_gn))
        || (paf_match_postag(prev1, &p.adjectiu) && !paf_match_postag(prev1, pat_gn_dis))
        || (paf_match_postag(prev1, &p.adjectiu) && !paf_match_postag(prev1, pat_adj))
        || (pos > 2
            && paf_match_postag(prev1, &p.adverbis_acceptats)
            && !paf_match_postag(&sent[pos - 2], &p.verb)
            && !paf_match_postag(&sent[pos - 2], &p.preposicions))
        || (pos > 3
            && paf_match_postag(prev1, &p.loc_adv)
            && paf_match_postag(&sent[pos - 2], &p.loc_adv)
            && !paf_match_postag(&sent[pos - 3], &p.verb)
            && !paf_match_postag(&sent[pos - 3], &p.preposicions));
    if !immediate_ok {
        return false;
    }

    // Pass 6: distant agreement check unless coordinated plural targets a singular adjective.
    if !(verdict.is_plural && paf_match_postag(&sent[pos], &p.adjectiu_s)) {
        let mut i = 1usize;
        let mut app = PafApparitions::default();
        while pos > i && app.keep_counting(&sent[pos - i], p) && (verdict.level > 1 || i < 4) {
            let t = &sent[pos - i];
            if !paf_match_postag(t, &p.gn_any)
                && paf_match_postag(t, &p.nom_det)
                && paf_match_postag(t, pat_gn)
            {
                return false;
            }
            if paf_match_postag(t, pat_gn_dis) {
                return false;
            }
            app.update(t, p);
            i += 1;
        }
    }
    true
}

fn paf_resolve_lemma_for_tag(
    tok: &Token,
    tag_re: &Regex,
    lexicon: Option<&dyn Lexicon>,
) -> Option<String> {
    if !paf_match_postag(tok, tag_re) {
        return None;
    }
    if tok.lemmas.len() == 1 {
        return Some(tok.lemmas[0].clone());
    }
    if let Some(lexicon) = lexicon {
        let readings = lexicon.readings(&tok.text);
        if let Some((lemma, _)) = readings
            .iter()
            .find(|(l, t)| tok.lemmas.contains(l) && tag_re.is_match(t))
            .or_else(|| readings.iter().find(|(_, t)| tag_re.is_match(t)))
        {
            return Some(lemma.clone());
        }
    }
    tok.lemmas.first().cloned()
}

fn paf_synthesize(
    adj_tok: &Token,
    lexicon: Option<&dyn Lexicon>,
    synth: &dyn Synthesizer,
    counts: &PafCounts,
    verdict: &PafLevelVerdict,
    p: &PafPatterns,
) -> Vec<String> {
    let mut raw = Vec::new();
    if let Some(lemma) = paf_resolve_lemma_for_tag(adj_tok, &p.adjectiu_cs, lexicon) {
        raw.extend(synth.synthesize_matching(&lemma, &p.synth_cp));
    }
    if raw.is_empty() {
        if let Some(lemma) = paf_resolve_lemma_for_tag(adj_tok, &p.adjectiu_cp, lexicon) {
            raw.extend(synth.synthesize_matching(&lemma, &p.synth_cs));
        }
    }
    if raw.is_empty() && verdict.is_plural {
        if let Some(lemma) = paf_resolve_lemma_for_tag(adj_tok, &p.adjectiu_p, lexicon) {
            raw.extend(synth.synthesize_matching(&lemma, &p.synth_p));
        }
    }
    if raw.is_empty() {
        if let Some(lemma) = paf_resolve_lemma_for_tag(adj_tok, &p.adjectiu, lexicon) {
            let has = |bit: u8| counts.seen_mask & bit != 0;
            if has(SEEN_MS) && !verdict.is_plural {
                raw.extend(synth.synthesize_matching(&lemma, &p.synth_ms));
            }
            if has(SEEN_FS) && !verdict.is_plural {
                raw.extend(synth.synthesize_matching(&lemma, &p.synth_fs));
            }
            if has(SEEN_MP) {
                raw.extend(synth.synthesize_matching(&lemma, &p.synth_mp));
            }
            if has(SEEN_FP) {
                raw.extend(synth.synthesize_matching(&lemma, &p.synth_fp));
            }
            if has(SEEN_MS) && (verdict.is_plural || verdict.more_than_one_noun) {
                raw.extend(synth.synthesize_matching(&lemma, &p.synth_mp));
            }
            if has(SEEN_FS) && !has(SEEN_MS) && (verdict.is_plural || verdict.more_than_one_noun) {
                raw.extend(synth.synthesize_matching(&lemma, &p.synth_fp));
            }
        }
    }
    let lower_tok = adj_tok.text.to_lowercase();
    raw.retain(|s| s != &lower_tok);
    raw
}

fn eval_postponed_adj_concordance(ctx: PostFilterCtx<'_>, add_comma: bool) -> PostVerdict {
    let Some(synthesizer) = ctx.synthesizer else {
        return PostVerdict::Reject;
    };
    let sent = &ctx.tokens[ctx.sentence_start..ctx.sentence_end];
    let pos = ctx.match_start.saturating_sub(ctx.sentence_start);
    if pos == 0 || pos >= sent.len() {
        return PostVerdict::Reject;
    }

    let p = paf_patterns();
    let mut counts = paf_scan_backward(sent, pos, p);
    let Some(verdict) = paf_analyze_levels(&mut counts, sent, pos, p) else {
        return PostVerdict::Reject;
    };
    let Some(pats) = paf_select_patterns(&sent[pos], p) else {
        return PostVerdict::Reject;
    };
    if !paf_passes_context_guards(sent, pos, pats, &verdict, p) {
        return PostVerdict::Reject;
    }

    let raw = paf_synthesize(&sent[pos], ctx.lexicon, synthesizer, &counts, &verdict, p);
    if raw.is_empty() {
        return PostVerdict::Reject;
    }

    let mut suggestions = Vec::new();
    let mut span = ctx.span;
    if add_comma {
        push_unique(&mut suggestions, &format!(", {}", sent[pos].text));
        for s in raw {
            push_unique(&mut suggestions, &format!(" {s}"));
        }
        if let Some((prev, _)) = ctx
            .text
            .get(..span.start)
            .and_then(|head| head.char_indices().next_back())
        {
            span.start = prev;
        }
    } else {
        for s in raw {
            push_unique(&mut suggestions, &s);
        }
    }

    PostVerdict::Keep {
        span,
        message: ctx.message,
        suggestions,
        allow_empty_suggestions: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    struct FakeLexicon {
        words: BTreeMap<String, Vec<(String, String)>>,
        similar: BTreeMap<String, Vec<String>>,
        alphabet: &'static str,
    }

    impl FakeLexicon {
        fn new(entries: &[(&str, &str, &str)], alphabet: &'static str) -> Self {
            let mut words: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
            for &(word, lemma, tag) in entries {
                words
                    .entry(word.to_owned())
                    .or_default()
                    .push((lemma.to_owned(), tag.to_owned()));
            }
            Self {
                words,
                similar: BTreeMap::new(),
                alphabet,
            }
        }
    }

    impl Lexicon for FakeLexicon {
        fn word_tags(&self, word: &str) -> Vec<String> {
            self.words
                .get(word)
                .map(|rs| rs.iter().map(|(_, t)| t.clone()).collect())
                .unwrap_or_default()
        }

        fn similar_words(&self, word: &str) -> Option<Vec<String>> {
            self.similar.get(word).cloned()
        }

        fn is_known(&self, word: &str) -> bool {
            self.words.contains_key(word)
        }

        fn readings(&self, word: &str) -> Vec<(String, String)> {
            self.words.get(word).cloned().unwrap_or_default()
        }

        fn spell_alphabet(&self) -> &'static str {
            self.alphabet
        }
    }

    struct FakeSynth {
        forms: Vec<(&'static str, &'static str, &'static str)>,
    }

    impl Synthesizer for FakeSynth {
        fn synthesize(&self, lemma: &str, tag: &str) -> Vec<String> {
            self.forms
                .iter()
                .filter(|&&(l, t, _)| l == lemma && t == tag)
                .map(|&(_, _, f)| f.to_owned())
                .collect()
        }

        fn synthesize_matching(&self, lemma: &str, tags: &Regex) -> Vec<String> {
            self.forms
                .iter()
                .filter(|&&(l, t, _)| l == lemma && tags.is_match(t))
                .map(|&(_, _, f)| f.to_owned())
                .collect()
        }
    }

    fn tok(text: &str, start: usize, tags: &[&str], lemmas: &[&str]) -> Token {
        Token {
            text: text.to_owned(),
            span: Span {
                start,
                end: start + text.len(),
            },
            tags: tags.iter().map(|s| (*s).to_owned()).collect(),
            lemmas: lemmas.iter().map(|s| (*s).to_owned()).collect(),
            ..Default::default()
        }
    }

    fn sent_start(at: usize) -> Token {
        Token {
            text: String::new(),
            span: Span { start: at, end: at },
            tags: vec!["SENT_START".to_owned()],
            ..Default::default()
        }
    }

    fn empty_ctx<'a>(
        text: &'a str,
        tokens: &'a [Token],
        match_start: usize,
        match_end: usize,
        lasts: &'a [Option<usize>],
        span: Span,
        lexicon: Option<&'a dyn Lexicon>,
    ) -> PostFilterCtx<'a> {
        PostFilterCtx {
            text,
            tokens,
            sentence_start: 0,
            sentence_end: tokens.len(),
            match_start,
            match_end,
            lasts,
            span,
            message: String::new(),
            suggestions: vec![],
            synthesizer: None,
            lexicon,
        }
    }

    #[test]
    fn adapt_suggestions_contracts_al_and_del() {
        let filter =
            PostFilter::compile("org.languagetool.rules.AdaptSuggestionsFilter", &[], false)
                .expect("compile");
        let text = "voy a el cine y de el parque";
        let verdict = filter.evaluate(PostFilterCtx {
            text,
            tokens: &[sent_start(0)],
            sentence_start: 0,
            sentence_end: 1,
            match_start: 0,
            match_end: 1,
            lasts: &[Some(0)],
            span: Span { start: 4, end: 8 },
            message: String::new(),
            suggestions: vec!["a el".to_owned(), "De el".to_owned(), "A el".to_owned()],
            synthesizer: None,
            lexicon: None,
        });
        match verdict {
            PostVerdict::Keep { suggestions, .. } => {
                assert_eq!(suggestions, vec!["al", "Del", "Al"]);
            }
            PostVerdict::Reject => panic!("expected keep"),
        }
    }

    #[test]
    fn add_commas_branches_and_semicolon() {
        let filter = PostFilter::compile("org.languagetool.rules.AddCommasFilter", &[], false)
            .expect("compile");
        let semi = PostFilter::compile(
            "org.languagetool.rules.AddCommasFilter",
            &[("suggestSemicolon".to_owned(), "true".to_owned())],
            false,
        )
        .expect("compile");

        let t1 = "Es decir esto";
        let tok1 = vec![
            sent_start(0),
            tok("Es", 0, &[], &[]),
            tok("decir", 3, &[], &[]),
            tok("esto", 9, &[], &[]),
        ];
        match filter.evaluate(empty_ctx(
            t1,
            &tok1,
            1,
            3,
            &[Some(1), Some(2)],
            Span { start: 0, end: 8 },
            None,
        )) {
            PostVerdict::Keep {
                span, suggestions, ..
            } => {
                assert_eq!(span, Span { start: 3, end: 8 });
                assert_eq!(suggestions, vec!["decir,"]);
            }
            PostVerdict::Reject => panic!("expected branch 2 keep"),
        }

        let t2 = "Esto es decir algo";
        let tok2 = vec![
            sent_start(0),
            tok("Esto", 0, &[], &[]),
            tok("es", 5, &[], &[]),
            tok("decir", 8, &[], &[]),
            tok("algo", 14, &[], &[]),
        ];
        match filter.evaluate(empty_ctx(
            t2,
            &tok2,
            2,
            4,
            &[Some(2), Some(3)],
            Span { start: 5, end: 13 },
            None,
        )) {
            PostVerdict::Keep {
                span, suggestions, ..
            } => {
                assert_eq!(span, Span { start: 4, end: 13 });
                assert_eq!(suggestions, vec![", es decir,"]);
            }
            PostVerdict::Reject => panic!("expected branch 4 keep"),
        }

        let t4 = "Esto, es decir algo";
        let tok4 = vec![
            sent_start(0),
            tok("Esto", 0, &[], &[]),
            tok(",", 4, &[], &[]),
            tok("es", 6, &[], &[]),
            tok("decir", 9, &[], &[]),
            tok("algo", 15, &[], &[]),
        ];
        match semi.evaluate(empty_ctx(
            t4,
            &tok4,
            3,
            5,
            &[Some(3), Some(4)],
            Span { start: 6, end: 14 },
            None,
        )) {
            PostVerdict::Keep {
                span, suggestions, ..
            } => {
                assert_eq!(span, Span { start: 4, end: 14 });
                assert_eq!(suggestions, vec!["; es decir,", ", es decir,"]);
            }
            PostVerdict::Reject => panic!("expected semicolon keep"),
        }
    }

    #[test]
    fn add_commas_branch_3_and_punctuation_reject() {
        let filter = PostFilter::compile("org.languagetool.rules.AddCommasFilter", &[], false)
            .expect("compile");

        let t3 = "Esto es decir, algo";
        let tok3 = vec![
            sent_start(0),
            tok("Esto", 0, &[], &[]),
            tok("es", 5, &[], &[]),
            tok("decir", 8, &[], &[]),
            tok(",", 13, &[], &[]),
            tok("algo", 15, &[], &[]),
        ];
        match filter.evaluate(empty_ctx(
            t3,
            &tok3,
            2,
            4,
            &[Some(2), Some(3)],
            Span { start: 5, end: 13 },
            None,
        )) {
            PostVerdict::Keep {
                span, suggestions, ..
            } => {
                assert_eq!(span, Span { start: 4, end: 7 });
                assert_eq!(suggestions, vec![", es"]);
            }
            PostVerdict::Reject => panic!("expected branch 3 keep"),
        }

        let t5 = "Esto, es decir, algo";
        let tok5 = vec![
            sent_start(0),
            tok("Esto", 0, &[], &[]),
            tok(",", 4, &[], &[]),
            tok("es", 6, &[], &[]),
            tok("decir", 9, &[], &[]),
            tok(",", 14, &[], &[]),
            tok("algo", 16, &[], &[]),
        ];
        assert!(matches!(
            filter.evaluate(empty_ctx(
                t5,
                &tok5,
                3,
                5,
                &[Some(3), Some(4)],
                Span { start: 6, end: 14 },
                None,
            )),
            PostVerdict::Reject
        ));
    }

    #[test]
    fn german_valid_word_filter_rejects_known_joined_form() {
        let lex = FakeLexicon::new(
            &[("dagegen", "dagegen", "ADV")],
            crate::spell::ASCII_ALPHABET,
        );
        let tokens = vec![
            sent_start(0),
            tok("da", 0, &[], &[]),
            tok("gegen", 3, &[], &[]),
            tok("foo", 9, &[], &[]),
            tok("bar", 13, &[], &[]),
        ];
        let valid = PostFilter::compile(
            "org.languagetool.rules.de.ValidWordFilter",
            &[
                ("word1".to_owned(), "\\1".to_owned()),
                ("word2".to_owned(), "\\2".to_owned()),
            ],
            false,
        )
        .expect("compile");
        assert!(matches!(
            valid.evaluate(empty_ctx(
                "",
                &tokens,
                1,
                3,
                &[Some(1), Some(2)],
                Span { start: 0, end: 8 },
                Some(&lex),
            )),
            PostVerdict::Reject
        ));
        assert!(matches!(
            valid.evaluate(empty_ctx(
                "",
                &tokens,
                3,
                5,
                &[Some(3), Some(4)],
                Span { start: 9, end: 16 },
                Some(&lex),
            )),
            PostVerdict::Keep { .. }
        ));
    }

    #[test]
    fn spanish_suppress_misspelled_filters_suggestions_and_honors_postag() {
        let lex = FakeLexicon::new(
            &[
                ("good", "good", "AQ0MS0"),
                ("badnoun", "badnoun", "NCMS000"),
            ],
            crate::spell::ASCII_ALPHABET,
        );
        let filter = PostFilter::compile(
            "org.languagetool.rules.es.SpanishSuppressMisspelledSuggestionsFilter",
            &[
                ("suppressMatch".to_owned(), "true".to_owned()),
                ("SuppressPostag".to_owned(), "NC.*".to_owned()),
            ],
            false,
        )
        .expect("compile");
        let tokens = vec![sent_start(0)];
        match filter.evaluate(PostFilterCtx {
            text: "",
            tokens: &tokens,
            sentence_start: 0,
            sentence_end: 1,
            match_start: 0,
            match_end: 1,
            lasts: &[Some(0)],
            span: Span { start: 0, end: 1 },
            message: String::new(),
            suggestions: vec!["typo".to_owned(), "badnoun".to_owned(), "good".to_owned()],
            synthesizer: None,
            lexicon: Some(&lex),
        }) {
            PostVerdict::Keep { suggestions, .. } => assert_eq!(suggestions, vec!["good"]),
            PostVerdict::Reject => panic!("expected keep"),
        }

        assert!(matches!(
            filter.evaluate(PostFilterCtx {
                text: "",
                tokens: &tokens,
                sentence_start: 0,
                sentence_end: 1,
                match_start: 0,
                match_end: 1,
                lasts: &[Some(0)],
                span: Span { start: 0, end: 1 },
                message: String::new(),
                suggestions: vec!["typo".to_owned(), "badnoun".to_owned()],
                synthesizer: None,
                lexicon: Some(&lex),
            }),
            PostVerdict::Reject
        ));

        let no_suppress = PostFilter::compile(
            "org.languagetool.rules.es.SpanishSuppressMisspelledSuggestionsFilter",
            &[("suppressMatch".to_owned(), "false".to_owned())],
            false,
        )
        .expect("compile");
        match no_suppress.evaluate(PostFilterCtx {
            text: "",
            tokens: &tokens,
            sentence_start: 0,
            sentence_end: 1,
            match_start: 0,
            match_end: 1,
            lasts: &[Some(0)],
            span: Span { start: 0, end: 1 },
            message: String::new(),
            suggestions: vec!["typo".to_owned()],
            synthesizer: None,
            lexicon: Some(&lex),
        }) {
            PostVerdict::Keep {
                suggestions,
                allow_empty_suggestions,
                ..
            } => {
                assert_eq!(suggestions, Vec::<String>::new());
                assert!(allow_empty_suggestions);
            }
            PostVerdict::Reject => panic!("expected keep with empty suggestions"),
        }
    }

    #[test]
    fn number_in_word_and_advanced_synthesizer_work() {
        let lex = FakeLexicon::new(
            &[("world", "world", "NN"), ("hello", "hello", "UH")],
            crate::spell::ASCII_ALPHABET,
        );
        let num = PostFilter::compile(
            "org.languagetool.rules.en.EnglishNumberInWordFilter",
            &[("word".to_owned(), "\\1".to_owned())],
            false,
        )
        .expect("compile");
        let tokens = vec![
            sent_start(0),
            tok("w0rld", 0, &[], &[]),
            tok("he3lo", 6, &[], &[]),
            tok("x999z", 12, &[], &[]),
        ];
        match num.evaluate(empty_ctx(
            "w0rld he3lo x999z",
            &tokens,
            1,
            2,
            &[Some(1)],
            Span { start: 0, end: 5 },
            Some(&lex),
        )) {
            PostVerdict::Keep { suggestions, .. } => assert_eq!(suggestions, vec!["world"]),
            PostVerdict::Reject => panic!("expected world"),
        }
        match num.evaluate(empty_ctx(
            "w0rld he3lo x999z",
            &tokens,
            2,
            3,
            &[Some(2)],
            Span { start: 6, end: 11 },
            Some(&lex),
        )) {
            PostVerdict::Keep { suggestions, .. } => assert_eq!(suggestions, vec!["hello"]),
            PostVerdict::Reject => panic!("expected hello"),
        }
        assert!(matches!(
            num.evaluate(empty_ctx(
                "w0rld he3lo x999z",
                &tokens,
                3,
                4,
                &[Some(3)],
                Span { start: 12, end: 17 },
                Some(&lex),
            )),
            PostVerdict::Reject
        ));

        let synth = FakeSynth {
            forms: vec![("rojo", "AQ0FP0", "rojas"), ("el", "DA0MS0", "el")],
        };
        let adv = PostFilter::compile(
            "org.languagetool.rules.es.AdvancedSynthesizerFilter",
            &[
                ("lemmaFrom".to_owned(), "marker".to_owned()),
                ("lemmaSelect".to_owned(), "(AQ0).*".to_owned()),
                ("postagFrom".to_owned(), "1".to_owned()),
                ("postagSelect".to_owned(), "_GN_(.)(.)".to_owned()),
                ("postagReplace".to_owned(), "\\a1\\b1\\b20".to_owned()),
            ],
            true,
        )
        .expect("compile");
        let es_toks = vec![
            sent_start(0),
            tok("las", 0, &["_GN_FP"], &["el"]),
            tok("a", 4, &["SPS00"], &["a"]),
            tok("rojo", 6, &["AQ0MS0"], &["rojo"]),
        ];
        match adv.evaluate(PostFilterCtx {
            text: "las a rojo",
            tokens: &es_toks,
            sentence_start: 0,
            sentence_end: es_toks.len(),
            match_start: 1,
            match_end: 4,
            lasts: &[Some(1), Some(2), Some(3)],
            span: Span { start: 6, end: 10 },
            message: String::new(),
            suggestions: vec!["a el {suggestion}".to_owned()],
            synthesizer: Some(&synth),
            lexicon: None,
        }) {
            PostVerdict::Keep { suggestions, .. } => assert_eq!(suggestions, vec!["al rojas"]),
            PostVerdict::Reject => panic!("expected al rojas"),
        }
    }

    #[test]
    fn confusion_check_handles_tilde_rewrite_and_gendernumber() {
        let first_active = ES_CONFUSION_PAIRS
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty() && !l.starts_with('#'))
            .expect("entry in es_confusion_pairs.txt");
        let parts: Vec<&str> = first_active.split(';').collect();
        let word_cap = capitalize_first(parts[0]);
        let t_conf = vec![sent_start(0), tok(&word_cap, 0, &[parts[2]], &[parts[0]])];
        let conf_exact = PostFilter::compile(
            "org.languagetool.rules.es.ConfusionCheckFilter",
            &[
                ("form".to_owned(), "\\1".to_owned()),
                ("postag".to_owned(), ".*".to_owned()),
            ],
            false,
        )
        .expect("compile");
        match conf_exact.evaluate(PostFilterCtx {
            text: &word_cap,
            tokens: &t_conf,
            sentence_start: 0,
            sentence_end: 2,
            match_start: 1,
            match_end: 2,
            lasts: &[Some(1)],
            span: Span {
                start: 0,
                end: word_cap.len(),
            },
            message: "Esta palabra se escribe con tilde.".to_owned(),
            suggestions: vec!["{suggestion}".to_owned()],
            synthesizer: None,
            lexicon: None,
        }) {
            PostVerdict::Keep { suggestions, .. } => {
                assert_eq!(suggestions, vec![capitalize_first(parts[1])]);
            }
            PostVerdict::Reject => panic!("expected confusion pair match"),
        }

        let gn_filter = PostFilter::compile(
            "org.languagetool.rules.es.ConfusionCheckFilter",
            &[
                ("form".to_owned(), "\\2".to_owned()),
                ("postag".to_owned(), "NC.*".to_owned()),
                ("gendernumberFrom".to_owned(), "1".to_owned()),
            ],
            false,
        )
        .expect("compile");
        let ms_entry = ES_CONFUSION_PAIRS
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty() && !l.starts_with('#') && l.ends_with("NCMS000"))
            .expect("NCMS000 entry");
        let ms_word = ms_entry.split(';').next().expect("key");
        let fem_det = vec![
            sent_start(0),
            tok("la", 0, &["DA0FS0"], &["el"]),
            tok(ms_word, 3, &["VMIP3S0"], &[ms_word]),
        ];
        assert!(matches!(
            gn_filter.evaluate(empty_ctx(
                "",
                &fem_det,
                1,
                3,
                &[Some(1), Some(2)],
                Span { start: 0, end: 5 },
                None,
            )),
            PostVerdict::Reject
        ));
    }

    #[test]
    fn find_suggestions_handles_diacritics_priority_inmarker_and_non_placeholder() {
        let mut lex = FakeLexicon::new(
            &[
                ("está", "estar", "VMIP3S0"),
                ("ésta", "este", "PD0FS000"),
                ("faltas", "falta", "NCFP000"),
                ("Falces", "Falces", "NP00G00"),
                ("están", "estar", "VMIP3P0"),
            ],
            "abcdefghijklmnopqrstuvwxyzáéíóúüñ",
        );
        lex.similar
            .insert("faltes".to_owned(), vec!["Falces".to_owned()]);
        let find_diac = PostFilter::compile(
            "org.languagetool.rules.es.FindSuggestionsFilter",
            &[
                ("wordFrom".to_owned(), "1".to_owned()),
                ("desiredPostag".to_owned(), "V.*".to_owned()),
                ("Mode".to_owned(), "diacritics".to_owned()),
            ],
            false,
        )
        .expect("compile");
        let t_dia = vec![sent_start(0), tok("Ésta", 0, &["PD0FS000"], &["este"])];
        match find_diac.evaluate(PostFilterCtx {
            text: "Ésta",
            tokens: &t_dia,
            sentence_start: 0,
            sentence_end: 2,
            match_start: 1,
            match_end: 2,
            lasts: &[Some(1)],
            span: Span { start: 0, end: 5 },
            message: String::new(),
            suggestions: vec!["{suggestion}".to_owned()],
            synthesizer: None,
            lexicon: Some(&lex),
        }) {
            PostVerdict::Keep { suggestions, .. } => assert_eq!(suggestions, vec!["Está"]),
            PostVerdict::Reject => panic!("expected Está"),
        }

        let find_inmarker = PostFilter::compile(
            "org.languagetool.rules.es.FindSuggestionsFilter",
            &[
                ("wordFrom".to_owned(), "inmarker".to_owned()),
                ("desiredPostag".to_owned(), ".*".to_owned()),
                ("suppressMatch".to_owned(), "true".to_owned()),
            ],
            false,
        )
        .expect("compile");
        let t_inm = vec![
            sent_start(0),
            tok("Est", 0, &[], &[]),
            tok("`", 3, &[], &[]),
            tok("n", 4, &[], &[]),
        ];
        match find_inmarker.evaluate(empty_ctx(
            "Est`n",
            &t_inm,
            1,
            4,
            &[Some(1), Some(2), Some(3)],
            Span { start: 0, end: 5 },
            Some(&lex),
        )) {
            PostVerdict::Keep { suggestions, .. } => assert_eq!(suggestions, vec!["Están"]),
            PostVerdict::Reject => panic!("expected Están"),
        }

        let find_prio = PostFilter::compile(
            "org.languagetool.rules.es.FindSuggestionsFilter",
            &[
                ("wordFrom".to_owned(), "1".to_owned()),
                ("desiredPostag".to_owned(), ".*".to_owned()),
                ("priorityPostag".to_owned(), "NP.*".to_owned()),
            ],
            false,
        )
        .expect("compile");
        let t_fal = vec![sent_start(0), tok("faltes", 0, &["VMSP2S0"], &["faltar"])];
        match find_prio.evaluate(PostFilterCtx {
            text: "faltes",
            tokens: &t_fal,
            sentence_start: 0,
            sentence_end: 2,
            match_start: 1,
            match_end: 2,
            lasts: &[Some(1)],
            span: Span { start: 0, end: 6 },
            message: String::new(),
            suggestions: vec!["de algo".to_owned(), "{suggestion}".to_owned()],
            synthesizer: None,
            lexicon: Some(&lex),
        }) {
            PostVerdict::Keep { suggestions, .. } => {
                assert_eq!(suggestions, vec!["de algo", "Falces", "faltas"]);
            }
            PostVerdict::Reject => panic!("expected prioritized Falces before faltas"),
        }
    }

    #[test]
    fn resolve_position_marker_skips_sent_start() {
        let pat_toks = vec![
            sent_start(0),
            tok("Faltes", 0, &["VMSP2S0"], &["faltar"]),
            tok("que", 7, &["CS"], &["que"]),
        ];
        assert_eq!(
            resolve_position("marker", &pat_toks, Span { start: 0, end: 6 }),
            Some(1)
        );
        assert_eq!(
            resolve_position("marker+1", &pat_toks, Span { start: 0, end: 6 }),
            Some(2)
        );
    }

    fn paf_fixture() -> (FakeSynth, PostFilter, PostFilter) {
        let synth = FakeSynth {
            forms: vec![
                ("blanco", "AQ0MS0", "blanco"),
                ("blanco", "AQ0FS0", "blanca"),
                ("blanco", "AQ0MP0", "blancos"),
                ("blanco", "AQ0FP0", "blancas"),
                ("montar", "VMP00PF", "montadas"),
                ("montar", "VMP00PM", "montados"),
                ("maestro", "AQ0MS0", "maestro"),
                ("maestro", "AQ0FS0", "maestra"),
                ("increíble", "AQ0CS0", "increíble"),
                ("increíble", "AQ0CP0", "increíbles"),
                ("posible", "AQ0CS0", "posible"),
                ("posible", "AQ0CP0", "posibles"),
            ],
        };
        let paf = PostFilter::compile(
            "org.languagetool.rules.es.PostponedAdjectiveConcordanceFilter",
            &[("key".to_owned(), "value".to_owned())],
            true,
        )
        .expect("compile PAF");
        let paf_comma = PostFilter::compile(
            "org.languagetool.rules.es.PostponedAdjectiveConcordanceFilter",
            &[("addComma".to_owned(), "true".to_owned())],
            true,
        )
        .expect("compile PAF addComma");
        assert!(paf.supplies_suggestions());
        assert!(PostFilter::requires_synthesizer(
            "org.languagetool.rules.es.PostponedAdjectiveConcordanceFilter"
        ));
        assert!(
            PostFilter::compile(
                "org.languagetool.rules.es.PostponedAdjectiveConcordanceFilter",
                &[],
                false,
            )
            .is_none()
        );
        (synth, paf, paf_comma)
    }

    fn eval_paf(
        filter: &PostFilter,
        synth: &FakeSynth,
        text: &str,
        toks: &[Token],
        idx: usize,
    ) -> PostVerdict {
        filter.evaluate(PostFilterCtx {
            text,
            tokens: toks,
            sentence_start: 0,
            sentence_end: toks.len(),
            match_start: idx,
            match_end: idx + 1,
            lasts: &[Some(idx)],
            span: toks[idx].span,
            message: "Revise la concordancia.".to_owned(),
            suggestions: Vec::new(),
            synthesizer: Some(synth),
            lexicon: None,
        })
    }

    #[test]
    fn postponed_adjective_concordance_multilevel_and_plural() {
        let (synth, paf, _) = paf_fixture();

        // 1. Multi-level prepositional phrase: "La casa del pueblo blancas."
        let s1 = "La casa del pueblo blancas.";
        let t1 = vec![
            sent_start(0),
            tok("La", 0, &["DA0FS0"], &["el"]),
            tok("casa", 3, &["NCFS000"], &["casa"]),
            tok("del", 8, &["SP:DA"], &["de"]),
            tok("pueblo", 12, &["NCMS000"], &["pueblo"]),
            tok("blancas", 19, &["AQ0FP0"], &["blanco"]),
            tok(".", 26, &["_PUNCT"], &["."]),
        ];
        match eval_paf(&paf, &synth, s1, &t1, 5) {
            PostVerdict::Keep { suggestions, .. } => {
                assert_eq!(suggestions, vec!["blanco", "blanca"]);
            }
            PostVerdict::Reject => panic!("expected blanco/blanca"),
        }

        // 2. Coordinated feminine nouns + masculine plural participle -> montadas; montadas -> Reject.
        let s2 = "con la bobina y la placa electrónica montados";
        let mut t2 = vec![
            sent_start(0),
            tok("con", 0, &["SPS00"], &["con"]),
            tok("la", 4, &["DA0FS0"], &["el"]),
            tok("bobina", 7, &["NCFS000"], &["bobina"]),
            tok("y", 14, &["CC"], &["y"]),
            tok("la", 16, &["DA0FS0"], &["el"]),
            tok("placa", 19, &["NCFS000"], &["placa"]),
            tok("electrónica", 25, &["AQ0FS0"], &["electrónico"]),
            tok("montados", 37, &["VMP00PM"], &["montar"]),
        ];
        match eval_paf(&paf, &synth, s2, &t2, 8) {
            PostVerdict::Keep { suggestions, .. } => assert_eq!(suggestions, vec!["montadas"]),
            PostVerdict::Reject => panic!("expected montadas"),
        }
        t2[8] = tok("montadas", 37, &["VMP00PF"], &["montar"]);
        assert!(matches!(
            eval_paf(
                &paf,
                &synth,
                "con la bobina y la placa electrónica montadas",
                &t2,
                8
            ),
            PostVerdict::Reject
        ));
    }

    #[test]
    fn postponed_adjective_concordance_comma_and_invariant() {
        let (synth, paf, paf_comma) = paf_fixture();

        // 3. addComma:true shifts span back by 1 char and offers comma + agreed form.
        let s3 = "Disculpe el retraso maestra.";
        let t3 = vec![
            sent_start(0),
            tok("Disculpe", 0, &["VMSP3S0"], &["disculpar"]),
            tok("el", 9, &["DA0MS0"], &["el"]),
            tok("retraso", 12, &["NCMS000"], &["retraso"]),
            tok("maestra", 20, &["AQ0FS0"], &["maestro"]),
            tok(".", 27, &["_PUNCT"], &["."]),
        ];
        match eval_paf(&paf_comma, &synth, s3, &t3, 4) {
            PostVerdict::Keep {
                span, suggestions, ..
            } => {
                assert_eq!(span, Span { start: 19, end: 27 });
                assert_eq!(suggestions, vec![", maestra", " maestro"]);
            }
            PostVerdict::Reject => panic!("expected addComma match"),
        }

        // 4. Invariant gender adjectives (CS <-> CP).
        let s4 = "una rapidez increíbles";
        let t4 = vec![
            sent_start(0),
            tok("una", 0, &["DI0FS0"], &["uno"]),
            tok("rapidez", 4, &["NCFS000"], &["rapidez"]),
            tok("increíbles", 12, &["AQ0CP0"], &["increíble"]),
        ];
        match eval_paf(&paf, &synth, s4, &t4, 3) {
            PostVerdict::Keep { suggestions, .. } => assert_eq!(suggestions, vec!["increíble"]),
            PostVerdict::Reject => panic!("expected increíble"),
        }
        let s5 = "las maneras posible";
        let t5 = vec![
            sent_start(0),
            tok("las", 0, &["DA0FP0"], &["el"]),
            tok("maneras", 4, &["NCFP000"], &["manera"]),
            tok("posible", 12, &["AQ0CS0"], &["posible"]),
        ];
        match eval_paf(&paf, &synth, s5, &t5, 3) {
            PostVerdict::Keep { suggestions, .. } => assert_eq!(suggestions, vec!["posibles"]),
            PostVerdict::Reject => panic!("expected posibles"),
        }
    }
}
