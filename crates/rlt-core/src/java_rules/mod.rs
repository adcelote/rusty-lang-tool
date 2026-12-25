//! Ports of LanguageTool 6.8 Java rules for English, German, and Spanish.
//!
//! All rules here run without filesystem access (external LGPL-2.1 word lists are supplied via
//! [`JavaRulesData`] at runtime, matching `CompoundRule`), so `rlt-wasm` and `rlt-core` stay
//! strictly free of `std::fs` and committed LGPL data.

mod common;
mod de;
mod en;
mod es;

use std::sync::Arc;

use crate::{Diagnostic, Lexicon, Source, Span, Suggestion, Synthesizer, Token};

/// Optional runtime word lists backing data-driven LT Java rules (never committed to git).
#[derive(Debug, Clone, Default)]
pub struct JavaRulesData {
    /// Contents of `rules/<lang>/replace.txt` (plus optional variant file concatenated).
    pub replace_rules: Option<String>,
    /// Contents of `rules/en/det_a.txt` (for `EN_A_VS_AN`).
    pub en_det_a: Option<String>,
    /// Contents of `rules/en/det_an.txt` (for `EN_A_VS_AN`).
    pub en_det_an: Option<String>,
    /// Contents of `resource/en/specific_case.txt` (for `EN_SPECIFIC_CASE`).
    pub en_specific_case: Option<String>,
    /// Contents of `resource/de/case_rule_exceptions.txt` (for `DE_CASE`).
    pub de_case_exceptions: Option<String>,
    /// Contents of `resource/de/ambiguous_case.txt` (for `DE_CASE`).
    pub de_ambiguous_case: Option<String>,
    /// Contents of `resource/de/verb_prefixes.txt` (for `DE_VERBAGREEMENT`).
    pub de_verb_prefixes: Option<String>,
    /// Contents of `resource/de/verb_stems.txt` (for `DE_VERBAGREEMENT` / `DE_CASE`).
    pub de_verb_stems: Option<String>,
    /// Contents of `resource/de/alt_neu.csv` (for `OLD_SPELLING_RULE`).
    pub de_old_spelling: Option<String>,
}

/// Callback returning LT's rule priority for `(rule_id, category)`.
pub type PriorityFn = Arc<dyn Fn(&str, &str) -> i32 + Send + Sync>;

/// Compiled set of LanguageTool 6.8 Java rules for a single language (`de`, `en`, or `es`).
pub struct JavaRules {
    lang: String,
    priority: PriorityFn,
    simple_replace: Option<common::SimpleReplaceData>,
    en_avs_an: Option<en::AvsAnData>,
    en_specific_case: Option<en::SpecificCaseData>,
    de_data: de::DeRuleData,
}

impl std::fmt::Debug for JavaRules {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JavaRules")
            .field("lang", &self.lang)
            .field("has_simple_replace", &self.simple_replace.is_some())
            .field("has_en_avs_an", &self.en_avs_an.is_some())
            .field("has_en_specific_case", &self.en_specific_case.is_some())
            .finish_non_exhaustive()
    }
}

impl JavaRules {
    /// Build the Java ruleset for `lang` (`"en"`, `"de"`, `"es"`), using `data` for rules backed
    /// by external LT word lists and `priority` to look up LT rule priorities.
    #[must_use]
    pub fn new(lang: &str, data: &JavaRulesData, priority: PriorityFn) -> Self {
        let simple_replace = data
            .replace_rules
            .as_deref()
            .and_then(|raw| common::SimpleReplaceData::parse(lang, raw));
        let en_avs_an = if lang == "en" {
            match (data.en_det_a.as_deref(), data.en_det_an.as_deref()) {
                (Some(a), Some(an)) => Some(en::AvsAnData::parse(a, an)),
                _ => None,
            }
        } else {
            None
        };
        let en_specific_case = (lang == "en")
            .then_some(data.en_specific_case.as_deref())
            .flatten()
            .map(en::SpecificCaseData::parse);
        let de_data = if lang == "de" {
            de::DeRuleData::parse(data)
        } else {
            de::DeRuleData::default()
        };
        Self {
            lang: lang.to_owned(),
            priority,
            simple_replace,
            en_avs_an,
            en_specific_case,
            de_data,
        }
    }

    /// Build a Java ruleset containing only the zero-data rules (no external word lists needed).
    #[must_use]
    pub fn zero_data(lang: &str, priority: PriorityFn) -> Self {
        Self::new(lang, &JavaRulesData::default(), priority)
    }

    /// Language code this ruleset was built for.
    #[must_use]
    pub fn lang(&self) -> &str {
        &self.lang
    }

    /// Run all enabled Java rules over `text` and its analyzed `tokens`.
    pub(crate) fn diagnostics(
        &self,
        text: &str,
        tokens: &[Token],
        lexicon: Option<&Arc<dyn Lexicon>>,
        synthesizer: Option<&Arc<dyn Synthesizer>>,
    ) -> Vec<Diagnostic> {
        let mut out = Vec::new();
        let sentences = crate::matcher::sentence_ranges(tokens);
        if sentences.is_empty() {
            return out;
        }
        let ctx = RuleCtx {
            lang: &self.lang,
            text,
            tokens,
            sentences: &sentences,
            lexicon: lexicon.map(Arc::as_ref),
            synthesizer: synthesizer.map(Arc::as_ref),
            priority: self.priority.as_ref(),
        };

        // Shared Paket C rules
        common::uppercase_sentence_start(&ctx, &mut out);
        common::word_repeat(&ctx, &mut out);
        common::word_repeat_beginning(&ctx, &mut out);
        common::sentence_whitespace(&ctx, &mut out);
        common::comma_whitespace(&ctx, &mut out);
        common::double_punctuation(&ctx, &mut out);
        common::unpaired_brackets(&ctx, &mut out);
        common::unpaired_quotes(&ctx, &mut out);
        if let Some(sr) = &self.simple_replace {
            common::simple_replace(&ctx, sr, &mut out);
        }

        match self.lang.as_str() {
            "en" => {
                if let Some(data) = &self.en_avs_an {
                    en::a_vs_an(&ctx, data, &mut out);
                }
                if let Some(data) = &self.en_specific_case {
                    en::specific_case(&ctx, data, &mut out);
                }
                en::contraction_spelling(&ctx, &mut out);
            }
            "es" => {
                es::question_mark(&ctx, &mut out);
            }
            "de" => {
                de::agreement(&ctx, &self.de_data, &mut out);
                de::verb_agreement(&ctx, &self.de_data, &mut out);
                de::case_rule(&ctx, &self.de_data, &mut out);
                de::mit_freundlichen_spelling(&ctx, &mut out);
                de::empfohlene_zusammenschreibung(&ctx, &mut out);
                de::compound_infinitiv(&ctx, &mut out);
                de::nach_haus(&ctx, &mut out);
                de::f_anstatt_ph(&ctx, &mut out);
                de::erste_person_sin_ohne_e(&ctx, &mut out);
                de::comma_relative_clause(&ctx, &mut out);
                de::comma_behind_relative_clause(&ctx, &mut out);
                de::prp_was_wo(&ctx, &mut out);
                de::old_spelling(&ctx, &self.de_data, &mut out);
            }
            _ => {}
        }

        out
    }
}

pub(crate) struct RuleCtx<'a> {
    pub lang: &'a str,
    pub text: &'a str,
    pub tokens: &'a [Token],
    pub sentences: &'a [std::ops::Range<usize>],
    pub lexicon: Option<&'a dyn Lexicon>,
    pub synthesizer: Option<&'a dyn Synthesizer>,
    pub priority: &'a (dyn Fn(&str, &str) -> i32 + Send + Sync),
}

impl RuleCtx<'_> {
    pub(crate) fn push(
        &self,
        out: &mut Vec<Diagnostic>,
        span: Span,
        code: &str,
        category: &str,
        message: impl Into<String>,
        suggestions: Vec<String>,
    ) {
        let priority = (self.priority)(code, category);
        out.push(Diagnostic {
            span,
            code: code.to_owned(),
            message: message.into(),
            suggestions: suggestions
                .into_iter()
                .map(|replacement| Suggestion { replacement })
                .collect(),
            source: Source::Grammar,
            priority,
        });
    }
}

/// True when `tok` is LT's synthetic zero-width `SENT_START` token.
pub(crate) fn is_sent_start(tok: &Token) -> bool {
    tok.text.is_empty() && tok.span.start == tok.span.end
}

/// True when there is at least one character of gap between `prev` and `cur` in `text`.
pub(crate) fn has_ws_before(sentence: &[Token], idx: usize) -> bool {
    if idx == 0 {
        return false;
    }
    let prev = &sentence[idx - 1];
    if is_sent_start(prev) {
        return false;
    }
    sentence[idx].span.start > prev.span.end
}

/// True when `tok` has POS tag `tag`.
pub(crate) fn has_tag(tok: &Token, tag: &str) -> bool {
    tok.tags.iter().any(|t| t == tag)
}

/// True when `tok` has any POS tag starting with `prefix`.
pub(crate) fn has_tag_prefix(tok: &Token, prefix: &str) -> bool {
    tok.tags.iter().any(|t| t.starts_with(prefix))
}

/// Check if a token looks like a URL or e-mail address (LT `WordTokenizer.isUrl`/`isEMail`).
pub(crate) fn is_url_or_email(s: &str) -> bool {
    let lower: String = crate::fold_case(s).collect();
    if lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("www.")
        || lower.starts_with("ftp://")
    {
        return true;
    }
    if let Some((local, domain)) = s.split_once('@')
        && !local.is_empty()
        && domain.contains('.')
        && !domain.starts_with('.')
        && !domain.ends_with('.')
    {
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    fn tok(text: &str, start: usize, tags: &[&str], lemmas: &[&str]) -> Token {
        Token {
            text: text.to_owned(),
            span: Span {
                start,
                end: start + text.len(),
            },
            tags: tags.iter().map(|s| (*s).to_owned()).collect(),
            lemmas: lemmas.iter().map(|s| (*s).to_owned()).collect(),
            chunks: None,
            immunized: false,
            ignore_spelling: false,
        }
    }

    fn sent_start(at: usize) -> Token {
        Token {
            text: String::new(),
            span: Span { start: at, end: at },
            tags: vec!["SENT_START".to_owned()],
            lemmas: Vec::new(),
            chunks: None,
            immunized: false,
            ignore_spelling: false,
        }
    }

    fn rules(lang: &str, data: &JavaRulesData) -> JavaRules {
        JavaRules::new(lang, data, Arc::new(|_, _| 0))
    }

    #[test]
    fn en_uppercase_repeat_comma_avsan_and_unpaired() {
        let jr = rules(
            "en",
            &JavaRulesData {
                en_det_a: Some("university\nEuropean\n".to_owned()),
                en_det_an: Some("hour\nhonest\n".to_owned()),
                replace_rules: Some("bussiness=business\n".to_owned()),
                ..JavaRulesData::default()
            },
        );
        let text = "this is is a hour , at an university in (bussiness.";
        let tokens = vec![
            sent_start(0),
            tok("this", 0, &["DT"], &["this"]),
            tok("is", 5, &["VBZ"], &["be"]),
            tok("is", 8, &["VBZ"], &["be"]),
            tok("a", 11, &["DT"], &["a"]),
            tok("hour", 13, &["NN"], &["hour"]),
            tok(",", 18, &[","], &[","]),
            tok("at", 20, &["IN"], &["at"]),
            tok("an", 23, &["DT"], &["a"]),
            tok("university", 26, &["NN"], &["university"]),
            tok("in", 37, &["IN"], &["in"]),
            tok("(", 40, &["("], &["("]),
            tok("bussiness", 41, &["NN"], &["bussiness"]),
            tok(".", 50, &["."], &["."]),
        ];
        let diags = jr.diagnostics(text, &tokens, None, None);
        let codes: Vec<&str> = diags.iter().map(|d| d.code.as_str()).collect();
        for expected in [
            "UPPERCASE_SENTENCE_START",
            "ENGLISH_WORD_REPEAT_RULE",
            "EN_A_VS_AN",
            "COMMA_PARENTHESIS_WHITESPACE",
            "EN_UNPAIRED_BRACKETS",
            "EN_SIMPLE_REPLACE_BUSSINESS",
        ] {
            assert!(codes.contains(&expected), "missing {expected} in {codes:?}");
        }
    }

    #[test]
    fn es_question_mark_after_comma_and_start() {
        let jr = rules("es", &JavaRulesData::default());
        let text = "Llegamos tarde, no?";
        let tokens = vec![
            sent_start(0),
            tok("Llegamos", 0, &["VMIP1P0"], &["llegar"]),
            tok("tarde", 9, &["RG"], &["tarde"]),
            tok(",", 14, &["Fc"], &[","]),
            tok("no", 16, &["RN"], &["no"]),
            tok("?", 18, &["Fit"], &["?"]),
        ];
        let diags = jr.diagnostics(text, &tokens, None, None);
        let q = diags
            .iter()
            .find(|d| d.code == "ES_QUESTION_MARK")
            .expect("expected ES_QUESTION_MARK");
        assert_eq!(q.suggestions[0].replacement, "¿no");

        // Bare `, CC` without following PT*/DT* or no/sí must place `¡` at sentence start.
        let excl_text = "Nosotros cantamos mal, pero fue divertido!";
        let excl_tokens = vec![
            sent_start(0),
            tok("Nosotros", 0, &["PP1MP000"], &["yo"]),
            tok("cantamos", 9, &["VMIP1P0"], &["cantar"]),
            tok("mal", 18, &["RG"], &["mal"]),
            tok(",", 21, &["Fc"], &[","]),
            tok("pero", 23, &["CC"], &["pero"]),
            tok("fue", 28, &["VSIS3S0"], &["ser"]),
            tok("divertido", 32, &["AQ0MS0"], &["divertido"]),
            tok("!", 41, &["Fat"], &["!"]),
        ];
        let excl_diags = jr.diagnostics(excl_text, &excl_tokens, None, None);
        let q_excl = excl_diags
            .iter()
            .find(|d| d.code == "ES_QUESTION_MARK")
            .expect("expected ES_QUESTION_MARK on exclamation");
        assert_eq!(q_excl.suggestions[0].replacement, "¡Nosotros");

        // `, CC PT*` places `¿` before the conjunction.
        let cc_pt_text = "Bueno, y qué pasa?";
        let cc_pt_tokens = vec![
            sent_start(0),
            tok("Bueno", 0, &["AQ0MS0"], &["bueno"]),
            tok(",", 5, &["Fc"], &[","]),
            tok("y", 7, &["CC"], &["y"]),
            tok("qué", 9, &["PT0CS000"], &["qué"]),
            tok("pasa", 13, &["VMIP3S0"], &["pasar"]),
            tok("?", 17, &["Fit"], &["?"]),
        ];
        let cc_pt_diags = jr.diagnostics(cc_pt_text, &cc_pt_tokens, None, None);
        let q_cc_pt = cc_pt_diags
            .iter()
            .find(|d| d.code == "ES_QUESTION_MARK")
            .expect("expected ES_QUESTION_MARK on CC+PT");
        assert_eq!(q_cc_pt.suggestions[0].replacement, "¿y");

        // `_english_ignore_` on a later token does not suppress ES_QUESTION_MARK;
        // only `_english_ignore_` on the insertion token itself suppresses it.
        let eng_mid_text = "Como se dice \"famous\"?";
        let eng_mid_tokens = vec![
            sent_start(0),
            tok("Como", 0, &["PT0CS000"], &["como"]),
            tok("se", 5, &["P0000000"], &["se"]),
            tok("dice", 8, &["VMIP3S0"], &["decir"]),
            tok("\"", 13, &["Fe"], &["\""]),
            tok("famous", 14, &["_english_ignore_"], &["famous"]),
            tok("\"", 20, &["Fe"], &["\""]),
            tok("?", 21, &["Fit"], &["?"]),
        ];
        let eng_mid_diags = jr.diagnostics(eng_mid_text, &eng_mid_tokens, None, None);
        assert_eq!(
            eng_mid_diags
                .iter()
                .find(|d| d.code == "ES_QUESTION_MARK")
                .map(|d| d.suggestions[0].replacement.as_str()),
            Some("¿Como")
        );

        let eng_start_text = "What?";
        let eng_start_tokens = vec![
            sent_start(0),
            tok("What", 0, &["_english_ignore_"], &["what"]),
            tok("?", 4, &["Fit"], &["?"]),
        ];
        let eng_start_diags = jr.diagnostics(eng_start_text, &eng_start_tokens, None, None);
        assert!(
            eng_start_diags.iter().all(|d| d.code != "ES_QUESTION_MARK"),
            "{eng_start_diags:?}"
        );
    }

    #[test]
    fn de_agreement_verbagreement_and_nested_quotes() {
        let jr = rules("de", &JavaRulesData::default());
        let text = "Er bist mein kleiner Haus »test ›a«.";
        let tokens = vec![
            sent_start(0),
            tok("Er", 0, &["PRO:PER:3:SIN:NOM:MAS"], &["er"]),
            tok("bist", 3, &["VER:AUX:2:SIN:PRÄ"], &["sein"]),
            tok("mein", 8, &["PRO:POS:NOM:SIN:MAS"], &["mein"]),
            tok("kleiner", 13, &["ADJ:NOM:SIN:MAS:GRU:IND"], &["klein"]),
            tok("Haus", 21, &["SUB:NOM:SIN:NEU"], &["Haus"]),
            tok("»", 26, &["PKT"], &["»"]),
            tok("test", 27, &["UNKNOWN"], &["test"]),
            tok("›", 32, &["PKT"], &["›"]),
            tok("a", 33, &["UNKNOWN"], &["a"]),
            tok("«", 34, &["PKT"], &["«"]),
            tok(".", 35, &["PKT"], &["."]),
        ];
        let diags = jr.diagnostics(text, &tokens, None, None);
        let codes: Vec<&str> = diags.iter().map(|d| d.code.as_str()).collect();
        assert!(codes.contains(&"DE_VERBAGREEMENT"), "{codes:?}");
        assert!(codes.contains(&"DE_AGREEMENT"), "{codes:?}");
        assert!(codes.contains(&"DE_UNPAIRED_QUOTES"), "{codes:?}");
    }

    #[test]
    fn de_expletive_es_and_abbrev_dot_do_not_false_positive() {
        let jr = rules("de", &JavaRulesData::default());
        let text = "Es sind Kinder. z. B. wenn man sagen kann.";
        let tokens = vec![
            sent_start(0),
            tok("Es", 0, &["PRO:PER:3:SIN:NOM:NEU"], &["es"]),
            tok("sind", 3, &["VER:AUX:3:PLU:PRÄ"], &["sein"]),
            tok("Kinder", 8, &["SUB:NOM:PLU:NEU"], &["Kind"]),
            tok(".", 14, &["PKT"], &["."]),
            sent_start(16),
            tok("z", 16, &["ABK"], &["z"]),
            tok(".", 17, &["PKT"], &["."]),
            sent_start(19),
            tok("B", 19, &["ABK"], &["B"]),
            tok(".", 20, &["PKT"], &["."]),
            sent_start(22),
            tok("wenn", 22, &["KON:UNT"], &["wenn"]),
            tok("man", 27, &["PRO:IND:NOM:SIN:ALG"], &["man"]),
            tok("sagen", 31, &["VER:INF:NON"], &["sagen"]),
            tok("kann", 37, &["VER:MOD:3:SIN:PRÄ"], &["können"]),
            tok(".", 41, &["PKT"], &["."]),
        ];
        let diags = jr.diagnostics(text, &tokens, None, None);
        assert!(diags.is_empty(), "unexpected diagnostics: {diags:?}");
    }

    #[test]
    fn de_v5_quotes_agreement_and_case_guards() {
        let jr = rules("de", &JavaRulesData::default());

        // Sentence-start straight quotes must pair (empty SENT_START must not trigger digit skip).
        let q_text = "\"Ja\".";
        let q_tokens = vec![
            sent_start(0),
            tok("\"", 0, &["UNKNOWN"], &[]),
            tok("Ja", 1, &["SUB:NOM:SIN:NEU"], &["Ja"]),
            tok("\"", 3, &["UNKNOWN"], &[]),
            tok(".", 4, &["PKT"], &["."]),
        ];
        assert!(
            jr.diagnostics(q_text, &q_tokens, None, None).is_empty(),
            "\"Ja\". must not trigger DE_UNPAIRED_QUOTES"
        );

        // `:STV`-only `man`, `der einen Seite`, `Sehr geehrte`, `Polnisch` must not fire;
        // `ein sehr spezielle Gruppe` must trigger DE_AGREEMENT.
        let text = "man Wege und der einen Seite ein sehr spezielle Gruppe.";
        let tokens = vec![
            sent_start(0),
            tok("man", 0, &["PRO:IND:NOM:SIN:ALG:STV"], &["man"]),
            tok("Wege", 4, &["SUB:AKK:PLU:MAS"], &["Weg"]),
            tok("und", 9, &["KON:NEB"], &["und"]),
            tok("der", 13, &["ART:DEF:DAT:SIN:FEM"], &["der"]),
            tok("einen", 17, &["ART:IND:AKK:SIN:MAS"], &["ein"]),
            tok("Seite", 23, &["SUB:DAT:SIN:FEM"], &["Seite"]),
            tok("ein", 29, &["ART:IND:NOM:SIN:NEU"], &["ein"]),
            tok("sehr", 33, &["ADV:MOD"], &["sehr"]),
            tok("spezielle", 38, &["ADJ:AKK:SIN:FEM:GRU:IND"], &["speziell"]),
            tok("Gruppe", 48, &["SUB:AKK:SIN:FEM"], &["Gruppe"]),
            tok(".", 54, &["PKT"], &["."]),
        ];
        let diags = jr.diagnostics(text, &tokens, None, None);
        let agr: Vec<_> = diags.iter().filter(|d| d.code == "DE_AGREEMENT").collect();
        assert_eq!(agr.len(), 1, "expected only Det+Adv+Adj+Noun: {diags:?}");
        assert_eq!(
            &text[agr[0].span.start..agr[0].span.end],
            "ein sehr spezielle Gruppe"
        );
    }

    #[test]
    fn de_v6_relative_comma_contracted_prep_inverted_verb_and_curly_quotes() {
        let jr = rules("de", &JavaRulesData::default());

        // Both ‘…’ and ‚…‘ must pair without DE_UNPAIRED_QUOTES.
        let q1 = "Ein ‘Quick Fix’ und ‚Test‘.";
        let q1_tokens = vec![
            sent_start(0),
            tok("Ein", 0, &["ART:IND:NOM:SIN:MAS"], &["ein"]),
            tok("‘", 4, &["PKT"], &[]),
            tok("Quick", 7, &["UNKNOWN"], &[]),
            tok("Fix", 13, &["UNKNOWN"], &[]),
            tok("’", 16, &["PKT"], &[]),
            tok("und", 20, &["KON:NEB"], &["und"]),
            tok("‚", 24, &["PKT"], &[]),
            tok("Test", 27, &["SUB:NOM:SIN:MAS"], &["Test"]),
            tok("‘", 31, &["PKT"], &[]),
            tok(".", 34, &["PKT"], &["."]),
        ];
        let q1_diags = jr.diagnostics(q1, &q1_tokens, None, None);
        assert!(
            q1_diags.iter().all(|d| d.code != "DE_UNPAIRED_QUOTES"),
            "unexpected quote diagnostics: {q1_diags:?}"
        );

        // Contracted prep (`zur Widerstand` -> `zum Widerstand`) + inverted verb (`Kann du`).
        let g = "Kann du zur Widerstand? Menschen die an ihm arbeiten. Der Verlust der Arbeit ist groß.";
        let g_tokens = vec![
            sent_start(0),
            tok(
                "Kann",
                0,
                &["VER:MOD:1:SIN:PRÄ", "VER:MOD:3:SIN:PRÄ"],
                &["können"],
            ),
            tok("du", 5, &["PRO:PER:NOM:SIN:ALG:2:B"], &["du"]),
            tok("zur", 8, &["PRP:LOK+TMP:DAT"], &["zu"]),
            tok("Widerstand", 12, &["SUB:DAT:SIN:MAS"], &["Widerstand"]),
            tok("?", 22, &["PKT"], &["?"]),
            sent_start(24),
            tok("Menschen", 24, &["SUB:NOM:PLU:MAS"], &["Mensch"]),
            tok(
                "die",
                33,
                &["ART:DEF:NOM:PLU:MAS", "PRO:REL:NOM:PLU:MAS"],
                &["der"],
            ),
            tok("an", 37, &["PRP:LOK:DAT"], &["an"]),
            tok("ihm", 40, &["PRO:PER:DAT:SIN:MAS"], &["er"]),
            tok("arbeiten", 44, &["VER:3:PLU:PRÄ:SFT"], &["arbeiten"]),
            tok(".", 52, &["PKT"], &["."]),
            sent_start(54),
            tok("Der", 54, &["ART:DEF:NOM:SIN:MAS"], &["der"]),
            tok("Verlust", 58, &["SUB:NOM:SIN:MAS"], &["Verlust"]),
            tok("der", 66, &["ART:DEF:GEN:SIN:FEM"], &["der"]),
            tok("Arbeit", 70, &["SUB:GEN:SIN:FEM"], &["Arbeit"]),
            tok("ist", 77, &["VER:3:SIN:PRÄ:NON"], &["sein"]),
            tok("groß", 81, &["ADJ:PRD:GRU"], &["groß"]),
            tok(".", 85, &["PKT"], &["."]),
        ];
        let g_diags = jr.diagnostics(g, &g_tokens, None, None);
        let codes: Vec<_> = g_diags.iter().map(|d| d.code.as_str()).collect();
        assert!(codes.contains(&"DE_VERBAGREEMENT"), "{g_diags:?}");
        assert!(codes.contains(&"DE_AGREEMENT"), "{g_diags:?}");
        let agr = g_diags.iter().find(|d| d.code == "DE_AGREEMENT").unwrap();
        let agr_sugs: Vec<&str> = agr
            .suggestions
            .iter()
            .map(|s| s.replacement.as_str())
            .collect();
        assert_eq!(agr_sugs, vec!["zum Widerstand"]);
        let rel: Vec<_> = g_diags
            .iter()
            .filter(|d| d.code == "COMMA_IN_FRONT_RELATIVE_CLAUSE")
            .collect();
        assert_eq!(
            rel.len(),
            1,
            "expected only relative clause, not genitive NP: {g_diags:?}"
        );
        let rel_sugs: Vec<&str> = rel[0]
            .suggestions
            .iter()
            .map(|s| s.replacement.as_str())
            .collect();
        assert_eq!(rel_sugs, vec!["Menschen, die"]);
    }

    #[test]
    fn de_v7_nog_ver_imp_and_mit_freundlichen() {
        let jr = rules("de", &JavaRulesData::default());
        let text = "das Kosten. ein spezifisches Beruf. Mit Freundlichen grüßen.";
        let tokens = vec![
            sent_start(0),
            tok("das", 0, &["ART:DEF:NOM:SIN:NEU"], &["der"]),
            tok("Kosten", 4, &["SUB:NOM:PLU:NOG"], &["Kosten"]),
            tok(".", 10, &["PKT"], &["."]),
            sent_start(12),
            tok(
                "ein",
                12,
                &["ART:IND:NOM:SIN:MAS", "ART:IND:NOM:SIN:NEU"],
                &["ein"],
            ),
            tok(
                "spezifisches",
                16,
                &["ADJ:NOM:SIN:NEU:GRU:IND"],
                &["spezifisch"],
            ),
            tok(
                "Beruf",
                29,
                &["SUB:NOM:SIN:MAS", "VER:IMP:SIN:NON"],
                &["Beruf"],
            ),
            tok(".", 34, &["PKT"], &["."]),
            sent_start(36),
            tok("Mit", 36, &["PRP:MOD:DAT"], &["mit"]),
            tok("Freundlichen", 40, &["SUB:DAT:PLU:ADJ"], &["freundlich"]),
            tok("grüßen", 53, &["VER:INF:SFT"], &["grüßen"]),
            tok(".", 59, &["PKT"], &["."]),
        ];
        let diags = jr.diagnostics(text, &tokens, None, None);
        let agr_spans: Vec<&str> = diags
            .iter()
            .filter(|d| d.code == "DE_AGREEMENT")
            .map(|d| &text[d.span.start..d.span.end])
            .collect();
        assert_eq!(agr_spans, vec!["das Kosten", "ein spezifisches Beruf"]);
        let greet: Vec<&str> = diags
            .iter()
            .filter(|d| d.code == "MIT_FREUNDLICHEN_SPELLING_RULE")
            .map(|d| &text[d.span.start..d.span.end])
            .collect();
        assert_eq!(greet, vec!["Freundlichen", "grüßen"]);
    }

    #[test]
    fn de_v8_case_proper_names_and_adv() {
        struct MockLex;
        impl Lexicon for MockLex {
            fn word_tags(&self, word: &str) -> Vec<String> {
                match word {
                    "stark" => vec!["ADJ:PRD:GRU".into(), "ZUS".into()],
                    "de" => vec!["PRP:MOD:NOM".into()],
                    "gelben" => vec!["ADJ:AKK:PLU:FEM:GRU:DEF".into()],
                    "süddeutschen" => vec!["ADJ:DAT:SIN:FEM:GRU:DEF".into()],
                    "um" => vec!["PRP:AKK".into()],
                    "bis" => vec!["ADV".into(), "PRP:AKK".into()],
                    "ist" => vec!["VER:3:SIN:PRÄ:NON".into(), "VER:AUX:3:SIN:PRÄ".into()],
                    _ => vec![],
                }
            }
            fn is_known(&self, _word: &str) -> bool {
                true
            }
            fn similar_words(&self, _word: &str) -> Option<Vec<String>> {
                None
            }
        }

        let jr = rules("de", &JavaRulesData::default());
        let lex: Arc<dyn Lexicon> = Arc::new(MockLex);
        let text = "für Tony Stark. Gemeinde De Panne. Die Gelben Seiten. der Süddeutschen Zeitung. Irr / Um / Unwege. und Bis bald.";
        let at = |needle: &str, from: usize| from + text[from..].find(needle).unwrap();
        let mut cursor = 0;
        let mut tokens = Vec::new();
        let mut push_sent = |items: &[(&str, &[&str], &[&str])]| {
            let sent_off = at(items[0].0, cursor);
            tokens.push(sent_start(sent_off));
            for &(s, tags, lemmas) in items {
                let start = at(s, cursor);
                cursor = start + s.len();
                tokens.push(tok(s, start, tags, lemmas));
            }
        };
        push_sent(&[
            ("für", &["PRP:AKK"], &["für"]),
            ("Tony", &["EIG:NOM:SIN:MAS"], &["Tony"]),
            ("Stark", &["ADJ:PRD:GRU", "ZUS"], &["stark"]),
            (".", &["PKT"], &["."]),
        ]);
        push_sent(&[
            ("Gemeinde", &["SUB:NOM:SIN:FEM"], &["Gemeinde"]),
            ("De", &["PRP:MOD:NOM"], &["de"]),
            ("Panne", &["UNKNOWN"], &[]),
            (".", &["PKT"], &["."]),
        ]);
        push_sent(&[
            ("Die", &["ART:DEF:NOM:PLU:FEM"], &["der"]),
            ("Gelben", &["SUB:NOM:PLU:ADJ"], &["gelb"]),
            ("Seiten", &["SUB:NOM:PLU:FEM"], &["Seite"]),
            (".", &["PKT"], &["."]),
        ]);
        push_sent(&[
            ("der", &["ART:DEF:DAT:SIN:FEM"], &["der"]),
            ("Süddeutschen", &["SUB:DAT:SIN:FEM:ADJ"], &["süddeutsch"]),
            ("Zeitung", &["SUB:DAT:SIN:FEM"], &["Zeitung"]),
            (".", &["PKT"], &["."]),
        ]);
        push_sent(&[
            ("Irr", &["ADJ:PRD:GRU"], &["irr"]),
            ("/", &["UNKNOWN"], &[]),
            ("Um", &["PRP:AKK"], &["um"]),
            ("/", &["UNKNOWN"], &[]),
            ("Unwege", &["UNKNOWN"], &[]),
            (".", &["PKT"], &["."]),
        ]);
        push_sent(&[
            ("und", &["KON:NEB"], &["und"]),
            ("Bis", &["ADV", "PRP:AKK"], &["bis"]),
            ("bald", &["ADV:TMP"], &["bald"]),
            (".", &["PKT"], &["."]),
        ]);
        let diags = jr.diagnostics(text, &tokens, Some(&lex), None);
        let case_hits: Vec<&str> = diags
            .iter()
            .filter(|d| d.code == "DE_CASE")
            .map(|d| &text[d.span.start..d.span.end])
            .collect();
        assert_eq!(case_hits, vec!["Bis"], "unexpected DE_CASE hits: {diags:?}");
    }

    #[test]
    fn de_v9_empfohlene_zusammenschreibung() {
        let jr = rules("de", &JavaRulesData::default());
        let text = "kennen lernen. kennen zu lernen. im Stande. so dass. Mit Hilfe.";
        let mut cursor = 0;
        let at = |needle: &str, from: usize| from + text[from..].find(needle).unwrap();
        let mut tokens = Vec::new();
        let mut push_sent = |items: &[&str]| {
            tokens.push(sent_start(at(items[0], cursor)));
            for &s in items {
                let start = at(s, cursor);
                cursor = start + s.len();
                tokens.push(tok(s, start, &["UNKNOWN"], &[]));
            }
        };
        push_sent(&["kennen", "lernen", "."]);
        push_sent(&["kennen", "zu", "lernen", "."]);
        push_sent(&["im", "Stande", "."]);
        push_sent(&["so", "dass", "."]);
        push_sent(&["Mit", "Hilfe", "."]);
        let diags = jr.diagnostics(text, &tokens, None, None);
        let sugs: Vec<&str> = diags
            .iter()
            .filter(|d| d.code == "EMPFOHLENE_ZUSAMMENSCHREIBUNG")
            .map(|d| d.suggestions[0].replacement.as_str())
            .collect();
        assert_eq!(
            sugs,
            vec![
                "kennenlernen",
                "kennenzulernen",
                "imstande",
                "sodass",
                "Mithilfe"
            ]
        );
    }

    #[test]
    fn de_v10_style_rules() {
        struct MockVerbLex;
        impl Lexicon for MockVerbLex {
            fn word_tags(&self, word: &str) -> Vec<String> {
                match word {
                    "denke" | "brauche" => vec!["VER:1:SIN:PRÄ:SFT".into()],
                    _ => vec![],
                }
            }
            fn is_known(&self, _word: &str) -> bool {
                true
            }
            fn similar_words(&self, _word: &str) -> Option<Vec<String>> {
                None
            }
        }
        let jr = rules("de", &JavaRulesData::default());
        let lex: Arc<dyn Lexicon> = Arc::new(MockVerbLex);
        let text = "zu Haus. Phantasie und geographischen. denk ich. ich brauch. Haus zu Haus.";
        let mut cursor = 0;
        let at = |needle: &str, from: usize| from + text[from..].find(needle).unwrap();
        let mut tokens = Vec::new();
        let mut push_sent = |items: &[(&str, &[&str])]| {
            tokens.push(sent_start(at(items[0].0, cursor)));
            for &(s, tags) in items {
                let start = at(s, cursor);
                cursor = start + s.len();
                tokens.push(tok(s, start, tags, &[]));
            }
        };
        push_sent(&[
            ("zu", &["PRP:DAT"]),
            ("Haus", &["SUB:DAT:SIN:NEU"]),
            (".", &["PKT"]),
        ]);
        push_sent(&[
            ("Phantasie", &["SUB:NOM:SIN:FEM"]),
            ("und", &["KON:NEB"]),
            ("geographischen", &["ADJ:DAT:SIN:FEM:GRU:DEF"]),
            (".", &["PKT"]),
        ]);
        push_sent(&[
            ("denk", &["VER:IMP:SIN:SFT"]),
            ("ich", &["PRO:PER:NOM:SIN:ALG"]),
            (".", &["PKT"]),
        ]);
        push_sent(&[
            ("ich", &["PRO:PER:NOM:SIN:ALG"]),
            ("brauch", &["VER:IMP:SIN:SFT"]),
            (".", &["PKT"]),
        ]);
        push_sent(&[
            ("Haus", &["SUB:NOM:SIN:NEU"]),
            ("zu", &["PRP:DAT"]),
            ("Haus", &["SUB:DAT:SIN:NEU"]),
            (".", &["PKT"]),
        ]);
        let diags = jr.diagnostics(text, &tokens, Some(&lex), None);
        let pairs: Vec<(&str, &str)> = diags
            .iter()
            .filter(|d| {
                matches!(
                    d.code.as_str(),
                    "NACH_HAUS" | "F_ANSTATT_PH" | "ERSTE_PERSON_SIN_OHNE_E"
                )
            })
            .map(|d| (d.code.as_str(), d.suggestions[0].replacement.as_str()))
            .collect();
        assert_eq!(
            pairs,
            vec![
                ("NACH_HAUS", "Hause"),
                ("F_ANSTATT_PH", "Fantasie"),
                ("F_ANSTATT_PH", "geografischen"),
                ("ERSTE_PERSON_SIN_OHNE_E", "denke"),
                ("ERSTE_PERSON_SIN_OHNE_E", "brauche"),
            ]
        );
    }

    #[test]
    fn de_v16_erste_person_and_w_question_verbagreement() {
        struct MockVerbLex;
        impl Lexicon for MockVerbLex {
            fn word_tags(&self, word: &str) -> Vec<String> {
                match word {
                    "denke" | "wünsche" | "treffe" => vec!["VER:1:SIN:PRÄ:SFT".into()],
                    _ => vec![],
                }
            }
            fn is_known(&self, _word: &str) -> bool {
                true
            }
            fn similar_words(&self, _word: &str) -> Option<Vec<String>> {
                None
            }
        }
        let jr = rules("de", &JavaRulesData::default());
        let lex: Arc<dyn Lexicon> = Arc::new(MockVerbLex);
        let text = "Ich wünsch Glück. denk ich mir. Ich treff mich. Wie gehst es dir?";
        let mut cursor = 0usize;
        let at = |needle: &str, from: usize| from + text[from..].find(needle).unwrap();
        let mut tokens = Vec::new();
        let mut push_sent = |items: &[(&str, &[&str])]| {
            tokens.push(sent_start(at(items[0].0, cursor)));
            for &(s, tags) in items {
                let start = at(s, cursor);
                cursor = start + s.len();
                tokens.push(tok(s, start, tags, &[]));
            }
        };
        push_sent(&[
            ("Ich", &["PRO:PER:NOM:SIN:ALG"]),
            ("wünsch", &["VER:1:SIN:PRÄ:NON", "VER:IMP:SIN:NON"]),
            ("Glück", &["SUB:AKK:SIN:NEU"]),
            (".", &["PKT"]),
        ]);
        push_sent(&[
            ("denk", &["VER:1:SIN:PRÄ:SFT", "VER:IMP:SIN:SFT"]),
            ("ich", &["PRO:PER:NOM:SIN:ALG"]),
            ("mir", &["PRO:PER:DAT:SIN:ALG"]),
            (".", &["PKT"]),
        ]);
        push_sent(&[
            ("Ich", &["PRO:PER:NOM:SIN:ALG"]),
            ("treff", &["VER:1:SIN:PRÄ:NON"]),
            ("mich", &["PRO:PER:AKK:SIN:ALG"]),
            (".", &["PKT"]),
        ]);
        push_sent(&[
            ("Wie", &["PWAV"]),
            ("gehst", &["VER:2:SIN:PRÄ:SFT"]),
            ("es", &["PRO:PER:NOM:SIN:NEU"]),
            ("dir", &["PRO:PER:DAT:SIN:ALG"]),
            ("?", &["PKT"]),
        ]);
        let diags = jr.diagnostics(text, &tokens, Some(&lex), None);
        let summary: Vec<(&str, Vec<&str>)> = diags
            .iter()
            .filter(|d| {
                matches!(
                    d.code.as_str(),
                    "ERSTE_PERSON_SIN_OHNE_E" | "DE_VERBAGREEMENT"
                )
            })
            .map(|d| {
                (
                    d.code.as_str(),
                    d.suggestions
                        .iter()
                        .map(|s| s.replacement.as_str())
                        .collect(),
                )
            })
            .collect();
        assert_eq!(
            summary,
            vec![
                ("DE_VERBAGREEMENT", vec![]),
                ("ERSTE_PERSON_SIN_OHNE_E", vec!["wünsche", "wünsch’"]),
                ("ERSTE_PERSON_SIN_OHNE_E", vec!["denke", "denk’"]),
            ]
        );
    }

    #[test]
    fn de_v21_prep_adj_sug_slash_and_gen_rel() {
        let jr = rules("de", &JavaRulesData::default());
        let text = "beim privaten Firma. die Student/in geht. die Zahl der während der Zeit hergestellten Teile. alle Studenten der meisten ihrer Zeit lernen.";
        let mut cursor = 0usize;
        let at = |needle: &str, from: usize| from + text[from..].find(needle).unwrap();
        let mut tokens = Vec::new();
        let mut push_sent = |items: &[(&str, &[&str])]| {
            tokens.push(sent_start(at(items[0].0, cursor)));
            for &(s, tags) in items {
                let start = at(s, cursor);
                cursor = start + s.len();
                tokens.push(tok(s, start, tags, &[]));
            }
        };
        push_sent(&[
            ("beim", &["PRP:DAT"]),
            ("privaten", &["ADJ:DAT:SIN:MAS:GRU:DEF"]),
            ("Firma", &["SUB:DAT:SIN:FEM"]),
            (".", &["PKT"]),
        ]);
        push_sent(&[
            ("die", &["ART:DEF:NOM:SIN:FEM"]),
            ("Student", &["SUB:NOM:SIN:MAS"]),
            ("/", &["PKT"]),
            ("in", &["PRP:DAT"]),
            ("geht", &["VER:3:SIN:PRÄ:SFT"]),
            (".", &["PKT"]),
        ]);
        push_sent(&[
            ("die", &["ART:DEF:NOM:SIN:FEM"]),
            ("Zahl", &["SUB:NOM:SIN:FEM"]),
            ("der", &["ART:DEF:GEN:PLU:ALL"]),
            ("während", &["PRP:GEN"]),
            ("der", &["ART:DEF:GEN:SIN:FEM"]),
            ("Zeit", &["SUB:GEN:SIN:FEM"]),
            ("hergestellten", &["PA2:GEN:PLU:ALL:GRU:DEF"]),
            ("Teile", &["SUB:GEN:PLU:NEU"]),
            (".", &["PKT"]),
        ]);
        push_sent(&[
            ("alle", &["PRO:IND:NOM:PLU:ALL"]),
            ("Studenten", &["SUB:NOM:PLU:MAS"]),
            ("der", &["ART:DEF:GEN:SIN:FEM"]),
            ("meisten", &["PRO:IND:GEN:SIN:FEM"]),
            ("ihrer", &["PRO:POS:GEN:SIN:FEM"]),
            ("Zeit", &["SUB:GEN:SIN:FEM"]),
            ("lernen", &["VER:3:PLU:PRÄ:NON"]),
            (".", &["PKT"]),
        ]);
        let diags = jr.diagnostics(text, &tokens, None, None);
        let summary: Vec<(&str, Vec<&str>)> = diags
            .iter()
            .filter(|d| {
                matches!(
                    d.code.as_str(),
                    "DE_AGREEMENT" | "COMMA_IN_FRONT_RELATIVE_CLAUSE"
                )
            })
            .map(|d| {
                (
                    d.code.as_str(),
                    d.suggestions
                        .iter()
                        .map(|s| s.replacement.as_str())
                        .collect(),
                )
            })
            .collect();
        assert_eq!(
            summary,
            vec![("DE_AGREEMENT", vec!["bei der privaten Firma"])]
        );
    }

    #[test]
    fn de_v25_casing_finite_verb_kon_unt_and_de_panne() {
        struct MockCaseLex;
        impl Lexicon for MockCaseLex {
            fn word_tags(&self, word: &str) -> Vec<String> {
                match word {
                    "klingt" => vec!["VER:3:SIN:PRÄ:NON".into(), "VER:2:PLU:PRÄ:NON".into()],
                    "teilnehme" => vec!["VER:1:SIN:PRÄ:NON:NEB".into()],
                    "ökologische" => vec!["ADJ:NOM:SIN:FEM:GRU:SOL".into()],
                    "herzliche" => vec!["ADJ:NOM:PLU:MAS:GRU:SOL".into()],
                    "de" => vec!["FM".into()],
                    _ => vec![],
                }
            }
            fn is_known(&self, _word: &str) -> bool {
                true
            }
            fn similar_words(&self, _word: &str) -> Option<Vec<String>> {
                None
            }
        }
        let jr = rules("de", &JavaRulesData::default());
        let lex: Arc<dyn Lexicon> = Arc::new(MockCaseLex);
        let text = "Sprachen Klingt hart. Ich will Teilnehme heute. weil Ökologische Landwirtschaft hilft. Bis bald Herzliche Grüße M. Die Gemeinde De Panne.";
        let mut cursor = 0usize;
        let at = |needle: &str, from: usize| from + text[from..].find(needle).unwrap();
        let mut tokens = Vec::new();
        let mut push_sent = |items: &[(&str, &[&str])]| {
            tokens.push(sent_start(at(items[0].0, cursor)));
            for &(s, tags) in items {
                let start = at(s, cursor);
                cursor = start + s.len();
                tokens.push(tok(s, start, tags, &[]));
            }
        };
        push_sent(&[
            ("Sprachen", &["SUB:NOM:PLU:FEM"]),
            ("Klingt", &["UNKNOWN"]),
            ("hart", &["ADJ:PRD:GRU"]),
            (".", &["PKT"]),
        ]);
        push_sent(&[
            ("Ich", &["PRO:PER:NOM:SIN:ALG"]),
            ("will", &["VER:MOD:1:SIN:PRÄ"]),
            ("Teilnehme", &["UNKNOWN"]),
            ("heute", &["ADV:TMP"]),
            (".", &["PKT"]),
        ]);
        push_sent(&[
            ("weil", &["KON:UNT"]),
            ("Ökologische", &["SUB:NOM:SIN:FEM:ADJ"]),
            ("Landwirtschaft", &["SUB:NOM:SIN:FEM"]),
            ("hilft", &["VER:3:SIN:PRÄ:NON"]),
            (".", &["PKT"]),
        ]);
        push_sent(&[
            ("Bis", &["PRP:AKK"]),
            ("bald", &["ADV:TMP"]),
            ("Herzliche", &["SUB:NOM:SIN:FEM:ADJ"]),
            ("Grüße", &["SUB:NOM:PLU:MAS"]),
            ("M", &["UNKNOWN"]),
            (".", &["PKT"]),
        ]);
        push_sent(&[
            ("Die", &["ART:DEF:NOM:SIN:FEM"]),
            ("Gemeinde", &["SUB:NOM:SIN:FEM"]),
            ("De", &["UNKNOWN"]),
            ("Panne", &["SUB:NOM:SIN:FEM"]),
            (".", &["PKT"]),
        ]);
        let diags = jr.diagnostics(text, &tokens, Some(&lex), None);
        let summary: Vec<(&str, Vec<&str>)> = diags
            .iter()
            .filter(|d| d.code == "DE_CASE")
            .map(|d| {
                (
                    &text[d.span.start..d.span.end],
                    d.suggestions
                        .iter()
                        .map(|s| s.replacement.as_str())
                        .collect(),
                )
            })
            .collect();
        assert_eq!(
            summary,
            vec![
                ("Klingt", vec!["klingt"]),
                ("Teilnehme", vec!["teilnehme"]),
                ("Ökologische", vec!["ökologische"]),
                ("Herzliche", vec!["herzliche"]),
            ]
        );
    }

    #[test]
    fn en_word_repeat_beginning_flags_triple_i() {
        let jr = rules("en", &JavaRulesData::default());
        let text = "I think so. I want one. I will go now.";
        let mut cursor = 0usize;
        let at = |needle: &str, from: usize| from + text[from..].find(needle).unwrap();
        let mut tokens = Vec::new();
        let mut push_sent = |items: &[(&str, &[&str])]| {
            tokens.push(sent_start(at(items[0].0, cursor)));
            for &(s, tags) in items {
                let start = at(s, cursor);
                cursor = start + s.len();
                tokens.push(tok(s, start, tags, &[]));
            }
        };
        push_sent(&[
            ("I", &["PRP"]),
            ("think", &["VBP"]),
            ("so", &["RB"]),
            (".", &["."]),
        ]);
        push_sent(&[
            ("I", &["PRP"]),
            ("want", &["VBP"]),
            ("one", &["CD"]),
            (".", &["."]),
        ]);
        push_sent(&[
            ("I", &["PRP"]),
            ("will", &["MD"]),
            ("go", &["VB"]),
            ("now", &["RB"]),
            (".", &["."]),
        ]);
        let diags = jr.diagnostics(text, &tokens, None, None);
        let hits: Vec<(&str, &str)> = diags
            .iter()
            .filter(|d| d.code == "ENGLISH_WORD_REPEAT_BEGINNING_RULE")
            .map(|d| (d.code.as_str(), &text[d.span.start..d.span.end]))
            .collect();
        assert_eq!(hits, vec![("ENGLISH_WORD_REPEAT_BEGINNING_RULE", "I")]);
    }

    #[test]
    fn de_v32_deren_dieses_and_participial_rel() {
        struct MockDetSynth;
        impl Synthesizer for MockDetSynth {
            fn synthesize(&self, _lemma: &str, _tag: &str) -> Vec<String> {
                vec![]
            }
            fn synthesize_matching(&self, lemma: &str, pattern: &regex::Regex) -> Vec<String> {
                if lemma == "dies" && pattern.is_match("PRO:DEM:NOM:SIN:NEU:BEG") {
                    vec!["dies".into(), "dieses".into()]
                } else {
                    vec![]
                }
            }
        }
        let jr = rules("de", &JavaRulesData::default());
        let synth: Arc<dyn Synthesizer> = Arc::new(MockDetSynth);
        let text = "deren Interesse er schützt. diese System hilft. die Zahl der während der Zeit hergestellten Waren wächst.";
        let mut cursor = 0usize;
        let at = |needle: &str, from: usize| from + text[from..].find(needle).unwrap();
        let mut tokens = Vec::new();
        let mut push_sent = |items: &[(&str, &[&str], &[&str])]| {
            tokens.push(sent_start(at(items[0].0, cursor)));
            for &(s, tags, lemmas) in items {
                let start = at(s, cursor);
                cursor = start + s.len();
                tokens.push(tok(s, start, tags, lemmas));
            }
        };
        push_sent(&[
            ("deren", &["PRO:REL:GEN:PLU:ALG"], &["der"]),
            ("Interesse", &["SUB:AKK:SIN:NEU"], &["Interesse"]),
            ("er", &["PRO:PER:NOM:SIN:MAS"], &["er"]),
            ("schützt", &["VER:3:SIN:PRÄ:SFT"], &["schützen"]),
            (".", &["PKT"], &[]),
        ]);
        push_sent(&[
            (
                "diese",
                &["PRO:DEM:NOM:SIN:FEM:BEG", "PRO:DEM:AKK:SIN:FEM:BEG"],
                &["dies"],
            ),
            ("System", &["SUB:NOM:SIN:NEU"], &["System"]),
            ("hilft", &["VER:3:SIN:PRÄ:NON"], &["helfen"]),
            (".", &["PKT"], &[]),
        ]);
        push_sent(&[
            ("die", &["ART:DEF:NOM:SIN:FEM"], &["der"]),
            ("Zahl", &["SUB:NOM:SIN:FEM"], &["Zahl"]),
            ("der", &["ART:DEF:GEN:PLU:ALL"], &["der"]),
            ("während", &["PRP:GEN"], &["während"]),
            ("der", &["ART:DEF:GEN:SIN:FEM"], &["der"]),
            ("Zeit", &["SUB:GEN:SIN:FEM"], &["Zeit"]),
            (
                "hergestellten",
                &["PA2:GEN:PLU:ALL:GRU:DEF"],
                &["herstellen"],
            ),
            ("Waren", &["SUB:GEN:PLU:FEM"], &["Ware"]),
            ("wächst", &["VER:3:SIN:PRÄ:NON"], &["wachsen"]),
            (".", &["PKT"], &[]),
        ]);
        let diags = jr.diagnostics(text, &tokens, None, Some(&synth));
        let summary: Vec<(&str, &str, Vec<&str>)> = diags
            .iter()
            .filter(|d| {
                matches!(
                    d.code.as_str(),
                    "DE_AGREEMENT" | "COMMA_IN_FRONT_RELATIVE_CLAUSE"
                )
            })
            .map(|d| {
                (
                    d.code.as_str(),
                    &text[d.span.start..d.span.end],
                    d.suggestions
                        .iter()
                        .map(|s| s.replacement.as_str())
                        .collect(),
                )
            })
            .collect();
        assert_eq!(
            summary,
            vec![("DE_AGREEMENT", "diese System", vec!["dieses System"])]
        );
    }

    #[test]
    fn de_v34_stv_det_and_neb_verb_noun() {
        let jr = rules("de", &JavaRulesData::default());
        let text = "wurde ihrer Bruder. nur einer Teil. In eines fremde Land. eine große Anreize. wenn einer Hunger hat. wenn man konkrete Fächer studiert.";
        let mut cursor = 0usize;
        let at = |needle: &str, from: usize| from + text[from..].find(needle).unwrap();
        let mut tokens = Vec::new();
        let mut push_sent = |items: &[(&str, &[&str], &[&str])]| {
            tokens.push(sent_start(at(items[0].0, cursor)));
            for &(s, tags, lemmas) in items {
                let start = at(s, cursor);
                cursor = start + s.len();
                tokens.push(tok(s, start, tags, lemmas));
            }
        };
        push_sent(&[
            ("wurde", &["VER:AUX:3:SIN:PRT"], &["werden"]),
            ("ihrer", &["PRO:POS:NOM:SIN:MAS:STV"], &["ihr"]),
            ("Bruder", &["SUB:NOM:SIN:MAS"], &["Bruder"]),
            (".", &["PKT"], &[]),
        ]);
        push_sent(&[
            ("nur", &["ADV:MOD"], &["nur"]),
            ("einer", &["PRO:IND:NOM:SIN:MAS:STV"], &["ein"]),
            ("Teil", &["SUB:NOM:SIN:MAS"], &["Teil"]),
            (".", &["PKT"], &[]),
        ]);
        push_sent(&[
            ("In", &["PRP:LOK+TMP+MOD:DAT+AKK"], &["in"]),
            ("eines", &["PRO:IND:AKK:SIN:NEU:STV"], &["ein"]),
            ("fremde", &["ADJ:AKK:SIN:NEU:GRU:DEF"], &["fremd"]),
            ("Land", &["SUB:AKK:SIN:NEU"], &["Land"]),
            (".", &["PKT"], &[]),
        ]);
        push_sent(&[
            ("eine", &["ART:IND:NOM:SIN:FEM"], &["ein"]),
            ("große", &["ADJ:NOM:SIN:FEM:GRU:IND"], &["groß"]),
            (
                "Anreize",
                &["SUB:NOM:PLU:MAS", "VER:3:SIN:KJ1:SFT:NEB"],
                &["Anreiz"],
            ),
            (".", &["PKT"], &[]),
        ]);
        push_sent(&[
            ("wenn", &["KON:UNT"], &["wenn"]),
            ("einer", &["PRO:IND:NOM:SIN:MAS:STV"], &["ein"]),
            (
                "Hunger",
                &["SUB:NOM:SIN:MAS", "SUB:AKK:SIN:MAS"],
                &["Hunger"],
            ),
            ("hat", &["VER:3:SIN:PRÄ:NON"], &["haben"]),
            (".", &["PKT"], &[]),
        ]);
        push_sent(&[
            ("wenn", &["KON:UNT"], &["wenn"]),
            ("man", &["PRO:IND:NOM:SIN:ALG:STV"], &["man"]),
            ("konkrete", &["ADJ:AKK:PLU:NEU:GRU:SOL"], &["konkret"]),
            ("Fächer", &["SUB:AKK:PLU:NEU"], &["Fach"]),
            ("studiert", &["VER:3:SIN:PRÄ:SFT"], &["studieren"]),
            (".", &["PKT"], &[]),
        ]);
        let diags = jr.diagnostics(text, &tokens, None, None);
        let spans: Vec<(&str, &str)> = diags
            .iter()
            .filter(|d| d.code == "DE_AGREEMENT")
            .map(|d| (d.code.as_str(), &text[d.span.start..d.span.end]))
            .collect();
        assert_eq!(
            spans,
            vec![
                ("DE_AGREEMENT", "ihrer Bruder"),
                ("DE_AGREEMENT", "einer Teil"),
                ("DE_AGREEMENT", "eines fremde Land"),
                ("DE_AGREEMENT", "eine große Anreize"),
            ]
        );
    }

    #[test]
    fn de_v35_compound_infinitiv() {
        struct MockLex;
        impl Lexicon for MockLex {
            fn word_tags(&self, word: &str) -> Vec<String> {
                if word == "zusammenzuarbeiten" {
                    vec!["VER:EIZ:SFT".to_owned()]
                } else {
                    Vec::new()
                }
            }
            fn similar_words(&self, _word: &str) -> Option<Vec<String>> {
                None
            }
            fn is_misspelled(&self, word: &str) -> Option<bool> {
                Some(!matches!(word, "zusammenzuarbeiten" | "gutzumachen"))
            }
        }
        let jr = rules("de", &JavaRulesData::default());
        let lex: Arc<dyn Lexicon> = Arc::new(MockLex);
        let text =
            "in Gruppen zusammen zu arbeiten. gut zu machen. schnell zu laufen. um zu leben.";
        let mut cursor = 0usize;
        let at = |needle: &str, from: usize| from + text[from..].find(needle).unwrap();
        let mut tokens = Vec::new();
        let mut push_sent = |items: &[(&str, &[&str], &[&str])]| {
            tokens.push(sent_start(at(items[0].0, cursor)));
            for &(s, tags, lemmas) in items {
                let start = at(s, cursor);
                cursor = start + s.len();
                tokens.push(tok(s, start, tags, lemmas));
            }
        };
        push_sent(&[
            ("in", &["PRP:DAT"], &["in"]),
            ("Gruppen", &["SUB:DAT:PLU:FEM"], &["Gruppe"]),
            ("zusammen", &["ADV:MOD", "ZUS"], &["zusammen"]),
            ("zu", &["PRP:DAT", "ZUS"], &["zu"]),
            ("arbeiten", &["VER:INF:SFT"], &["arbeiten"]),
            (".", &["PKT"], &[]),
        ]);
        push_sent(&[
            ("gut", &["ADJ:PRD:GRU", "ZUS"], &["gut"]),
            ("zu", &["PRP:DAT", "ZUS"], &["zu"]),
            ("machen", &["VER:INF:SFT"], &["machen"]),
            (".", &["PKT"], &[]),
        ]);
        push_sent(&[
            ("schnell", &["ADJ:PRD:GRU", "ZUS"], &["schnell"]),
            ("zu", &["PRP:DAT", "ZUS"], &["zu"]),
            ("laufen", &["VER:INF:NON"], &["laufen"]),
            (".", &["PKT"], &[]),
        ]);
        push_sent(&[
            ("um", &["KON:UNT", "ZUS"], &["um"]),
            ("zu", &["PRP:DAT", "ZUS"], &["zu"]),
            ("leben", &["VER:INF:SFT"], &["leben"]),
            (".", &["PKT"], &[]),
        ]);
        let diags = jr.diagnostics(text, &tokens, Some(&lex), None);
        let summary: Vec<(&str, &str, Vec<&str>, i32)> = diags
            .iter()
            .filter(|d| d.code == "COMPOUND_INFINITIV_RULE")
            .map(|d| {
                (
                    d.code.as_str(),
                    &text[d.span.start..d.span.end],
                    d.suggestions
                        .iter()
                        .map(|s| s.replacement.as_str())
                        .collect(),
                    d.priority,
                )
            })
            .collect();
        assert_eq!(
            summary,
            vec![
                (
                    "COMPOUND_INFINITIV_RULE",
                    "zusammen zu arbeiten",
                    vec!["zusammenzuarbeiten"],
                    -60,
                ),
                (
                    "COMPOUND_INFINITIV_RULE",
                    "gut zu machen",
                    vec!["gutzumachen"],
                    -60,
                ),
            ]
        );
    }

    #[test]
    fn de_v36_relative_commas() {
        let jr = rules("de", &JavaRulesData::default());
        let text = "für das was ist. Das Geld was hilft. Das, was man lernt sollte helfen. alles was passiert könnte helfen. der ein Buch gelesen hat. , was wir tun sollten. , das studiert wird.";
        let mut cursor = 0usize;
        let at = |needle: &str, from: usize| from + text[from..].find(needle).unwrap();
        let mut tokens = Vec::new();
        let mut push_sent = |items: &[(&str, &[&str], &[&str])]| {
            tokens.push(sent_start(at(items[0].0, cursor)));
            for &(s, tags, lemmas) in items {
                let start = at(s, cursor);
                cursor = start + s.len();
                tokens.push(tok(s, start, tags, lemmas));
            }
        };
        push_sent(&[
            ("für", &["PRP:AKK"], &["für"]),
            ("das", &["PRO:DEM:AKK:SIN:NEU"], &["der"]),
            ("was", &["PRO:RIN:NOM:NEU"], &["was"]),
            ("ist", &["VER:3:SIN:PRÄ:NON"], &["sein"]),
            (".", &["PKT"], &[]),
        ]);
        push_sent(&[
            ("Das", &["ART:DEF:NOM:SIN:NEU"], &["der"]),
            ("Geld", &["SUB:NOM:SIN:NEU"], &["Geld"]),
            ("was", &["PRO:RIN:NOM:NEU"], &["was"]),
            ("hilft", &["VER:3:SIN:PRÄ:NON"], &["helfen"]),
            (".", &["PKT"], &[]),
        ]);
        push_sent(&[
            ("Das", &["PRO:DEM:NOM:SIN:NEU"], &["der"]),
            (",", &["PKT"], &[]),
            ("was", &["PRO:RIN:AKK:NEU"], &["was"]),
            ("man", &["PRO:IND:NOM:SIN:ALG:STV"], &["man"]),
            ("lernt", &["VER:3:SIN:PRÄ:SFT"], &["lernen"]),
            ("sollte", &["VER:MOD:3:SIN:KJ2"], &["sollen"]),
            ("helfen", &["VER:INF:NON"], &["helfen"]),
            (".", &["PKT"], &[]),
        ]);
        push_sent(&[
            ("alles", &["PRO:DEM:NOM:SIN:NEU"], &["all"]),
            ("was", &["PRO:RIN:NOM:NEU"], &["was"]),
            (
                "passiert",
                &["VER:3:SIN:PRÄ:SFT", "VER:PA2:SFT"],
                &["passieren"],
            ),
            ("könnte", &["VER:MOD:3:SIN:KJ2"], &["können"]),
            ("helfen", &["VER:INF:NON"], &["helfen"]),
            (".", &["PKT"], &[]),
        ]);
        push_sent(&[
            ("der", &["PRO:REL:NOM:SIN:MAS"], &["der"]),
            ("ein", &["ART:IND:AKK:SIN:NEU"], &["ein"]),
            ("Buch", &["SUB:AKK:SIN:NEU"], &["Buch"]),
            ("gelesen", &["PA2:PRD:GRU:VER", "VER:PA2:NON"], &["lesen"]),
            (
                "hat",
                &["VER:AUX:3:SIN:PRÄ", "VER:3:SIN:PRÄ:NON"],
                &["haben"],
            ),
            (".", &["PKT"], &[]),
        ]);
        let diags = jr.diagnostics(text, &tokens, None, None);
        let summary: Vec<(&str, &str)> = diags
            .iter()
            .filter(|d| {
                matches!(
                    d.code.as_str(),
                    "COMMA_IN_FRONT_RELATIVE_CLAUSE" | "COMMA_BEHIND_RELATIVE_CLAUSE"
                )
            })
            .map(|d| (d.code.as_str(), &text[d.span.start..d.span.end]))
            .collect();
        assert_eq!(
            summary,
            vec![
                ("COMMA_IN_FRONT_RELATIVE_CLAUSE", "das was"),
                ("COMMA_IN_FRONT_RELATIVE_CLAUSE", "Geld was"),
                ("COMMA_IN_FRONT_RELATIVE_CLAUSE", "alles was"),
                ("COMMA_BEHIND_RELATIVE_CLAUSE", "lernt sollte"),
                ("COMMA_BEHIND_RELATIVE_CLAUSE", "passiert könnte"),
            ]
        );
    }

    #[test]
    fn de_v36_relative_commas_negatives() {
        let jr = rules("de", &JavaRulesData::default());
        let text = ", was wir tun sollten. , das studiert wird.";
        let tokens = vec![
            sent_start(0),
            tok(",", 0, &["PKT"], &[]),
            tok("was", 2, &["PRO:RIN:AKK:NEU"], &["was"]),
            tok("wir", 6, &["PRO:PER:NOM:PLU:ALG"], &["wir"]),
            tok("tun", 10, &["VER:1:PLU:PRÄ:NON", "VER:INF:NON"], &["tun"]),
            tok("sollten", 14, &["VER:MOD:1:PLU:KJ2"], &["sollen"]),
            tok(".", 21, &["PKT"], &[]),
            sent_start(23),
            tok(",", 23, &["PKT"], &[]),
            tok("das", 25, &["PRO:REL:NOM:SIN:NEU"], &["der"]),
            tok(
                "studiert",
                29,
                &["VER:3:SIN:PRÄ:SFT", "VER:PA2:SFT"],
                &["studieren"],
            ),
            tok(
                "wird",
                38,
                &["VER:AUX:3:SIN:PRÄ", "VER:3:SIN:PRÄ:NON"],
                &["werden"],
            ),
            tok(".", 42, &["PKT"], &[]),
        ];
        let diags = jr.diagnostics(text, &tokens, None, None);
        assert!(
            diags
                .iter()
                .all(|d| d.code != "COMMA_BEHIND_RELATIVE_CLAUSE")
        );
    }

    #[test]
    fn de_v37_noun_verb_wohl_and_wovon() {
        let jr = rules("de", &JavaRulesData::default());
        let text = "Arbeiter verdienst besser. zwei kleine Kinder war dort. der Kinder hat. sich wohl fühlen. von was man spricht. für was für eine.";
        let mut cursor = 0usize;
        let at = |needle: &str, from: usize| from + text[from..].find(needle).unwrap();
        let mut tokens = Vec::new();
        let mut push_sent = |items: &[(&str, &[&str], &[&str])]| {
            tokens.push(sent_start(at(items[0].0, cursor)));
            for &(s, tags, lemmas) in items {
                let start = at(s, cursor);
                cursor = start + s.len();
                tokens.push(tok(s, start, tags, lemmas));
            }
        };
        push_sent(&[
            (
                "Arbeiter",
                &["SUB:NOM:SIN:MAS", "SUB:NOM:PLU:MAS"],
                &["Arbeiter"],
            ),
            ("verdienst", &["VER:2:SIN:PRÄ:SFT"], &["verdienen"]),
            ("besser", &["ADJ:PRD:KOM"], &["gut"]),
            (".", &["PKT"], &[]),
        ]);
        push_sent(&[
            ("zwei", &["ZAL"], &["zwei"]),
            ("kleine", &["ADJ:NOM:PLU:NEU:GRU:SOL"], &["klein"]),
            ("Kinder", &["SUB:AKK:PLU:NEU", "SUB:NOM:PLU:NEU"], &["Kind"]),
            (
                "war",
                &[
                    "VER:1:SIN:PRT:NON",
                    "VER:3:SIN:PRT:NON",
                    "VER:AUX:3:SIN:PRT",
                ],
                &["sein"],
            ),
            ("dort", &["ADV:LOK"], &["dort"]),
            (".", &["PKT"], &[]),
        ]);
        push_sent(&[
            ("der", &["PRO:REL:NOM:SIN:MAS"], &["der"]),
            ("Kinder", &["SUB:AKK:PLU:NEU", "SUB:NOM:PLU:NEU"], &["Kind"]),
            (
                "hat",
                &["VER:AUX:3:SIN:PRÄ", "VER:3:SIN:PRÄ:NON"],
                &["haben"],
            ),
            (".", &["PKT"], &[]),
        ]);
        push_sent(&[
            ("sich", &["PRO:REF:AKK:SIN:ALG"], &["sich"]),
            ("wohl", &["ADJ:PRD:GRU", "ADV:MOD"], &["wohl"]),
            ("fühlen", &["VER:INF:SFT"], &["fühlen"]),
            (".", &["PKT"], &[]),
        ]);
        push_sent(&[
            ("von", &["PRP:DAT"], &["von"]),
            ("was", &["PRO:RIN:AKK:NEU"], &["was"]),
            ("man", &["PRO:IND:NOM:SIN:ALG:STV"], &["man"]),
            ("spricht", &["VER:3:SIN:PRÄ:NON"], &["sprechen"]),
            (".", &["PKT"], &[]),
        ]);
        push_sent(&[
            ("für", &["PRP:AKK"], &["für"]),
            ("was", &["PRO:RIN:AKK:NEU"], &["was"]),
            ("für", &["PRP:AKK"], &["für"]),
            ("eine", &["ART:IND:AKK:SIN:FEM"], &["ein"]),
            (".", &["PKT"], &[]),
        ]);
        let diags = jr.diagnostics(text, &tokens, None, None);
        let summary: Vec<(&str, &str)> = diags
            .iter()
            .filter(|d| d.code != "UPPERCASE_SENTENCE_START")
            .map(|d| (d.code.as_str(), &text[d.span.start..d.span.end]))
            .collect();
        assert_eq!(
            summary,
            vec![
                ("DE_VERBAGREEMENT", "verdienst"),
                ("DE_SUBJECT_VERB_AGREEMENT", "war"),
                ("EMPFOHLENE_ZUSAMMENSCHREIBUNG", "wohl fühlen"),
                ("PRP_WAS_WO", "von was"),
            ]
        );
    }

    #[test]
    fn de_v38_leben_leben_and_ersten_mal() {
        let jr = rules("de", &JavaRulesData::default());
        let text = "mein Leben leben. zum ersten mal. nach nach dem.";
        let tokens = vec![
            sent_start(0),
            tok("mein", 0, &["PRO:POS:AKK:SIN:NEU:BEG"], &["mein"]),
            tok("Leben", 5, &["SUB:AKK:SIN:NEU"], &["Leben"]),
            tok("leben", 11, &["VER:INF:SFT"], &["leben"]),
            tok(".", 16, &["PKT"], &[]),
            sent_start(18),
            tok("zum", 18, &["PRP:DAT"], &["zu"]),
            tok("ersten", 22, &["ADJ:DAT:SIN:NEU:GRU:DEF"], &["erst"]),
            tok("mal", 29, &["ADV:MOD"], &["mal"]),
            tok(".", 32, &["PKT"], &[]),
            sent_start(34),
            tok("nach", 34, &["PRP:DAT"], &["nach"]),
            tok("nach", 39, &["PRP:DAT"], &["nach"]),
            tok("dem", 44, &["ART:DEF:DAT:SIN:NEU"], &["der"]),
            tok(".", 47, &["PKT"], &[]),
        ];
        let diags = jr.diagnostics(text, &tokens, None, None);
        let summary: Vec<(&str, &str)> = diags
            .iter()
            .filter(|d| d.code != "UPPERCASE_SENTENCE_START")
            .map(|d| (d.code.as_str(), &text[d.span.start..d.span.end]))
            .collect();
        assert_eq!(summary, vec![("GERMAN_WORD_REPEAT_RULE", "nach nach")]);
    }

    #[test]
    fn en_v39_a_vs_an_hyphenated_vowel_modifier() {
        let jr = rules(
            "en",
            &JavaRulesData {
                en_det_a: Some("university\n".to_owned()),
                en_det_an: Some("hour\n".to_owned()),
                ..Default::default()
            },
        );
        let text = "That is an environmentally-induced reduction. That is a eco-friendly car. That is an \"apple\" pie.";
        let mut cursor = 0usize;
        let at = |needle: &str, from: usize| from + text[from..].find(needle).unwrap();
        let mut tokens = Vec::new();
        let mut push_sent = |items: &[(&str, &[&str])]| {
            tokens.push(sent_start(at(items[0].0, cursor)));
            for &(s, tags) in items {
                let start = at(s, cursor);
                cursor = start + s.len();
                tokens.push(tok(s, start, tags, &[]));
            }
        };
        push_sent(&[
            ("That", &["DT"]),
            ("is", &["VBZ"]),
            ("an", &["DT"]),
            ("environmentally-induced", &["JJ"]),
            ("reduction", &["NN"]),
            (".", &["."]),
        ]);
        push_sent(&[
            ("That", &["DT"]),
            ("is", &["VBZ"]),
            ("a", &["DT"]),
            ("eco-friendly", &["JJ"]),
            ("car", &["NN"]),
            (".", &["."]),
        ]);
        push_sent(&[
            ("That", &["DT"]),
            ("is", &["VBZ"]),
            ("an", &["DT"]),
            ("\"", &["\""]),
            ("apple", &["NN"]),
            ("\"", &["\""]),
            ("pie", &["NN"]),
            (".", &["."]),
        ]);
        let diags = jr.diagnostics(text, &tokens, None, None);
        let summary: Vec<(&str, &str, Vec<&str>)> = diags
            .iter()
            .filter(|d| d.code == "EN_A_VS_AN")
            .map(|d| {
                (
                    d.code.as_str(),
                    &text[d.span.start..d.span.end],
                    d.suggestions
                        .iter()
                        .map(|s| s.replacement.as_str())
                        .collect(),
                )
            })
            .collect();
        assert_eq!(summary, vec![("EN_A_VS_AN", "a", vec!["an"])]);
    }

    #[test]
    fn en_v41_contraction_spelling() {
        let jr = rules("en", &JavaRulesData::default());
        let text = "Dont worry, I dont and shouldnt. They wont stop.";
        let mut cursor = 0usize;
        let at = |needle: &str, from: usize| from + text[from..].find(needle).unwrap();
        let mut tokens = Vec::new();
        let mut push_sent = |items: &[&str]| {
            tokens.push(sent_start(at(items[0], cursor)));
            for &s in items {
                let start = at(s, cursor);
                cursor = start + s.len();
                tokens.push(tok(s, start, &[], &[]));
            }
        };
        push_sent(&["Dont", "worry", ",", "I", "dont", "and", "shouldnt", "."]);
        push_sent(&["They", "wont", "stop", "."]);
        let diags = jr.diagnostics(text, &tokens, None, None);
        let summary: Vec<(&str, &str, Vec<&str>)> = diags
            .iter()
            .filter(|d| d.code == "EN_CONTRACTION_SPELLING")
            .map(|d| {
                (
                    d.code.as_str(),
                    &text[d.span.start..d.span.end],
                    d.suggestions
                        .iter()
                        .map(|s| s.replacement.as_str())
                        .collect(),
                )
            })
            .collect();
        assert_eq!(
            summary,
            vec![
                ("EN_CONTRACTION_SPELLING", "Dont", vec!["Don't"]),
                ("EN_CONTRACTION_SPELLING", "dont", vec!["don't"]),
                ("EN_CONTRACTION_SPELLING", "shouldnt", vec!["shouldn't"]),
            ]
        );
    }

    #[test]
    fn en_v42_unpaired_quotes_ws_before_close() {
        let jr = rules("en", &JavaRulesData::default());
        let text = "It called \" ballast water \". She said \"hello\".";
        let mut cursor = 0usize;
        let at = |needle: &str, from: usize| from + text[from..].find(needle).unwrap();
        let mut tokens = Vec::new();
        let mut push_sent = |items: &[&str]| {
            tokens.push(sent_start(at(items[0], cursor)));
            for &s in items {
                let start = at(s, cursor);
                cursor = start + s.len();
                tokens.push(tok(s, start, &[], &[]));
            }
        };
        push_sent(&["It", "called", "\"", "ballast", "water", "\"", "."]);
        push_sent(&["She", "said", "\"", "hello", "\"", "."]);
        let diags = jr.diagnostics(text, &tokens, None, None);
        let spans: Vec<(usize, usize)> = diags
            .iter()
            .filter(|d| d.code == "EN_UNPAIRED_QUOTES")
            .map(|d| (d.span.start, d.span.end))
            .collect();
        // Both quotes in `" ballast water "` are flagged; normal `"hello"` is clean.
        assert_eq!(spans, vec![(10, 11), (26, 27)]);

        // Closing quote followed by whitespace (`'LAN-party ' with`) or EOF (`" money "`)
        // pairs with its opener (matching LT 6.8 on jfleg-test-317 and jfleg-dev-383).
        let check_clean = |s: &str, items: &[&str]| {
            let mut cur = 0usize;
            let mut ts = vec![sent_start(0)];
            for &item in items {
                let start = cur + s[cur..].find(item).unwrap();
                cur = start + item.len();
                ts.push(tok(item, start, &[], &[]));
            }
            let ds = jr.diagnostics(s, &ts, None, None);
            assert!(
                ds.iter().all(|d| d.code != "EN_UNPAIRED_QUOTES"),
                "{s}: {ds:?}"
            );
        };
        check_clean(
            "A 'LAN-party ' with kids.",
            &["A", "'", "LAN-party", "'", "with", "kids", "."],
        );
        check_clean(
            "I listen \" money \"",
            &["I", "listen", "\"", "money", "\""],
        );
    }

    #[test]
    fn en_v45_specific_case() {
        let jr = rules(
            "en",
            &JavaRulesData {
                en_specific_case: Some(
                    "# comment\nDiscovery Channel\nVietnam War\nNorthern Europe\n".to_owned(),
                ),
                ..JavaRulesData::default()
            },
        );
        let text = "On the discovery channel during the Vietnam war in northern Europe and VIETNAM WAR or Discovery Channel.";
        let mut cursor = 0usize;
        let at = |needle: &str, from: usize| from + text[from..].find(needle).unwrap();
        let mut tokens = vec![sent_start(0)];
        for s in [
            "On",
            "the",
            "discovery",
            "channel",
            "during",
            "the",
            "Vietnam",
            "war",
            "in",
            "northern",
            "Europe",
            "and",
            "VIETNAM",
            "WAR",
            "or",
            "Discovery",
            "Channel",
            ".",
        ] {
            let start = at(s, cursor);
            cursor = start + s.len();
            tokens.push(tok(s, start, &[], &[]));
        }
        let diags = jr.diagnostics(text, &tokens, None, None);
        let hits: Vec<(&str, &str, Vec<&str>)> = diags
            .iter()
            .filter(|d| d.code == "EN_SPECIFIC_CASE")
            .map(|d| {
                (
                    d.code.as_str(),
                    &text[d.span.start..d.span.end],
                    d.suggestions
                        .iter()
                        .map(|s| s.replacement.as_str())
                        .collect(),
                )
            })
            .collect();
        assert_eq!(
            hits,
            vec![
                (
                    "EN_SPECIFIC_CASE",
                    "discovery channel",
                    vec!["Discovery Channel"]
                ),
                ("EN_SPECIFIC_CASE", "Vietnam war", vec!["Vietnam War"]),
                (
                    "EN_SPECIFIC_CASE",
                    "northern Europe",
                    vec!["Northern Europe"]
                ),
            ]
        );
    }

    #[test]
    fn de_v46_old_spelling() {
        let jr = rules(
            "de",
            &JavaRulesData {
                de_old_spelling: Some(
                    "# comment\ndaß;dass\ngut tun;guttun\nbeiseite legen;beiseitelegen\nleid tun|Leid tun;leidtun\nShort story;Shortstory|Short Story\n".to_owned(),
                ),
                ..JavaRulesData::default()
            },
        );
        let text = "Daß es gut tun und beiseite legen soll, kann uns Leid tun.";
        let mut cursor = 0usize;
        let at = |needle: &str, from: usize| from + text[from..].find(needle).unwrap();
        let mut tokens = vec![sent_start(0)];
        for s in [
            "Daß", "es", "gut", "tun", "und", "beiseite", "legen", "soll", ",", "kann", "uns",
            "Leid", "tun", ".",
        ] {
            let start = at(s, cursor);
            cursor = start + s.len();
            tokens.push(tok(s, start, &[], &[]));
        }
        let diags = jr.diagnostics(text, &tokens, None, None);
        let hits: Vec<(&str, &str, Vec<&str>)> = diags
            .iter()
            .filter(|d| d.code == "OLD_SPELLING_RULE")
            .map(|d| {
                (
                    d.code.as_str(),
                    &text[d.span.start..d.span.end],
                    d.suggestions
                        .iter()
                        .map(|s| s.replacement.as_str())
                        .collect(),
                )
            })
            .collect();
        assert_eq!(
            hits,
            vec![
                ("OLD_SPELLING_RULE", "Daß", vec!["Dass"]),
                ("OLD_SPELLING_RULE", "gut tun", vec!["guttun"]),
                ("OLD_SPELLING_RULE", "beiseite legen", vec!["beiseitelegen"]),
                ("OLD_SPELLING_RULE", "Leid tun", vec!["leidtun"]),
            ]
        );
    }

    #[test]
    fn de_v47_agreement_suggestions_and_suspended_hyphen() {
        struct MockSynth;
        impl Synthesizer for MockSynth {
            fn synthesize(&self, _lemma: &str, _tag: &str) -> Vec<String> {
                Vec::new()
            }
            fn synthesize_matching(&self, lemma: &str, re: &regex::Regex) -> Vec<String> {
                match lemma {
                    "neu" if re.is_match("ADJ:DAT:SIN:NEU:GRU:DEF") => vec!["neuen".to_owned()],
                    "fremd" if re.is_match("ADJ:AKK:SIN:NEU:GRU:IND") => {
                        vec!["fremdes".to_owned()]
                    }
                    "ein" if re.is_match("ART:IND:AKK:SIN:NEU") => vec!["ein".to_owned()],
                    _ => Vec::new(),
                }
            }
        }
        let synth: Arc<dyn Synthesizer> = Arc::new(MockSynth);
        let jr = rules("de", &JavaRulesData::default());

        // 1. Im neue Jahr (tagger dropped DAT from syncretic Jahr) -> Im neuen Jahr
        let t1 = "Im neue Jahr.";
        let toks1 = vec![
            sent_start(0),
            tok("Im", 0, &["PRP:LOK:DAT"], &[]),
            tok("neue", 3, &["ADJ:AKK:SIN:NEU:GRU:DEF"], &["neu"]),
            tok("Jahr", 8, &["SUB:AKK:SIN:NEU"], &["Jahr"]),
            tok(".", 12, &[], &[]),
        ];
        let d1 = jr.diagnostics(t1, &toks1, None, Some(&synth));
        let a1: Vec<_> = d1
            .iter()
            .filter(|d| d.code == "DE_AGREEMENT")
            .map(|d| {
                (
                    &t1[d.span.start..d.span.end],
                    d.suggestions
                        .iter()
                        .map(|s| s.replacement.as_str())
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        assert_eq!(a1, vec![("Im neue Jahr", vec!["Im neuen Jahr"])]);

        // 2. Suspended hyphen: meine Verkauf - und IT-Kenntnisse -> skipped
        let t2 = "meine Verkauf - und IT-Kenntnisse.";
        let toks2 = vec![
            sent_start(0),
            tok("meine", 0, &["PRO:POS:AKK:PLU:MAS:BEG"], &["mein"]),
            tok("Verkauf", 6, &["SUB:AKK:SIN:MAS"], &["Verkauf"]),
            tok("-", 14, &[], &[]),
            tok("und", 16, &["KON:NEB"], &[]),
            tok("IT-Kenntnisse", 20, &["SUB:AKK:PLU:FEM"], &[]),
            tok(".", 33, &[], &[]),
        ];
        let d2 = jr.diagnostics(t2, &toks2, None, Some(&synth));
        assert!(
            d2.iter().all(|d| d.code != "DE_AGREEMENT"),
            "suspended hyphen must be skipped: {d2:?}"
        );

        // 3. STV-only eines fremde Land -> ein fremdes Land (ART:IND fallback)
        let t3 = "In eines fremde Land.";
        let toks3 = vec![
            sent_start(0),
            tok("In", 0, &["PRP:LOK:AKK"], &[]),
            tok("eines", 3, &["PRO:IND:AKK:SIN:NEU:STV"], &["ein"]),
            tok("fremde", 9, &["ADJ:AKK:SIN:NEU:GRU:DEF"], &["fremd"]),
            tok("Land", 16, &["SUB:AKK:SIN:NEU"], &["Land"]),
            tok(".", 20, &[], &[]),
        ];
        let d3 = jr.diagnostics(t3, &toks3, None, Some(&synth));
        let a3: Vec<_> = d3
            .iter()
            .filter(|d| d.code == "DE_AGREEMENT")
            .map(|d| {
                (
                    &t3[d.span.start..d.span.end],
                    d.suggestions
                        .iter()
                        .map(|s| s.replacement.as_str())
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        assert_eq!(a3, vec![("eines fremde Land", vec!["ein fremdes Land"])]);
    }

    #[test]
    fn de_v48_plural_contracted_preps() {
        let jr = rules("de", &JavaRulesData::default());
        let text = "im Straßen und vom Kneipen.";
        let mut cursor = 0usize;
        let at = |needle: &str, from: usize| from + text[from..].find(needle).unwrap();
        let mut toks = vec![sent_start(0)];
        for (s, tags, lemmas) in [
            ("im", &["PRP:LOK:DAT"][..], &[][..]),
            ("Straßen", &["SUB:DAT:PLU:FEM"][..], &["Straße"][..]),
            ("und", &["KON:NEB"][..], &[][..]),
            ("vom", &["PRP:LOK:DAT"][..], &[][..]),
            ("Kneipen", &["SUB:DAT:PLU:FEM"][..], &["Kneipe"][..]),
            (".", &[][..], &[][..]),
        ] {
            let start = at(s, cursor);
            cursor = start + s.len();
            toks.push(tok(s, start, tags, lemmas));
        }
        let diags = jr.diagnostics(text, &toks, None, None);
        let hits: Vec<_> = diags
            .iter()
            .filter(|d| d.code == "DE_AGREEMENT")
            .map(|d| {
                (
                    &text[d.span.start..d.span.end],
                    d.suggestions
                        .iter()
                        .map(|s| s.replacement.as_str())
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        assert_eq!(
            hits,
            vec![
                ("im Straßen", vec!["in Straßen", "in den Straßen"]),
                ("vom Kneipen", vec!["von Kneipen", "von den Kneipen"]),
            ]
        );
    }

    #[test]
    fn de_v53_sentence_whitespace() {
        let jr = rules("de", &JavaRulesData::default());
        let text = "Stadt .Hier geht es weiter. Danke!NET";
        let mut cursor = 0usize;
        let at = |needle: &str, from: usize| from + text[from..].find(needle).unwrap();
        let mut toks = Vec::new();
        let mut push_sent = |items: &[&str]| {
            toks.push(sent_start(at(items[0], cursor)));
            for &s in items {
                let start = at(s, cursor);
                cursor = start + s.len();
                toks.push(tok(s, start, &[], &[]));
            }
        };
        push_sent(&["Stadt", "."]);
        push_sent(&["Hier", "geht", "es", "weiter", "."]);
        push_sent(&["Danke", "!"]);
        push_sent(&["NET"]);
        let diags = jr.diagnostics(text, &toks, None, None);
        let hits: Vec<_> = diags
            .iter()
            .filter(|d| d.code == "DE_SENTENCE_WHITESPACE")
            .map(|d| {
                (
                    &text[d.span.start..d.span.end],
                    d.suggestions
                        .iter()
                        .map(|s| s.replacement.as_str())
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        assert_eq!(hits, vec![("Hier", vec![" Hier"])]);
    }

    #[test]
    fn es_v55_unpaired_brackets_suggestions() {
        let jr_es = rules("es", &JavaRulesData::default());
        let text = "Dijo “hola y (adios.";
        let toks = vec![
            sent_start(0),
            tok("Dijo", 0, &[], &[]),
            tok("“", 5, &[], &[]),
            tok("hola", 8, &[], &[]),
            tok("y", 13, &[], &[]),
            tok("(", 15, &[], &[]),
            tok("adios", 16, &[], &[]),
            tok(".", 21, &[], &[]),
        ];
        let diags = jr_es.diagnostics(text, &toks, None, None);
        let hits: Vec<_> = diags
            .iter()
            .filter(|d| d.code == "ES_UNPAIRED_BRACKETS")
            .map(|d| {
                (
                    &text[d.span.start..d.span.end],
                    d.suggestions
                        .iter()
                        .map(|s| s.replacement.as_str())
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        assert_eq!(hits, vec![("“", vec!["“”", ""]), ("(", vec!["()", ""])]);

        let jr_es_close = rules("es", &JavaRulesData::default());
        let close_text = "cántaro’ y listo.";
        let close_toks = vec![
            sent_start(0),
            tok("cántaro", 0, &[], &[]),
            tok("’", 8, &[], &[]),
            tok("y", 12, &[], &[]),
            tok("listo", 14, &[], &[]),
            tok(".", 19, &[], &[]),
        ];
        let close_diags = jr_es_close.diagnostics(close_text, &close_toks, None, None);
        let close_hits: Vec<_> = close_diags
            .iter()
            .filter(|d| d.code == "ES_UNPAIRED_BRACKETS")
            .map(|d| {
                d.suggestions
                    .iter()
                    .map(|s| s.replacement.as_str())
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(close_hits, vec![vec!["‘’", ""]]);

        let paired_text = "Como 'Jane' hoy.";
        let paired_toks = vec![
            sent_start(0),
            tok("Como", 0, &["CS"], &["como"]),
            tok("'", 5, &[], &["'"]),
            tok("Jane", 6, &["NP00000"], &["jane"]),
            tok("'", 10, &[], &["'"]),
            tok("hoy", 12, &["RG"], &["hoy"]),
            tok(".", 15, &["Fp"], &["."]),
        ];
        let paired_diags = jr_es.diagnostics(paired_text, &paired_toks, None, None);
        assert!(
            paired_diags
                .iter()
                .all(|d| d.code != "ES_UNPAIRED_BRACKETS"),
            "{paired_diags:?}"
        );

        let english = rules("en", &JavaRulesData::default());
        let en_text = "Hello (world.";
        let en_toks = vec![
            sent_start(0),
            tok("Hello", 0, &[], &[]),
            tok("(", 6, &[], &[]),
            tok("world", 7, &[], &[]),
            tok(".", 12, &[], &[]),
        ];
        let en_diags = english.diagnostics(en_text, &en_toks, None, None);
        let en_hits: Vec<_> = en_diags
            .iter()
            .filter(|d| d.code == "EN_UNPAIRED_BRACKETS")
            .map(|d| d.suggestions.len())
            .collect();
        assert_eq!(en_hits, vec![0]);
    }

    #[test]
    fn simple_replace_skips_ignore_spelling() {
        let data = JavaRulesData {
            replace_rules: Some("Lopez=López\n".to_owned()),
            ..JavaRulesData::default()
        };
        let jr = rules("es", &data);
        let text = "Jennifer Lopez y Lopez.";
        let mut ignored_lopez = tok("Lopez", 9, &[], &[]);
        ignored_lopez.ignore_spelling = true;
        let toks = vec![
            sent_start(0),
            tok("Jennifer", 0, &[], &[]),
            ignored_lopez,
            tok("y", 15, &[], &[]),
            tok("Lopez", 17, &[], &[]),
            tok(".", 22, &[], &[]),
        ];
        let diags = jr.diagnostics(text, &toks, None, None);
        let hits: Vec<_> = diags
            .iter()
            .filter(|d| d.code == "ES_SIMPLE_REPLACE_SIMPLE_LOPEZ")
            .map(|d| (d.span.start, d.span.end))
            .collect();
        assert_eq!(hits, vec![(17, 22)]);
    }

    #[test]
    fn comma_whitespace_flags_spaces_around_single_quote() {
        let jr = rules("en", &JavaRulesData::default());
        let text = "twenty years ' time.";
        let toks = vec![
            sent_start(0),
            tok("twenty", 0, &[], &[]),
            tok("years", 7, &[], &[]),
            tok("'", 13, &[], &[]),
            tok("time", 15, &[], &[]),
            tok(".", 19, &[], &[]),
        ];
        let diags = jr.diagnostics(text, &toks, None, None);
        let hits: Vec<_> = diags
            .iter()
            .filter(|d| d.code == "COMMA_PARENTHESIS_WHITESPACE")
            .map(|d| {
                (
                    d.span.start,
                    d.span.end,
                    d.suggestions
                        .iter()
                        .map(|s| s.replacement.as_str())
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        assert_eq!(hits, vec![(12, 15, vec!["' ", " '"])]);
    }

    #[test]
    fn de_verbagreement_du_weiss_and_er_lieb_dich() {
        let jr = rules("de", &JavaRulesData::default());
        let t1 = "Du weiß dass es stimmt.";
        let toks1 = vec![
            sent_start(0),
            tok("Du", 0, &["PRO:PER:2:SIN:NOM"], &["du"]),
            tok(
                "weiß",
                3,
                &["VER:1:SIN:PRÄ", "VER:3:SIN:PRÄ", "ADJ:PRD:GRU"],
                &["wissen", "weiß"],
            ),
            tok("dass", 8, &["KON:UNT"], &["dass"]),
            tok("es", 13, &["PRO:PER:3:SIN:NOM:NEU"], &["es"]),
            tok("stimmt", 16, &["VER:3:SIN:PRÄ"], &["stimmen"]),
            tok(".", 22, &["PKT"], &["."]),
        ];
        let d1 = jr.diagnostics(t1, &toks1, None, None);
        assert!(
            d1.iter()
                .any(|d| d.code == "DE_VERBAGREEMENT" && d.span.start == 0 && d.span.end == 8),
            "{d1:?}"
        );

        let t2 = "Bist du weiß?";
        let toks2 = vec![
            sent_start(0),
            tok("Bist", 0, &["VER:AUX:2:SIN:PRÄ"], &["sein"]),
            tok("du", 5, &["PRO:PER:2:SIN:NOM"], &["du"]),
            tok(
                "weiß",
                8,
                &["VER:1:SIN:PRÄ", "VER:3:SIN:PRÄ", "ADJ:PRD:GRU"],
                &["wissen", "weiß"],
            ),
            tok("?", 12, &["PKT"], &["?"]),
        ];
        let d2 = jr.diagnostics(t2, &toks2, None, None);
        assert!(d2.iter().all(|d| d.code != "DE_VERBAGREEMENT"), "{d2:?}");

        let t3 = "Er lieb dich.";
        let toks3 = vec![
            sent_start(0),
            tok("Er", 0, &["PRO:PER:3:SIN:NOM:MAS"], &["er"]),
            tok(
                "lieb",
                3,
                &["VER:IMP:SIN", "ADJ:PRD:GRU"],
                &["lieben", "lieb"],
            ),
            tok("dich", 8, &["PRO:PER:2:SIN:AKK"], &["du"]),
            tok(".", 12, &["PKT"], &["."]),
        ];
        let d3 = jr.diagnostics(t3, &toks3, None, None);
        assert!(
            d3.iter()
                .any(|d| d.code == "DE_VERBAGREEMENT" && d.span.start == 0 && d.span.end == 7),
            "{d3:?}"
        );
    }

    #[test]
    fn en_scientific_abbrevs_and_roman_list_skip_uppercase_start() {
        let jr = rules("en", &JavaRulesData::default());
        let text = "Term on the r.h.s. describes x.";
        let toks = vec![
            sent_start(0),
            tok("Term", 0, &[], &[]),
            tok("on", 5, &[], &[]),
            tok("the", 8, &[], &[]),
            tok("r", 12, &[], &[]),
            tok(".", 13, &[], &[]),
            tok("h", 14, &[], &[]),
            tok(".", 15, &[], &[]),
            tok("s", 16, &[], &[]),
            tok(".", 17, &[], &[]),
            sent_start(19),
            tok("describes", 19, &[], &[]),
            tok("x", 29, &[], &[]),
            tok(".", 30, &[], &[]),
        ];
        let diags = jr.diagnostics(text, &toks, None, None);
        assert!(
            diags.iter().all(|d| d.code != "UPPERCASE_SENTENCE_START"),
            "{diags:?}"
        );

        let text2 = "(iii) a toy model.";
        let toks2 = vec![
            sent_start(0),
            tok("(", 0, &[], &[]),
            tok("iii", 1, &[], &[]),
            tok(")", 4, &[], &[]),
            tok("a", 6, &[], &[]),
            tok("toy", 8, &[], &[]),
            tok("model", 12, &[], &[]),
            tok(".", 17, &[], &[]),
        ];
        let diags2 = jr.diagnostics(text2, &toks2, None, None);
        assert!(
            diags2.iter().all(|d| d.code != "UPPERCASE_SENTENCE_START"),
            "{diags2:?}"
        );
    }

    #[test]
    fn unpaired_brackets_closes_across_sentence_split_before_digit_paren() {
        let jr = rules("en", &JavaRulesData::default());
        let text = "Output (Sec. 1).";
        let toks = vec![
            sent_start(0),
            tok("Output", 0, &[], &[]),
            tok("(", 7, &[], &[]),
            tok("Sec", 8, &[], &[]),
            tok(".", 11, &[], &[]),
            sent_start(13),
            tok("1", 13, &[], &[]),
            tok(")", 14, &[], &[]),
            tok(".", 15, &[], &[]),
        ];
        let diags = jr.diagnostics(text, &toks, None, None);
        assert!(
            diags.iter().all(|d| d.code != "EN_UNPAIRED_BRACKETS"),
            "{diags:?}"
        );
    }

    #[test]
    fn comma_whitespace_skips_colon_and_semicolon_in_en_de_es() {
        for lang in ["en", "de", "es"] {
            let jr = rules(lang, &JavaRulesData::default());
            for text in ["Result : positive.", "First ; second."] {
                let mut toks = vec![sent_start(0)];
                let mut pos = 0;
                for part in text.split(' ') {
                    let clean = part.trim_end_matches('.');
                    toks.push(tok(clean, pos, &[], &[]));
                    if part.ends_with('.') {
                        toks.push(tok(".", pos + clean.len(), &[], &[]));
                    }
                    pos += part.len() + 1;
                }
                let diags = jr.diagnostics(text, &toks, None, None);
                assert!(
                    diags
                        .iter()
                        .all(|d| d.code != "COMMA_PARENTHESIS_WHITESPACE"),
                    "lang={lang} text={text:?} diags={diags:?}"
                );
            }
        }
    }
}
