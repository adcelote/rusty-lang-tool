//! Spanish LanguageTool 6.8 Java rules (`ES_QUESTION_MARK`).

use super::{RuleCtx, has_tag, has_tag_prefix, is_sent_start};
use crate::Diagnostic;

fn has_token(sent: &[crate::Token], needle: &str) -> bool {
    sent.iter().any(|t| t.text == needle)
}

/// LT 6.8 `QuestionMarkRule` (`ES_QUESTION_MARK`).
///
/// Flags sentences containing `?` or `!` without a matching opening `¿` or `¡`, locating the
/// insertion point after `:`, after a comma clause boundary, or at the first content token.
pub(crate) fn question_mark(ctx: &RuleCtx<'_>, out: &mut Vec<Diagnostic>) {
    for range in ctx.sentences {
        let sent = &ctx.tokens[range.clone()];
        if sent.iter().any(|t| has_tag(t, "_english_ignore_")) {
            continue;
        }
        let has_q_end = has_token(sent, "?");
        let has_excl_end = has_token(sent, "!");
        if !has_q_end && !has_excl_end {
            continue;
        }
        // Skip sentences already having both opening marks or matching the present closing mark.
        let has_q_start = has_token(sent, "¿");
        let has_excl_start = has_token(sent, "¡");

        // Skip standalone `?` / `!` or parenthesized `(?)` / `(!)`.
        if sent.iter().any(|t| t.text == "(") && sent.iter().any(|t| t.text == ")") {
            let paren_q = sent.windows(3).any(|w| {
                w[0].text == "(" && matches!(w[1].text.as_str(), "?" | "!") && w[2].text == ")"
            });
            if paren_q {
                continue;
            }
        }

        // Choose missing opening mark (`¿` takes priority over `¡` when both are absent).
        let (open_mark, close_mark, msg) = if has_q_end && !has_q_start {
            ("¿", "?", "Falta el signo de interrogación de apertura «¿».")
        } else if has_excl_end && !has_excl_start {
            ("¡", "!", "Falta el signo de exclamación de apertura «¡».")
        } else {
            continue;
        };

        // Pick insertion position matching LT `QuestionMarkRule`:
        // 1. After `:` (direct quote / question after colon)
        // 2. After comma + interrogative/conjunction/preposition/tag-question (`no`, `sí`, `eh`)
        // 3. First non-start token (skipping leading quotes/opening punctuation)
        let mut insert_idx = sent.iter().position(|t| {
            !is_sent_start(t) && !matches!(t.text.as_str(), "«" | "\"" | "'" | "“" | "—" | "-")
        });
        let Some(mut idx) = insert_idx else {
            continue;
        };

        if let Some(colon) = sent.iter().position(|t| t.text == ":")
            && colon + 1 < sent.len()
            && sent[colon + 1..].iter().any(|t| t.text == close_mark)
        {
            idx = colon + 1;
        } else {
            for (i, tok) in sent.iter().enumerate() {
                if tok.text != "," || i + 1 >= sent.len() {
                    continue;
                }
                let next = &sent[i + 1];
                let next_lower = next.text.to_lowercase();
                let is_question_clause = has_tag_prefix(next, "PT")
                    || has_tag_prefix(next, "CC")
                    || has_tag_prefix(next, "SPS00")
                    || has_tag_prefix(next, "DT")
                    || matches!(next_lower.as_str(), "no" | "sí" | "eh" | "verdad");
                if is_question_clause && sent[i + 1..].iter().any(|t| t.text == close_mark) {
                    idx = i + 1;
                    // For tag questions like `, ¿no?` keep `no` inside.
                    break;
                }
            }
        }
        // Skip opening quote right after `:` if present.
        if let Some(t) = sent.get(idx)
            && matches!(t.text.as_str(), "«" | "\"" | "'" | "“" | "—" | "-")
            && idx + 1 < sent.len()
        {
            idx += 1;
        }
        insert_idx = Some(idx);
        if let Some(i) = insert_idx {
            let tok = &sent[i];
            if tok.immunized || tok.text == open_mark || tok.text == close_mark {
                continue;
            }
            ctx.push(
                out,
                tok.span,
                "ES_QUESTION_MARK",
                "PUNCTUATION",
                msg,
                vec![format!("{open_mark}{}", tok.text)],
            );
        }
    }
}
