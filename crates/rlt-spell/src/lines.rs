//! Reading LanguageTool's word lists the way its Java code does.

use crate::java;

/// The lines `BufferedReader.readLine` yields for UTF-8 `bytes`: split at `\n`, `\r` or `\r\n`, no
/// empty line after a final terminator, malformed bytes decoded as U+FFFD (`InputStreamReader`).
pub(crate) fn read_lines(bytes: &[u8]) -> Vec<String> {
    let text = String::from_utf8_lossy(bytes);
    let mut out = Vec::new();
    let mut rest: &str = &text;
    while !rest.is_empty() {
        if let Some(i) = rest.find(['\n', '\r']) {
            out.push(rest[..i].to_owned());
            let skip = if rest[i..].starts_with("\r\n") { 2 } else { 1 };
            rest = &rest[i + skip..];
        } else {
            out.push(rest.to_owned());
            rest = "";
        }
    }
    out
}

/// `CachingWordListLoader.loadWords` (LT 6.8, `CachingWordListLoader.java:51-58`): lines that are
/// neither empty nor start with `#`, trimmed, cut at the first `#` and trimmed again.
pub(crate) fn load_words(bytes: &[u8]) -> Vec<String> {
    read_lines(bytes)
        .into_iter()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| java::trim(java::substring_before(java::trim(&l), '#')).to_owned())
        .collect()
}

/// `English.prepareLineForSpeller` (LT 6.8, `English.java:741-761`).
pub(crate) fn prepare_line_en(line: &str) -> Vec<String> {
    let parts = java::split(line, '#');
    let Some(first) = parts.first() else {
        return vec![line.to_owned()];
    };
    if line.contains('+') {
        // "while the morfologik separator is "+", multiwords with '+' can cause undesired results"
        return vec![String::new()];
    }
    let form_tag = java::split(first, '\t');
    // Java indexes `formTag[0]` unchecked; a line that is only tabs would throw there.
    let form = java::trim(form_tag.first().copied().unwrap_or_default()).to_owned();
    match form_tag.get(1) {
        Some(tag) => {
            let tag = java::trim(tag);
            if tag.starts_with("NN") || tag.starts_with("JJ") {
                vec![form]
            } else {
                vec![String::new()]
            }
        }
        None => vec![line.to_owned()],
    }
}

/// `German.prepareLineForSpeller` (LT 6.8, `German.java:690-715`).
pub(crate) fn prepare_line_de(line: &str) -> Vec<String> {
    let parts = java::split(line, '#');
    let Some(first) = parts.first() else {
        return vec![line.to_owned()];
    };
    let form_tag = java::split(first, '/');
    let Some(form) = form_tag.first() else {
        return vec![String::new()];
    };
    let mut out = vec![(*form).to_owned()];
    let tag = if form_tag.len() == 2 { form_tag[1] } else { "" };
    if tag.contains('E') {
        out.push(format!("{form}e"));
    }
    if tag.contains('S') {
        out.push(format!("{form}s"));
    }
    if tag.contains('N') {
        out.push(format!("{form}n"));
    }
    out
}

/// `Spanish.prepareLineForSpeller` (LT 6.8, `Spanish.java`).
pub(crate) fn prepare_line_es(line: &str) -> Vec<String> {
    let parts = java::split(line, '#');
    let Some(first) = parts.first() else {
        return vec![line.to_owned()];
    };
    let form_tag = java::split_any(first, &['\t', ';']);
    if form_tag.len() > 1 {
        let tag = java::trim(form_tag[1]);
        if tag.starts_with('N') || tag == "_Latin_" || tag == "LOC_ADV" {
            return vec![java::trim(form_tag[0]).to_owned()];
        }
        return vec![String::new()];
    }
    vec![line.to_owned()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_lines_splits_like_buffered_reader() {
        assert_eq!(read_lines(b"a\nb\r\nc\rd"), ["a", "b", "c", "d"]);
        assert_eq!(read_lines(b"a\n\nb\n"), ["a", "", "b"]);
        assert_eq!(read_lines(b""), [] as [&str; 0]);
    }

    #[test]
    fn load_words_skips_comments_and_cuts_tags() {
        assert_eq!(
            load_words(b"# head\n\n word #tag\n  #indented\nother"),
            ["word", "", "other"]
        );
    }

    #[test]
    fn english_lines_keep_nouns_and_adjectives_only() {
        assert_eq!(prepare_line_en("IKS Health\tNNP"), ["IKS Health"]);
        assert_eq!(prepare_line_en("run up\tVB"), [""]);
        assert_eq!(prepare_line_en("C++"), [""]);
        assert_eq!(prepare_line_en("word # note"), ["word # note"]);
        assert_eq!(prepare_line_en("#"), ["#"]);
    }

    #[test]
    fn german_lines_expand_e_s_n() {
        assert_eq!(
            prepare_line_de("Paul Sahner/S"),
            ["Paul Sahner", "Paul Sahners"]
        );
        assert_eq!(
            prepare_line_de("Hund/SEN"),
            ["Hund", "Hunde", "Hunds", "Hundn"]
        );
        assert_eq!(prepare_line_de("/"), [""]);
    }

    #[test]
    fn spanish_lines_keep_nouns_latin_and_loc_adv() {
        assert_eq!(prepare_line_es("Nueva York\tNP00G00"), ["Nueva York"]);
        assert_eq!(prepare_line_es("ipso facto;_Latin_"), ["ipso facto"]);
        assert_eq!(prepare_line_es("in situ\tLOC_ADV"), ["in situ"]);
        assert_eq!(prepare_line_es("echar de menos;VMIP3S0"), [""]);
        assert_eq!(prepare_line_es("word\t#comment"), ["word\t#comment"]);
        assert_eq!(prepare_line_es("simple # note"), ["simple # note"]);
        assert_eq!(prepare_line_es("#"), ["#"]);
    }
}
