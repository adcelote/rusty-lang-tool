//! Agreement with LanguageTool 6.8 on the Java probe's verdicts.
//!
//! `tools/spell-probe/SpellProbe.java` writes `target/spell-probe/<lang>/words.java.jsonl`
//! (`{"w":word,"m":isMisspelled}`) and `phrases.java.jsonl` (`{"p":phrase,"a":accepted,
//! "s":suggestions}`); `cargo xtask build-spell --lang <lang>` writes the artifact. The tests skip
//! when either is missing.

use std::path::PathBuf;

use rlt_spell::LtSpelling;
use serde_json::Value;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn load(lang: &str) -> Option<LtSpelling> {
    let path = root().join(format!("resources/{lang}/spell.rkyv"));
    let Ok(bytes) = std::fs::read(&path) else {
        eprintln!(
            "skip: {} not built (cargo xtask build-spell --lang {lang})",
            path.display()
        );
        return None;
    };
    Some(LtSpelling::from_bytes(&bytes).expect("artifact loads"))
}

fn probe_lines(lang: &str, name: &str) -> Option<Vec<Value>> {
    let path = root().join(format!("target/spell-probe/{lang}/{name}.java.jsonl"));
    let Ok(text) = std::fs::read_to_string(&path) else {
        eprintln!("skip: {} absent (run tools/spell-probe)", path.display());
        return None;
    };
    Some(
        text.lines()
            .map(|l| serde_json::from_str(l).expect("probe line is JSON"))
            .collect(),
    )
}

fn words(lang: &str) {
    let (Some(spell), Some(lines)) = (load(lang), probe_lines(lang, "words")) else {
        return;
    };
    let mut bad: Vec<String> = Vec::new();
    for v in &lines {
        let w = v["w"].as_str().expect("w");
        let java = v["m"].as_bool().expect("m");
        if spell.is_misspelled(w) != java {
            bad.push(format!("{w:?} java={java}"));
        }
    }
    eprintln!("{lang} words: {} of {} disagree", bad.len(), lines.len());
    for b in bad.iter().take(40) {
        eprintln!("  {b}");
    }
    assert_eq!(bad, [] as [String; 0]);
}

fn phrases(lang: &str) {
    let (Some(spell), Some(lines)) = (load(lang), probe_lines(lang, "phrases")) else {
        return;
    };
    let mut bad: Vec<String> = Vec::new();
    for v in &lines {
        let p = v["p"].as_str().expect("p");
        let a = v["a"].as_bool().expect("a");
        let java: Vec<&str> = v["s"]
            .as_array()
            .expect("s")
            .iter()
            .map(|s| s.as_str().expect("string"))
            .collect();
        let ours = spell.multitoken_suggestions(p, a);
        if ours != java {
            bad.push(format!("{p:?} a={a}: java={java:?} ours={ours:?}"));
        }
    }
    eprintln!("{lang} phrases: {} of {} disagree", bad.len(), lines.len());
    for b in bad.iter().take(40) {
        eprintln!("  {b}");
    }
    assert_eq!(bad, [] as [String; 0]);
}

#[test]
fn en_words_agree_with_languagetool() {
    words("en");
}

#[test]
fn en_phrases_agree_with_languagetool() {
    phrases("en");
}

#[test]
fn de_words_agree_with_languagetool() {
    words("de");
}

#[test]
fn de_phrases_agree_with_languagetool() {
    phrases("de");
}

#[test]
fn es_words_agree_with_languagetool() {
    words("es");
}

#[test]
fn es_phrases_agree_with_languagetool() {
    phrases("es");
}
