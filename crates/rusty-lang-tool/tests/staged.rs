//! The whole pipeline on the artifacts the web demo stages (`web/static/`: `web-artifacts.json`
//! and `artifacts/*.gz|.br`, written by `pnpm --prefix web run stage`), the same files the npm
//! package's tests use. Each test returns early when they are absent.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rusty_lang_tool::{
    ArtifactSource, CancelToken, Checker, CheckerEvent, Codec, ErrorKind, LoadOptions, Manifest,
};

const TEXT: &str = "Your going to recieve to many msgs.";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn static_dir() -> Option<PathBuf> {
    let dir = root().join("web/static");
    (dir.join("web-artifacts.json").is_file() && dir.join("artifacts/en-tagger.rkyv.gz").is_file())
        .then_some(dir)
}

macro_rules! staged_or_skip {
    () => {
        match static_dir() {
            Some(d) => d,
            None => {
                eprintln!("skip: web/static has no staged artifacts");
                return;
            }
        }
    };
}

fn builder(dir: &Path) -> rusty_lang_tool::CheckerBuilder {
    Checker::builder()
        .manifest_path(dir.join("web-artifacts.json"))
        .source(ArtifactSource::Dir(dir.join("artifacts")))
        .no_cache()
        .languages(["en"])
}

fn flagged(checker: &Checker, text: &str) -> Vec<String> {
    let r = checker.check(text).expect("checks");
    r.diagnostics
        .iter()
        .map(|d| r.text[d.range.clone()].to_owned())
        .collect()
}

#[test]
fn loads_english_and_flags_a_misspelling_with_a_usable_range() {
    let dir = staged_or_skip!();
    let checker = builder(&dir).build().expect("builds");
    checker.load("en").expect("loads");
    assert_eq!(checker.language().as_deref(), Some("en"));
    assert!(flagged(&checker, TEXT).contains(&"recieve".to_owned()));
}

#[test]
fn loads_the_brotli_encoding_too() {
    let dir = staged_or_skip!();
    let checker = builder(&dir).codec(Codec::Brotli).build().expect("builds");
    checker.load("en").expect("loads");
    assert!(flagged(&checker, TEXT).contains(&"recieve".to_owned()));
}

#[test]
fn validates_options_and_inputs() {
    let dir = staged_or_skip!();
    let kind = |b: rusty_lang_tool::CheckerBuilder| b.build().err().map(|e| e.kind());
    assert_eq!(
        kind(Checker::builder().source(ArtifactSource::Dir(dir.clone()))),
        Some(ErrorKind::InvalidOptions)
    );
    assert_eq!(
        kind(Checker::builder().manifest_path(dir.join("web-artifacts.json"))),
        Some(ErrorKind::InvalidOptions)
    );
    assert_eq!(
        kind(builder(&dir).max_live_languages(0)),
        Some(ErrorKind::InvalidOptions)
    );
    assert_eq!(
        kind(builder(&dir).languages(["en", "xx"])),
        Some(ErrorKind::UnknownLanguage)
    );
    assert_eq!(
        kind(
            builder(&dir)
                .manifest_path(dir.join("nope.json"))
                .manifest_path(dir.join("missing.json"))
                .languages(["zz"])
        ),
        Some(ErrorKind::UnknownLanguage),
        "the first readable manifest wins"
    );
    assert_eq!(
        kind(
            Checker::builder()
                .manifest_path(dir.join("nope.json"))
                .source(ArtifactSource::Dir(dir.clone()))
        ),
        Some(ErrorKind::ManifestUnavailable)
    );

    let checker = builder(&dir).max_text_len(10).build().expect("builds");
    assert_eq!(
        checker.check("short").err().map(|e| e.kind()),
        Some(ErrorKind::NotLoaded)
    );
    assert_eq!(
        checker.load("de").err().map(|e| e.kind()),
        Some(ErrorKind::UnknownLanguage)
    );
    checker.load("en").expect("loads");
    assert_eq!(
        checker.check(&"x".repeat(11)).err().map(|e| e.kind()),
        Some(ErrorKind::InputTooLarge)
    );
}

#[test]
fn uses_a_later_source_when_the_first_serves_wrong_bytes() {
    let dir = staged_or_skip!();
    let tmp = tempfile::tempdir().expect("tmp");
    for entry in std::fs::read_dir(dir.join("artifacts")).expect("read") {
        let entry = entry.expect("entry");
        std::fs::write(tmp.path().join(entry.file_name()), b"not the file").expect("write");
    }
    let failed = Arc::new(AtomicUsize::new(0));
    let seen = failed.clone();
    let checker = Checker::builder()
        .manifest_path(dir.join("web-artifacts.json"))
        .source(ArtifactSource::Dir(tmp.path().to_owned()))
        .source(ArtifactSource::Dir(dir.join("artifacts")))
        .no_cache()
        .languages(["en"])
        .on_event(move |e| {
            if matches!(e, CheckerEvent::SourceFailed { .. }) {
                seen.fetch_add(1, Ordering::SeqCst);
            }
        })
        .build()
        .expect("builds");
    checker.load("en").expect("loads");
    assert!(
        failed.load(Ordering::SeqCst) >= 5,
        "every file failed once on the broken source"
    );
}

#[test]
fn rejects_a_hash_matching_artifact_the_engine_cannot_read_after_one_retry() {
    let dir = staged_or_skip!();
    // The grammar entry points at the tagger's file: hash and size match, the engine rejects it.
    // This is what an artifact built for another engine version looks like.
    let mut manifest =
        Manifest::from_json(&std::fs::read(dir.join("web-artifacts.json")).expect("read"))
            .expect("parses");
    let en = manifest.languages.get_mut("en").expect("en");
    let tagger = en.files["tagger.rkyv"].clone();
    en.files.insert("grammar.rkyv".into(), tagger);
    let tmp = tempfile::tempdir().expect("tmp");
    let reads = Arc::new(AtomicUsize::new(0));
    let checker = Checker::builder()
        .manifest(manifest)
        .source(ArtifactSource::Dir(dir.join("artifacts")))
        .cache_dir(tmp.path())
        .languages(["en"])
        .build()
        .expect("builds");
    let counter = reads.clone();
    let progress = move |p: rusty_lang_tool::Progress| {
        if p.loaded == 0 {
            counter.fetch_add(1, Ordering::SeqCst);
        }
    };
    let err = checker
        .load_with(
            "en",
            &LoadOptions {
                on_progress: Some(&progress),
                ..LoadOptions::default()
            },
        )
        .expect_err("rejected");
    assert_eq!(err.kind(), ErrorKind::ArtifactInvalid);
    assert_eq!(
        reads.load(Ordering::SeqCst),
        2,
        "built twice: the second time after evicting the cache"
    );
}

#[test]
fn reads_a_built_resources_tree() {
    let res = root().join("resources");
    if !res.join("en/grammar.rkyv").is_file() {
        eprintln!("skip: resources/en is not built");
        return;
    }
    let checker = Checker::from_resources(&res).expect("finds languages");
    assert!(checker.languages().iter().any(|l| l.code == "en"));
    checker.load("en").expect("loads");
    assert!(flagged(&checker, TEXT).contains(&"recieve".to_owned()));
    if res.join("de/grammar.rkyv").is_file() && res.join("de/spell.rkyv").is_file() {
        checker.load("de").expect("loads de");
        let de = checker
            .check("Das haus und wir müßen daß machen.")
            .expect("checks de");
        let hit = |word: &str, sug: &str| {
            de.diagnostics.iter().any(|d| {
                de.text[d.range.clone()] == *word && d.suggestions.iter().any(|s| s == sug)
            })
        };
        assert!(
            hit("haus", "Haus"),
            "lowercase noun should suggest Haus: {de:?}"
        );
        assert!(
            hit("müßen", "müssen"),
            "umlaut typo should suggest müssen: {de:?}"
        );
        assert!(
            hit("daß", "dass"),
            "prohibited daß should suggest dass: {de:?}"
        );
    }
    assert_eq!(
        Checker::from_resources(root().join("crates"))
            .err()
            .map(|e| e.kind()),
        Some(ErrorKind::InvalidOptions)
    );
}

/// An http server over `dir` that waits `delay` before each answer, counting requests.
fn slow_server(dir: PathBuf, delay: Duration) -> (String, Arc<AtomicUsize>) {
    let server = tiny_http::Server::http("127.0.0.1:0").expect("bind");
    let url = format!("http://{}/", server.server_addr().to_ip().expect("ip"));
    let hits = Arc::new(AtomicUsize::new(0));
    let count = hits.clone();
    std::thread::spawn(move || {
        for req in server.incoming_requests() {
            count.fetch_add(1, Ordering::SeqCst);
            let name = req.url().trim_start_matches('/').to_owned();
            let dir = dir.clone();
            std::thread::spawn(move || {
                std::thread::sleep(delay);
                let _ = match std::fs::read(dir.join(&name)) {
                    Ok(body) if !name.contains('/') => {
                        req.respond(tiny_http::Response::from_data(body))
                    }
                    _ => req.respond(tiny_http::Response::empty(404)),
                };
            });
        }
    });
    (url, hits)
}

#[test]
fn downloads_over_http() {
    let dir = staged_or_skip!();
    let (url, hits) = slow_server(dir.join("artifacts"), Duration::ZERO);
    let checker = Checker::builder()
        .manifest_path(dir.join("web-artifacts.json"))
        .source(ArtifactSource::url(url).expect("url"))
        .no_cache()
        .languages(["en"])
        .build()
        .expect("builds");
    checker.load("en").expect("loads");
    assert!(hits.load(Ordering::SeqCst) >= 5);
    assert!(flagged(&checker, TEXT).contains(&"recieve".to_owned()));
}

#[test]
fn cancels_a_load_and_lets_a_newer_one_replace_an_older_one() {
    let dir = staged_or_skip!();
    let (url, _) = slow_server(dir.join("artifacts"), Duration::from_millis(300));
    let checker = Arc::new(
        Checker::builder()
            .manifest_path(dir.join("web-artifacts.json"))
            .source(ArtifactSource::url(url).expect("url"))
            .no_cache()
            .attempts(1)
            .languages(["en"])
            .build()
            .expect("builds"),
    );

    let cancel = CancelToken::new();
    let (c, t) = (checker.clone(), cancel.clone());
    let first = std::thread::spawn(move || {
        c.load_with(
            "en",
            &LoadOptions {
                cancel: Some(t),
                ..LoadOptions::default()
            },
        )
    });
    std::thread::sleep(Duration::from_millis(50));
    cancel.cancel();
    assert_eq!(
        first.join().expect("join").err().map(|e| e.kind()),
        Some(ErrorKind::Cancelled)
    );
    assert_eq!(checker.language(), None);

    // Start the newer load only once the older one is downloading (its first progress report
    // comes after it registered as the current load), not after a guessed sleep.
    let (started, wait) = std::sync::mpsc::sync_channel::<()>(1);
    let c = checker.clone();
    let older = std::thread::spawn(move || {
        let progress = move |_: rusty_lang_tool::Progress| {
            let _ = started.try_send(());
        };
        c.load_with(
            "en",
            &LoadOptions {
                on_progress: Some(&progress),
                ..LoadOptions::default()
            },
        )
    });
    wait.recv().expect("the older load started");
    checker.load("en").expect("the newer load finishes");
    assert_eq!(
        older.join().expect("join").err().map(|e| e.kind()),
        Some(ErrorKind::Cancelled)
    );
    assert_eq!(checker.language().as_deref(), Some("en"));
}

#[test]
fn checks_from_several_threads_at_once() {
    let dir = staged_or_skip!();
    let checker = Arc::new(builder(&dir).build().expect("builds"));
    checker.load("en").expect("loads");
    let results = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                let r = flagged(&checker, TEXT);
                results.lock().expect("lock").push(r);
            });
        }
    });
    let results = results.into_inner().expect("lock");
    assert!(results.windows(2).all(|w| w[0] == w[1]) && results.len() == 4);
}

/// Every language whose files are all staged.
fn staged_languages(dir: &Path) -> Vec<String> {
    let manifest =
        Manifest::from_json(&std::fs::read(dir.join("web-artifacts.json")).expect("read"))
            .expect("parses");
    manifest
        .languages
        .iter()
        .filter(|(_, l)| {
            l.files
                .values()
                .all(|a| dir.join("artifacts").join(&a.gzip.asset).is_file())
        })
        .map(|(c, _)| c.clone())
        .collect()
}

#[test]
fn random_text_gives_ranges_on_character_boundaries_in_every_staged_language() {
    use proptest::test_runner::{Config, TestRunner};
    let dir = staged_or_skip!();
    for code in staged_languages(&dir) {
        let checker = Checker::builder()
            .manifest_path(dir.join("web-artifacts.json"))
            .source(ArtifactSource::Dir(dir.join("artifacts")))
            .no_cache()
            .languages([code.as_str()])
            .build()
            .expect("builds");
        checker.load(&code).expect("loads");
        let mut runner = TestRunner::new(Config {
            cases: 200,
            ..Config::default()
        });
        // Arbitrary Unicode, and word-like text in the language's own spelling alphabet, which yields
        // misspellings with suggestions so the fix invariants below get exercised (Latin letters
        // alone never do for Arabic, whose speller checks only Arabic-script words).
        let alphabet: String = rlt_lang::config(&code)
            .expect("a staged language is configured")
            .spell
            .alphabet
            .chars()
            .flat_map(|c| {
                let special = matches!(c, '\\' | '^' | '-' | '[' | ']');
                special.then_some('\\').into_iter().chain([c])
            })
            .collect();
        let text = proptest::prop_oneof![
            proptest::string::string_regex("\\PC{0,120}").expect("regex"),
            proptest::string::string_regex("([a-zäöüßé]{1,9}[ ,.!?]{1,2}){1,14}").expect("regex"),
            proptest::string::string_regex(&format!("([{alphabet}]{{1,9}}[ ,.!?]{{1,2}}){{1,14}}"))
                .expect("regex"),
        ];
        let with_fixes = std::cell::Cell::new(0);
        runner
            .run(&text, |text| {
                let r = checker.check(&text).expect("checks");
                for d in &r.diagnostics {
                    proptest::prop_assert!(
                        d.range.start <= d.range.end && d.range.end <= text.len()
                    );
                    proptest::prop_assert!(
                        text.is_char_boundary(d.range.start) && text.is_char_boundary(d.range.end)
                    );
                }
                // Planned fixes are ordered and disjoint, and applying them leaves the text outside
                // the planned ranges as it was.
                let plan = rusty_lang_tool::plan_fixes(&r.diagnostics);
                for pair in plan.windows(2) {
                    proptest::prop_assert!(pair[0].range.end <= pair[1].range.start);
                }
                let fixed = rusty_lang_tool::apply_edits(&text, &plan);
                let mut at = 0;
                let mut out_at = 0;
                for e in &plan {
                    let kept = &text[at..e.range.start];
                    proptest::prop_assert_eq!(&fixed[out_at..out_at + kept.len()], kept);
                    out_at += kept.len() + e.text.len();
                    at = e.range.end;
                }
                proptest::prop_assert_eq!(&fixed[out_at..], &text[at..]);
                if !plan.is_empty() {
                    with_fixes.set(with_fixes.get() + 1);
                }
                Ok(())
            })
            .unwrap_or_else(|e| panic!("{code}: {e}"));
        let with_fixes = with_fixes.get();
        eprintln!("{code}: {with_fixes} of 200 random texts had fixes to apply");
        assert!(
            with_fixes > 0,
            "{code}: the generator never produced a fixable text"
        );
    }
}

#[test]
fn the_clock_decides_the_year_of_a_date_without_one() {
    use rusty_lang_tool::{Date, FixedClock};
    let dir = staged_or_skip!();
    // Ask the manifest, not one file: staging another language rewrites the manifest and leaves
    // earlier German files behind, which a file check alone takes for German being staged.
    if !staged_languages(&dir).iter().any(|c| c == "de") {
        eprintln!("skip: German is not staged");
        return;
    }
    // "Samstag, 23.08." names no year, so LT's DateCheckFilter takes the current one: 23 August
    // was a Saturday in 2014 and a Sunday in 2015.
    let text = "Der Termin ist am Samstag, 23.08. in Berlin.";
    let weekday_messages = |year: i32| -> Vec<String> {
        let checker = Checker::builder()
            .manifest_path(dir.join("web-artifacts.json"))
            .source(ArtifactSource::Dir(dir.join("artifacts")))
            .no_cache()
            .languages(["de"])
            .clock(Arc::new(FixedClock(Date::new(year, 1, 1).expect("date"))))
            .build()
            .expect("builds");
        checker.load("de").expect("loads");
        let r = checker.check(text).expect("checks");
        r.diagnostics
            .into_iter()
            .filter(|d| d.code.starts_with("DE_DATE_WEEKDAY"))
            .map(|d| d.message)
            .collect()
    };
    assert_eq!(weekday_messages(2014), Vec::<String>::new());
    // The message names the clock's year, so this cannot pass on the real date by coincidence.
    let in_2015 = weekday_messages(2015);
    assert!(
        in_2015.len() == 1 && in_2015[0].contains("23.08.2015"),
        "{in_2015:?}"
    );
}

#[test]
fn reports_compounds_written_apart_from_the_staged_lists() {
    let dir = staged_or_skip!();
    if !staged_languages(&dir).iter().any(|c| c == "de") {
        eprintln!("skip: German is not staged");
        return;
    }
    let checker = Checker::builder()
        .manifest_path(dir.join("web-artifacts.json"))
        .source(ArtifactSource::Dir(dir.join("artifacts")))
        .no_cache()
        .languages(["de"])
        .build()
        .expect("builds");
    checker.load("de").expect("loads");
    // LT's own example for DE_COMPOUNDS (GermanCompoundRuleTest): only the compound rule's
    // match, the overlapping XML rules dropped as LT drops them.
    let r = checker
        .check("Wenn es schlimmer wird, solltest Du zum HNO Arzt gehen.")
        .expect("checks");
    let compounds: Vec<(&str, &str, &[String])> = r
        .diagnostics
        .iter()
        .filter(|d| d.range.start < 44 && d.range.end > 40)
        .map(|d| {
            (
                d.code.as_str(),
                &r.text[d.range.clone()],
                &d.suggestions[..],
            )
        })
        .collect();
    assert_eq!(
        compounds,
        [("DE_COMPOUNDS", "HNO Arzt", &["HNO-Arzt".to_owned()][..])]
    );
}
