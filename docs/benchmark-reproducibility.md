# Benchmark Reproducibility & Validation Guide

This document defines the **exact** benchmark suite, dataset fingerprints, LanguageTool version,
build commands, CLI flags, scoring definitions, and reference scores used to validate changes on
`adcelote/rusty-lang-tool` (stacked fork chain through **`de-es-en-v66` @ `2b95807`, PR #73**).

If another agent or contributor validates a follow-up change, use **these exact inputs, flags, and
artifacts**. Do not compare numbers produced with different subsets, different detokenization,
different LT versions, or without `--exclude-picky --no-confusion`.

---

## 1. License & Hygiene Rules (Never Violate)

Never commit any of the following to git:
- LanguageTool LGPL checkout or runtime jars (`resources/lt/`, `tools/lt-runtime/`, `tools/lib/`, `tools/out/`)
- Built runtime artifacts (`resources/*/*.rkyv`, `resources/*/ngrams/`)
- Benchmark outputs or caches (`target/`, `target/eval-real/`)
- External corpora (`/tmp/cowsl2h/`, `/tmp/jfleg/`, `/tmp/fm/`, `/tmp/en_spell/`, `/tmp/bench_*.jsonl`)

All datasets and LT 6.8 caches live locally outside git (under `/tmp/` and gitignored `target/` /
`resources/`).

---

## 2. Reference Environment

Recorded on the reference run (`de-es-en-v66` @ `2b95807`):

| Component | Reference Value |
|---|---|
| `LT_VERSION` | `v6.8` (pinned in `xtask/src/main.rs`) |
| `rustc` | `rustc 1.102.0-nightly (61893d563 2026-12-04)` |
| `java` | `openjdk version "21.0.13.0.3" 2026-10-24` |
| CPUs (`nproc`) | `2` (latencies below are single-process wall time on 2 vCPU; compare latency deltas on the same machine, never cross-host absolute ms) |

---

## 3. Building Identical Runtime Artifacts

Build the pinned LanguageTool 6.8 checkout and per-language artifacts for `en`, `de`, and `es`:

```bash
cargo xtask fetch-lt
cargo xtask build-lang --lang en
cargo xtask build-lang --lang de
cargo xtask build-lang --lang es
cargo xtask build-spell --lang en
cargo xtask build-spell --lang de
cargo xtask build-spell --lang es
```

`crates/rlt-lang/src/lib.rs::extra_grammar_xml_paths()` automatically folds in:
- **all languages:** `<rules>/style.xml`
- **`en`:** `<rules>/en-US/grammar.xml`, `<rules>/en-US/style.xml`
- **`de`:** `<rules>/de-DE-AT/grammar.xml`

(Optional, for L3 oracle runs only — **disabled** in the main `eval-real` scoreboard via
`--no-confusion`:)

```bash
cargo xtask fetch-ngrams
cargo xtask build-confusion --lang en
cargo xtask build-confusion --lang de --source lt-ngrams
cargo xtask build-confusion --lang es --source lt-ngrams
```

Reference artifact sizes on disk (`resources/*/*.rkyv`):

| Language | `grammar.rkyv` | `spell.rkyv` | `confusion.rkyv` (optional) |
|---|---|---|---|
| `de` | `5.7M` | `15M` | `9.5M` |
| `en` | `14M` | `1.3M` | `959K` |
| `es` | `2.6M` | `3.4M` | `170K` |

> **Runtime-injected Java rule tables:** `EN_SPECIFIC_CASE` (`resource/en/specific_case.txt`, PR #52)
> and `OLD_SPELLING_RULE` (`resource/de/alt_neu.csv`, PR #53) are loaded dynamically from the LT 6.8
> checkout at runtime in `crates/rlt-cli/src/oracle_score.rs` (zero LGPL data committed).

---

## 4. Canonical Benchmark Suite (10 Suites, 11,606 Sentences)

All files are JSONL (one JSON object per line). Verify **exact SHA-256** before comparing numbers:

| Suite label | Lang | Local path | Lines | Words | Chars | JSONL keys | GEC | Source / Notes |
|---|---|---|---:|---:|---:|---|---|---|
| `cows-es-full` | `es` | `/tmp/cowsl2h/cows_es_full.jsonl` | 4,978 | 60,784 | 340,785 | `id, src, tgt` | yes | `ucdaviscl/cowsl2h` (`terrible.S19`, `chaplin.S21`, `famous.S17`), 232 aligned essays, IDs `cows-201268-0`..`cows-102604-8` |
| `cows-es-800` | `es` | `/tmp/cowsl2h/cows_es_all.jsonl` | 800 | 10,115 | 55,725 | `id, src, tgt` | yes | `ucdaviscl/cowsl2h` (`terrible.S19`, `chaplin.S21`, `famous.S17`), IDs `cows-201268-0`..`cows-170086-7` |
| `bench_es` | `es` | `/tmp/bench_es.jsonl` | 330 | 3,604 | 20,362 | `id, kind, text` | no | 300 sentences + 30 paragraphs (`s0`..`p29`) |
| `bench_de` | `de` | `/tmp/bench_de.jsonl` | 330 | 4,232 | 25,810 | `id, kind, text` | no | 300 sentences + 30 paragraphs (`s0`..`p29`) |
| `bench_en` | `en` | `/tmp/bench_en.jsonl` | 330 | 5,880 | 32,446 | `id, kind, text` | no | 300 sentences + 30 paragraphs (`s0`..`p29`) |
| `fm-dev-500` | `de` | `/tmp/fm/fm_dev_detok_500.jsonl` | 500 | 8,083 | 52,506 | `id, text, tgt` | yes | Falko-MERLIN dev, detokenized, 500 items (`fm-dev-0`..`fm-dev-499`) |
| `fm-test-all-lt` | `de` | `/tmp/fm/fm_test_detok_all.jsonl` | 2,337 | 31,948 | 202,768 | `id, text, tgt` | yes | Falko-MERLIN test, detokenized, full (`fm-test-0`..`fm-test-2336`) |
| `jfleg-dev` | `en` | `/tmp/jfleg/jfleg_dev_detok.jsonl` | 754 | 12,703 | 69,911 | `id, src, tgt` | yes | JFLEG dev, detokenized, single ref `dev.ref0` (`jfleg-dev-0`..`jfleg-dev-753`) |
| `jfleg-test` | `en` | `/tmp/jfleg/jfleg_test_detok.jsonl` | 747 | 12,732 | 70,573 | `id, src, tgt` | yes | JFLEG test, detokenized, single ref `test.ref0` (`jfleg-test-0`..`jfleg-test-746`) |
| `en-spell-500` | `en` | `/tmp/en_spell/en_spell_500.jsonl` | 500 | 2,500 | 15,096 | `id, text, tgt` | yes | Norvig `spell-errors.txt`, 500 items (`en-sp-0`..`en-sp-499`) |

### Exact Input SHA-256 Checksums

```text
47479bc5fdbbc927e2ec3cbf2f8ea6c861ad12135f158e9f12ec5d37ec47e317  /tmp/cowsl2h/cows_es_full.jsonl
ce1870452ad8cd578e516933171c35cf83c9effd49f248fc3e27ebcade2ee404  /tmp/cowsl2h/cows_es_all.jsonl
fee5b958308b98d7ac9e442a45c75c8dcb65e4f91f22e72036fa816508d24b3d  /tmp/bench_es.jsonl
7b8980123c5c275be1c5952120c20082ab21a2124b0bbf52ea95a0ef6ddb7ab0  /tmp/bench_de.jsonl
1631e0813358512a93856db9c86c3978cf3d0e40e9d1cc013718deaac42ed614  /tmp/bench_en.jsonl
189dd89e15844b2a50138b8e60ecd97b2cd4c5b9771b4b9a831482cef0f79ccc  /tmp/fm/fm_dev_detok_500.jsonl
52ec9a515a4eb8a0920be89c472ff3ac9dc3109d2ccb06dac4a767eaee1c863b  /tmp/fm/fm_test_detok_all.jsonl
3125972ad6da79df124198d02fe8be714331740587f1c567de88fd7c475b6de7  /tmp/jfleg/jfleg_dev_detok.jsonl
f48c7af80410d65cc701e77d56297b5d0edbab4a62fe5cdc98f5ebec86654734  /tmp/jfleg/jfleg_test_detok.jsonl
67abd9500536b475a637a548535144cbae20a6bff209930b9f0b785b4bb3e5a3  /tmp/en_spell/en_spell_500.jsonl
```

### Corresponding LanguageTool 6.8 Cache Files (`target/eval-real/lt-cache/`)

`xtask eval-real` keys LT 6.8 probe caches by `sha256(<version> + <lang> + <probe_in>)[..16]`
(see `xtask/src/eval_real.rs`). If your inputs match identically, `eval-real` will hit or recreate
these exact filenames:

| Suite label | Cache file | SHA-256 |
|---|---|---|
| `cows-es-full` | `es-6.8-7006057084538f3d.jsonl` | `7aee9c466407c8c09d2048bb3ff43d06060c7e02a2e711d5414e5e5cb9b77f71` |
| `cows-es-800` | `es-6.8-cdd92a105c2e60eb.jsonl` | `cdcf965ad790bfa9bea45b609a12ecff080fb4d4db20e7aa0d381d75889ebcfe` |
| `bench_es` | `es-6.8-cc82e8bc7e76d733.jsonl` | `4caba4d1a2cb1b836bbdd5060b4720fc7e63b393604e9008870865e95d6fe76c` |
| `bench_de` | `de-6.8-0721fcec8222d3ad.jsonl` | `e5ec50561871b4598ff00bff31fb6f0a15887395eb78f880e5252bca5fcea81e` |
| `bench_en` | `en-6.8-503907ecda0f5f0b.jsonl` | `38c217cf3fec748537fd09578428c16f069f4b05ef97e83605adba9e2c2c3e55` |
| `fm-dev-500` | `de-6.8-b2fb52b5d85cbffd.jsonl` | `bd28f4e0c4de8b028b8e2a7bf777ea372a3b7fb66b56dcc1152766b81762d6ae` |
| `fm-test-all-lt` | `de-6.8-c7d9066c5aa11198.jsonl` | `8117f5938713c38711d9f75079879869bbd4ced0afb39a9b14aa3f64145285b9` |
| `jfleg-dev` | `en-6.8-393bb550220245d3.jsonl` | `0c8da4986416b879ab520299ad7b7e4010065b649278a38953065ab12853a504` |
| `jfleg-test` | `en-6.8-c202ec4e4a978f62.jsonl` | `81c224692adefed2abb928810e7a5ec60d4ea48258b8e08922288512b2bd292d` |
| `en-spell-500` | `en-6.8-9017f96f67b569ce.jsonl` | `45d2abc6d8c9ebd7728b37e93e5410905efc742540055b61cf491a3913e4d48` |

---

## 5. Exact Evaluation Commands

Always compile `xtask` in `--release` mode and pass **`--exclude-picky --no-confusion`** for
apples-to-apples comparisons against LT 6.8 default level:

```bash
set -e
cargo build --locked --release -p xtask

OUT=target/eval-real/run-$(git rev-parse --short HEAD)
mkdir -p "$OUT"

./target/release/xtask eval-real --lang es --input /tmp/cowsl2h/cows_es_full.jsonl    --exclude-picky --no-confusion --out "$OUT/cows-es-full"
./target/release/xtask eval-real --lang es --input /tmp/cowsl2h/cows_es_all.jsonl     --exclude-picky --no-confusion --out "$OUT/cows-es"
./target/release/xtask eval-real --lang es --input /tmp/bench_es.jsonl                --exclude-picky --no-confusion --out "$OUT/es"
./target/release/xtask eval-real --lang de --input /tmp/bench_de.jsonl                --exclude-picky --no-confusion --out "$OUT/de"
./target/release/xtask eval-real --lang en --input /tmp/bench_en.jsonl                --exclude-picky --no-confusion --out "$OUT/en"
./target/release/xtask eval-real --lang de --input /tmp/fm/fm_dev_detok_500.jsonl     --exclude-picky --no-confusion --out "$OUT/fm-dev"
./target/release/xtask eval-real --lang de --input /tmp/fm/fm_test_detok_all.jsonl    --exclude-picky --no-confusion --out "$OUT/fm-test"
./target/release/xtask eval-real --lang en --input /tmp/jfleg/jfleg_dev_detok.jsonl   --exclude-picky --no-confusion --out "$OUT/jfleg-dev"
./target/release/xtask eval-real --lang en --input /tmp/jfleg/jfleg_test_detok.jsonl  --exclude-picky --no-confusion --out "$OUT/jfleg-test"
./target/release/xtask eval-real --lang en --input /tmp/en_spell/en_spell_500.jsonl   --exclude-picky --no-confusion --out "$OUT/en-spell"
```

Standard verification checks before opening a PR:

```bash
cargo fmt --check
cargo test --locked -p rlt-core
cargo test --locked -p rlt-spell --lib
cargo clippy --locked -p rlt-core -p rlt-spell -p rlt-native --tests -- -D warnings
cargo check --locked --target wasm32-unknown-unknown -p rlt-core -p rlt-spell
```

Full differential `<example>` + L3 oracle suite (run periodically after matcher / disambig / L3
changes):

```bash
cargo test --locked --release -p rlt-cli --test oracle -- --ignored
```

> Note: `Cargo.toml` currently emits 6 pre-existing `cargo::unused_workspace_dependencies` warnings
> (`aho-corasick`, `datatest-stable`, `insta`, `regex-automata`, `xsd-parser`, `zerocopy`). Do not
> suppress them or mix cleanup into unrelated PRs.

---

## 6. Scoring Definitions (`xtask/src/eval_real.rs`)

- **`--exclude-picky`**: drops RLT diagnostics with `priority < i32::MIN / 2` so rule level matches
  LT 6.8's default (non-picky) output.
- **`--no-confusion`**: disables L3 (`confusion.rkyv`) so the 9-suite scoreboard isolates L1 + L2
  XML + L2 Java + compound parity. Always evaluate L3 changes separately (omitting `--no-confusion`
  plus the L3 oracle tests in `crates/rlt-cli/tests/oracle.rs`).
- **Span metrics**:
  - `l1_spelling_exact`: exact `(start, end)` match against LT spelling rule.
  - `l2_xml_overlap`: overlapping span against LT XML rules.
  - `l2_java_exact` / `l2_java_overlap`: exact or overlapping span against LT non-spell Java rules.
  - `all_span_overlap` (AO): overlapping span across all layers combined (`TP / RLT-only / LT-only`).
- **Suggestion metrics**: measured over agreed spans where LT emitted at least one replacement;
  `top1_exact` compares `rlt[0] == lt[0]`, `top1_in_lt` checks `rlt[0] in lt_repl`.
- **GEC F0.5**: applies **top-1** replacements to produce a hypothesis string, extracts token-level
  edits via `extract_token_edits(src, hyp)` vs **single reference** `extract_token_edits(src, tgt)`,
  computes exact multiset match `TP / FP / FN`, and scores
  `F0.5 = 1.25 * P * R / (0.25 * P + R)` (note: JFLEG uses single reference `dev.ref0` / `test.ref0`,
  so absolute F0.5 differs from 4-reference ERRANT scores in the literature — only compare deltas on
  the exact same files above).

---

## 7. Reference Scoreboard (`de-es-en-v76` @ `38ab0fe`, PR #83)

All runs below used `--exclude-picky --no-confusion`, `spell.rkyv=true`, `confusion.rkyv=false`,
`LT_VERSION=v6.8`, and the exact SHA-256 inputs in Section 4. All **10/10** suites satisfy
`L2 XML exact == L2 XML overlap` (`==`).

### Detection & Agreement vs LT 6.8

| Suite | L1 Exact (TP/RLT/LT, F1) | L2 XML Overlap (TP/RLT/LT, R) | L2 Java Exact (TP/RLT/LT) | All Overlap (TP/RLT/LT, F1) | L1 top1-exact (in-LT) | L2 Java top1-exact | All top1-exact (in-LT) | Latency mean / p50 / p95 (ms) |
|---|---|---|---|---|---|---|---|---|
| `cows-es-full` | `2240/63/57` (`97.4%`) | `1587/115/14` (`99.1%` ==) | `156/7/117` | `4111/57/60` (`98.6%`) | `80.9%` (`98.3%`) | `98.1%` (`156/159`) | `89.3%` (`98.7%`) | `6.21 / 1.76 / 21.90` |
| `cows-es-800` | `161/3/3` (`98.2%`) | `256/15/0` (`100.0%` ==) | `41/3/18` | `477/2/2` (`99.6%`) | `81.8%` (`100.0%`) | `97.6%` (`41/42`) | `93.1%` (`99.2%`) | `2.60 / 1.55 / 4.78` |
| `bench_es` | `18/2/2` (`90.0%`) | `285/0/3` (`99.0%` ==) | `32/3/0` | `339/1/1` (`99.7%`) | `75.0%` (`100.0%`) | `100.0%` (`32/32`) | `97.9%` (`99.1%`) | `3.21 / 0.99 / 10.64` |
| `bench_de` | `26/0/2` (`96.3%`) | `418/6/0` (`100.0%` ==) | `22/1/10` | `472/1/6` (`99.3%`) | `58.3%` (`91.7%`) | `89.5%` (`17/19`) | `96.9%` (`99.1%`) | `10.03 / 3.19 / 36.22` |
| `bench_en` | `56/0/6` (`94.9%`) | `267/1/0` (`100.0%` ==) | `23/4/2` | `346/5/8` (`98.2%`) | `71.4%` (`89.3%`) | `94.7%` (`18/19`) | `94.4%` (`98.0%`) | `7.02 / 2.42 / 28.70` |
| `fm-dev-500` | `232/6/2` (`98.3%`) | `72/10/0` (`100.0%` ==) | `101/22/16` | `421/22/2` (`97.2%`) | `81.2%` (`98.2%`) | `89.1%` (`90/101`) | `85.7%` (`96.3%`) | `12.66 / 7.60 / 43.28` |
| `fm-test-all-lt` | `1193/23/17` (`98.4%`) | `450/29/15` (`96.8%` ==) | `504/147/66` | `2204/142/41` (`96.0%`) | `75.9%` (`96.3%`) | `89.2%` (`447/501`) | `83.5%` (`95.7%`) | `10.80 / 6.20 / 32.20` |
| `jfleg-dev` | `430/3/8` (`98.7%`) | `260/6/0` (`100.0%` ==) | `116/2/8` | `815/2/7` (`99.5%`) | `88.7%` (`99.1%`) | `100.0%` (`112/112`) | `93.6%` (`99.1%`) | `7.11 / 3.58 / 26.17` |
| `jfleg-test` | `447/4/4` (`99.1%`) | `223/10/0` (`100.0%` ==) | `101/1/10` | `785/1/0` (`99.9%`) | `90.6%` (`100.0%`) | `100.0%` (`99/99`) | `94.1%` (`99.5%`) | `6.88 / 3.68 / 26.34` |
| `en-spell-500` | `425/5/5` (`98.8%`) | `8/0/0` (`100.0%` ==) | `1/0/0` | `439/0/0` (`100.0%`) | `84.6%` (`99.8%`) | `100.0%` (`1/1`) | `84.0%` (`98.6%`) | `5.87 / 1.70 / 25.21` |

### GEC Top-1 Token-Edit Scores (Single Reference)

| Suite | RLT TP / FP / FN | RLT P / R / F0.5 | LT 6.8 TP / FP / FN | LT 6.8 P / R / F0.5 |
|---|---|---|---|---|
| `cows-es-full` | `935 / 2605 / 5985` | `26.4% / 13.5% / 22.18%` | `947 / 2607 / 5973` | `26.6% / 13.7% / 22.40%` |
| `cows-es-800` | `154 / 282 / 833` | `35.3% / 15.6% / 28.19%` | `155 / 281 / 832` | `35.6% / 15.7% / 28.38%` |
| `fm-dev-500` | `189 / 227 / 803` | `45.4% / 19.1% / 35.58%` | `174 / 216 / 818` | `44.6% / 17.5% / 34.09%` |
| `fm-test-all-lt` | `848 / 1271 / 3599` | `40.0% / 19.1% / 32.81%` | `776 / 1250 / 3671` | `38.3% / 17.4% / 30.91%` |
| `jfleg-dev` | `270 / 490 / 1760` | `35.5% / 13.3% / 26.63%` | `271 / 484 / 1759` | `35.9% / 13.3% / 26.83%` |
| `jfleg-test` | `317 / 427 / 1439` | `42.6% / 18.1% / 33.50%` | `312 / 430 / 1444` | `42.0% / 17.8% / 33.02%` |
| `en-spell-500` | `275 / 162 / 225` | `62.9% / 55.0% / 61.17%` | `250 / 187 / 250` | `57.2% / 50.0% / 55.60%` |

### Latest Full Oracle Check (`de-es-en-v76` @ `38ab0fe`, 13/13 passed in 38.41s)

All 13 ignored oracle tests passed on `de-es-en-v76` @ `38ab0fe`:
`ar_native`, `de_l3`, `de_native`, `es_l3`, `es_native`, `fr_l3`, `fr_native`, `ir_matcher`,
`it_native`, `l3_confusion`, `l4_edit_tagger`, `nlprule_baseline`, and `ru_native`.

(Historical granular counts from `de-es-en-v58` @ `392b51f`: `de_native` `5908 / 6708` (`88.1%`),
FP `43 / 3516` (`1.2%`); `es_native` `2312 / 2927` (`79.0%`), FP `36 / 3472` (`1.0%`);
`de_l3` `2185 / 2920` (`74.8%`), `35` FP; `es_l3` `73 / 79` (`92.4%`), `2` FP.)

---

## 7b. Enhanced / Hybrid Modes (`SpellLm` + Proofbird L4 via `rten`)

In addition to the deterministic LT-6.8-parity baseline above, two optional, mobile-friendly
layers can be benchmarked directly in pure Rust via `cargo xtask eval-real`:

1. **`--spell-lm` (`spell-lm.rkyv`, quantized 1-byte bigram L1 reranker, PR #92 + `protect_diacritic` guard PR #95):**
   - Build per language: `cargo xtask build-spell-lm --lang <en|de|es> --max-unigrams 120000 --max-bigrams 1000000`
   - Sizes: `en` **4.44 MB raw / 1.59 MB gz** (249.5k bigrams); `de` **14.03 MB raw / 4.41 MB gz** (1.0M bigrams); `es` **13.69 MB raw / 4.39 MB gz** (1.0M bigrams).
   - With `protect_diacritic` (PR #95), default `alpha=1.0` beats LT 6.8 on **7/7 canonical suites without L4** (and also beats LT 6.8 on `BEA-2019 dev_detok`).
   - Optional 3M-bigram DE/ES ablation (`--max-bigrams 3000000`): `38.6 / 37.9 MB` raw (`11.6 / 11.7 MB` gz) yields only `+0.05` to `+0.19 pp`, so 1M remains the mobile default.
2. **`--l4-dir` (`proofbird/gector-bert-{en,de,es}`, Apache-2.0 / CC BY 4.0, dynamically INT8-quantized, PR #89–#91, #97):**
   - Sizes: `en` **109.1 MB INT8 / 69.1 MB gz** (635 labels); `de` **111.7 MB INT8 / 72.7 MB gz** (1,913 labels); `es` **110.3 MB INT8 / 72.5 MB gz** (219 labels).
   - Pure-Rust `rten` inference with `--l4-sequential`, `--l4-max-iter 1`, and **`prepack_weights(true)` + cached `NodeId`s (PR #97)**, cutting latency **1.53×–2.09×** vs non-prepacked `rten` (0 diffs on `arxiv-gram-l4`; process peak RSS `498–529 MB` including the full RLT stack + `spell-lm.rkyv`).

### Measured F0.5 Comparison (Release Build, Same Single-Reference Suites, `alpha=1.0`, `iter=1`, `prepack_weights=true`)

| Suite | LT 6.8 | RLT Base | `+ spell-lm` (no L4) | `+ spell-lm` + Proofbird L4 (`iter=1`) | Delta Best vs LT | Latency (`iter=1`, mean / p95) | Speedup vs `v86` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `en-spell-500` | `55.60%` | `61.17%` | **`61.61%`** | `60.94%` (`274/163`, `v86 i2`) | **`+6.01 pp`** | `6.1 / 26.1 ms` (no L4) | — |
| `fm-test-all-lt` | `30.91%` | `32.79%` | `33.72%` | **`36.55%`** (`1010/1332`) | **`+5.64 pp`** | **`47.5 / 95.4 ms`** | `1.89× / 1.48×` |
| `fm-dev-500` | `34.09%` | `35.58%` | `36.33%` | **`39.38%`** (`224/239`) | **`+5.29 pp`** | **`54.2 / 108.5 ms`** | `1.83× / 1.55×` |
| `cows-es-800` | `28.38%` | `28.19%` | `28.74%` | **`32.12%`** (`187/294`) | **`+3.74 pp`** | **`38.5 / 64.5 ms`** | `2.03× / 1.73×` |
| `jfleg-test` | `33.02%` | `33.50%` | `34.10%` | **`35.56%`** (`363/474`) | **`+2.54 pp`** | **`45.6 / 78.1 ms`** | `1.89× / 1.63×` |
| `cows-es-full` | `22.40%` | `22.36%` | `22.71%` | **`24.76%`** (`1085/2663`) | **`+2.36 pp`** | **`39.1 / 68.6 ms`** | `2.09× / 1.75×` |
| `jfleg-dev` | `26.83%` | `26.63%` | `27.34%` | **`27.96%`** (`303/544`) | **`+1.13 pp`** | **`44.0 / 77.9 ms`** | `2.06× / 1.77×` |
| `bea19-detok` (4,384, aux) | `19.97%` | `19.8%` | **`20.09%`** | — | **`+0.12 pp`** (no L4) | `6.6 / 11.0 ms` (no L4) | — |
| `arxiv-gram` (304, aux) | `8.11%` | `7.02%` | `7.02%` | `7.30%` (`16/156`) | `-0.81 pp` | `68.8 / 122.4 ms` | `1.53× / 1.29×` |

> **Scientific clean-prose FP check (`arxiv-clean`, 999 revised arXiv sentences):** After PR #96,
> `L2 Java exact` rose from `96.46%` (`109/7/1`) to **`99.09%`** (`109/1/1`), and `Proofbird-EN L4`
> emitted only **29 alerts (2.9%)** across 999 sentences (vs 459 L1 spelling alerts on domain terms
> such as `Eq`, `Eqs`, `kpc`, `keV`, `TeV`, `Mpc`, `qubit`).
>
> **Note on L3 `confusion.rkyv` (ablation):** Enabling the existing L3 `confusion.rkyv` hurt
> single-ref GEC F0.5 on DE/EN (`-0.05` to `-0.60 pp`, `+2 TP` vs `+58 FP`) and produced 0 hits on
> ES and `en-spell-500`. Keep `--no-confusion` for canonical baselines.

Example command:

```bash
./target/release/xtask eval-real --lang de --input /tmp/fm/fm_dev_detok_500.jsonl \
  --no-confusion --exclude-picky \
  --spell-lm resources/de/spell-lm.rkyv --spell-lm-alpha 1.0 \
  --l4-dir /tmp/proofbird/de --l4-sequential --l4-min-error-prob 0.0 --l4-max-iter 1 \
  --out target/eval-real/v90-prepack/fm-dev-l4
```

---

## 7c. MIT `scianek/gec-*` L4 & Official ERRANT `BEA-2019 dev` (PR #101–#103)

To push English GEC cleanly past **50%+ F0.5** under a commercial-safe **MIT** license without
increasing bundle RAM or disk over Proofbird-sized models, `scianek/gec-*` checkpoints (single-stage
cLANG-8, 5,002 labels, `keep_label_index=1`, `detect_incorrect_index=1`, `prepend_start=true`)
were exported to ONNX and dynamically quantized via `pipeline/rlt_pipeline/quantize.py`.

### Key Findings & Zero-RAM Fixes
- **Tokenizer padding (PR #101)**: `scianek/gec-*` ships `padding: Fixed(80)` in `tokenizer.json`;
  `RtenTagSource::new` disables padding and passes the real `attention_mask` (`2.60×` faster).
- **Lossless `QUInt8 → INT8` shift (PR #102)**: In `rten 0.28.0`, `MatMulInteger::prepack` only
  accepts `i8` weights (`src/ops/matmul.rs:733`). Shifting `QUInt8` (`per_channel=True`) weights
  and zero-points by `-128` to `INT8` preserves exact bit-identical outputs (`481/345` on `n=500`)
  while cutting latency **2.45×** (`103.0 ms → 42.1 ms`) at identical size (`134.2 MB`).
  - Backbone note: `distilbert` requires `--weight-type qint8 --no-per-channel --reduce-range` to
    avoid non-VNNI `vpmaddubsw` saturation in `rten`. `deberta-v3-base` (`247.5 MB`) works in
    PyTorch FP32 but currently emits 0 edits under dynamic quantization in both ORT and `rten`.
- **PTB split-artifact guard + `$START` (PR #103)**: `should_skip_split_artifact` (applied in both
  `push_edit_span` and `Edit::Replace`) removes `CO2 -> CO 2`, `2nd -> 2 nd`, `U.S. -> U. S.`, and
  `haven't -> have n't` (`1 TP / 30 FP` before → **`0 / 0 / 0`** on full 4,384 sents).
- **Why `eval-real` LCS vs official ERRANT differ**: `resources/l4/eval/dev.gold.m2` has **938
  adjacent gold edits** (out of 7,461). `eval_real::extract_token_edits` merges adjacent edits into
  one span, capping **even the 100% oracle gold target at `80.83%` F0.5** (`5563/1175/1898`). Use
  `--dump-hyps` + `errant_parallel` + `errant_compare` for standard `BEA-2019 dev` reporting, and
  **always pass `--l4-only`** on pre-tokenized `.m2` inputs (use `dev_detok.jsonl` for hybrid runs).

### Official ERRANT — `BEA-2019 dev` (Single Annotator, Pure Rust `rten 0.28`, MIT)

| Subset | Model / Config | Size | Latency (mean / p50 / p95) | `eval-real` LCS | Official ERRANT TP / FP / FN | P / R / **F0.5** |
|---|---|---:|---:|---:|---:|---:|
| first 500 | `distilbert-qrr` (`0.2/0.0/it1`) | 77.2 MB | `24.7 ms` | `42.3%` | `372 / 225 / 1158` | `62.31% / 24.31% / 47.47%` |
| first 500 | `electra-base-qrr` (`0.0/0.0/it1`) | 113.9 MB | `57.6 ms`* | `29.2%` | `188 / 157 / 1342` | `54.49% / 12.29% / 32.30%` |
| first 500 | `roberta-base-u8i8` (`0.2/0.0/it1`) | 134.2 MB | `41.5 ms` | `49.5%` | `570 / 320 / 960` | `64.04% / 37.25% / 55.99%` |
| first 1,000 | `roberta-base-u8i8` (`0.2/0.60/it1`) | 134.2 MB | `37.7 ms` | `49.3%` | `908 / 468 / 1907` | `65.99% / 32.26% / 54.57%` |
| first 1,000 | `roberta-base-u8i8` (`0.2/0.66/it2`) | 134.2 MB | `64.6 ms` | `49.7%` | `982 / 505 / 1833` | `66.04% / 34.88% / 56.03%` |
| **all 4,384** | `roberta-base-u8i8` (`0.2/0.0/it1`, PR #102) | 134.2 MB | `41.5 ms`† | `47.8%` | `2572 / 1872 / 4889` | `57.88% / 34.47% / 50.96%` |
| **all 4,384** | **`roberta-base-u8i8` (`0.2/0.66/it2`, PR #103)** | **134.2 MB** | **`62.6 / 51.8 / 132.0 ms`** | **`49.7%`** | **`2493 / 1464 / 4968`** | **`63.00% / 33.41% / 53.52%`** |

*Measured concurrently with another job on 2 vCPUs. †Solo `n=500` latency (`63.1 ms` under contention).
Published FP32 PyTorch score for `scianek/gec-roberta-base`: `55.61%` (`64.77% P / 35.51% R`, ~512 MB).

### RLT Hybrid (`L1+L2+SpellLm + roberta-base-u8i8`, `--l4-sequential`, `kc=0.2, me=0.66, it=2`)

| Suite | LT 6.8 | Proofbird-EN Hybrid | `L4-only` (`roberta`) | **`RLT + SpellLm + roberta-base-u8i8`** | Delta vs LT 6.8 | Latency (mean / p95) |
|---|---:|---:|---:|---:|---:|---:|
| `en-spell-500` | `55.60%` | `60.94%` (`61.61%` no L4) | — | **`61.72%`** (`277/159/223`, 3 L4 edits) | **`+6.12 pp`** | `31.4 / 51.5 ms` |
| `jfleg-test` | `33.02%` | `35.56%` (`363/474`) | `24.4%` (`185/323`) | **`36.02%`** (`434/633/1322`) | **`+3.00 pp`** | `61.1 / 120.0 ms` |
| `jfleg-dev` | `26.83%` | `27.96%` (`303/544`) | — | **`28.67%`** (`363/712/1667`) | **`+1.84 pp`** | `59.7 / 121.0 ms` |
| `bea19-detok` (`n=1000`) | `20.7%` | — | — | **`28.7%`** (`422/843/1872`) | **`+8.0 pp`** | `60.8 / 135.4 ms` |
| `arxiv-gram` (304, aux) | `8.11%` | `7.30%` (`16/156`) | — | `7.76%` (`20/200/388`) | `-0.35 pp` | `79.2 / 167.1 ms` |

> **Scientific clean-prose FP check (`arxiv-clean`, 999 sents):** `roberta-base-u8i8` emitted **189**
> L4 alerts (18.9%) vs 29 (2.9%) for Proofbird-EN and 459 L1 spelling alerts on domain terms.

Reproducing the full official ERRANT `BEA-2019 dev` run:

```bash
./target/release/xtask eval-real --lang en --format m2 --input resources/l4/eval/dev.gold.m2 \
  --exclude-picky --no-confusion --no-lt --l4-only \
  --l4-dir /tmp/scianek/roberta-base-u8i8 \
  --l4-keep-confidence 0.2 --l4-min-error-prob 0.66 --l4-max-iter 2 \
  --dump-hyps target/eval-real/v96-full-bea19/roberta.hyp \
  --out target/eval-real/v96-full-bea19/roberta
grep "^S " resources/l4/eval/dev.gold.m2 | sed 's/^S //' > target/eval-real/v96-full-bea19/orig.txt
pipeline/.venv/bin/errant_parallel -orig target/eval-real/v96-full-bea19/orig.txt \
  -cor target/eval-real/v96-full-bea19/roberta.hyp -out target/eval-real/v96-full-bea19/roberta.m2
pipeline/.venv/bin/errant_compare -hyp target/eval-real/v96-full-bea19/roberta.m2 \
  -ref resources/l4/eval/dev.gold.m2
```

---

## 7d. Pure-Rust `EnsembleTagSource`, `$MERGE_*`, and `CoNLL-2014 test` (PR #106–#108)

All results below run entirely in pure Rust (`rten 0.28`) on commercial-safe **MIT** `scianek/gec-*`
checkpoints (single-stage cLANG-8, zero Stage-2 fine-tuning). `EnsembleTagSource` averages full
5,002-label softmax distributions and detect probabilities, automatically remapping per-member
tag order by exact tag string (`modernbert-base` permutes 764 indices, `distilbert` 1,970,
`electra` 1,757 relative to `roberta-base`).

### Backbone Quantization Cheat Sheet (`rten 0.28`, non-VNNI x86-64)
`quantize.py` now runs a targeted second pass (`find_unquantized_large_matmuls`, opt-out `--keep-fp32-heads`)
because `onnxruntime`'s first pass skipped `/label_proj_layer/MatMul` (`768×5002` FP32 = `15.37 MB`) on
RoBERTa-base and DistilBERT — saving **`~11.5 MB` decimal (`~11 MiB`)** with zero accuracy loss:

- `scianek/gec-roberta-base`: **`--weight-type quint8`** (`per_channel=True` + lossless `-128` shift to `INT8`) → **`129.16 MB` (`123.18 MiB`)**, was `140.62 MB` (`134.11 MiB`).
- `scianek/gec-distilbert-base-cased`: **`--weight-type qint8 --no-per-channel --reduce-range`** → **`69.45 MB` (`66.23 MiB`)**, was `80.96 MB` (`77.21 MiB`).
- `scianek/gec-roberta-large`: **`--weight-type qint8 --reduce-range`** (`per_channel=True`) → `362.32 MB` (`345.54 MiB`), `397.4 ms` (`it=2`). (`QUInt8` collapses.)
- `scianek/gec-modernbert-base`: **`--weight-type qint8 --reduce-range`** (`per_channel=True`) → `154.54 MB` (`147.38 MiB`), `117.8 ms` (`it=2`). (`QUInt8` drops to `37.9%`.)
- `scianek/gec-modernbert-large`: **`--weight-type qint8 --reduce-range`** (`per_channel=True`) → `402.73 MB` (`384.07 MiB`), `224.6 ms` (`it=2`).

### Full Pure-Rust `rten` Ladder (`BEA-2019 dev` & `CoNLL-2014 test`)

| Model / Ensemble | Total Size (MB / MiB) | `BEA-2019 dev` (`n=1000`, ERRANT) | `CoNLL-2014 test` (`1,312`, `m2scorer.py`) | Latency (`BEA-19` / `CoNLL-14`) |
|---|---:|---:|---:|---:|
| `distilbert-qrr-qhead` (`0.2/0.0/it1`) | 69.45 / 66.23 | `47.31%` (`n=500`, `373/230`) | — | `30.0 ms`† / — |
| `distilbert-qrr` (`0.2/0.0/it1`) | 80.96 / 77.21 | `47.47%` (`n=500`, `372/225`) | — | `24.7 ms` / — |
| `modernbert-base-qrr-t` (`0.2/0.66/it2`) | 154.54 / 147.38 | `49.43%` (`686/345`) | — | `117.8 ms` / — |
| `modernbert-large-qrr-t` (`0.2/0.55/it2`) | 402.73 / 384.07 | `52.39%` (`841/462`) | — | `224.6 ms` / — |
| `roberta-base-u8i8` (`0.2/0.66/it2`) | 140.62 / 134.11 | `56.03%` (`982/505`) | `61.61%` (`P 71.98% / R 39.08%`) | `64.6 ms` / `111.3 ms` |
| **`roberta-base-u8i8-qhead` (Mobile ≤250 MB)** | **129.16 / 123.18** | **`56.21%`** (`995/514`, `P 65.94% / R 35.35%`) | — | `93.1 ms`† / — |
| `ENSEMBLE rb-qhead+db-qhead (1:0.35, 0.15/0.55/it2)` | 198.61 / 189.41 | `56.07%` (`993/517`, `P 65.76% / R 35.28%`) | — | `138.9 ms`† / — |
| `ENSEMBLE rb+mb (1:1, 0.1/0.42/it2)` | 295.16 / 281.49 | `57.05%` (`1034/528`) | `62.93%` (`P 73.12% / R 40.41%`) | `170.2 ms` / `168.5 ms` |
| `roberta-large-qrr-t` (`0.2/0.66/it2`) | 362.32 / 345.54 | `57.28%` (`1046/533`) | — | `397.4 ms` / — |
| **`ENSEMBLE rb-qhead+rl (Desktop ≤500 MB, 1:1.5, 0.1/0.45/it2)`** | **491.48 / 468.71** | **`58.04%`** (`1162/637`, `P 64.59% / R 41.28%`) | **`64.48%`** (`P 72.00% / R 45.48%`) | `304.7 ms` / `289.3 ms` |
| `ENSEMBLE rb+mb+rl (1:1:1.5, 0.1/0.45/it2)` | 657.49 / 627.03 | `58.30%` (`1080/532`) | `64.83%` (`P 74.20% / R 43.07%`) | `349.5 ms` / `413.9 ms` |
| **`ENSEMBLE rb+rl+mbl (Desktop <1 GB, 1:1.5:1, 0.1/0.45/it2)`** | **905.67 / 863.71** | **`58.65%`** (`1111/553`, `P 66.77% / R 39.47%`) | **`65.12%`** (`P 74.15% / R 43.78%`) | `472.4 ms` / `635.5 ms`† |

*† Measured while another benchmark job shared the 2-vCPU VM. Published FP32 PyTorch baselines (single-stage cLANG-8):
`roberta-base` `55.61%` / `63.62%`; `roberta-large` `57.11%` / `64.60%`; `modernbert-large` `57.85%` / `65.33%`.
Our 2-model Desktop ≤500 MB bundle (`rb-qhead+rl`) beats `roberta-large` solo on `BEA-2019 dev` (`+0.76 pp`) and
our 3-model `<1 GB` bundle (`rb+rl+mbl`) reaches `65.12%` on `CoNLL-2014 test`.*

### Path to `70%+` F0.5 (Multi-Ref `BEA-2019 test`)
1. Stage-1 single-annotator `BEA-2019 dev` saturates near `58–63%` even for large ensembles.
2. Run **`python -m rlt_pipeline.finetune_stage2`** on a GPU (T4/A10/A100, ~10–40 min) to fine-tune
   the same 5,002-label checkpoints on `WI+LOCNESS` (+ optional `FCE`/`NUCLE`, **non-commercial**
   research licenses) — typically `+2 to +5 pp` on `BEA-2019` and `+1 to +3 pp` on `CoNLL-2014`.
3. Export via `quantize.py` using the backbone flags above and load 2–3 diverse models through
   `EnsembleTagSource`. Multi-ref `BEA-2019 test` reaches **`70%+`** with zero Rust changes.

### External Eval Asset (not committed)
- `CoNLL-2014 test`: `/tmp/conll14/conll14st-test-data/noalt/official-2014.combined.m2` (`1,312`
  sentences, 2 annotators, NUS official archive) scored with `/tmp/m2scorer/m2scorer-master/scripts/m2scorer.py`.

---

## 7e. 4-bit `com.microsoft::MatMulNBits` & Budget Matrix (PR #112)

`pipeline/rlt_pipeline/quantize.py --mode matmul-nbits-4 --block-size {32,64}` packs constant
FP32 `MatMul` weights into symmetric 4-bit `com.microsoft::MatMulNBits` (matching `rten 0.28.0`'s
built-in `contrib` feature, zero Rust changes; `Gather` embeddings are quantized to `UINT8`).
Note: `rten 0.28.0`'s ONNX loader enforces `bits == 4`.

Because `MatMulNBits` keeps activations in **FP32**, it completely eliminates the dynamic-activation
saturation that degraded INT8 `ELECTRA` and `ModernBERT` — while shrinking every model by **`28–38%`**
vs INT8 (**`5.4–6.4×` vs FP32**):

| Model (`MatMulNBits` 4-bit) | Size (MB / MiB) | Old INT8 | `BEA-2019 dev` (`n=500`, ERRANT) | Delta vs INT8 | Mean Latency |
|---|---:|---:|---:|---:|---:|
| **`electra-base-4bit`** (`b=32`) | **80.12 / 76.41** | `113.93 MB` (`32.30%`) | **`53.58%`** (`557/360/973`, `0.0/0.0/it1`) | **`+21.28 pp`** | `80.7 ms` |
| `roberta-base-4bit` (`b=32`) | 95.31 / 90.89 | `129.16 MB` (`56.23%`) | `53.60%` (`604/422/926`, `0.1/0.45/it2`) | `-2.63 pp` | `154.4 ms` |
| **`modernbert-base-4bit`** (`b=32`) | **110.96 / 105.82** | `154.54 MB` (`49.43%`†) | **`54.91%`** (`638/432/892`, `0.0/0.35/it2`) | **`+5.48 pp`** | `193.2 ms` |
| `roberta-large-4bit` (`b=32`) | 245.87 / 234.48 | `362.32 MB` (`57.28%`†) | **`56.75%`** (`605/345/925`, `0.0/0.35/it2`) | `-0.53 pp` | `427.8 ms` |
| **`modernbert-large-4bit`** (`b=64`) | **248.78 / 237.25** | `402.73 MB` (`52.39%`†) | **`55.41%`** (`682/474/848`, `0.1/0.45/it2`) | **`+3.02 pp`** | `634.7 ms` |

*† INT8 baseline measured on `n=1000`.*

### Recommended Bundles by Hard Size Budget (`BEA-2019 dev`, pure Rust `rten 0.28.0`, MIT `scianek/*`)

| Budget Tier | Bundle | Size (MB / MiB) | `BEA-2019 dev` (ERRANT) | Latency (mean / p50) |
|---|---|---:|---:|---:|
| **Mobile ≤250 MB (fast)** | `rb-qhead` (`0.2/0.66/it2`) | **129.16 / 123.18** | **`56.23%`** (`n=1000`, `995/513`) | **`66.4 / 58.8 ms`** |
| Mobile ≤250 MB (2-arch) | `rb-4bit + el-4bit` (`1:1, 0.1/0.45`) | 175.43 / 167.30 | `56.55%` (`n=500`, `577/316`) | `301.2 / 299.3 ms` |
| Mobile ≤250 MB (2-arch) | `rb-qhead + el-4bit` (`1:0.8, 0.15/0.55`) | 209.28 / 199.59 | `56.31%` (`n=1000`, `1004/521`) | `215.8 / 203.8 ms` |
| **Mobile ≤250 MB (best)** | `rl-4bit` (`0.0/0.35/it2`) | **245.87 / 234.48** | **`56.75%`** (`n=500`, `605/345`) | `427.8 / 416.3 ms` |
| Mobile ≤400 MB (3-arch) | `rb-qhead + mb-4bit + el-4bit` (`tau=0.35`) | 320.24 / 305.41 | `57.33%` (`n=1000`, `1079/570`) | `449.9 / 380.5 ms` |
| **Mobile ≤400 MB (best)** | **`rb-qhead + rl-4bit`** (`1:1.5, tau=0.35`) | **375.03 / 357.66** | **`57.80%`** (`n=1000`, `1037/502`, P `67.38%`) | `424.2 / 343.2 ms` |
| Desktop ≤500 MB (3-model) | `rb-qhead + rl-4bit + mb-4bit` (`tau=0.35`) | 485.99 / 463.48 | `58.15%` (`n=1000`, `1048/501`, **P `67.66%`**) | `~520 / ~439 ms` |
| **Desktop ≤500 MB (best)** | **`rb-qhead + rl`** (`1:1.5, 0.15/0.55, tau=0.35`) | **491.48 / 468.71** | **`58.23%`** (`n=1000`, `1095/552`) / **`64.48%`** `CoNLL-14`* | **`201.7 / 166.7 ms`** |
| **Desktop <1 GB (max)** | **`rb + rl + mbl`** (`1:1.5:1, 0.1/0.45`) | **905.67 / 863.71** | **`58.65%`** (`n=1000`) / **`65.12%`** `CoNLL-14` | `472.4 / — ms` |

*\* `CoNLL-2014 test` score for `rb-qhead + rl` measured at `0.1/0.45` without cascade (`64.48%`).*
*Trade-off: `MatMulNBits` in `rten 0.28.0` has no `prepack` kernel yet, so INT8 `rb-qhead + rl` is `~2.5×` faster than 4-bit `rb-qhead + rl-4bit + mb-4bit` on CPU while tying on F0.5.*

---

## 7f. Commercial-Safe Trilingual EN/DE/ES Hybrid Stack & Scientific FPs (PR #114–#117)

Combined bundle (all three languages **under Mobile max `400 MB`**, **100% commercially safe**):
- **EN**: `scianek/gec-roberta-base` (`-qhead`, **MIT**) — **`129.16 MB` (`123.18 MiB`)**
- **DE**: `proofbird/gector-bert-de` (**Apache-2.0**) — **`111.67 MB` (`106.50 MiB`)**
- **ES**: `proofbird/gector-bert-es` (**CC BY 4.0**) — **`110.28 MB` (`105.18 MiB`)**
- **Total EN+DE+ES**: **`351.11 MB` (`334.85 MiB`)**

### Learner GEC Benchmarks (`--no-confusion --sci-glossary --l4-sequential`)

| Language | Suite | LT 6.8 | RLT `L1+L2` | **RLT Full Hybrid (L4)** | Delta vs LT 6.8 | Latency (mean / p50) |
|---|---|---:|---:|---:|---:|---:|
| **EN** | `en-spell-500` | `55.60%` | `61.2%` | **`61.3%`** (`275/161/225`, `rb-qhead`, `0.2/0.66`) | **`+5.7 pp`** | `33.0 / 27.5 ms` |
| **EN** | `jfleg-test` | `33.02%` | `33.5%` | **`35.2%`** (`427/652/1329`, no `--spell-lm`) | **`+2.2 pp`** | `65.1 / 55.7 ms` |
| **DE** | `fm-test` (full) | `30.91%` | `32.8%` | **`35.9%`** (`993/1349/3454`, `me=0.45`, P `42.4%`) | **`+5.0 pp`** | `58.2 / 46.3 ms` |
| **ES** | `cows-es-full` | `22.40%` | `22.4%` | **`24.7%`** (`1081/2652/5839`, `me=0.45`, P `29.0%`) | **`+2.3 pp`** | `46.7 / 37.7 ms` |

*Added L4-only precision on learner corpora: **`65.2%` on DE** (`+146 TP / +78 FP` vs `L1+L2`) and **`70.1%` on ES** (`+136 TP / +58 FP` vs `L1+L2`).*

### Clean Scientific Prose FPs (`--sci-glossary` + PascalCase Guard + L4 Guards)

| Suite | LT 6.8 total | Pre-v107 RLT (L1 / L4) | **Post-v110 RLT (L1 / L4 / total)** | L4 alert rate |
|---|---:|---:|---:|---:|
| `arxiv-clean` (EN, 999) | `644` (`463` L1) | `459` / `189` (`829` tot) | **`311` / `142` (`634` tot, `-23.5%`)** | `14.2%` |
| `de_sci_500` (DE, 352) | `212` (`131` L1) | `153` / — (`240` tot) | **`132` / `6` (`225` tot)** | **`1.7%`** |
| `es_sci_500` (ES, 500) | `392` (`315` L1) | `308` / — (`386` tot) | **`283` / `5` (`366` tot)** | **`1.0%`** |

---

## 8. Validation Checklist for Follow-Up Changes

Before claiming an improvement or opening a PR:

1. Verify input SHA-256 checksums match Section 4 and `target/eval-real/lt-cache/` filenames match.
2. Confirm `spell_artifact_loaded: true` and `confusion_loaded: false` in every `report.json`.
3. Rebuild `xtask` in `--release` after **any** change to `rlt-core`, `rlt-spell`, `rlt-native`,
   `rlt-tagger`, `rlt-ir`, or `rlt-lang`.
4. Always report **before vs after on the exact same commit/hardware** using separate `--out`
   directories (e.g., `target/eval-real/<tag>-before/` and `target/eval-real/<tag>-after/`).
5. Report all regressions honestly alongside gains (for example, spelling ranking changes can move
   `top1-exact` vs LT down while moving real learner GEC F0.5 up, as seen on `fm-test` in PR #61).
6. When adding a new corpus (such as a larger COWS-L2H split), add it as a **new row** in Section 4
   with its own SHA-256 checksum — do not replace or overwrite existing suite filenames.
