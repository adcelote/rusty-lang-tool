# rusty-lang-tool (`rlt`)

> [!WARNING]
> **Work in progress.** `rlt` is under active development — expect rough edges and bugs, especially in
> rule conversion (some LanguageTool rules don't yet lower faithfully) and the web demo.
> This fork (`adcelote/rusty-lang-tool`) extends upstream
> [`KaiErikNiermann/rusty-lang-tool`](https://github.com/KaiErikNiermann/rusty-lang-tool) with
> trilingual **EN / DE / ES** LT `v6.8` coverage, native Java-rule ports, **7.2× smaller** compressed
> `.rkyv` artifacts, scientific-writing guards, commercial-safe + 4-bit L4 ensembles, and a GPU
> Stage-2 / knowledge-distillation training pipeline.

A **fully local, web-native grammar and spell checker** that reuses
[LanguageTool](https://github.com/languagetool-org/languagetool)'s open rule corpus but runs
entirely client-side (native or WebAssembly, zero JVM).

## Three-Way Comparison: Original `rlt` vs. This Fork vs. LanguageTool `6.8`

All fork and LT `6.8` numbers below come from the pinned suite in
[`docs/benchmark-reproducibility.md`](docs/benchmark-reproducibility.md) (`--exclude-picky --no-confusion`,
same 2-vCPU reference host unless noted). Cells marked `—` were not benchmarked on that suite;
cells marked **`[TBD]`** are reserved for the custom GPU-trained Stage-2/KD model once training finishes.

### 1. Capabilities, Languages & Footprint

| Dimension | Original `rlt` (upstream) | This Fork (`adcelote/rusty-lang-tool`) | LanguageTool `6.8` (JVM) |
|---|---|---|---|
| **Languages w/ full eval** | `en` (LT `v6.7`) | **`en`, `de`, `es` (LT `v6.8` + Java rules)** | `en`, `de`, `es` (+ 30 more) |
| **Runtime** | Pure Rust / WASM (no JVM) | Pure Rust / WASM (no JVM) | Java 21 JVM (`287 MB` runtime) |
| **Core `L1+L2` data (`EN+DE+ES`)** | — *(EN-only)* | **`24.99 MB` (`23.83 MiB`)** *(down from `180.56 MB`, **`-86.2%` / `7.23×`**)* | `92.32 MB` (`88.04 MiB`, deduped JARs, excl. JVM) |
| **All 22 `.rkyv` (incl. `spell-lm` + `confusion`)** | — | **`34.99 MB` (`33.37 MiB`)** *(down from `223.77 MB`, **`-84.4%`**)* | `92.32 MB` + n-grams + JVM |
| **Tagger artifact (`EN+DE+ES`)** | — | **`5.90 MB` (`5.63 MiB`)** (`RLTG3` + `RLGZ1`, **`19.53×`** vs v1 `115.24 MB`) | Bundled in JARs |
| **Neural L4 runtime** | `rten` INT8 (`gotutiyan`, non-commercial, `F0.5 0.545`) | **`rten 0.28` INT8 + 4-bit `MatMulNBits` + multi-model `EnsembleTagSource` + cascade routing** | None (rule/n-gram engine) |
| **Commercial-safe L4 option** | No (`gotutiyan` non-commercial) | **Yes** (`351.11 MB` EN+DE+ES: MIT / Apache-2.0 / CC BY 4.0) | LGPL-2.1 |
| **GPU Stage-2 / KD pipeline** | Export/quantize only | **Cross-tokenizer word-aligned KD, offline top-K cache, `(K+1)` sparse KL, DKD, EMA/Soup, STE QAT** | — |
| **Scientific writing guards** | — | **Opt-in `--sci-glossary` (MIT EN/DE/ES), PascalCase & L4 proper-name guards** | Standard rules |

### 2. Cold Start & Peak RSS (Single Sentence, Release Binary, 2 vCPU)

Measured after the `RLGZ1` / `RLTG3` / `RLSL1` / `RLCH2` compression rollout (PRs #119–#126; no L4):

| Language | This Fork (`rlt`) | LanguageTool `6.8` (`LtProbe`) | Reduction |
|---|---:|---:|---|
| **`en`** | **`256.0 MiB` / `1.68 s`** | `383.0 MiB` / `7.28 s` | **`-33%` RSS / `4.3×` faster** |
| **`de`** | **`306.6 MiB` / `3.42 s`** | `851.5 MiB` / `18.65 s` | **`-64%` RSS / `5.5×` faster** |
| **`es`** | **`157.5 MiB` / `1.29 s`** | `326.6 MiB` / `5.22 s` | **`-52%` RSS / `4.0×` faster** |

### 3. Learner GEC Benchmarks (`--no-confusion --sci-glossary --l4-sequential`)

F0.5 scores from Section 7f of [`docs/benchmark-reproducibility.md`](docs/benchmark-reproducibility.md)
using the **100% commercial-safe** trilingual L4 stack (`351.11 MB` / `334.85 MiB` total:
EN `scianek/gec-roberta-base` MIT `129.16 MB`, DE `proofbird/gector-bert-de` Apache-2.0 `111.67 MB`,
ES `proofbird/gector-bert-es` CC BY 4.0 `110.28 MB`):

| Lang | Suite | Original `rlt` | LT `6.8` | This Fork (`L1+L2`) | This Fork (**Full Hybrid w/ L4**) | Delta vs LT `6.8` | This Fork (custom GPU L4) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`en`** | `en-spell-500` | — | `55.60%` | `61.2%` | **`61.3%`** (`33.0 ms` mean) | **`+5.7 pp`** | `[TBD]` |
| **`en`** | `jfleg-test` | — | `33.02%` | `33.5%` | **`35.2%`** (`65.1 ms` mean) | **`+2.2 pp`** | `[TBD]` |
| **`de`** | `fm-test` (full, 2,337) | — | `30.91%` | `32.8%` | **`36.0%`** (`59.5 ms` mean) | **`+5.1 pp`** | `[TBD]` |
| **`es`** | `cows-es-full` (4,978) | — | `22.40%` | `22.4%` | **`24.7%`** (`46.7 ms` mean) | **`+2.3 pp`** | `[TBD]` |

*Added L4-only precision on learner corpora: **`65.5%` on DE** (`+148 TP / +78 FP`) and **`70.1%` on ES** (`+136 TP / +58 FP`).*

### 4. Clean Scientific Prose False Positives

| Suite | LT `6.8` total | Pre-guard Fork (`L1 / L4 / total`) | **This Fork (`L1 / L4 / total`)** | L4 alert rate |
|---|---:|---:|---:|---:|
| `arxiv-clean` (EN, 999) | `644` (`463` L1) | `459 / 189` (`829`) | **`311 / 142` (`634`, `-23.5%`)** | `14.2%` |
| `de_sci_500` (DE, 352) | `212` (`131` L1) | `153 / —` (`240`) | **`132 / 6` (`225`)** | **`1.7%`** |
| `es_sci_500` (ES, 500) | `392` (`315` L1) | `308 / —` (`386`) | **`283 / 4` (`364`)** | **`0.8%`** |

### 5. Neural L4 Bundles by Size Budget (`BEA-2019 dev` ERRANT & `CoNLL-2014 test`)

Pure Rust `rten 0.28.0`, MIT `scianek/gec-*` checkpoints (Sections 7d–7e of
[`docs/benchmark-reproducibility.md`](docs/benchmark-reproducibility.md)):

| Budget Tier | Bundle | Size (MB / MiB) | `BEA-2019 dev` (ERRANT) | `CoNLL-2014 test` | Mean Latency |
|---|---|---:|---:|---:|---:|
| Upstream baseline | `gotutiyan/gector-roberta-base-5k` *(non-commercial)* | — | `54.5%` *(upstream README)* | — | — |
| **Mobile ≤ 250 MB (fast)** | `rb-qhead` (`0.2/0.66/it2`) | **`129.16 / 123.18`** | **`56.23%`** (`n=1000`) | — | **`66.4 ms`** |
| **Mobile ≤ 250 MB (best)** | `rl-4bit` (`0.0/0.35/it2`) | **`245.87 / 234.48`** | **`56.75%`** (`n=500`) | — | `427.8 ms` |
| **Mobile ≤ 400 MB (best)** | `rb-qhead + rl-4bit` (`tau=0.35`) | **`375.03 / 357.66`** | **`57.80%`** (`n=1000`) | — | `424.2 ms` |
| **Desktop ≤ 500 MB (best)** | `rb-qhead + rl` (`tau=0.35`) | **`491.48 / 468.71`** | **`58.23%`** (`n=1000`) | **`64.48%`**\* | **`201.7 ms`** |
| **Desktop < 1 GB (max)** | `rb + rl + mbl` | **`905.67 / 863.71`** | **`58.65%`** (`n=1000`) | **`65.12%`** | `472.4 ms` |
| **Custom GPU Stage-2 / KD** | `scianek/gec-roberta-base` fine-tuned *(WIP)* | `~129 / ~123` | `[TBD]` | `[TBD]` | `[TBD]` |

*\* `CoNLL-2014 test` measured at `0.1/0.45` without cascade (`64.48%`).*

> **Custom GPU Training Status (in progress):**
> - Non-KD Stage-2 baseline (`scianek/gec-roberta-base` on `WI+LOCNESS` train, 4 epochs, `--bf16`): `loss 1.6672 → 1.4620`, `dev token F0.5 0.5335 → 0.5479` (raw token-level metric, prior to ERRANT export).
> - Offline KD sparse `(K + 1)`-bucket KL fix (PR #130) resolved `$KEEP` tail-mass poisoning (`mean_topk_mass=0.800` at `T=2.0`), bringing Step 100 loss from `26.95` → `1.49` and peak VRAM from `4.69 GiB` → `2.85 GiB`.
> - Final ERRANT `BEA-2019 dev`, `CoNLL-2014 test`, and hybrid `jfleg-test` rows will replace `[TBD]` once training and export complete.

---

## Acknowledgements

This project stands entirely on the shoulders of others:

- **[LanguageTool](https://github.com/languagetool-org/languagetool)** and its contributors — for ~20
  years of hand-authored, open multilingual grammar rules, dictionaries, and the `<example>` corpus
  that this tool reuses and is differentially tested against. `rlt` is a reuse of their data, not a
  replacement for their work; please support the upstream project.
- **[nlprule](https://github.com/bminixhofer/nlprule)** by Benjamin Minixhofer — the original Rust
  reuse of LanguageTool's rule engine, which inspired this project's approach (and whose analysis
  engine is vendored behind the baseline backend).
- The POS-dictionary maintainers whose morfologik data the taggers build on — including
  [Softcatalà](https://github.com/Softcatala) (Spanish/French dictionaries) and the LanguageTool
  language-module authors.
- **[rten](https://github.com/robertknight/rten)** — the pure-Rust ONNX runtime powering the L4 neural
  tagger, and the [GECToR](https://github.com/grammarly/gector) line of work it derives from.

## Architecture

Each layer slots in additively behind clean traits (`Engine` / `GrammarChecker`, composed by
`WithGrammar`); a new layer never overrides the ones below it.

| Layer | What | Status |
|---|---|---|
| L0 | Segmentation (wtpsplit/SaT ONNX) | planned |
| **L1** | **Spelling (`is_known` + Norvig edit-1/2, Morfologik freq ranking, optional `--sci-glossary`)** | **done (`en`, `de`, `es`)** |
| **L2** | **LT `v6.8` rule grammar — IR matcher + native Java-rule ports (`en`, `de`, `es`, common)** | **done (`en`, `de`, `es`)** |
| **L3** | **Confusion-pair real-word errors (bigram + POS likelihood ratio over pruned n-grams)** | **done (`en`, `de`, `es`, optional)** |
| **L4** | **Neural GECToR edit-tagger (pure-Rust `rten` INT8 / 4-bit `MatMulNBits` + multi-model ensemble)** | **done (native + wasm)** |

## Workspace

| Crate / Dir | Role |
|---|---|
| `rlt-ir` | Sealed IR for LT constructs + `RLGZ1` gzip envelope & `RLSL1` delta+varint `SpellLmModel` |
| `rlt-convert` | Offline LT XML → IR → compressed `.rkyv` artifact converter |
| `rlt-native` | Native EN/DE/ES analyzer, `RLTG3` tagger, and synthesizer |
| `rlt-spell` | L1 spellchecker, Morfologik frequencies, optional MIT scientific glossary |
| `rlt-chunk` | English chunker (`RLCH2` symmetric `i16` quantization + `RLGZ1`) |
| `rlt-engine` | Vendored nlprule analysis engine behind `rlt-core::Engine` |
| `rlt-core` | Runtime: `Engine`/`GrammarChecker` seams, `Diagnostic` types, Java-rule ports, L1–L4 cascade |
| `rlt-tagger` | L4 neural edit-tagger: GECToR decoder + `EnsembleTagSource` + `rten` INT8/4-bit inference |
| `rlt-cli` | `rlt check` / `rlt convert` / `rlt tokens` / oracle scoring |
| `rlt-wasm` | `wasm-bindgen` surface for browser/Node |
| `pipeline/` | Offline L4 export, quantization (`int8` / `matmul-nbits-4`), and GPU Stage-2 / KD training |
| `xtask` | `fetch-lt` / `build-lang` / `build-spell` / `build-tagger` / `build-l4` / `build-wasm` / `eval-real` |

## Quick start

```sh
cargo xtask fetch-lt                  # pinned LT v6.8 resources + schemas
cargo xtask build-lang --lang en      # repeat for de, es
cargo xtask build-spell --lang en     # repeat for de, es
cargo run --release -p rlt-cli -- check --matcher ir --lang en path/to/file.txt
cargo xtask build-l4                  # export + quantize L4 neural tagger (uv + Python 3.12)
cargo xtask build-wasm                # wasm-pack build + Node smoke test
```

See [`docs/benchmark-reproducibility.md`](docs/benchmark-reproducibility.md) for the exact SHA-256
dataset checksums, commands, and validation checklist used across all benchmarks.

## Web demo

A client-side [Svelte](web/) demo (**[upstream live demo](https://kaierikniermann.github.io/rusty-lang-tool/)**)
lets you pick a language, fetch its compiled artifacts once (verified and cached in the browser), and
check text in a Monaco editor with inline squiggles and quick-fixes — no server, no telemetry.
See [`web/README.md`](web/README.md) to run it locally.

## Licensing

- **Code:** `Apache-2.0 OR MIT`.
- **LanguageTool-derived artifacts (`*.rkyv`, `confusion.rkyv`, `ngrams/`):** `LGPL-2.1` and **not committed**.
- **Optional L4 models:**
  - *Commercial-safe bundle (`351.11 MB` EN+DE+ES):* `scianek/gec-*` (**MIT**), `proofbird/gector-bert-de` (**Apache-2.0**), `proofbird/gector-bert-es` (**CC BY 4.0**).
  - *Non-commercial research checkpoints / datasets:* `gotutiyan/gector-*`, `WI+LOCNESS`, `FCE`, and `NUCLE` are **non-commercial only**.
  - L4 is opt-in and separable — without `resources/l4/` (or `resources/*/l4/`), `rlt` runs L1–L3 only.

See [`LICENSES.md`](LICENSES.md) and [`NOTICE`](NOTICE) for full details.
