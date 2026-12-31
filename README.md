# rusty-lang-tool (`rlt`)

> [!WARNING]
> **Work in progress.** `rlt` is under active development — expect rough edges and bugs, especially in
> rule conversion (some LanguageTool rules don't yet lower faithfully) and the web demo.
> This fork (`adcelote/rusty-lang-tool`) extends upstream
> [`KaiErikNiermann/rusty-lang-tool`](https://github.com/KaiErikNiermann/rusty-lang-tool) with
> native Java-rule ports, Spanish spelling/synth, **7.75× smaller** shared `.rkyv` artifacts,
> scientific-writing guards, commercial-safe + 4-bit L4 ensembles, and a GPU Stage-2 / KD pipeline.

A **fully local, web-native grammar and spell checker** that reuses
[LanguageTool](https://github.com/languagetool-org/languagetool)'s open rule corpus but runs
entirely client-side (native or WebAssembly, zero JVM).

## Three-Way Comparison: Original `rlt` (`f88ee68`) vs. This Fork vs. LanguageTool `6.8`

Measured **1:1 on the same 2-vCPU host** using the same pinned LT `v6.8` checkout and datasets
([`docs/benchmark-reproducibility.md`](docs/benchmark-reproducibility.md)). Both `rlt` binaries ran
in isolated directories with **no `confusion.rkyv` and no `l4/`** for pure `L1+L2` rows.
Cells marked **`[TBD]`** are reserved for the custom GPU-trained Stage-2/KD model once training finishes.

### 1. Capabilities & Artifact Disk Size (`EN + DE + ES`)

| Dimension | Original `rlt` (`f88ee68`) | This Fork (`adcelote/rusty-lang-tool`) | LanguageTool `6.8` (JVM) |
|---|---|---|---|
| **LT rule corpus** | `v6.8` (`en`, `de`, `es` + 4 manifests) | `v6.8` + native Java-rule ports (`en`, `de`, `es`) | `v6.8` (`en`, `de`, `es` + 30 more) |
| **Spanish spelling (`es/spell.rkyv` & `synth`)** | **Absent** *(supported: `en`, `de`)* | **Yes** (`2.09 MB` + `1.15 MB`) | Yes |
| **Runtime** | Pure Rust / WASM (no JVM) | Pure Rust / WASM (no JVM) | Java 21 JVM (`287 MB` runtime) |
| **Common Core `L1+L2` `.rkyv`** | `168.54 MB` (`160.73 MiB`) | **`21.76 MB` (`20.75 MiB`, `7.75×` smaller)** | `92.32 MB` (`88.04 MiB`, deduped JARs) |
| **All Core `L1+L2` (incl. `es/spell`+`synth`)** | `168.54 MB` *(no ES spell)* | **`24.99 MB` (`23.83 MiB`)** | `92.32 MB` + JVM |
| **All 22 `.rkyv` (incl. `spell-lm` + `confusion`)** | — | **`34.99 MB` (`33.37 MiB`, `-84.4%` vs raw)** | `92.32 MB` + n-grams + JVM |
| **`tagger.rkyv` (`en` / `de` / `es`)** | `6.82` / `47.79` / `60.62 MB` | **`1.64` / `2.06` / `2.21 MB`** (`4.2×` / **`23.2×`** / **`27.5×`**) | Bundled in JARs |
| **Neural L4 runtime** | `rten` INT8 (`gotutiyan`, non-commercial) | **`rten 0.28` INT8 + 4-bit `MatMulNBits` + `EnsembleTagSource` + cascade** | None (rule/n-gram engine) |
| **Commercial-safe L4 option** | No (`gotutiyan` non-commercial) | **Yes** (`351.11 MB` EN+DE+ES: MIT / Apache-2.0 / CC BY 4.0) | LGPL-2.1 |
| **GPU Stage-2 / KD pipeline** | Export/quantize only | **Cross-tokenizer KD, offline top-K cache, `(K+1)` sparse KL, DKD, EMA/Soup, QAT** | — |
| **Scientific writing guards** | — | **Opt-in `--sci-glossary` (MIT EN/DE/ES), PascalCase & L4 guards** | Standard rules |

### 2. Cold Start & Peak RSS (Single Sentence, Release Binary, No L4, 2 vCPU)

True per-process Peak RSS (`ru_maxrss` in fresh child process) on the exact same sentence:

| Lang | Original `rlt` (`f88ee68`) | This Fork (`rlt`) | LanguageTool `6.8` (`LtProbe`) | Fork vs. Original `rlt` |
|---|---:|---:|---:|---|
| **`en`** | `333.1 MiB` / `2.68 s` | **`252.4 MiB` / `1.69 s`** | `383.0 MiB` / `7.28 s` | **`-80.7 MiB` (`-24%`) / `1.59×` faster** |
| **`de`** | `332.3 MiB` / `3.37 s` | **`237.2 MiB` / `3.16 s`** | `851.5 MiB` / `18.65 s` | **`-95.1 MiB` (`-29%`) / `1.07×` faster** |
| **`es`** | `318.4 MiB` / `1.34 s` | **`120.3 MiB` / `1.20 s`** | `326.6 MiB` / `5.22 s` | **`-198.1 MiB` (`-62%`) / `1.12×` faster** |

### 3. Pure `L1+L2` 1:1 Comparison (No L4, No Confusion, Identical Word-Edit Scorer)

Exact same isolated runs of both release `rlt check` binaries (`--matcher ir --engine native`):

| Suite | Lang | Original `rlt` (`f88ee68`) | **This Fork (`L1+L2`)** | Delta | Wall Time (Up vs. Fork) |
|---|---|---:|---:|---:|---:|
| **`en-spell-500`** (`n=500`) | `en` | `47.16%` (`P 50.5% / R 37.2%`) | **`61.60%`** (`P 63.5% / R 55.0%`) | **`+14.44 pp`** | `6.29 s` vs `8.04 s` |
| **`jfleg-test`** (`n=747`) | `en` | `22.28%` (`P 31.6% / R 10.2%`) | **`29.04%`** (`P 38.4% / R 14.7%`) | **`+6.76 pp`** | `38.14 s` vs **`12.98 s` (`2.9×` faster)** |
| **`jfleg-dev`** (`n=754`) | `en` | `16.86%` (`P 25.7% / R 7.1%`) | **`22.67%`** (`P 31.8% / R 10.6%`) | **`+5.81 pp`** | `28.94 s` vs **`12.56 s` (`2.3×` faster)** |
| **`fm-test-all-lt`** (`n=2,337`) | `de` | `9.13%` (`P 14.0% / R 3.8%`) | **`31.72%`** (`P 38.5% / R 18.6%`) | **`+22.59 pp`** | `28.36 s` vs **`27.59 s`** |
| **`cows-es-full`** (`n=4,978`) | `es` | `9.98%` (`P 13.3% / R 5.0%`) | **`21.43%`** (`P 25.1% / R 13.5%`) | **`+11.45 pp`** | `13.75 s`\* vs `40.54 s` |

*\* Upstream `f88ee68` has no `es/spell.rkyv` or `es/synth.rkyv` builder, so it runs without Spanish spelling/synth.*

### 4. Full Hybrid GEC Benchmarks (Fork w/ Commercial-Safe L4 vs. LT `6.8`)

F0.5 scores from Section 7f of [`docs/benchmark-reproducibility.md`](docs/benchmark-reproducibility.md)
using the **100% commercial-safe** trilingual L4 stack (`351.11 MB` / `334.85 MiB` total:
EN `scianek/gec-roberta-base` MIT `129.16 MB`, DE `proofbird/gector-bert-de` Apache-2.0 `111.67 MB`,
ES `proofbird/gector-bert-es` CC BY 4.0 `110.28 MB`, `--no-confusion --sci-glossary --l4-sequential`):

| Lang | Suite | LT `6.8` | This Fork (`L1+L2`) | This Fork (**Full Hybrid w/ L4**) | Delta vs LT `6.8` | This Fork (custom GPU L4) |
|---|---|---:|---:|---:|---:|---:|
| **`en`** | `en-spell-500` | `55.60%` | `61.2%` | **`61.3%`** (`33.0 ms` mean) | **`+5.7 pp`** | `[TBD]` |
| **`en`** | `jfleg-test` | `33.02%` | `33.5%` | **`35.2%`** (`65.1 ms` mean) | **`+2.2 pp`** | `[TBD]` |
| **`de`** | `fm-test` (full, 2,337) | `30.91%` | `32.8%` | **`36.0%`** (`59.5 ms` mean) | **`+5.1 pp`** | `[TBD]` |
| **`es`** | `cows-es-full` (4,978) | `22.40%` | `22.4%` | **`24.7%`** (`46.7 ms` mean) | **`+2.3 pp`** | `[TBD]` |

*Added L4-only precision on learner corpora: **`65.5%` on DE** (`+148 TP / +78 FP`) and **`70.1%` on ES** (`+136 TP / +58 FP`).*

### 5. Clean Scientific Prose Alerts (1:1 `L1+L2` + LT `6.8` / Full Hybrid)

| Suite | Original `rlt` `L1+L2` (`L1` / total) | Fork `L1+L2` (`L1` / total) | **Fork `+ --sci-glossary` (`L1` / total)** | LT `6.8` (`L1` / total) |
|---|---:|---:|---:|---:|
| `arxiv-clean` (EN, 999) | `470` / `597` | `445` / `832` | **`311`** (`-33.8%` vs up) / `698` | `463` / `644` |
| `de_sci_500` (DE, 352) | `208` / `254` | **`132`** / `304` | **`132`** (`-36.5%` vs up) / `304` | `131` / `212` |
| `es_sci_500` (ES, 500) | `294` / `350` | `285` / `430` | **`283`** / `428` | `315` / `392` |

*With our L4 scientific/proper-name guards (Section 7f, `eval-real`), total alerts drop to **`634`** on `arxiv-clean`, **`225`** on `de_sci_500`, and **`364`** on `es_sci_500`.*

### 6. Neural L4 Bundles by Size Budget (`BEA-2019 dev` ERRANT & `CoNLL-2014 test`)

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
| **Custom GPU 5-Large KD** | `gotu-rb-kd5large-a10` *(non-commercial, 5-Large FP32 KD, `0.0/0.60/it2`)* | `~129 / ~123` | **`55.82%`** (`n=4,384`, vs. `53.45%` scianek / `54.5%` upstream) | `[TBD]` | **`25.8 ms`** |

*\* `CoNLL-2014 test` measured at `0.1/0.45` without cascade (`64.48%`).*

> **Custom GPU Training Progression (full `4,384`-sentence `BEA-2019 dev` ERRANT, `L4-only`, `~129 MB` INT8):**
> - **`scianek/gec-roberta-base` 0-epoch INT8 roundtrip** (`0.2/0.66/it2`): `TP 2509 / FP 1493 / FN 4952`, `P 62.69%`, `R 33.63%`, **`F0.5 53.45%`** *(documented: `53.52%`; FP32 PyTorch: `55.61%`)*.
> - **`rb-s2-verb-s42`** (pre-PR #132, `WI+LOCNESS`, no KD): best **`48.62%`** (`0.0/0.30`).
> - **`rb-s2-fixed`** (PR #132 M2 `-100` masking + calibration, `WI+LOCNESS`, no KD): **`50.62%`** (`0.1/0.45`).
> - **`rb-wifce-a`** (PR #133 `WI+LOCNESS+FCE`, `--max-error-free-frac 0.25`, `lr=1e-6`, no KD): **`48.47%`** (`0.0/0.30`).
> - **`rb-wifce-kd3m`** (PR #133 3-model `bf16` KD `rb+rl+mbl`, `alpha=0.7`): **`54.17%`** (`0.2/0.66/it2`, `TP 2416 / FP 1294 / FN 5045`, `P 65.12%`, `R 32.38%`, `38.0 ms/sent`).
> - **`gotu-rb-kd5large-a09`** (PR #137 5-Large sequential FP32 KD: `gotutiyan` DeBERTa/RoBERTa/XLNet-Large + `scianek` ModernBERT/DeBERTa-v3-Large, `nonfinite_tokens=0`, `mean_topk_mass=0.957`, `alpha=0.90`, `--select-by ema`): **`55.55%`** (`0.3/0.60/it2`, `P 66.68%`, `R 33.31%`).
> - **`gotu-rb-kd5large-a10`** (same 5-Large FP32 cache, **pure KD `alpha=1.0`**, `--select-by ema`): **`55.82%`** (`0.0/0.60/it2`, `TP 2545 / FP 1289 / FN 4916`, **`P 66.38%`**, **`R 34.11%`**, **`25.8 ms/sent`**) — **`+2.37 pp`** over `scianek` INT8, **`+1.32 pp`** over upstream's `54.5%` baseline, and even edging past `scianek` FP32 PyTorch (`55.61%`) at `4×` smaller INT8 size.
> - *Next:* check `--l4-max-iter 4` / `0-epoch gotutiyan` delta, `CoNLL-2014 test`, and hybrid `L1+L2+L4` (`jfleg-test`, `en-spell-500`, `arxiv-clean`).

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
