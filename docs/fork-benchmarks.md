# Fork Benchmarks & Progress Log (Since Upstream Snapshot `f88ee68`)

> [!NOTE]
> All baseline numbers below compare against the early WIP upstream snapshot `f88ee68` from which
> this fork branched (`KaiErikNiermann/rusty-lang-tool`). Upstream continues to evolve
> independently; these tables serve as an internal progress log for the experiments in this fork,
> not as a competitive scorecard.

Measured **1:1 on the same 2-vCPU host** using the same pinned LanguageTool `v6.8` checkout and
datasets (see [`docs/benchmark-reproducibility.md`](benchmark-reproducibility.md) for exact
SHA-256 checksums and commands). Both `rlt` binaries ran in isolated directories with **no
`confusion.rkyv` and no `l4/`** for pure `L1+L2` rows. Cells marked **`[TBD]`** are reserved for
upcoming custom GPU Stage-2/KD evaluations.

---

## 1. Capabilities & Artifact Disk Size (`EN + DE + ES`)

| Dimension | Baseline Snapshot (`f88ee68`) | Current Fork (`adcelote/rusty-lang-tool`) | LanguageTool `6.8` (JVM) |
|---|---|---|---|
| **LT rule corpus** | `v6.8` (`en`, `de`, `es` + 4 manifests) | `v6.8` + native Java-rule ports (`en`, `de`, `es`) | `v6.8` (`en`, `de`, `es` + 30 more) |
| **Spanish spelling (`es/spell.rkyv` & `synth`)** | Not yet implemented at `f88ee68` *(supported: `en`, `de`)* | Yes (`2.09 MB` + `1.15 MB`) | Yes |
| **Runtime** | Pure Rust / WASM (no JVM) | Pure Rust / WASM (no JVM) | Java 21 JVM (`287 MB` runtime) |
| **Common Core `L1+L2` `.rkyv`** | `168.54 MB` (`160.73 MiB`) | **`21.76 MB` (`20.75 MiB`, `7.75×` smaller)** | `92.32 MB` (`88.04 MiB`, deduped JARs) |
| **All Core `L1+L2` (incl. `es/spell`+`synth`)** | `168.54 MB` *(EN + DE only)* | **`24.99 MB` (`23.83 MiB`)** | `92.32 MB` + JVM |
| **All 22 `.rkyv` (incl. `spell-lm` + `confusion`)** | — | **`34.99 MB` (`33.37 MiB`, `-84.4%` vs raw)** | `92.32 MB` + n-grams + JVM |
| **`tagger.rkyv` (`en` / `de` / `es`)** | `6.82` / `47.79` / `60.62 MB` | **`1.64` / `2.06` / `2.21 MB`** (`4.2×` / `23.2×` / `27.5×`) | Bundled in JARs |
| **Neural L4 runtime** | `rten` INT8 (`gotutiyan`, non-commercial) | `rten 0.28` INT8 + 4-bit `MatMulNBits` + `EnsembleTagSource` + cascade | None (rule/n-gram engine) |
| **Commercial-safe L4 option** | Not yet wired at `f88ee68` | Yes (`351.11 MB` EN+DE+ES: MIT / Apache-2.0 / CC BY 4.0) | LGPL-2.1 |
| **GPU Stage-2 / KD pipeline** | Export/quantize | Cross-tokenizer KD, offline top-K cache, `(K+1)` sparse KL, DKD, EMA/Soup, QAT | — |
| **Scientific writing guards** | — | Opt-in `--sci-glossary` (MIT EN/DE/ES), PascalCase & L4 guards | Standard rules |

---

## 2. Cold Start & Peak RSS (Single Sentence, Release Binary, No L4, 2 vCPU)

True per-process Peak RSS (`ru_maxrss` in fresh child process) on the exact same sentence:

| Lang | Baseline Snapshot (`f88ee68`) | Current Fork (`rlt`) | LanguageTool `6.8` (`LtProbe`) | Delta vs. `f88ee68` |
|---|---:|---:|---:|---|
| **`en`** | `333.1 MiB` / `2.68 s` | **`252.4 MiB` / `1.69 s`** | `383.0 MiB` / `7.28 s` | `-80.7 MiB` (`-24%`) / `1.59×` faster |
| **`de`** | `332.3 MiB` / `3.37 s` | **`237.2 MiB` / `3.16 s`** | `851.5 MiB` / `18.65 s` | `-95.1 MiB` (`-29%`) / `1.07×` faster |
| **`es`** | `318.4 MiB` / `1.34 s` | **`120.3 MiB` / `1.20 s`** | `326.6 MiB` / `5.22 s` | `-198.1 MiB` (`-62%`) / `1.12×` faster |

---

## 3. Pure `L1+L2` Progress Since `f88ee68` (No L4, No Confusion, Identical Word-Edit Scorer)

Exact same isolated runs of both release `rlt check` binaries (`--matcher ir --engine native`):

| Suite | Lang | Baseline Snapshot (`f88ee68`) | Current Fork (`L1+L2`) | Delta | Wall Time (`f88ee68` → Fork) |
|---|---|---:|---:|---:|---:|
| **`en-spell-500`** (`n=500`) | `en` | `47.16%` (`P 50.5% / R 37.2%`) | **`61.60%`** (`P 63.5% / R 55.0%`) | `+14.44 pp` | `6.29 s` → `8.04 s` |
| **`jfleg-test`** (`n=747`) | `en` | `22.28%` (`P 31.6% / R 10.2%`) | **`29.04%`** (`P 38.4% / R 14.7%`) | `+6.76 pp` | `38.14 s` → `12.98 s` (`2.9×` faster) |
| **`jfleg-dev`** (`n=754`) | `en` | `16.86%` (`P 25.7% / R 7.1%`) | **`22.67%`** (`P 31.8% / R 10.6%`) | `+5.81 pp` | `28.94 s` → `12.56 s` (`2.3×` faster) |
| **`fm-test-all-lt`** (`n=2,337`) | `de` | `9.13%` (`P 14.0% / R 3.8%`) | **`31.72%`** (`P 38.5% / R 18.6%`) | `+22.59 pp` | `28.36 s` → `27.59 s` |
| **`cows-es-full`** (`n=4,978`) | `es` | `9.98%` (`P 13.3% / R 5.0%`) | **`21.43%`** (`P 25.1% / R 13.5%`) | `+11.45 pp` | `13.75 s`\* → `40.54 s` |

*\* Snapshot `f88ee68` did not yet include an `es/spell.rkyv` or `es/synth.rkyv` builder, so it ran without Spanish spelling/synthesis.*

---

## 4. Full Hybrid GEC Benchmarks (Commercial-Safe L4 vs. LanguageTool `6.8`)

F0.5 scores from Section 7f of [`docs/benchmark-reproducibility.md`](benchmark-reproducibility.md)
using the **100% commercial-safe** trilingual L4 stack (`351.11 MB` / `334.85 MiB` total:
EN `scianek/gec-roberta-base` MIT `129.16 MB`, DE `proofbird/gector-bert-de` Apache-2.0 `111.67 MB`,
ES `proofbird/gector-bert-es` CC BY 4.0 `110.28 MB`, `--no-confusion --sci-glossary --l4-sequential`):

| Lang | Suite | LT `6.8` | Fork (`L1+L2`) | Fork (Commercial-Safe L4) | Delta vs. LT `6.8` | Fork (**Custom EN L4 `w8a32`**) |
|---|---|---:|---:|---:|---:|---:|
| **`en`** | `en-spell-500` | `55.60%` | `61.2%` | `61.3%` (`33.0 ms` mean) | `+5.7 pp` | **`61.3%`** (`+spell-lm`, `277/163`; `60.8%` w/o LM) |
| **`en`** | `jfleg-test` | `33.02%` | `33.5%` | `35.2%` (`65.1 ms` mean) | `+2.2 pp` | **`38.8%`** (`+5.8 pp` vs LT; **`39.1%`** `+spell-lm`) |
| **`en`** | `jfleg-dev` | `26.83%` | `26.6%` | `28.7%` | `+1.8 pp` | **`30.4%`** (`+3.6 pp` vs LT, `451/896`) |
| **`de`** | `fm-test` (full, 2,337) | `30.91%` | `32.8%` | **`36.0%`** (`59.5 ms` mean) | `+5.1 pp` | `[next]` |
| **`es`** | `cows-es-full` (4,978) | `22.40%` | `22.4%` | **`24.7%`** (`46.7 ms` mean) | `+2.3 pp` | `[planned]` |

*Added L4-only precision on learner corpora: `65.5%` on DE (`+148 TP / +78 FP`) and `70.1%` on ES (`+136 TP / +58 FP`).*

---

## 5. Clean Scientific Prose Alerts (`L1+L2` + Scientific Guards)

| Suite | Snapshot `f88ee68` (`L1` / total) | Fork `L1+L2` (`L1` / total) | Fork `+ --sci-glossary` (`L1` / total) | LT `6.8` (`L1` / total) |
|---|---:|---:|---:|---:|
| `arxiv-clean` (EN, 999) | `470` / `597` | `445` / `832` | **`311`** (`-33.8%` vs. `f88ee68`) / `698` | `463` / `644` |
| `de_sci_500` (DE, 352) | `208` / `254` | **`132`** / `304` | **`132`** (`-36.5%` vs. `f88ee68`) / `304` | `131` / `212` |
| `es_sci_500` (ES, 500) | `294` / `350` | `285` / `430` | **`283`** / `428` | `315` / `392` |

*With L4 scientific/proper-name guards (Section 7f, `eval-real`), total Full-Hybrid alerts drop to `634` (`142` L4) on `arxiv-clean` with `scianek` — and even lower to **`621` (`129` L4, `12.9%` alert rate, `-23` vs. LT `6.8`)** with `Adcelote/rlt-gec-en-roberta-base-w8a32` — plus `225` on `de_sci_500` and `364` on `es_sci_500`.*

---

## 6. Neural L4 Bundles by Size Budget (`BEA-2019 dev` ERRANT & `CoNLL-2014 test`)

Pure Rust `rten 0.28.0` (Sections 7d–7e of
[`docs/benchmark-reproducibility.md`](benchmark-reproducibility.md)):

| Budget Tier | Bundle | Size (MB / MiB) | `BEA-2019 dev` (ERRANT) | `CoNLL-2014 test` | Mean Latency |
|---|---|---:|---:|---:|---:|
| Reference baseline | `gotutiyan/gector-roberta-base-5k` *(non-commercial)* | — | `54.5%` *(documented)* | — | — |
| **Mobile ≤ 250 MB (fast, MIT)** | `rb-qhead` (`0.2/0.66/it2`) | `129.16 / 123.18` | `56.23%` (`n=1000`) | — | `66.4 ms` |
| **Mobile ≤ 250 MB (4-bit, MIT)** | `rl-4bit` (`0.0/0.35/it2`) | `245.87 / 234.48` | `56.75%` (`n=500`) | — | `427.8 ms` |
| **Mobile ≤ 400 MB (MIT)** | `rb-qhead + rl-4bit` (`tau=0.35`) | `375.03 / 357.66` | `57.80%` (`n=1000`) | — | `424.2 ms` |
| **Desktop ≤ 500 MB (MIT)** | `rb-qhead + rl` (`tau=0.35`) | `491.48 / 468.71` | `58.23%` (`n=1000`) | `64.48%`\* | `201.7 ms` |
| **Desktop < 1 GB (MIT)** | `rb + rl + mbl` | `905.67 / 863.71` | `58.65%` (`n=1000`) | `65.12%` | `472.4 ms` |
| **Custom GPU 5-Large KD** | [`Adcelote/rlt-gec-en-roberta-base-w8a32`](https://huggingface.co/Adcelote/rlt-gec-en-roberta-base-w8a32) *(non-commercial, `w8a32`)* | `~129 / ~123` | **`57.50%`** (`n=4,384`, `0.0/0.60/it3`) | **`65.34%`** (`0.0/0.50/it3`; `64.96%` @ `0.60`) | `~34–42 ms` |

*\* `CoNLL-2014 test` measured at `0.1/0.45` without cascade (`64.48%`).*

### Custom GPU Stage-2 / KD Progression (Full `4,384`-Sentence `BEA-2019 dev` ERRANT, `L4-only`, `~129 MB` on disk)

- **`scianek/gec-roberta-base` 0-epoch INT8 roundtrip** (`0.2/0.66/it2`): `TP 2509 / FP 1493 / FN 4952`, `P 62.69%`, `R 33.63%`, **`F0.5 53.45%`** *(documented: `53.52%`; FP32 PyTorch: `55.61%`)*.
- **`rb-s2-verb-s42`** (pre-PR #132, `WI+LOCNESS`, no KD): best `48.62%` (`0.0/0.30`).
- **`rb-s2-fixed`** (PR #132 M2 `-100` masking + calibration, `WI+LOCNESS`, no KD): `50.62%` (`0.1/0.45`).
- **`rb-wifce-a`** (PR #133 `WI+LOCNESS+FCE`, `--max-error-free-frac 0.25`, `lr=1e-6`, no KD): `48.47%` (`0.0/0.30`).
- **`rb-wifce-kd3m`** (PR #133 3-model `bf16` KD `rb+rl+mbl`, `alpha=0.7`): `54.17%` (`0.2/0.66/it2`, `TP 2416 / FP 1294 / FN 5045`, `P 65.12%`, `R 32.38%`, `38.0 ms/sent`).
- **`gotu-rb-kd5large-a09`** (PR #137 5-Large sequential FP32 KD: `gotutiyan` DeBERTa/RoBERTa/XLNet-Large + `scianek` ModernBERT/DeBERTa-v3-Large, `nonfinite_tokens=0`, `mean_topk_mass=0.957`, `alpha=0.90`, `--select-by ema`): `55.55%` (`0.3/0.60/it2`, `P 66.68%`, `R 33.31%`).
- **`gotu-rb-kd5large-a10`** (same 5-Large FP32 cache, **pure KD `alpha=1.0`**, `--select-by ema`): `55.82%` INT8 (`0.0/0.60/it2`, `25.8 ms/sent`) → `56.35%` `w8a32` (`0.0/0.55/it3`, `33.6 ms/sent`) vs. `56.60%` exact FP32 (`0.0/0.60/it3`, `P 67.86%`, `31.3 ms/sent`).
- **`gotu-rb-kd5large-v2`** (PR #139 `kd_on_unmappable=True`, 8 epochs, `lr=1e-5`, `edit_kd_weight=2.5`, 2 epochs `w8a32`-matched 8-bit symmetric STE QAT, pure KD `alpha=1.0`, EMA): `55.91%` INT8 (`0.0/0.55/it3`, `32.5 ms/sent`) → `56.94%` `w8a32` (`0.0/0.55/it3`, `TP 2768 / FP 1443 / FN 4693`, `P 65.73%`, `R 37.10%`); `a10 + v2` Model Soup `w8a32`: `56.97%` (`0.0/0.60/it3`, `P 68.08%`).
- **`gotu-rb-kd5large-154k` ([`Adcelote/rlt-gec-en-roberta-base-w8a32`](https://huggingface.co/Adcelote/rlt-gec-en-roberta-base-w8a32))** (PR #139 + #141, `146,237` sentences = `WI+LOCNESS + FCE` + `92,301` leak-free `CoEdIT-GEC + C4_200M`, 5-Large FP32 KD `nonfinite_tokens=0`, 6 epochs + 2 epochs `w8a32`-matched 8-bit STE QAT, `edit_kd_weight=1.5`, EMA, `w8a32` `~129 MB` on disk):
  - **`BEA-2019 dev` (`4,384`, ERRANT):** **`57.50%`** (`0.0/0.60/it3`, `TP 2613 / FP 1202 / FN 4848`, `P 68.49%`, `R 35.02%`) — `+4.05 pp` over `scianek` INT8 (`53.45%`), `+3.00 pp` over upstream `54.5%`, ahead of `1.7 GB` FP32 `DeBERTa-v3-Large` (`57.36%`).
  - **`CoNLL-2014 test` (`1,312`, `m2scorer.py`):** **`65.34%`** (`0.0/0.50/it3`, `P 74.37% / R 43.99%`; `65.31%` @ `0.55`; `64.96%` @ `0.60`, `P 77.43%`) — surpassing our `906 MB` 3-model ensemble (`65.12%`) and `1.6 GB` FP32 `ModernBERT-Large` (`65.33%`) at `7×–12×` smaller disk size.
  - **Full Hybrid `L1+L2+L4` (2-vCPU VM, `--no-confusion --sci-glossary --l4-sequential`):** `jfleg-test` **`38.8%`** (`+5.8 pp` vs. LT `6.8`; **`39.1%`** with `--spell-lm`), `jfleg-dev` **`30.4%`** (`+3.6 pp` vs. LT), `en-spell-500` **`61.3%`** (`+spell-lm`, `+5.7 pp` vs. LT), and `arxiv-clean` **`621`** total alerts (`129` L4 = `12.9%`, fewer FPs than both `scianek` `634` and LT `6.8` `644`).
