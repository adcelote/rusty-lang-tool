# rusty-lang-tool (`rlt`)

A **fully local, web-native grammar and spell checker** that reuses
[LanguageTool](https://github.com/languagetool-org/languagetool)'s open rule corpus but runs
entirely client-side (native or WebAssembly, zero JVM).

> [!NOTE]
> **About this fork (`adcelote/rusty-lang-tool`):**
> This repository is an experimental downstream fork of
> **[`KaiErikNiermann/rusty-lang-tool`](https://github.com/KaiErikNiermann/rusty-lang-tool)** —
> created by Kai Erik Niermann, whose layered `Engine`/`GrammarChecker` architecture, sealed IR,
> differential LanguageTool test harness, WASM web demo, and pure-Rust `rten` L4 integration form
> the entire foundation here.
>
> Building on top of upstream snapshot `f88ee68`, this fork explores `.rkyv` artifact compression,
> Spanish spelling/synthesis, native Java-rule ports, scientific-writing guards, commercial-safe &
> 4-bit L4 neural taggers, and GPU Stage-2 knowledge distillation. Self-contained improvements are
> intended to be shared back upstream where useful. See
> [`docs/fork-benchmarks.md`](docs/fork-benchmarks.md) for the detailed experiment log.

> [!WARNING]
> **Work in progress.** `rlt` is under active development — expect rough edges and bugs, especially in
> rule conversion (some LanguageTool rules don't yet lower faithfully) and the web demo.

---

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

---

## Fork Highlights & Benchmarks

A compact summary of the experiments explored in this fork (full 1:1 tables, cold-start RSS,
scientific-prose alerts, and training logs live in
[`docs/fork-benchmarks.md`](docs/fork-benchmarks.md)):

- **Compact `.rkyv` artifacts (`EN + DE + ES`):** `RLTG3` tagger + `RLCH2` chunker + `RLGZ1` gzip
  envelope shrink shared `L1+L2` core artifacts to **`21.76 MB`** (`24.99 MB` including new Spanish
  `es/spell.rkyv` + `es/synth.rkyv`; `34.99 MB` across all 22 artifacts including `spell-lm` &
  `confusion`), with `120–252 MiB` cold-start peak RSS vs. `327–852 MiB` for LanguageTool `6.8` JVM.
- **Full hybrid GEC (`L1+L2` + L4 vs. LT `6.8`):**

| Lang | Suite | LT `6.8` | Fork (`L1+L2`) | Fork (Commercial-Safe L4) | Fork (**Custom EN L4 `w8a32`**) |
|---|---|---:|---:|---:|---:|
| **`en`** | `en-spell-500` | `55.60%` | `61.2%` | `61.3%` (`+5.7 pp`) | **`61.3%`** (`+spell-lm`, `+5.7 pp`) |
| **`en`** | `jfleg-test` | `33.02%` | `33.5%` | `35.2%` (`+2.2 pp`) | **`38.8%`** (`+5.8 pp`; **`39.1%`** `+spell-lm`) |
| **`de`** | `fm-test` (2,337) | `30.91%` | `32.8%` | **`36.0%`** (`+5.1 pp`) | `[next]` |
| **`es`** | `cows-es-full` (4,978) | `22.40%` | `22.4%` | **`24.7%`** (`+2.3 pp`) | `[planned]` |

- **Neural L4 size budgets (pure-Rust `rten 0.28.0`, `BEA-2019 dev` ERRANT & `CoNLL-2014 test`):**

| Tier | Bundle | Size (MB / MiB) | `BEA-2019 dev` | `CoNLL-2014 test` | Mean Latency |
|---|---|---:|---:|---:|---:|
| **Mobile ≤ 250 MB (MIT)** | `rb-qhead` (`scianek` INT8) | `129.16 / 123.18` | `53.45%` (`n=4,384`) / `56.23%` (`n=1,000`) | — | `66.4 ms` |
| **Mobile ≤ 250 MB (KD, non-comm.)** | [`Adcelote/rlt-gec-en-roberta-base-w8a32`](https://huggingface.co/Adcelote/rlt-gec-en-roberta-base-w8a32) (`146k` KD + QAT) | `~129 / ~123` | **`57.50%`** (`n=4,384`, `P 68.5% / R 35.0%`) | **`65.34%`** (`64.96%` @ `0.60`) | `~34–42 ms` |
| **Desktop ≤ 500 MB (MIT)** | `rb-qhead + rl` cascade (`tau=0.35`) | `491.48 / 468.71` | `58.23%` (`n=1,000`) | `64.48%` | `201.7 ms` |
| **Desktop < 1 GB (MIT)** | `rb + rl + mbl` ensemble | `905.67 / 863.71` | `58.65%` (`n=1,000`) | `65.12%` | `472.4 ms` |

See **[`docs/l4-models.md`](docs/l4-models.md)** for the full L4 model options catalog
(**commercial-safe MIT/Apache-2.0/CC-BY-4.0** vs. **non-commercial high-accuracy `~129 MB` `w8a32`**),
calibrated `meta.json` defaults, and Rust (`features = ["l4"]`) / CLI / WASM integration snippets.

---

## Acknowledgements

This fork stands entirely on the shoulders of others:

- **[Kai Erik Niermann](https://github.com/KaiErikNiermann/rusty-lang-tool)** — creator of
  `rusty-lang-tool`, whose clean layered architecture (`rlt-ir`, `Engine`/`GrammarChecker` seams,
  differential LanguageTool testing, WASM demo, and pure-Rust `rten` L4 integration) makes every
  experiment in this fork possible.
- **[LanguageTool](https://github.com/languagetool-org/languagetool)** and its contributors — for ~20
  years of hand-authored, open multilingual grammar rules, dictionaries, and the `<example>` corpus
  that this tool reuses and is differentially tested against. `rlt` is a reuse of their data, not a
  replacement for their work; please support the upstream project.
- **[nlprule](https://github.com/bminixhofer/nlprule)** by Benjamin Minixhofer — the original Rust
  reuse of LanguageTool's rule engine, which inspired `rlt`'s approach (and whose analysis engine is
  vendored behind the baseline backend).
- The POS-dictionary maintainers whose morfologik data the taggers build on — including
  [Softcatalà](https://github.com/Softcatala) (Spanish/French dictionaries) and the LanguageTool
  language-module authors.
- **[rten](https://github.com/robertknight/rten)** — the pure-Rust ONNX runtime powering the L4 neural
  tagger, along with [GECToR](https://github.com/grammarly/gector) and the open checkpoint authors
  ([scianek](https://huggingface.co/scianek), [proofbird](https://huggingface.co/proofbird),
  [gotutiyan](https://huggingface.co/gotutiyan)).

## Licensing

- **Code:** `Apache-2.0 OR MIT`.
- **LanguageTool-derived artifacts (`*.rkyv`, `confusion.rkyv`, `ngrams/`):** `LGPL-2.1` and **not committed**.
- **Optional L4 models:**
  - *Commercial-safe bundle (`351.11 MB` EN+DE+ES):* `scianek/gec-*` (**MIT**), `proofbird/gector-bert-de` (**Apache-2.0**), `proofbird/gector-bert-es` (**CC BY 4.0**).
  - *Non-commercial research checkpoints / datasets:* `gotutiyan/gector-*`, `WI+LOCNESS`, `FCE`, and `NUCLE` are **non-commercial only**.
  - L4 is opt-in and separable — without `resources/l4/` (or `resources/*/l4/`), `rlt` runs L1–L3 only.

See [`LICENSES.md`](LICENSES.md) and [`NOTICE`](NOTICE) for full details.
