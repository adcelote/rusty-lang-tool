# Licensing

This project deliberately keeps **code** and **data** licenses separate.

## Code — `Apache-2.0 OR MIT` (with one `MPL-1.1 / GPL-2.0+ / LGPL-2.1+` module)

All Rust source in this repository is dual-licensed under Apache-2.0 or MIT, at your option
(see `LICENSE-APACHE` and `LICENSE-MIT`), with one pre-existing exception:

- `crates/rlt-spell/src/hunspell/` is a line-by-line Rust port of Hunspell 1.7.1's `spell` check
  and is therefore licensed `MPL-1.1 OR GPL-2.0-or-later OR LGPL-2.1-or-later` (matching Hunspell
  itself; see `crates/rlt-spell/src/hunspell/mod.rs`). No GPL-only Hunspell code is added to the
  core crates.

## Data — Per-artifact runtime licenses (not committed)

The rule corpora, confusion sets, compound lists, spelling dictionaries, and morphology taggers
come from [LanguageTool](https://github.com/languagetool-org/languagetool) and its dictionary
dependencies. They are **not committed** to this repository; they are fetched and compiled on
demand (`cargo xtask fetch-lt`, `cargo xtask build-lang`, `cargo xtask build-spell`) and loaded
dynamically at runtime rather than baked into binaries:

- **Rules, confusion sets, compound lists, and EN/ES dictionaries — `LGPL-2.1`:**
  LanguageTool rules (`grammar.rkyv`, `disambig.rkyv`, `confusion.rkyv`), compound lists
  (`compound-rule.txt` for `en`, `de`, `es`), `english-pos-dict` (`en/tagger.rkyv`, `en/synth.rkyv`,
  `en/spell.rkyv`), and `spanish-pos-dict` (`es/tagger.rkyv`, `es/synth.rkyv`, `es/spell.rkyv`) are
  **LGPL-2.1**.
- **German POS & synthesis dictionary (`german-pos-dict`) — `CC-BY-SA 4.0`:**
  `de.danielnaber:german-pos-dict:1.2.4` (Morphy-derived, backing `resources/de/tagger.rkyv` and
  `resources/de/synth.rkyv`) is licensed **CC-BY-SA 4.0** (attribution: Daniel Naber / Morphy).
- **Optional German speller (`resources/de/spell.rkyv`) — `GPL-2.0 OR GPL-3.0`:**
  `resources/de/spell.rkyv` embeds LanguageTool's `de_DE_frami` Hunspell dictionary (derived from
  `igerman98` by Björn Jacke and Franz Michael Baumann, plus public-domain wordlists from Jan
  Schreiber's `germandict`), which is licensed **GPL-2.0 OR GPL-3.0**. `spell.rkyv` is **strictly
  optional** and loaded dynamically at runtime: without `resources/de/spell.rkyv`, the engine
  falls back cleanly to the tagger lexicon (`Engine::is_known`). By default,
  `cargo xtask web-manifest` does **not** package `spell.rkyv` so web/library distributions do not
  unintentionally inherit `GPL-2.0`/`GPL-3.0` obligations; if you choose to distribute
  `resources/de/spell.rkyv`, distribute that artifact (and any combined distribution containing it)
  under `GPL-2.0` or `GPL-3.0` terms.

### What this means in practice

- The **engine and tooling** (this repo's code) remain `Apache-2.0 OR MIT` (with `rlt-spell`'s
  Hunspell module tri-licensed `MPL-1.1 / GPL-2.0+ / LGPL-2.1+`).
- The **runtime data artifacts** stay gitignored, separable, and dynamically loaded at runtime so
  each artifact keeps its upstream license cleanly (`LGPL-2.1`, `CC-BY-SA 4.0`, or optional
  `GPL-2.0 OR GPL-3.0` for `de/spell.rkyv`).

## L4 neural model — **Non-commercial** (GECToR-derived)

The optional L4 layer ships a quantized edit-tagger derived from
[`gotutiyan/gector-roberta-base-5k`](https://huggingface.co/gotutiyan/gector-roberta-base-5k), whose
trained weights are licensed **for non-commercial use only**. The exported/quantized artifact
(`resources/l4/model.int8.onnx` and the rest of the `resources/l4/` tuple) is a derivative of those
weights and inherits that restriction. It is **not committed** to the repository; it is produced
on demand by the offline `pipeline/` (`cargo xtask build-l4`).

### What this means in practice

- The **Rust code** (`crates/*`, including `rlt-tagger`) stays `Apache-2.0 OR MIT` — the tagger
  engine, decoder, and runtime are permissively licensed and reusable on their own.
- The **L4 model artifact** and **any distribution that bundles it** are **non-commercial**
  (we apply [PolyForm Noncommercial 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0/)
  to such bundles). Commercial use would require a model trained from commercially-usable data.
- L4 is **opt-in and separable**: without `resources/l4/`, the checker runs L1–L3 only and is fully
  permissive/LGPL/CC-BY-SA as above. Shipping L4 is what makes the bundle non-commercial.

## Evaluation datasets (`xtask eval-real`)

The real-world and GEC evaluation harness (`cargo xtask eval-real`) contains only `Apache-2.0 OR MIT`
evaluation code. **No external corpora or GEC benchmarks** (e.g., Wikipedia, Leipzig Corpora
Collection, BEA-2019, Falko-MERLIN, COWS-L2H) are committed or redistributed in this repository;
users supply local input files offline, and evaluation outputs go under the gitignored `target/`
directory.

See [`NOTICE`](NOTICE) for the third-party attributions.
