# Optional L4 Neural GEC Models (`rlt-tagger`)

`rlt`'s L4 layer is **completely optional and pluggable** — any exported ONNX GECToR bundle can be
dropped into `resources/<lang>/l4/` (or passed explicitly via `CheckerBuilder::l4_dir` /
`Checker::with_l4_dir` with `features = ["l4"]`) with zero Rust code changes.

---

## Available Model Options

| Option | Language | License | Disk Size | `BEA-2019 dev` (`n=4,384`) | Notes |
|---|---|---|---|---:|---|
| **Commercial-Safe Default (`scianek/gec-roberta-base`)** | `en` | **MIT** | `129.16 MB` (`123.18 MiB`) | `53.45%` INT8 | Safe for commercial apps; build via `pipeline/` |
| **Commercial-Safe DE (`proofbird/gector-bert-de`)** | `de` | **Apache-2.0** | `111.67 MB` (`106.50 MiB`) | `36.0%` `fm-test` Hybrid (`+5.1 pp` vs LT 6.8) | Proofbird layout (`config.json`) |
| **Commercial-Safe ES (`proofbird/gector-bert-es`)** | `es` | **CC BY 4.0** | `110.28 MB` (`105.17 MiB`) | `24.7%` `cows-es-full` Hybrid (`+2.3 pp` vs LT 6.8) | Proofbird layout (`config.json`) |
| **High-Accuracy Research ([`Adcelote/rlt-gec-en-roberta-base-w8a32`](https://huggingface.co/Adcelote/rlt-gec-en-roberta-base-w8a32))** | `en` | **Non-commercial research**\* | `~129 MB` (`~123 MiB`) | **`57.50%`** BEA-19 / **`65.34%`** CoNLL-14 | `jfleg-test` Hybrid **`38.8%`** (`39.1%` `+spell-lm`); `arxiv-clean` `12.9%` L4 FPs |

*\* [`Adcelote/rlt-gec-en-roberta-base-w8a32`](https://huggingface.co/Adcelote/rlt-gec-en-roberta-base-w8a32)
(`gotu-rb-kd5large-154k`) is distilled from `gotutiyan/gector-*-5k` on `WI+LOCNESS`, `FCE v2.1`,
`CoEdIT`, and `C4_200M` — strictly **non-commercial research only**. Use the MIT / Apache-2.0 /
CC BY 4.0 options above for commercial distribution.*

### Quick Download (Prebuilt EN `~129 MB` `w8a32` Bundle)

```sh
hf download Adcelote/rlt-gec-en-roberta-base-w8a32 --local-dir resources/en/l4
```

Or download directly via HTTPS from
`https://huggingface.co/Adcelote/rlt-gec-en-roberta-base-w8a32/resolve/main/<file>`
(`model.int8.onnx`, `tokenizer.json`, `labels.json`, `meta.json`, `verb-form-vocab.txt`).

---

## 5-File Bundle Format

Every L4 directory (e.g. `resources/en/l4/`) contains:

```text
<l4-dir>/
├── model.int8.onnx       # ONNX graph (`int8`, `w8a32`, or `matmul-nbits-4`; pure-Rust `rten 0.28`)
├── tokenizer.json        # HuggingFace tokenizer (padding cleared)
├── labels.json           # Ordered GECToR edit vocabulary
├── meta.json             # Graph indices + optional calibrated decode thresholds
└── verb-form-vocab.txt   # Optional verb inflection table for `$TRANSFORM_VERB_*` tags
```

### Calibrated `meta.json` (auto-loaded by `rlt-tagger`)

`rlt-tagger` (`Tagger::from_dir` / `Tagger::from_bytes`) automatically applies optional decode
thresholds from `meta.json` (falling back to `TaggerConfig::default()` if omitted). For
`Adcelote/rlt-gec-en-roberta-base-w8a32`, `meta.json` already ships with:

```json
{
  "keep_label_index": 1,
  "detect_incorrect_index": 1,
  "start_token": "$START",
  "prepend_start": true,
  "keep_confidence": 0.0,
  "min_error_probability": 0.60,
  "max_iterations": 3
}
```

---

## Integration

### 1. Rust Native Crate (`rusty-lang-tool`, e.g. in `silizium` / desktop apps)

Enable the optional `l4` feature in `Cargo.toml`:

```toml
[dependencies]
rusty-lang-tool = { git = "https://github.com/adcelote/rusty-lang-tool", branch = "master", features = ["l4"] }
```

Either drop the 5 files into `<resources>/en/l4/` (auto-discovered by `Checker::from_resources`):

```rust
let checker = rusty_lang_tool::Checker::from_resources("resources")?;
checker.load("en")?;
let result = checker.check("They was very happy.")?;
```

Or point to any downloaded / bundled model folder explicitly (works with both `Checker::builder()`
and `Checker::from_resources()`):

```rust
let checker = rusty_lang_tool::Checker::builder()
    .manifest_path("artifacts/web-artifacts.json")
    .source(rusty_lang_tool::ArtifactSource::Dir("artifacts".into()))
    .l4_dir("en", "models/en-l4")
    .build()?;
checker.load("en")?;
```

### 2. CLI (`rlt-cli`)

Place the 5 files under `resources/en/l4/` and run:

```sh
cargo run --release -p rlt-cli -- check --matcher ir --lang en path/to/file.txt
```

### 3. WebAssembly (`rlt-wasm`)

Fetch the 5 files directly from Hugging Face Hub (supports CORS) or your static CDN as
`Uint8Array`s and pass them to `RltChecker::with_neural(...)` — `meta.json`'s calibrated thresholds
are applied automatically.

---

## Hosting Notes

Large `.onnx` weights are intentionally kept out of this Git repository:

- **Hugging Face Hub (primary):** Prebuilt bundles such as
  [`Adcelote/rlt-gec-en-roberta-base-w8a32`](https://huggingface.co/Adcelote/rlt-gec-en-roberta-base-w8a32)
  are hosted with explicit license metadata and direct HTTPS/CORS access for Rust, Python, and WASM.
- **GitHub Releases (optional mirror):** Attach a single `.zip` / `.tar.gz` archive per model
  variant to a release tag when shipping offline app installers.
