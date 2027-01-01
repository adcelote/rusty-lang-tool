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
| **High-Accuracy Research (`gotu-rb-kd5large-154k`, `w8a32`)** | `en` | **Non-commercial research**\* | `~129 MB` (`~123 MiB`) | **`57.50%`** (`P 68.49% / R 35.02%`) | 5-Large FP32 KD on `146k` sentences + `w8a32` QAT (`34–42 ms/sent`) |

*\* `gotu-rb-kd5large-154k` is distilled from `gotutiyan/gector-*-5k` on `WI+LOCNESS`, `FCE v2.1`,
`CoEdIT`, and `C4_200M` — strictly **non-commercial research only**. Use the MIT / Apache-2.0 /
CC BY 4.0 options above for commercial distribution.*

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
`gotu-rb-kd5large-154k`, include:

```json
{
  "keep_label_index": 0,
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
rusty-lang-tool = { git = "https://github.com/adcelote/rusty-lang-tool", features = ["l4"] }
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

Fetch the 5 files (e.g. from Hugging Face Hub or your static CDN) as `Uint8Array`s and pass them
to `RltChecker::with_neural(...)` — `meta.json`'s calibrated thresholds are applied automatically.

---

## Hosting Recommendations

Keep large `.onnx` weights out of the Git repository:

- **Hugging Face Hub (recommended):** Host the 5 files directly in a model repo (e.g.
  `adcelote/rlt-gec-en-roberta-base-w8a32`) with a clear license tag (`other` / non-commercial vs.
  `mit` for commercial-safe bundles). Supports direct HTTPS + CORS downloads from Rust, Python, and
  browsers.
- **GitHub Releases (optional mirror):** Attach a single `.tar.gz` / `.zip` archive per model
  variant to a release tag for offline/bundled app builds.
