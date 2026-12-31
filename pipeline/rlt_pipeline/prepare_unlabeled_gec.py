"""Prepare space-tokenized, leak-free unlabeled GEC sentences for pure ensemble KD.

Downloads public errorful English GEC source sentences (ignoring their synthetic/reference targets
so the 5-Large FP32 teacher ensemble provides clean calibrated distributions), tokenizes them to
match BEA-2019 / ERRANT (`spacy.blank("en")` with regex fallback), and strictly filters out any
sentence overlapping `--exclude-m2` eval/train sets (both normalized-text and alphanumeric-only
fingerprints).

Example:
    python -m rlt_pipeline.prepare_unlabeled_gec \\
        --coedit --c4-agentlans --max-c4 80000 \\
        --exclude-m2 data/wi+locness/m2/ABCN.dev.gold.bea19.m2 \\
        --exclude-m2 data/wi+locness/m2/ABC.train.gold.bea19.m2 \\
        --exclude-m2 data/fce/m2/fce.train.gold.bea19.m2 \\
        --out data/unlabeled_coedit_c4.jsonl
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
from collections.abc import Callable, Iterator
from pathlib import Path

from huggingface_hub import hf_hub_download

_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_WS_RE = re.compile(r"\s+")
_FALLBACK_TOK_RE = re.compile(r"\w+(?:'\w+)?|[^\w\s]")


def normalize_fingerprint(text: str) -> str:
    """Alphanumeric-only lowercase fingerprint immune to punctuation/spacing differences."""
    return _ALNUM_RE.sub("", text.lower())


def build_tokenizer() -> tuple[Callable[[str], list[str]], str]:
    """Return a BEA-2019/ERRANT-compatible word tokenizer (`spacy.blank('en')` or regex fallback)."""
    try:
        import spacy

        nlp = spacy.blank("en")

        def _spacy_tok(text: str) -> list[str]:
            return [tok.text for tok in nlp.make_doc(text) if not tok.is_space]

        return _spacy_tok, "spacy.blank('en')"
    except Exception:
        def _regex_tok(text: str) -> list[str]:
            return _FALLBACK_TOK_RE.findall(text)

        return _regex_tok, "regex-fallback"


def load_m2_exclusions(m2_paths: list[Path]) -> set[str]:
    """Collect alphanumeric fingerprints for every `S ` sentence in `m2_paths`."""
    excluded: set[str] = set()
    for p in m2_paths:
        if not p.is_file():
            raise SystemExit(f"ERROR: --exclude-m2 file not found: {p}")
        for raw in p.read_text(encoding="utf-8").splitlines():
            if raw.startswith("S "):
                fp = normalize_fingerprint(raw[2:])
                if fp:
                    excluded.add(fp)
    return excluded


def strip_coedit_prefix(src: str) -> str | None:
    """Strip CoEdIT task instruction prefix before the first `': '`."""
    if ": " not in src:
        return None
    _, rest = src.split(": ", 1)
    rest = _WS_RE.sub(" ", rest).strip()
    return rest or None


def iter_coedit_gec(path: Path) -> Iterator[str]:
    """Yield raw ungrammatical GEC sentences from `grammarly/coedit` `train.jsonl`."""
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("task") != "gec":
                continue
            text = strip_coedit_prefix(str(obj.get("src", "")))
            if text:
                yield text


def iter_c4_agentlans(path: Path) -> Iterator[str]:
    """Yield raw ungrammatical sentences from `agentlans/grammar-correction` `train.jsonl.zst`."""
    try:
        import zstandard as zstd
    except ImportError as exc:
        raise SystemExit(
            "ERROR: reading `agentlans/grammar-correction` (.jsonl.zst) requires `zstandard`.\n"
            "Install it in your pipeline venv with:\n"
            "  pip install zstandard"
        ) from exc

    dctx = zstd.ZstdDecompressor()
    with path.open("rb") as raw_fh, dctx.stream_reader(raw_fh) as reader:
        text_fh = io.TextIOWrapper(reader, encoding="utf-8")
        for line in text_fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = _WS_RE.sub(" ", str(obj.get("input", ""))).strip()
            if text:
                yield text


def collect_sentences(
    sources: list[tuple[str, Iterator[str], int]],
    *,
    tokenize: Callable[[str], list[str]],
    excluded_fps: set[str],
    min_words: int = 4,
    max_words: int = 64,
    seed: int = 42,
) -> tuple[list[str], dict[str, dict[str, int]]]:
    """Tokenize, filter, deduplicate, and exclude eval/train overlaps across all sources."""
    seen: set[str] = set(excluded_fps)
    out: list[str] = []
    stats: dict[str, dict[str, int]] = {}

    for name, it, cap in sources:
        st = {"seen": 0, "kept": 0, "skipped_len": 0, "skipped_dup_or_excl": 0}
        pool: list[str] = []
        for raw_text in it:
            st["seen"] += 1
            fp = normalize_fingerprint(raw_text)
            if not fp or fp in seen:
                st["skipped_dup_or_excl"] += 1
                continue
            toks = tokenize(raw_text)
            if len(toks) < min_words or len(toks) > max_words:
                st["skipped_len"] += 1
                continue
            seen.add(fp)
            pool.append(" ".join(toks))
        if cap > 0 and len(pool) > cap:
            rng = random.Random(seed)
            pool = rng.sample(pool, cap)
        st["kept"] = len(pool)
        stats[name] = st
        out.extend(pool)
    return out, stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build leak-free space-tokenized unlabeled GEC JSONL for pure ensemble KD."
    )
    parser.add_argument("--coedit", action="store_true", help="Include `grammarly/coedit` GEC train rows")
    parser.add_argument("--c4-agentlans", action="store_true", help="Include `agentlans/grammar-correction` C4_200M rows")
    parser.add_argument("--max-coedit", type=int, default=0, help="Optional cap on CoEdIT sentences (0 keeps all)")
    parser.add_argument("--max-c4", type=int, default=80000, help="Optional cap on C4 sentences (0 keeps all 100k)")
    parser.add_argument("--exclude-m2", action="append", type=Path, default=[], help="Repeatable M2 files to exclude (eval + train)")
    parser.add_argument("--min-words", type=int, default=4)
    parser.add_argument("--max-words", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if not args.coedit and not args.c4_agentlans:
        raise SystemExit("ERROR: pass at least one source (--coedit and/or --c4-agentlans).")

    excluded = load_m2_exclusions(args.exclude_m2)
    print(f"loaded {len(excluded)} exclusion fingerprints from {len(args.exclude_m2)} M2 file(s)", flush=True)

    tokenize, tok_name = build_tokenizer()
    print(f"using tokenizer: {tok_name}", flush=True)

    sources: list[tuple[str, Iterator[str], int]] = []
    if args.coedit:
        coedit_path = Path(
            hf_hub_download("grammarly/coedit", "train.jsonl", repo_type="dataset")
        )
        sources.append(("coedit-gec", iter_coedit_gec(coedit_path), args.max_coedit))
    if args.c4_agentlans:
        c4_path = Path(
            hf_hub_download("agentlans/grammar-correction", "train.jsonl.zst", repo_type="dataset")
        )
        sources.append(("c4-agentlans", iter_c4_agentlans(c4_path), args.max_c4))

    sentences, stats = collect_sentences(
        sources,
        tokenize=tokenize,
        excluded_fps=excluded,
        min_words=args.min_words,
        max_words=args.max_words,
        seed=args.seed,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for sent in sentences:
            fh.write(json.dumps({"text": sent}, ensure_ascii=False) + "\n")

    for name, st in stats.items():
        print(
            f"  [{name}] seen={st['seen']} kept={st['kept']} "
            f"skipped_len={st['skipped_len']} skipped_dup_or_excl={st['skipped_dup_or_excl']}",
            flush=True,
        )
    print(f"wrote {len(sentences)} space-tokenized unlabeled GEC sentences -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
