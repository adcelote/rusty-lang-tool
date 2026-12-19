"""Baut die rlt-Sprachpakete (Rechtschreibung und Grammatik für die Schreibhilfe) und trägt sie in den Katalog ein.

Eingabe ist ein Checkout des Forks rusty-lang-tool (Branch `silizium`), in dem schon gebaut wurde:
  cargo xtask fetch-lt
  cargo xtask build-lang --lang de
  cargo xtask build-spell --lang de
  wasm-pack build crates/rlt-wasm --target web --out-dir pkg --release -- --no-default-features
Die Dateiliste kommt aus `pack-files.json` im Fork. Das Skript packt `rlt-runtime-any-<version>.tlang`
(WebAssembly) und je Sprache `rlt-<sprache>-any-<version>.tlang` und trägt beide in
`src-tauri/language-packages/catalog.json` ein (der Katalog ist in die App einkompiliert).
Veröffentlicht wird nichts: die .tlang-Dateien gehören in das Release `language-packs-<version>` von
adcelote/kasten-language-packs.
"""
import argparse
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CATALOG = HERE.parent / "src-tauri/language-packages/catalog.json"

RUNTIME_LICENSE = "Code des Prüfmoduls: Apache-2.0 oder MIT (rusty-lang-tool, Fork adcelote/rusty-lang-tool, Branch silizium).\n"
LANGUAGE_LICENSES = {
    "de": (
        "Daten des Sprachpakets Deutsch (getrennt vom Programmcode, jeweils eigene Lizenz):\n"
        "- Regeln (grammar.rkyv, segment.srx, compound-rule.txt): LanguageTool, LGPL-2.1.\n"
        "- Morphologie (tagger.rkyv, disambig.rkyv, synth.rkyv): german-pos-dict von Daniel Naber, CC BY-SA 4.0,\n"
        "  Grundlage Morphy (Wolfgang Lezius) mit Ergänzungen von Julian von Heyl.\n"
        "- Rechtschreibung (spell.rkyv): LanguageTool de_DE / igerman98, GPL 2 oder 3 (hier: Version 3).\n"
        "Quelle und Bauanleitung: https://github.com/adcelote/rusty-lang-tool (Branch silizium).\n"
    ),
    "en": (
        "Daten des Sprachpakets English, US-Schreibung (getrennt vom Programmcode, jeweils eigene Lizenz):\n"
        "- Regeln (grammar.rkyv, segment.srx, compound-rule.txt): LanguageTool, LGPL-2.1.\n"
        "- Morphologie (tagger.rkyv, disambig.rkyv, synth.rkyv): english-pos-dict (LanguageTool), LGPL-2.1 laut pom.xml.\n"
        "- Rechtschreibung (spell.rkyv): en_US aus english-pos-dict, LGPL-2.1; die Wortliste stammt aus SCOWL\n"
        "  (Copyright 2000-2018 Kevin Atkinson; Nutzung, Kopie, Änderung und Verbreitung für jeden Zweck ohne Gebühr erlaubt,\n"
        "  wenn der Copyright-Hinweis erhalten bleibt) auf Grundlage gemeinfreier Listen (Moby, Brian Kelk).\n"
        "Quelle und Bauanleitung: https://github.com/adcelote/rusty-lang-tool (Branch silizium).\n"
    ),
}


def load_packer():
    spec = importlib.util.spec_from_file_location("language_packages", HERE / "language-packages.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.pack


def pack_files(rlt: Path) -> dict:
    path = rlt / "pack-files.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if not data.get("language") or not data.get("runtime"):
        raise SystemExit(f"{path}: runtime und language fehlen")
    return data


def merge_record(record):
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    catalog["packages"] = [p for p in catalog["packages"] if p["id"] != record["id"]] + [record]
    CATALOG.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rlt", type=Path, required=True, help="Checkout von rusty-lang-tool mit gebauten Daten")
    ap.add_argument("--version", required=True, help="Paketversion, z. B. 2026-12-19 (Release-Tag language-packs-<version>)")
    ap.add_argument("--langs", nargs="*", default=["de"], choices=sorted(LANGUAGE_LICENSES))
    ap.add_argument("--out", type=Path, default=HERE.parent / "build/rlt")
    ap.add_argument("--no-runtime", action="store_true", help="Prüfmodul nicht neu packen (schon veröffentlicht)")
    ap.add_argument("--no-catalog", action="store_true", help="catalog.json nicht ändern")
    args = ap.parse_args()
    filespec = pack_files(args.rlt)
    pack = load_packer()
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    wasm = args.rlt / "crates/rlt-wasm/pkg/rlt_wasm_bg.wasm"
    if not args.no_runtime:
        runtime = {name: wasm.read_bytes() if name == "rlt_wasm_bg.wasm" else (args.rlt / name).read_bytes()
                   for name in filespec["runtime"]}
        runtime["LICENSES.txt"] = RUNTIME_LICENSE.encode()
        records.append(pack(args.out, "rlt-runtime", "any", runtime,
                            version=args.version, filename=f"rlt-runtime-any-{args.version}.tlang"))
    shared = set(filespec.get("shared", []))
    for lang in args.langs:
        files = {}
        for name in filespec["language"]:
            path = args.rlt / "resources" / (name if name in shared else f"{lang}/{name}")
            files[name] = path.read_bytes()
        files["LICENSES.txt"] = LANGUAGE_LICENSES[lang].encode()
        records.append(pack(args.out, f"rlt-{lang}", "any", files, version=args.version, filename=f"rlt-{lang}-any-{args.version}.tlang"))
    for record in records:
        print(f"{record['filename']}  {record['bytes']} Bytes  sha256 {record['sha256']}")
        if not args.no_catalog:
            merge_record(record)
    print(f"Fertig. Pakete: {args.out}")


if __name__ == "__main__":
    main()
