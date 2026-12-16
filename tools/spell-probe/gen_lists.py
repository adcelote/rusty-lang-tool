"""Generate the word and phrase lists the spell probe and the Rust port are compared on.

Usage (from the repository root; `just spell-probe LANG` runs it):
    python3 tools/spell-probe/gen_lists.py LANG LT_PROBE RUNTIME GRAMMAR OUTDIR

LT_PROBE is the coverage probe's output (`target/coverage/LANG/lt-probe.jsonl`), whose token texts
seed the lists; RUNTIME the LT jars (`tools/lt-runtime/6.8/LANG`); GRAMMAR LT's `grammar.xml` for
LANG, whose EN_/DE_MULTITOKEN_SPELLING_* examples give phrases. Writes OUTDIR/words.in.jsonl,
OUTDIR/phrases.in.jsonl and, for de, OUTDIR/hunspell.in.jsonl (the same words, for the bare
Hunspell dictionary). The lists depend only on these inputs and a fixed seed.
"""

import json
import random
import re
import sys
import zipfile
from pathlib import Path

LANG, LT_PROBE, RUNTIME, GRAMMAR, OUT = sys.argv[1], *map(Path, sys.argv[2:6])
OUT.mkdir(parents=True, exist_ok=True)
rng = random.Random(20261206)
RESOURCE = "org/languagetool/resource/"


def jar_text(jar_prefix: str, entry: str) -> list[str]:
    """The lines of `entry` in the runtime jar whose name starts with `jar_prefix`."""
    (jar,) = RUNTIME.glob(f"{jar_prefix}*.jar")
    with zipfile.ZipFile(jar) as z:
        return z.read(entry).decode("utf-8").splitlines(keepends=True)


def jar_entries(jar_prefix: str, prefix: str, suffix: str) -> list[str]:
    (jar,) = RUNTIME.glob(f"{jar_prefix}*.jar")
    with zipfile.ZipFile(jar) as z:
        return sorted(
            n for n in z.namelist() if n.startswith(prefix) and n.endswith(suffix) and "/" not in n[len(prefix):]
        )


sentences: list[list[str]] = []
for line in LT_PROBE.open(encoding="utf-8"):
    row = json.loads(line)
    sentences.append([t["text"] for t in row["tokens"] if t["text"]])

tokens: list[str] = []
seen: set[str] = set()


def add(w: str) -> None:
    if w and "\n" not in w and "\r" not in w and w not in seen:
        seen.add(w)
        tokens.append(w)


for s in sentences:
    for t in s:
        add(t)
corpus = list(tokens)
for t in corpus:
    add(t.lower())
    add(t[:1].upper() + t[1:].lower())
    add(t.upper())

letters = sorted({c for t in corpus for c in t if c.isalpha()})
alpha_words = [t for t in corpus if t.isalpha() and len(t) > 2]


def edit(w: str) -> str:
    i = rng.randrange(len(w))
    match rng.randrange(4):
        case 0:
            return w[:i] + w[i + 1 :]
        case 1:
            return w[:i] + rng.choice(letters) + w[i:]
        case 2:
            return w[:i] + rng.choice(letters) + w[i + 1 :]
        case _:
            if i + 1 < len(w):
                return w[:i] + w[i + 1] + w[i] + w[i + 2 :]
            return w + rng.choice(letters)


for w in rng.sample(alpha_words, min(8000, len(alpha_words))):
    add(edit(w))

# Digits, hyphens, apostrophes, dots.
for w in rng.sample(alpha_words, min(1500, len(alpha_words))):
    v = rng.choice(alpha_words)
    for form in (
        f"{w}-{v}", f"{w}-", f"-{w}", f"{w}--{v}", f"{w}'s", f"{w}'", f"'{w}", f"{w}.",
        f"{w}..", f".{w}", f"{w}.{v}", f"{w}2", f"2{w}", f"{w}-19", f"3-{w}", f"{w}s'",
        f"{w}-{edit(v)}", f"{edit(w)}-{v}",
    ):
        add(form)
for form in ("-", "--", "---", "'", ".", "..", "...", "3D", "2x", "x2", "1990s", "19th", "1st", "A4",
             "COVID-19", "Covid-19", "e-mail", "E-Mail", "e.g.", "z.B.", "z. B.", "u.a.", "Dr.", "Nr.",
             "LanguageTool", "LanguageTooler", "Languagetool", "a", "A", "ß", "ẞ", "é", "1", "%", "€",
             "😀", "a-", "-a", "ab", "AB", "Ab", "aB", "O'Neill", "o'clock", "rock'n'roll", "don't", "isn't",
             "won't", "can't", "it's", "Straße", "STRASSE", "Strasse", "groß", "GROSS", "Fußball-WM",
             "Alpenschaf", "Ackerschaf", "Gemeinschaf", "Landwirtschafte", "Spielzug", "Spielzugs",
             "Spielzugmaschine", "Standart", "Standarte", "Standartenträger", "Standartbrief",
             "Wirtschafte", "Herrschafte", "Mannschafte", " ", " ", "a b", "New York", "new york"):
    add(form)

# Entries of the plain-text word lists themselves, and edits of them.
own = f"language-{LANG}-"
lists = [(own, e) for e in jar_entries(own, f"{RESOURCE}{LANG}/hunspell/", ".txt")]
lists.append(("languagetool-core-", f"{RESOURCE}spelling_global.txt"))
if LANG == "en":
    lists.append((own, f"{RESOURCE}en/multiwords.txt"))
elif LANG == "es":
    lists.append((own, f"{RESOURCE}es/multiwords.txt"))
    lists.append((own, f"{RESOURCE}es/hyphenated_words.txt"))
else:
    lists.append((own, f"{RESOURCE}de/multitoken-suggest.txt"))
for jar, entry in lists:
    lines = [l.rstrip("\n") for l in jar_text(jar, entry) if l.strip()]
    for l in rng.sample(lines, min(1500, len(lines))):
        base = l.split("#")[0].strip()
        add(base)
        form = re.split(r"[/\t;]", base)[0].strip()
        add(form)
        if form:
            add(edit(form))
            add(form + ".")
            add(form.lower())
            add(form[:1].upper() + form[1:])
            add(form.upper())
            if " " in form:
                for part in form.split(" "):
                    add(part)

with (OUT / "words.in.jsonl").open("w", encoding="utf-8") as f:
    for w in tokens:
        f.write(json.dumps({"w": w}, ensure_ascii=False) + "\n")
if LANG == "de":
    with (OUT / "hunspell.in.jsonl").open("w", encoding="utf-8") as f:
        for w in tokens:
            f.write(json.dumps({"h": w}, ensure_ascii=False) + "\n")

# Phrases: marked spans of the multitoken rules' examples, corpus n-grams, list entries with edits.
phrases: list[str] = []
pseen: set[str] = set()


def addp(p: str) -> None:
    if p and "\n" not in p and p not in pseen:
        pseen.add(p)
        phrases.append(p)


text = GRAMMAR.read_text(encoding="utf-8")
prefix = LANG.upper()
for m in re.finditer(r'<rulegroup id="' + prefix + r'_MULTITOKEN_SPELLING_[A-Z]+".*?</rulegroup>', text, re.S):
    body = re.sub(r"<!--.*?-->", "", m.group(0), flags=re.S)
    for ex in re.finditer(r"<marker>(.*?)</marker>", body, re.S):
        addp(re.sub(r"<[^>]+>", "", ex.group(1)).replace("&amp;", "&").replace("&apos;", "'").replace("&quot;", '"'))
n_examples = len(phrases)
words_only = [s for s in sentences if len(s) > 3]
for _ in range(400):
    s = rng.choice(words_only)
    n = rng.choice((2, 3))
    i = rng.randrange(len(s) - n + 1)
    addp(" ".join(s[i : i + n]))
multi = [
    re.split(r"[/\t;]", l.split("#")[0].strip())[0].strip()
    for jar, entry in lists
    for l in jar_text(jar, entry)
    if " " in l.split("#")[0].strip() and not l.startswith("#")
]
for form in rng.sample(multi, min(600, len(multi))):
    words = form.split(" ")
    j = rng.randrange(len(words))
    if len(words[j]) > 1:
        words[j] = edit(words[j])
    addp(" ".join(words))
    addp(form.lower())
    addp(form.replace(" ", "-"))
    addp(form.replace(" ", ""))
with (OUT / "phrases.in.jsonl").open("w", encoding="utf-8") as f:
    for p in phrases:
        for a in (False, True):
            f.write(json.dumps({"p": p, "a": a}, ensure_ascii=False) + "\n")
print(f"{LANG}: {len(tokens)} words ({len(corpus)} corpus tokens), {len(phrases)} phrases ({n_examples} rule examples)")
