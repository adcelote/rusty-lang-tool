set shell := ["bash", "-eu", "-o", "pipefail", "-c"]

REPO := "KaiErikNiermann/rusty-lang-tool"
PAGES_URL := "https://kaierikniermann.github.io/rusty-lang-tool/"

# List recipes
default:
    @just --list

# --- Development setup ---

# Point git at the repo's pre-push hooks (run once after cloning)
dev:
    git config core.hooksPath .githooks
    @echo "pre-push hooks enabled (.githooks)"

# --- Rust: build / test / lint ---

# Build the whole workspace
build:
    cargo build --workspace

# Run the workspace test suite (the LT-data oracle tests are #[ignore]d — see `oracle`)
test:
    cargo test --workspace

# Clippy, warnings-as-errors (the house gate)
clippy:
    cargo clippy --workspace --all-targets -- -D warnings

# Apply rustfmt
fmt:
    cargo fmt --all

# Check rustfmt (informational — the tree predates fmt enforcement)
fmt-check:
    cargo fmt --all --check

# Every configured language is wired into all sites (no fetched data needed)
coherence:
    cargo run -q -p xtask -- lang-coherence

# Repo-specific semgrep rules — conventions + reuse (see .semgrep/README.md)
semgrep:
    # `--error` makes any finding a non-zero exit, so this can gate.
    poetry run semgrep --config .semgrep/ --error --metrics=off .

# Check the repo's semgrep rules fire on their planted cases (.semgrep/fixtures)
semgrep-test:
    for f in .semgrep/fixtures/*.*; do r=$(basename "${f%.*}"); poetry run semgrep --test --metrics=off --config ".semgrep/$r.yml" "$f"; done

# Install the pinned semgrep (Poetry, py3.12) — run once after cloning
semgrep-setup:
    poetry install --no-interaction

# ESLint over web/ (sonarjs, unicorn, security; the docs stylesheets via @eslint/css) plus stylelint's token check
web-lint:
    cd web && pnpm install --frozen-lockfile && pnpm run lint

# Duplicated code past the threshold in .jscpd.json (1.59% on 2026-11-23; the gate fails above 2%)
dup:
    jscpd --config .jscpd.json --silent

# Dependency advisories (deny.toml; CI pins cargo-deny 0.20.2)
deny:
    cargo deny check advisories

# The blocking gate mirrored from CI / pre-push (clippy + semgrep + web lint + duplication + advisories + coherence + tests)
check: clippy semgrep semgrep-test web-semgrep web-lint dup deny coherence test

# --- LanguageTool data & artifacts ---

# Fetch pinned LT sources + schemas (resumable)
fetch-lt:
    cargo run -p xtask -- fetch-lt

# Fetch the nlprule baseline engine binaries (resumable)
fetch-engine:
    cargo run -p xtask -- fetch-engine

# The configured language codes (en de ru ar fr es it)
langs:
    @cargo run -q -p xtask -- lang-codes

# Build one language's native artifacts (tagger + disambig + grammar blob, + synthesizer where configured)
build-lang lang:
    cargo run -p xtask -- build-lang --lang {{lang}}

# Build one language's word-form synthesis artifact (suggestions that need inflected forms)
build-synth lang="de":
    cargo run -p xtask -- build-synth --lang {{lang}}

# Build the English chunker artifact (resources/en/chunker.rkyv) from LT's OpenNLP model jars
build-chunker:
    cargo run -p xtask -- build-chunker --lang en

# Every stage of LT's English chunker over the coverage corpus (needs `just coverage en` first)
chunk-probe:
    java -cp "tools/lt-runtime/$(just lt-version)/en/*" tools/opennlp-probe/OpenNlpProbe.java sentences \
        < target/coverage/en/outcomes.jsonl > target/coverage/en/opennlp-probe.jsonl

# The chunker against OpenNLP and LT on the corpus: agreement per stage, load and sentence times
chunk-check:
    cargo test --release -p rlt-chunk -- --nocapture

# Build every configured language's artifacts
build-all:
    for c in $(cargo run -q -p xtask -- lang-codes); do \
        echo "::: build-lang $c"; cargo run -p xtask -- build-lang --lang "$c"; \
    done

# Grammar-rule health audit for a language (fidelity gate + firing-rate + convergence/no-op scan)
audit lang="en":
    cargo run -p xtask -- audit-rules --lang {{lang}}

# Compare with LanguageTool itself on its examples and attribute every gap (needs java 21+, gradle)
coverage lang="de" *args:
    cargo run --release -p xtask -- coverage --lang {{lang}} {{ args }}

# Point the docs at a benchmark run and a coverage snapshot (`--bench ID|latest --coverage ID|latest`)
docs-metrics *args:
    cargo run -q --release -p xtask -- docs-metrics {{ args }}

# Build the rlt-spell artifact (resources/<lang>/spell.rkyv; en, de or es; needs the coverage runtime)
build-spell lang="de":
    cargo run --release -p xtask -- build-spell --lang {{lang}}

# LT's spelling verdicts on generated lists, for rlt-spell's agreement tests (needs `just coverage <lang>` first)
spell-probe lang="de":
    #!/usr/bin/env bash
    set -euo pipefail
    out=target/spell-probe/{{lang}}
    runtime=tools/lt-runtime/6.8/{{lang}}
    python3 -I tools/spell-probe/gen_lists.py {{lang}} target/coverage/{{lang}}/lt-probe.jsonl "$runtime" \
        resources/lt/_repo/languagetool-language-modules/{{lang}}/src/main/resources/org/languagetool/rules/{{lang}}/grammar.xml "$out"
    probe() { java -cp "$runtime/*" tools/spell-probe/SpellProbe.java {{lang}} < "$out/$1.in.jsonl" > "$out/$2"; }
    probe words words.java.jsonl
    probe phrases phrases.java.jsonl
    if [[ -f "$out/hunspell.in.jsonl" ]]; then probe hunspell words.hunspell.jsonl; fi

# Score the example-corpus oracle for both backends (the on-thesis gate; needs built artifacts)
oracle:
    cargo test -p rlt-cli --test oracle --release -- --ignored --nocapture --test-threads 1

# Run the nightly miri job locally (needs nightly with miri + rust-src). It runs in a throwaway
# worktree of HEAD, so like CI it has no resources/ and the tests that load full artifacts skip.
miri:
    #!/usr/bin/env bash
    set -euo pipefail
    # A fixed path and a target dir of its own: miri's cached test runners record the source path, so
    # a fresh path each run, or the main target/, leaves runners pointing at a removed checkout.
    wt="$PWD/.scratch/miri-wt"
    git worktree remove --force "$wt" 2>/dev/null || true
    git worktree add --detach "$wt" HEAD
    trap 'git worktree remove --force "$wt"' EXIT
    cd "$wt"
    MIRIFLAGS="-Zmiri-tree-borrows -Zmiri-disable-isolation" \
      CARGO_TARGET_DIR="{{justfile_directory()}}/target/miri-ci" \
      cargo +nightly miri test -p rlt-core -p rlt-ir -p rlt-convert -p rlt-native

# --- Fuzzing ---

# Fuzz each target for `secs` seconds, one after another (needs nightly + cargo-fuzz; see fuzz/README.md)
fuzz secs="60" *targets: fuzz-seeds
    #!/usr/bin/env bash
    set -euo pipefail
    cd fuzz
    targets="{{ targets }}"
    [ -n "$targets" ] || targets=$(cargo +nightly fuzz list)
    for t in $targets; do
        echo "=== $t"
        # Per-target libFuzzer flags, when a target has them (fuzz/README.md says why).
        extra=$(cat "args/$t" 2>/dev/null || true)
        cargo +nightly fuzz run "$t" -- -max_total_time={{ secs }} -rss_limit_mb=8192 $extra
    done

# --- Benchmarks ---

# Time rusty-lang-tool against LanguageTool on the same texts (args go to `xtask bench-lt`, e.g. --remote user@host)
bench-lt *args:
    cargo run -q --release -p xtask -- bench-lt {{ args }}

# Write the artifact targets' seed corpora into fuzz/corpus/, cut from the built artifacts
fuzz-seeds:
    cargo run -q --release -p xtask -- fuzz-seeds

# --- Native library ---

# Tests of the rusty-lang-tool crate (the staged-artifact tests skip without web/static artifacts)
lib-test:
    cargo test -p rusty-lang-tool

# The xilem desktop example over the built resources/ tree (its own workspace; builds a GPU stack)
example-xilem *args:
    cd examples/xilem-checker && cargo run --release -- {{ args }}

# --- Web demo ---

# Build the wasm pkg consumed by the web app (--target web, no nlprule)
wasm:
    pnpm --prefix web run wasm

# Run the dev server (wasm-packs + stages English artifacts first)
web-dev:
    cd web && pnpm install && pnpm run dev

# Dev server on the LAN over https (self-signed), so phones get WebCrypto; prints its addresses
web-dev-lan port="5199":
    cd web && pnpm install && DEV_HTTPS=1 pnpm exec vite dev --host 0.0.0.0 --port {{ port }} --strictPort

# Stage artifacts + manifest into web/static (default English; `all` for every built language)
web-stage langs="en":
    cd web && node scripts/stage-artifacts.mjs {{langs}}

# Strict svelte-check + vitest + the production build gate
web-check:
    cd web && pnpm install && pnpm run check && pnpm test && pnpm exec vite build

# Package browser tests in Chromium + Firefox (Vite and webpack builds; needs staged en artifacts)
web-test-browser:
    cd web/packages/rusty-lang-tool && RLT_BROWSERS=chromium,firefox pnpm run test:browser

# Package browser tests in all three engines, in Playwright's Ubuntu image (WebKit needs its libraries)
web-test-browser-docker:
    cd web/packages/rusty-lang-tool && pnpm run test:browser:docker

# Package memory-leak test: load/dispose cycles and 20k checks, wasm memory must stay flat (~4 min)
web-leak:
    cd web/packages/rusty-lang-tool && pnpm run leak

# Static production build into web/build: the docs site and the demo, as deployed to Pages
web-build:
    cd web && pnpm install && pnpm run build

# Serve web/build as the Pages site would (run web-build first); the docs are at /, the demo at /demo
web-preview port="4173":
    cd web && pnpm exec vite preview --port {{ port }} --strictPort

# Principled-CSS semgrep rules over the docs site's styles and markup (the demo's own files are left out)
web-semgrep:
    EIO_BACKEND=posix poetry run semgrep --config web/.semgrep/principled-css.yml --error --metrics=off --quiet --exclude src/lib/ui --exclude src/lib/editor --exclude src/routes/demo web/src

# --- Backlog board ---
#
# Tasks live in backlog/ (gitignored: local planning, not shared). The board is a fork of Backlog.md
# that adds a Graph view; it serves this project on port 6421 so it can run beside other projects'
# boards on the default 6420.

# Checkout of the Backlog.md fork that adds a Graph view to the web board (override: BACKLOG_BOARD_DIR)
board_dir := env("BACKLOG_BOARD_DIR", home_directory() / "Projects/ext-projects/Backlog.md")

# Build the board fork (needs bun 1.4.4); run again after pulling or editing the fork
board-build:
    cd {{ board_dir }} && bun install --frozen-lockfile --ignore-scripts && bun scripts/build.ts

# Open this project's Backlog board (LAN host + printed ?token= URL; `just board 6421 127.0.0.1` stays local)
board port="6421" host=env("BACKLOG_BOARD_HOST", ""):
    #!/usr/bin/env bash
    set -euo pipefail
    # On a non-loopback address the server refuses every request without a session token: open the
    # `?token=` URL it prints once per browser (it sets a cookie), or send `Authorization: Bearer
    # <token>`. The token is random per start; BACKLOG_BROWSER_TOKEN (16+ characters) keeps it across
    # restarts. Anyone who holds it can edit tasks, so treat the URL as a password.
    test -x {{ board_dir }}/dist/backlog || { echo "no build in {{ board_dir }}: run just board-build (or set BACKLOG_BOARD_DIR)" >&2; exit 1; }
    test -f backlog/config.yml || { echo "no backlog/ here: run {{ board_dir }}/dist/backlog init" >&2; exit 1; }
    host={{ quote(host) }}
    if [ -z "$host" ]; then
        # The source address of the default route, i.e. this machine's LAN address.
        host=$(ip -4 route get 1.1.1.1 2>/dev/null | awk '{for (i = 1; i < NF; i++) if ($i == "src") { print $(i + 1); exit }}' || true)
        host=${host:-127.0.0.1}
    fi
    echo "board on http://$host:{{ port }} (open the ?token= URL printed below unless the host is 127.0.0.1)" >&2
    exec {{ board_dir }}/dist/backlog browser --port {{ port }} --host "$host" --no-open

# --- Versioning / deploy (the GitHub Pages demo) ---
#
# The "release" here is the per-language artifact bundle published to the
# `artifacts-<LT version>` GitHub Release; the site fetches it same-origin after
# deploy-pages bakes it in. These recipes abstract the multi-step dance so you
# don't run the gh workflow incantations by hand.

# The pinned LanguageTool version (drives the artifacts-<ver> release tag)
lt-version:
    @grep -oP 'const LT_VERSION: &str = "\K[^"]+' xtask/src/main.rs

# Recent CI / deploy / release runs + open dependency PRs
status:
    #!/usr/bin/env bash
    set -euo pipefail
    echo "── recent workflow runs ──"
    gh run list --repo {{REPO}} --limit 8
    echo; echo "── open PRs ──"
    gh pr list --repo {{REPO}}

# Dispatch the artifact rebuild + republish workflow (does NOT deploy the site)
release-artifacts:
    gh workflow run release-artifacts.yml --repo {{REPO}}

# Dispatch the Pages deploy workflow (uses whatever artifacts are released)
deploy:
    gh workflow run deploy-pages.yml --repo {{REPO}}

# Cancel any in-flight Pages deploy (so new wasm isn't published against old artifacts)
cancel-deploy:
    #!/usr/bin/env bash
    set -euo pipefail
    id=$(gh run list --workflow deploy-pages.yml --repo {{REPO}} --limit 1 \
            --json databaseId,status -q '.[] | select(.status != "completed") | .databaseId')
    if [ -n "${id:-}" ]; then
        gh run cancel "$id" --repo {{REPO}}
        echo "cancelled in-flight deploy $id"
    else
        echo "no in-flight deploy"
    fi

# Full redeploy for an engine/IR change: rebuild+republish ALL artifacts, then deploy Pages
redeploy:
    #!/usr/bin/env bash
    set -euo pipefail
    just cancel-deploy
    echo "→ rebuilding + republishing language artifacts (release-artifacts.yml)…"
    gh workflow run release-artifacts.yml --repo {{REPO}}
    just _wait release-artifacts.yml
    echo "→ deploying Pages (deploy-pages.yml)…"
    gh workflow run deploy-pages.yml --repo {{REPO}}
    just _wait deploy-pages.yml
    @echo "✓ live: {{PAGES_URL}}"

# Redeploy the site only (web/wasm change, no artifact-format change; reuses released artifacts)
redeploy-web:
    #!/usr/bin/env bash
    set -euo pipefail
    gh workflow run deploy-pages.yml --repo {{REPO}}
    just _wait deploy-pages.yml
    @echo "✓ live: {{PAGES_URL}}"

# Internal: wait for the most recent run of a workflow to finish (after a dispatch)
_wait workflow:
    #!/usr/bin/env bash
    set -euo pipefail
    sleep 6
    id=$(gh run list --workflow "{{workflow}}" --repo {{REPO}} --limit 1 --json databaseId -q '.[0].databaseId')
    echo "  watching {{workflow}} run $id…"
    gh run watch "$id" --repo {{REPO}} --exit-status
