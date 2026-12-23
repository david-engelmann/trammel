#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

if [ -d "${HOME}/.cargo/bin" ]; then
  export PATH="${HOME}/.cargo/bin:${PATH}"
fi

echo "==> [1/6] Checking repository hygiene (forbidden agent files & ASCII invariants)..."
TRACKED="$(git ls-files)"
if printf '%s\n' "${TRACKED}" | grep -Eq '^(\.agents/|\.claude/|\.grok/|\.opencode/|\.pi/|AGENTS\.md$|CLAUDE\.md$|GEMINI\.md$|GROK\.md$)'; then
  echo "FAIL: Forbidden agent/IDE files are tracked in git." >&2
  exit 2
fi

if [ -f "Cargo.toml" ]; then
  echo "==> [2/6] Running Rust format, clippy (-D warnings), deny, and workspace tests..."
  cargo fmt --all -- --check
  cargo clippy --workspace --all-targets -- -D warnings
  if command -v cargo-deny >/dev/null 2>&1; then
    cargo deny check licenses advisories sources
  fi
  cargo test --workspace
fi

if [ -f "lean/lakefile.toml" ] || [ -f "lean/lakefile.lean" ]; then
  echo "==> [3/6] Running Lean 4 zero-sorry build & axiom audit..."
  (
    cd lean
    lake build
    if grep -RIn --include='*.lean' -E '(^|[^A-Za-z0-9_])(sorry|admit|sorryAx)([^A-Za-z0-9_]|$)' . | grep -v '--'; then
      echo "FAIL: Lean proof placeholder detected." >&2
      exit 2
    fi
  )
fi

if [ -f "ocaml/dune-project" ]; then
  echo "==> [4/6] Running OCaml dune build & test suite..."
  (
    cd ocaml
    if command -v dune >/dev/null 2>&1; then
      dune build
      dune runtest
    elif command -v opam >/dev/null 2>&1; then
      opam exec -- dune build
      opam exec -- dune runtest
    else
      echo "FAIL: neither dune nor opam found." >&2
      exit 2
    fi
  )
fi

if [ -f "pyproject.toml" ]; then
  echo "==> [5/6] Running Python pytest suite..."
  if [ -x ".venv/bin/pytest" ]; then
    .venv/bin/pytest
  elif command -v uv >/dev/null 2>&1; then
    uv run --extra dev pytest
  fi
fi

if [ -f "pnpm-workspace.yaml" ] || [ -f "web/package.json" ]; then
  echo "==> [6/6] Running TypeScript/Web build & tests..."
  if [ -f "pnpm-workspace.yaml" ]; then
    pnpm -r test --if-present
    pnpm -r build
  elif [ -f "web/package.json" ]; then
    if [ ! -f "web/src/wasm/trammel_wasm.js" ] && command -v wasm-pack >/dev/null 2>&1; then
      wasm-pack build crates/trammel-wasm --target web --out-dir ../../web/src/wasm --no-pack
    fi
    if [ ! -d "web/node_modules" ]; then
      pnpm --dir web install --frozen-lockfile
    fi
    pnpm --dir web --if-present test
    pnpm --dir web build
  fi
fi

echo "==> ALL VERIFICATION GATES PASSED."
