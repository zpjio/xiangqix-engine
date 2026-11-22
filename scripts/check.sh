#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "==> rustfmt"
cargo fmt -- --check

echo "==> clippy"
cargo clippy --all-targets -- -D warnings

echo "==> cargo test"
cargo test

echo "==> release bench smoke"
cargo run --release -- bench 5

echo "OK"
