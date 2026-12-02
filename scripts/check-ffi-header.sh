#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
FFI_RS="$ROOT_DIR/src/ffi.rs"
HEADER="$ROOT_DIR/include/xiangqix_engine.h"

if [[ ! -f "$HEADER" ]]; then
  echo "error: missing $HEADER" >&2
  exit 1
fi

# Verify every exported `xiangqix_engine_*` symbol in src/ffi.rs is declared in include/xiangqix_engine.h
MISSING=0
while IFS= read -r fn_name; do
  if ! grep -q "\b${fn_name}\b" "$HEADER"; then
    echo "error: exported FFI symbol '${fn_name}' missing from include/xiangqix_engine.h" >&2
    MISSING=1
  fi
done < <(grep -oE 'fn (xiangqix_engine_[a-z0-9_]+)' "$FFI_RS" | awk '{print $2}' | sort -u)

if [[ "$MISSING" -ne 0 ]]; then
  exit 1
fi

echo "ok: all exported C-ABI symbols in src/ffi.rs are declared in include/xiangqix_engine.h"
