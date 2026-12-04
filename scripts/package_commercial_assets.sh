#!/usr/bin/env bash
# Package commercial NNUE (.xqnn), Opening Book (.xqbook), and Endgame Tablebases (.xqtb)
# into authenticated ChaCha20-Poly1305 `.xqpack` v1 containers + SHA-256 manifest.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${ENGINE_BIN:-$ROOT/target/release/xiangqix-engine}"
KEY_HEX="${XIANGQIX_PACK_KEY:-}"
KEY_ID="${XIANGQIX_PACK_KEY_ID:-1}"
OUT_DIR="${1:-$ROOT/training/packs}"

if [[ -z "$KEY_HEX" ]]; then
  echo "ERROR: set XIANGQIX_PACK_KEY=<64-hex-chars> before packaging" >&2
  exit 1
fi
if [[ ! -x "$BIN" ]]; then
  echo "ERROR: missing engine binary $BIN (run cargo build --release first)" >&2
  exit 1
fi

mkdir -p "$OUT_DIR/tables"

if [[ -n "${NNUE_FILE:-}" && -f "${NNUE_FILE}" ]]; then
  base="$(basename "${NNUE_FILE%.xqnn}")"
  "$BIN" pack-build --kind nnue --in "$NNUE_FILE" --out "$OUT_DIR/${base}.xqpack" --key-hex "$KEY_HEX" --key-id "$KEY_ID"
fi

if [[ -n "${BOOK_FILE:-}" && -f "${BOOK_FILE}" ]]; then
  base="$(basename "${BOOK_FILE%.xqbook}")"
  "$BIN" pack-build --kind book --in "$BOOK_FILE" --out "$OUT_DIR/${base}.xqpack" --key-hex "$KEY_HEX" --key-id "$KEY_ID"
fi

if [[ -d "${TB_DIR:-$ROOT/training/tables}" ]]; then
  for tb in "${TB_DIR:-$ROOT/training/tables}"/*.xqtb; do
    [[ -f "$tb" ]] || continue
    base="$(basename "${tb%.xqtb}")"
    "$BIN" pack-build --kind tb --in "$tb" --out "$OUT_DIR/tables/${base}.xqpack" --key-hex "$KEY_HEX" --key-id "$KEY_ID"
  done
fi

(cd "$OUT_DIR" && find . -type f -name '*.xqpack' | sort | xargs sha256sum > SHA256SUMS.txt)
echo "==> packaged .xqpack assets into $OUT_DIR"
