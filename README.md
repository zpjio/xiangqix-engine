# xiangqix-engine

Clean-room, high-performance **Xiangqi (Chinese Chess)** UCI engine written in pure Rust (`MIT OR Apache-2.0`), serving as the built-in analysis & play engine for **象棋X / XiangqiX**.

## Highlights (v0.2.0 · Milestone M2)

- **Search & Pruning**: Iterative-deepening PVS, Singular Extensions (SE), asymmetric Aspiration Windows, Lockless Atomic TT (`EVAL_NONE` reuse), QSearch TT + SEE pruning + repetition guard, Reverse Futility Pruning (`Improving`), Razoring, NMP with endgame zugzwang verification, Internal Iterative Reductions (IIR), LMP, Futility Pruning, main-search SEE pruning, Capture History, and dynamic LMR (never pruning checking moves).
- **Xiangqi Rules & Endgame Knowledge**: `u128` bitboard + transposed `occ_file` tables, stalemate-is-loss (`困毙判负`), flying general (`将帅照面`), perpetual check (`长将`) and perpetual chase (`长捉` / `一将一捉` vs legal `兵/卒` / `互捉` draws) adjudication, plus classical Chinese Xiangqi endgame fortress scaling (`例胜 / 例和定式`: bare cannon, single knight/cannon/pawn vs advisors/elephants, single rook vs full fortress, old pawn discount, king central assist, and crossed-pawn king proximity).
- **Lazy SMP Multi-Threading & Dual UCI/UCCI Protocol**: Lockless shared `TranspositionTable` + `std::thread::scope` multi-worker search with depth staggering and atomic node accounting; native compatibility with both **UCI** (`uci` -> `uciok`) and **UCCI** (`ucci` -> `ucciok`, `go time ...`, `---` FENs).
- **Evaluation, Opening Book & Tooling**: Hybrid Tapered HCE + Clean-Room Quantized SIMD NNUE (`1260 -> 32x2 -> 1` incremental accumulator, NEON SIMD, `.xqnn` binary weights + sparse L1+L2 Adam backprop `tune-nnue` trainer), Zobrist-keyed Xiangqi Opening Book (`OwnBook` / `BookFile`), embeddable C-ABI / FFI SDK (`src/ffi.rs`), built-in paired-opening UCI `sprt` match runner, self-play `datagen`, and Adam-based Texel HCE `tune` pipeline.
- **Measured Strength Gain**: `+223.3 ± 91.6 Elo` (`LOS 100.0%`, `LLR +4.05`, 43W-9L-8D paired-opening match vs M1 baseline at `80ms/move`, single-threaded; multi-threaded `Threads > 1` scales further).

## Build & CLI

```bash
./scripts/check.sh              # fmt, clippy (-D warnings), unit + integration tests, release bench
cargo run --release             # interactive UCI mode
cargo run --release -- bench 8 4
cargo run --release -- perft 4
cargo run --release -- eval
cargo run --release -- sprt --engine1 ./target/release/xiangqix-engine --engine2 ./other-engine --games 60 --movetime 80 --concurrency 6
cargo run --release -- datagen --games 240 --nodes 8000 --concurrency 6 --out dataset.epd
cargo run --release -- tune --data dataset.epd --epochs 200
cargo run --release -- tune-nnue --data dataset.epd --epochs 100 --out xiangqix.xqnn
```

## UCI Options & Commands

- `Hash` (`spin`, default `64`, `1..=4096` MB)
- `Threads` (`spin`, default `1`, `1..=64`; Lazy SMP shared-TT multi-threading)
- `MultiPV` (`spin`, default `1`, `1..=10`)
- `Skill Level` (`spin`, default `20`, `0..=20`)
- `Move Overhead` (`spin`, default `30`, `0..=2000` ms)
- `Ponder` (`check`, default `false`; supports `go ponder` + `ponderhit`)
- `Use NNUE` (`check`, default `true`; hybrid incremental SIMD NNUE + Tapered HCE)
- `EvalFile` (`string`, default `<internal>`; hot-loads external `.xqnn` binary weights)
- `OwnBook` (`check`, default `false`; built-in Xiangqi opening repertoire)
- `BookFile` (`string`, default `<internal>`; loads external opening book lines)
- `BookVariety` (`spin`, default `50`, `0..=100`; `0` = best-weight move, `>0` = weighted variety)
- `Contempt` (`spin`, default `0`, `-100..=100` cp; draw avoidance factor)
- `UCI_ShowWDL` (`check`, default `false`; emits phase-calibrated `wdl W D L` per-mille in `info`)
- `Clear Hash` (`button`)
- Root filtering, mate solving & diagnostics: `go mate <N>`, `go ... searchmoves <m1> <m2>`, `go ... banmoves <m1> <m2>` (and standalone `banmoves`), `eval`, `d`, `perft`, `bench`

## Architecture & Roadmap

See [docs/architecture.md](docs/architecture.md).

NNUE 自对弈 / Fairy（CC0）老师训练与古谱混入：[docs/nnue-training.md](docs/nnue-training.md)。
