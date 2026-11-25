# xiangqix-engine

Clean-room, high-performance **Xiangqi (Chinese Chess)** UCI engine written in pure Rust (`MIT OR Apache-2.0`), serving as the built-in analysis & play engine for **象棋X / XiangqiX**.

## Highlights (v0.2.0 · Milestones M1–M3)

- **Search & Pruning**: Iterative-deepening PVS, ProbCut, Enhanced Singular Extensions (double / negative / multi-cut), asymmetric Aspiration Windows, Lockless 64-byte 4-way Cluster TT (`EVAL_NONE` reuse + packed `tt_pv` flag in bit 47 + `TT::prefetch`), reusable per-worker `WorkerState` (`FinnyTable::reset`, zero per-move decay sweeps on large tables), QSearch TT + SEE pruning + repetition & stalemate guard, Multi-Key Static Eval Correction History (`struct_hash`, per-color `non_pawn_hash`, continuation correction), 1-ply / 2-ply / 4-ply Continuation History (`conthist4` + shallow history pruning), Reverse Futility Pruning (`Improving` + `tt_pv`), Razoring, NMP with endgame zugzwang verification, Internal Iterative Reductions (IIR on PV & cut nodes), LMP, Futility Pruning, main-search SEE pruning, Capture History ordering/SEE/LMR, and dynamic `cut_node` + TT-capture + bad-capture + History LMR with `lmr_deeper_shallower` re-search depth adjustment (never pruning checking moves).
- **Xiangqi Rules & Endgame Knowledge**: `u128` bitboard + transposed `occ_file` compile-time `.rodata` tables, stalemate-is-loss (`困毙判负`), flying general (`将帅照面`), perpetual check (`长将`) and perpetual chase (`长捉` / `一将一捉` vs legal `兵/卒` / `互捉` draws) adjudication, plus classical Chinese Xiangqi endgame fortress scaling (`例胜 / 例和定式`: bare cannon, single knight/cannon/pawn vs advisors/elephants, single rook vs full fortress, old pawn discount, king central assist, and crossed-pawn king proximity).
- **Lazy SMP Multi-Threading & Dual UCI/UCCI Protocol**: Lockless shared `TranspositionTable` + `std::thread::scope` multi-worker search with depth staggering and atomic node accounting; native compatibility with both **UCI** (`uci` -> `uciok`) and **UCCI** (`ucci` -> `ucciok`, `go time ...`, `---` FENs).
- **Evaluation, Opening Book & Tooling**: Independently implemented Tapered HCE, plus an optional Pure NNUE evaluator (`EvalFile`) using 6-bucket HalfKA SCReLU `7560 -> 256x2 -> 8` (`.xqnn` v1 weights with 8 output buckets, lazy dual-perspective accumulator + `FinnyTable` king-bucket cache, 4-accumulator `aarch64` NEON unrolling / `x86_64` AVX2 / scalar fallbacks, CPU AdamW `tune-nnue`, and CUDA PyTorch trainer with shared base Factorizer + SWA). Also ships a Zobrist-keyed Xiangqi Opening Book (`OwnBook` / `BookFile`), an embeddable C-ABI / FFI SDK (`src/ffi.rs`), a built-in paired-opening UCI `sprt` match runner, self-play `datagen`, and an Adam-based Texel HCE `tune` pipeline.
- **Measured Strength Gain**: Search v2 + self-trained `.xqnn` v2.0 (`xiangqix_v2.xqnn`, `29.60M` raw / `54.41M` train samples across 8 shards including `d15k` Shard-5 and 3-round DAgger) scores **`+511.5 ± 76.8 Elo`** (`1T`, `377-17-6`, `LOS 100.0%`) and **`+603.9 ± 155.7 Elo`** (`4T`, `192-4-4`, `LOS 100.0%`) over internal HCE at `80ms/move`, and achieves **`+20.9 ± 13.5 Elo`** (`1T`, `342-282-376`, `LOS 99.9%`) and **`+27.9 ± 31.0 Elo`** (`4T`, `62-46-92`, `LOS 96.2%`) grand total over the frozen `v1.1` baseline (`+27.2 ± 13.8 Elo`, `360-282-358`, `LOS 100.0%` net-only from `v2.0` vs `v1.1`, compounding on `v1.1`'s `+102.2 ± 15.3 Elo` over `v1.0` and M2's `+223.3 ± 91.6 Elo` over M1).

## Build & CLI

```bash
./scripts/check.sh              # fmt, clippy (-D warnings), unit + integration tests, release bench
cargo run --release             # interactive UCI mode
cargo run --release -- bench 8 4
cargo run --release -- perft 4
cargo run --release -- eval
cargo run --release -- sprt --engine1 ./target/release/xiangqix-engine --engine2 ./other-engine --games 60 --movetime 80 --concurrency 6
cargo run --release -- datagen --games 240 --nodes 8000 --concurrency 6 [--evalfile net.xqnn] --out dataset.epd
cargo run --release -- tune --data dataset.epd --epochs 200
cargo run --release -- tune-nnue --data dataset.epd --epochs 100 --out xiangqix.xqnn
# Net-vs-net SPRT (EvalFile is forwarded per side):
cargo run --release -- sprt --engine1 ./target/release/xiangqix-engine --engine2 ./target/release/xiangqix-engine --evalfile1 old.xqnn --evalfile2 new.xqnn --games 80 --concurrency 6
```

## UCI Options & Commands

- `Hash` (`spin`, default `64`, `1..=4096` MB)
- `Threads` (`spin`, default `1`, `1..=64`; Lazy SMP shared-TT multi-threading)
- `MultiPV` (`spin`, default `1`, `1..=10`)
- `Skill Level` (`spin`, default `20`, `0..=20`)
- `Move Overhead` (`spin`, default `30`, `0..=2000` ms)
- `Ponder` (`check`, default `false`; supports `go ponder` + `ponderhit`)
- `Use NNUE` (`check`, default `true`; uses Pure NNUE only when an `EvalFile` `.xqnn` is loaded, otherwise falls back to Tapered HCE + endgame)
- `EvalFile` (`string`, default `<internal>`; hot-loads external `.xqnn` v1 weights. No net is bundled, so `<internal>`/empty means HCE fallback)
- `OwnBook` (`check`, default `false`; built-in Xiangqi opening repertoire)
- `BookFile` (`string`, default `<internal>`; loads external opening book lines)
- `BookVariety` (`spin`, default `50`, `0..=100`; `0` = best-weight move, `>0` = weighted variety)
- `Contempt` (`spin`, default `0`, `-100..=100` cp; draw avoidance factor)
- `UCI_ShowWDL` (`check`, default `false`; emits phase-calibrated `wdl W D L` per-mille in `info`)
- `Clear Hash` (`button`)
- Root filtering, mate solving & diagnostics: `go mate <N>`, `go ... searchmoves <m1> <m2>`, `go ... banmoves <m1> <m2>` (and standalone `banmoves`), `eval`, `d`, `perft`, `bench`

## Architecture & Roadmap

See [docs/architecture.md](docs/architecture.md).

## NNUE Weights

All shipped `.xqnn` weights are self-trained from the engine's own datagen pipeline. No external engine code is linked or vendored. `training/`, `*.nnue`, and `*.xqnn` are git-ignored.
