# xiangqix-engine

Clean-room, high-performance **Xiangqi (Chinese Chess)** UCI engine written in pure Rust (`MIT OR Apache-2.0`), serving as the built-in analysis & play engine for **象棋X / XiangqiX**.

## Highlights (v0.2.0 · Milestones M1–M6 / v3.1)

- **Search & Pruning**: Exact-superset check-evasion generation (`generate_pseudo_legal_evasions`) & `MovePicker` (`GenEvasions` -> `GenCaptures` -> Killers/Countermove -> lazy quiets -> bad captures), `cannon_threat_attacks` + Threat-Aware Quiet History & Threat-Escape LMR, Iterative-deepening PVS, ProbCut, Enhanced Singular Extensions (`depth >= 6`), asymmetric Aspiration Windows, Lockless 64-byte 4-way Cluster TT (`EVAL_NONE` reuse + packed `tt_pv` flag in bit 47 + `TT::prefetch`), reusable per-worker `WorkerState` (`FinnyTable::reset`), QSearch TT + SEE pruning + repetition & stalemate guard, Multi-Key Static Eval Correction History (`struct_hash`, per-color `non_pawn_hash`, continuation correction), 1-ply / 2-ply / 4-ply Continuation History (`conthist4`), Reverse Futility Pruning (`Improving` + `tt_pv`), Razoring, NMP with endgame zugzwang verification, IIR on PV & cut nodes, LMP, Futility Pruning, Capture History ordering/SEE/LMR + quiet-cutoff capture malus, Dynamic Time Management v3.1 (`ponderhit` clock handoff, score-drop panic extension, bestmove stability, forced single-move early stop), and tunable `SearchParams` with grouped in-process `--group` `spsa` optimization & up-to-64 concurrency `sprt`.
- **Xiangqi Rules & Endgame Knowledge**: `u128` bitboard + transposed `occ_file` compile-time `.rodata` rank/file & Cannon threat tables, stalemate-is-loss (`困毙判负`), flying general (`将帅照面`), perpetual check (`长将`) and perpetual chase (`长捉` / `一将一捉` vs legal `兵/卒` / `互捉` draws) adjudication, plus classical Chinese Xiangqi endgame fortress scaling (`例胜 / 例和定式`).
- **Lazy SMP Multi-Threading & Dual UCI/UCCI Protocol**: Lockless shared `TranspositionTable` + `std::thread::scope` multi-worker search with depth staggering, SMP weighted line voting (`vote_smp_best_line`), and atomic node accounting; native compatibility with both **UCI** (`uci` -> `uciok`) and **UCCI** (`ucci` -> `ucciok`, `go time ...`, `---` FENs).
- **Evaluation, Opening Book & Tooling**: Independently implemented Tapered HCE, plus an optional Pure NNUE evaluator (`EvalFile`) using multi-width 6-bucket HalfKA SCReLU `7560 -> {256, 384, 512}x2 -> 8` (`.xqnn` v1 weights with 8 output buckets, lazy dual-perspective accumulator + `FinnyTable` king-bucket cache, overflow-proven `i32` `aarch64` NEON & `x86_64` AVX2 SCReLU kernels with automatic `i64` / scalar fallbacks, CPU AdamW `tune-nnue`, and CUDA PyTorch trainer supporting `--l1-size`, `--ft-wd`, shared base Factorizer, and SWA). Also ships a Zobrist-keyed Xiangqi Opening Book (`OwnBook` / `BookFile`), an embeddable C-ABI / FFI SDK (`src/ffi.rs`), a built-in paired-opening UCI `sprt` harness (`--movetime`, `--nodes`, `--tc`), grouped in-process `spsa`, self-play `datagen` (`--seed`), and Texel HCE `tune`.
- **Measured Strength Gain**: Search v3.1 + self-trained `.xqnn` v3.1 (`xiangqix_v3_1.xqnn`, `7560 -> 384x2 -> 8`, regularized `--ft-wd 5e-4` on `56.32M` raw / `103.16M` train samples across 14 multi-depth & 6-round DAgger shards) scores **`+516.1 ± 75.8 Elo`** (`1T`, `376-15-9`, `LOS 100.0%`) and **`+619.4 ± 173.3 Elo`** (`4T`, `193-4-3`, `LOS 100.0%`) over internal HCE at `80ms/move`. Against frozen `v3.0` (`xiangqix_v3.xqnn`), the complete `v3.1` release achieves **`+48.3 ± 14.7 Elo`** (`1T mt80 1,000g`, `396-258-346 [0.569]`, `LOS 100.0%`), **`+47.2 ± 29.9 Elo`** (`4T mt80 200g`, `72-45-83 [0.568]`, `LOS 99.9%`), and **`+66.8 ± 16.8 Elo`** (`1T --tc 4000+40 600g`, `240-126-234 [0.595]`, `LOS 100.0%`) — combining `+25.4 / +17.4 / +24.9 Elo` from Search & Dynamic TM v3.1, **`+33.1 ± 13.4 Elo`** (`1T`) / **`+29.6 ± 28.8 Elo`** (`4T`) net-only gain from `xiangqix_v3_1.xqnn` over `xiangqix_v3.xqnn`, and **`+9.0 ± 11.8 Elo`** from grouped `--group lmr` SPSA tuning (`-30.3%` depth-11 nodes) on top of `v3.0`'s `+44.0` / `+63.2 Elo` over `v2.0`, `v2.0`'s `+20.9` over `v1.1`, `v1.1`'s `+102.2` over `v1.0`, and M2's `+223.3` over M1.

## Build & CLI

```bash
./scripts/check.sh              # fmt, clippy (-D warnings), unit + integration tests, release bench
cargo run --release             # interactive UCI mode
cargo run --release -- bench 11 4
cargo run --release -- perft 4
cargo run --release -- eval [--evalfile net.xqnn]
cargo run --release -- sprt --engine1 ./target/release/xiangqix-engine --engine2 ./other-engine --games 60 --movetime 80 --concurrency 6
cargo run --release -- sprt --engine1 ./target/release/xiangqix-engine --engine2 ./target/release/xiangqix-engine --evalfile1 new.xqnn --evalfile2 old.xqnn --games 400 --tc 4000+40 --concurrency 8
cargo run --release -- spsa --evalfile net.xqnn --group lmr --iters 180 --games-per-iter 36 --movetime 50 --concurrency 18 --seed 3101
cargo run --release -- datagen --games 240 --nodes 8000 --concurrency 6 --seed 100003 [--evalfile net.xqnn] --out dataset.epd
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
