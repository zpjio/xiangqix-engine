# xiangqix-engine

Clean-room, high-performance **Xiangqi (Chinese Chess)** UCI engine written in pure Rust (`MIT OR Apache-2.0`), serving as the built-in analysis & play engine for **象棋X / XiangqiX**.

## Highlights (v0.4.0 · Milestones M1–M8 / v5.0)

- **Search & Pruning**: Exact-superset check-evasion generation (`generate_pseudo_legal_evasions`) & `MovePicker` (`GenEvasions` -> `GenCaptures` -> Killers/Countermove -> lazy quiets -> bad captures), `try_make_move_fast` king-cross legality fast-path + capture `gave_check` skip, `cannon_threat_attacks` + Threat-Aware Quiet History & Threat-Escape LMR, `1024`-scale Fractional LMR (`build_lmr_table_fp`) + child `cutoff_cnt` extra reduction (tuned via focused LMR SPSA: `+14.3 ± 12.0 Elo`, `LOS 99.0%`), Iterative-deepening PVS, ProbCut, Enhanced Singular Extensions (`depth >= 6`), asymmetric Aspiration Windows, Lockless 64-byte 4-way Cluster TT with exact-MB capacity + Lemire 128-bit fast-range indexing (`cluster_index`), `EVAL_NONE` reuse, packed `tt_pv` flag in bit 47 + `TT::prefetch`, reusable per-worker `WorkerState` (`FinnyTable::reset`) + zero-copy null-move accumulator stack, QSearch TT + SEE pruning + repetition & stalemate guard, Multi-Key Static Eval Correction History (`struct_hash`, per-color `non_pawn_hash`, continuation correction), 1-ply / 2-ply / 4-ply Continuation History (`conthist4`), Reverse Futility Pruning (`Improving` + `tt_pv`), Razoring, NMP with endgame zugzwang verification, IIR on PV & cut nodes, LMP, Futility Pruning, Capture History ordering/SEE/LMR + quiet-cutoff capture malus, Dynamic Time Management (`ponderhit` clock handoff, score-drop panic extension, bestmove stability, forced single-move early stop), and tunable `SearchParams` with grouped in-process `--group` `spsa` optimization, `--openings <path.epd>` paired UHO book support across `sprt`/`spsa`/`datagen`, and up-to-64 concurrency `sprt`.
- **Xiangqi Rules & Endgame Knowledge**: `u128` bitboard + transposed `occ_file` compile-time `.rodata` rank/file & Cannon threat tables, `O(1)` incremental `piece_counts` / `total_pieces` board counts, stalemate-is-loss (`困毙判负`), flying general (`将帅照面`), perpetual check (`长将`) and perpetual chase (`长捉` / `一将一捉` vs legal `兵/卒` / `互捉` draws) adjudication, plus expanded classical Chinese Xiangqi endgame fortress scaling (`例胜 / 例和定式`).
- **Lazy SMP Multi-Threading & Dual UCI/UCCI Protocol**: Lockless shared `TranspositionTable` + persistent `WorkerPool` multi-worker search with depth staggering (`+27.9 ± 25.6 Elo` `4T` gain over single-shot worker spawning, `bench 11 8 = 9.72M nps`), SMP weighted line voting (`vote_smp_best_line`), and atomic node accounting; native compatibility with both **UCI** (`uci` -> `uciok`) and **UCCI** (`ucci` -> `ucciok`, `go time ...`, `---` FENs).
- **Evaluation, Opening Book & Tooling**: Independently implemented Tapered HCE, plus optional Pure NNUE evaluation (`EvalFile`) supporting **`.xqnn` v1** (`7560 -> {256, 384, 512}x2 -> 8` SCReLU), **`.xqnn` v2** (`7560 -> {384, 512}x2 -> Pairwise CReLU >> 9 -> 16 -> 32 -> 8`), and **`.xqnn` v3** (`v2` + 8-bucket incremental `i32` PSQT + configurable `L2 ∈ {16, 32}`, `5,978,060 B` for `L1=384, L2=16`, fitting cleanly inside `8 MiB` L3), lazy dual-perspective accumulator + `FinnyTable` king-bucket cache with 64-byte unrolled accumulator updates, pre-transposed SDOT tiles + register-blocked `aarch64` `vdotq_laneq_s32` / NEON & `x86_64` AVX2 `_mm256_maddubs_epi16` / scalar fallbacks, CPU AdamW `tune-nnue`, and CUDA PyTorch trainer supporting `--arch {v1,v2,v3}`, `--l2-size {16,32}`, `--qat-epochs` STE QAT, `--base-cache`, `--l1-size`, `--ft-wd`, `--loss-power-end`, `--legacy-prefix-weight`, shared base Factorizer, and SWA. Also ships a Zobrist-keyed Xiangqi Opening Book (`OwnBook` / `BookFile`), an embeddable C-ABI / FFI SDK (`src/ffi.rs`), a built-in paired-opening UCI `sprt` harness (`--movetime`, `--nodes`, `--tc`, `--openings`), grouped in-process `spsa`, UHO-seeded self-play `datagen` (`--seed`, `--openings`), and Texel HCE `tune`.
- **Measured Strength Gain**: Release `v0.4.0` (`v5.0` kernel/TT/fractional-LMR/SPSA + `.xqnn` v3 `xiangqix_v5_0.xqnn` trained with STE QAT on `102.15M` raw / `185.97M` augmented train samples across 23 multi-depth & 12-round self-play DAgger shards) defeats frozen `v4.0` (`xiangqix_v4_0.xqnn`) across every benchmark condition: **`+19.1 ± 13.7 Elo`** (`1T mt80 1,000g`, `330-275-395 [0.527]`, `LOS 99.7%`, `LLR +3.75`), **`+16.2 ± 20.2 Elo`** (`4T Lazy SMP mt80 300g`, `93-79-128 [0.523]`, `LOS 94.3%`, `LLR +1.18`), **`+17.4 ± 14.8 Elo`** (`1T --tc 4000+40 600g`, `184-154-262 [0.525]`, `LOS 98.9%`, `LLR +2.60`), and **`+27.3 ± 16.8 Elo`** (`1T UHO mt80 600g`, `151-104-345 [0.539]`, `LOS 99.9%`, `LLR +4.76`) — building atop `v4.0`'s `+42.2 / +62.0 / +48.4 / +38.4 Elo` over `v3.1`, `v3.1`'s `+48.3 / +47.2 / +66.8 Elo` over `v3.0`, `v3.0`'s `+44.0 / +63.2 Elo` over `v2.0`, `v2.0`'s `+20.9` over `v1.1`, `v1.1`'s `+102.2` over `v1.0`, and M2's `+223.3` over M1.

## Build & CLI

```bash
./scripts/check.sh              # fmt, clippy (-D warnings), unit + integration tests, release bench
cargo run --release             # interactive UCI mode
cargo run --release -- bench 11 4 [--evalfile net.xqnn]
cargo run --release -- perft 4
cargo run --release -- eval [--evalfile net.xqnn]
cargo run --release -- sprt --engine1 ./target/release/xiangqix-engine --engine2 ./other-engine --games 60 --movetime 80 --concurrency 6
cargo run --release -- sprt --engine1 ./target/release/xiangqix-engine --engine2 ./target/release/xiangqix-engine --evalfile1 new.xqnn --evalfile2 old.xqnn [--openings book.epd] --games 600 --tc 4000+40 --concurrency 18
cargo run --release -- spsa --evalfile net.xqnn [--openings book.epd] --group lmr --iters 250 --games-per-iter 36 --movetime 30 --concurrency 18 --seed 403
cargo run --release -- datagen --games 240 --nodes 8000 --concurrency 6 --seed 100003 [--openings book.epd] [--evalfile net.xqnn] --out dataset.epd
cargo run --release -- tune --data dataset.epd --epochs 200
cargo run --release -- tune-nnue --data dataset.epd --epochs 100 --out xiangqix.xqnn
```

## UCI Options & Commands

- `Hash` (`spin`, default `64`, `1..=4096` MB)
- `Threads` (`spin`, default `1`, `1..=64`; Lazy SMP shared-TT multi-threading via persistent `WorkerPool`)
- `MultiPV` (`spin`, default `1`, `1..=10`)
- `Skill Level` (`spin`, default `20`, `0..=20`)
- `Move Overhead` (`spin`, default `30`, `0..=2000` ms)
- `Ponder` (`check`, default `false`; supports `go ponder` + `ponderhit`)
- `Use NNUE` (`check`, default `true`; uses Pure NNUE only when an `EvalFile` `.xqnn` is loaded, otherwise falls back to Tapered HCE + endgame)
- `EvalFile` (`string`, default `<internal>`; hot-loads external `.xqnn` v1, v2 & v3 weights. No net is bundled, so `<internal>`/empty means HCE fallback)
- `OwnBook` (`check`, default `false`; built-in Xiangqi opening repertoire)
- `BookFile` (`string`, default `<internal>`; loads external opening book lines)
- `BookVariety` (`spin`, default `50`, `0..=100`; `0` = best-weight move, `>0` = weighted variety)
- `Contempt` (`spin`, default `0`, `-100..=100` cp; draw avoidance factor)
- `UCI_ShowWDL` (`check`, default `false`; emits phase-calibrated `wdl W D L` per-mille in `info`)
- `Clear Hash` (`button`)
- Root filtering, mate solving & diagnostics: `go mate <N>`, `go ... searchmoves <m1> <m2>`, `go ... banmoves <m1> <m2>` (and standalone `banmoves`), `eval`, `d`, `perft`, `bench`

## Architecture & Roadmap

See [docs/architecture.md](docs/architecture.md).

## WebAssembly (ABI v4)

`cargo build --release --lib --target wasm32-unknown-unknown` produces a single-threaded, zero-dependency
module (≈528 KB raw / ≈115 KB Brotli) used by web and WeChat mini-program shells. Two variants ship from
the release workflow: `scalar` (universal) and `simd128` (accelerated, opt-in).

- Contract: [docs/wasm-abi.md](docs/wasm-abi.md) + machine-readable [docs/wasm-abi.json](docs/wasm-abi.json).
- SDK: [sdk/web/xiangqix_engine_worker.ts](sdk/web/xiangqix_engine_worker.ts) (asserts the ABI version at instantiation).
- Only import: `env.xiangqix_now_ms() -> f64`. It is polled inside the search loop — **without a live clock,
  `movetime` can never expire**. Pass `() => performance.now()`; a constant stub degrades to depth/nodes limits only.
- ABI v4 adds `movetime`/`multipv`/`skill` to `search_json`, `nnue_state`, `last_error_json`, `request_stop`,
  `set_hash_mb`, and a `lines[]` result. The never-released `xq_*` prototype ABI is gone.
- Verify before publishing: `node tests/wasm_smoke.mjs` and `node scripts/package-wasm.mjs <wasm> <variant>`
  (the latter enforces the size budget and diffs exports against `docs/wasm-abi.json`).

## NNUE Weights

All shipped `.xqnn` weights are self-trained from the engine's own datagen pipeline. No external engine code is linked or vendored. `training/`, `*.nnue`, and `*.xqnn` are git-ignored.

## Weights Licensing

The **source code** is licensed under `MIT OR Apache-2.0` (see `LICENSE-MIT` / `LICENSE-APACHE`). The **shipped engine asset files** (`.xqnn` weights and their packaged `.xqpack` forms, `.xqbook` opening books, `.xqtb` endgame tablebases) are **data assets licensed separately** under `CC BY-NC 4.0` (full text in [LICENSE-WEIGHTS](LICENSE-WEIGHTS)):

- Non-commercial use (study, testing, engine development, UCI analysis) is freely permitted with attribution.
- **Commercial use requires a commercial license** from the 象棋X / XiangqiX product line, delivered as `.xqpack` containers with per-license `key_id` management. Contact the project maintainers for terms.

