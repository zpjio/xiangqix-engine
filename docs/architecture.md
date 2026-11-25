# xiangqix-engine Architecture & Roadmap

## 1. Design Principles

1. **Clean-room & Zero Dependencies**: Pure Rust `std` only (`MIT OR Apache-2.0`), zero GPL/AGPL contamination, compiles natively across Windows, macOS, Linux, and future WASM targets.
2. **Zero-Allocation Hot Loop**:
   - `u128` bitboards (`90` bits = `9 × 10` board) + transposed `occ_file` (`file * 10 + rank`) for compile-time `.rodata` `O(1)` rank/file sliding tables (`rook_attacks`, `cannon_capture_attacks`) fitting comfortably inside L1/L2 cache (~74 KB).
   - Stack-allocated `MoveList([Move; 128])` and `Copy` `UndoInfo` returned by value from `make_move` / `try_make_move`, plus lightweight board-only pin/check probes (`is_legal_pseudo_move`, `is_legal_and_gives_check`).
   - Compile-time `.rodata` Zobrist keys, incremental main/structural/non-pawn split hashes (`hash`, `struct_hash`, `non_pawn_hash: [u64; 2]`), tapered MG/EG PST totals, and game phase tracking.
3. **Concurrent-Ready Core**:
   - Lockless 64-byte cache-line-aligned 4-way cluster `TranspositionTable` (`TTCluster`, 4 × `AtomicTTEntry`, packed `tt_pv` bit 47 + `TT::prefetch`) shared across helper workers via Lazy SMP (`std::thread::scope`) with reusable per-worker `WorkerState` (eliminating per-move large-table decay sweeps and per-search heap reallocations), `SearchHeuristics` (boxed 1-ply/2-ply/4-ply continuation history, capture history, and multi-key static eval correction history), root PV hint preservation, depth staggering, and low-overhead atomic abort polling.
   - Dedicated UCI worker thread with non-blocking `stop` / `ponderhit` / `isready` / `quit` handling (`<1 ms` stop latency and strict post-`stop`/`ucinewgame` `readyok` barrier ordering) plus `searchmoves` and `banmoves` root filtering.
4. **Tunable Evaluation (`HceEvaluator` + optional NNUE + Endgame Knowledge)**:
   - Parameterized `HceEvaluator` (`HceParams` + `EvalFeatures`) shares incremental MG/EG PST hooks with `Position` and adds `src/endgame.rs` classical Xiangqi fortress scaling (`例胜 / 例和定式`) plus endgame king-assist / pawn-proximity evaluation.
   - Optional Pure NNUE evaluation through `EvalFile`: independently implemented 6-bucket HalfKA SCReLU net (`7560 -> 256x2 -> 8`), dual-perspective lazy `NnueAccumulator` stack + reusable `FinnyTable` (`FinnyTable::reset`) king-bucket diff cache in search, 4-accumulator `aarch64` NEON unrolling / `x86_64` AVX2 / scalar forward passes, `.xqnn` v1 serialization with FNV-1a checksum, and a CPU AdamW `tune-nnue` trainer. No weights are bundled: without a loaded `.xqnn` the engine evaluates with Tapered HCE.
5. **Commercial Embeddable SDK, Opening Book & Dual UCI/UCCI Protocol**:
   - In-process C-ABI FFI (`src/ffi.rs`: `xiangqix_engine_create`, `xiangqix_engine_search`, `xiangqix_engine_stop`, `xiangqix_engine_destroy`) for desktop/mobile/Web host integration without subprocess overhead.
   - Zobrist-keyed `OpeningBook` (`src/book.rs`) with built-in classical Xiangqi repertoire and external `BookFile` loader.
   - Dual-protocol UCI (`uci` -> `uciok`) + UCCI (`ucci` -> `ucciok`, `uccinewgame`, `go time <ms> increment <ms>`, 2/4/5/6-token FEN parser) for universal Chinese Xiangqi GUI compatibility.

## 2. Xiangqi Rules Correctness

- **Stalemate = Loss** (`困毙判负`): `0` legal moves always scores `-MATE_SCORE + ply` whether in check or not; RFP/pruning guards preserve `depth = 1` stalemate detection accurately.
- **Flying General** (`将帅照面`): Enforced inside `is_in_check()` via `kings_facing()`.
- **Perpetual Check & Perpetual Chase** (`长将 / 长捉`): `repetition_status()` and `game_repetition_status()` rewind quiet repetition cycles with zero heap allocation, track persistent piece IDs, and use exact pin-checked SEE (`see_ge >= 1`) to distinguish illegal perpetual check/chase (`长将`, `长捉`, `一将一捉`) from legal draws (`兑子`, `兵/卒长捉`, `互捉`, idle shuffles).
- **60-Move Rule**: `halfmove_clock >= 120` scores draw (`0`).

## 3. Evolution Roadmap

- **M1 (Done)**: Bitboard core, exact Perft & `xq_rules` Golden Oracle parity, lockless TT, PVS + Aspiration + QSearch + NMP + RFP + LMR + MultiPV, Tapered HCE, Skill Level, async UCI.
- **M2 (Shipped in v0.2.0)**: Exact Xiangqi SEE (`see_ge` with Rook/Cannon x-rays & Knight-leg unblocking), Perpetual Chase (`长捉`) adjudication, Lazy SMP (`Threads` up to 64), modern pruning (`Improving`, Razoring, IIR, LMP, Futility, QSearch TT+SEE, Capture History, NMP verification), enriched Xiangqi HCE + self-play `datagen` & Texel `tune`, and built-in paired-opening UCI `sprt` harness (`+223.3 ± 91.6 Elo` vs M1).
- **M3 (Shipped in v1.1)**: Self-trained NNUE + NNUE-tuned search — `.xqnn` v1 6-bucket HalfKA SCReLU (`7560 -> 256x2 -> 8`) with lazy accumulator + Finny Table king-bucket diff cache (`aarch64` NEON / `x86_64` AVX2 / scalar fallback), 4-way cluster TT, CPU `tune-nnue` + GPU PyTorch trainers (shared base Factorizer folded at export + SWA, `23.51M` raw / `43.31M` train samples yielding **`+511.5 ± 74.2 Elo`** `1T` / **`+619.4 ± 156.9 Elo`** `4T` over HCE and **`+102.2 ± 15.3 Elo`** overall over `v1.0`), per-side `EvalFile` forwarding in `sprt` / `datagen`, plus Track #1 search upgrades (`+49.7 ± 12.8 Elo`). Weights are trained, not vendored.
- **M4 / v2.0 (Current)**: Search v2 + NPS optimization + 30M High-Depth NNUE Scaling —
  - **Search & Kernel v2 + Patch 2.4**: packed `tt_pv` (bit 47) + `TT::prefetch`, reusable `WorkerState` + `FinnyTable::reset`, 4-ply `conthist4`, `cap_history` SEE/LMR, PV/cut-node IIR, `lmr_deeper_shallower` re-search depth adjustment (`+20.0 ± 19.7 Elo`, `LOS 97.7%` over Search v2), and 4-accumulator `aarch64` NEON unrolling (`forward_l2_screlu`); Search v2 gained **`+16.7 ± 13.3 Elo`** (`1T 1,000g`) and **`+33.1 ± 26.5 Elo`** (`4T 200g`) with `bench 8` jumping to `4.55M`–`5.91M nps` (`4T` NNUE, up from `3.04M nps` in `v1_1-base`) and sustained `bench 11 1T` reaching `1.80M nps` (vs `1.72M` in `v1_1-base`).
  - **Empirical `.xqnn` v1 Pareto Optimality**: 1,000-game SPRT + GPU ablations on `23.51M` samples proved `.xqnn` v1 (`7560 -> 256x2 SCReLU -> 8`, `3,879,500 B`) Pareto-optimal on ARM64 vs `512x2+PSQT` (`-8.7 ± 13.4 Elo`, `-20%` 4T NPS), `deep256_screlu+PSQT` (`+2.4 ± 14.4 Elo` `mt80` / `-9.6 ± 26.6 Elo` `n10k`, bimodal `[1,500)` correlation drop), and `flat256_bilinear+PSQT` (`-18.4 ± 14.5 Elo`, `-9.1%` 1T NPS).
  - **`.xqnn` v2.0 Net & End-to-End Verification**: scaled training corpus to `29.60M` (`29,595,149`) raw / `54.41M` (`54,414,792`) train samples across 8 shards including `d15k` Shard-5 (`3.94M` @ `15k` nodes) and DAgger R3 (`2.15M` relabeled @ `12k` nodes), achieving `swa_val_mse=0.006054` and **`+27.2 ± 13.8 Elo`** (`360-282-358`, `LOS 100.0%`) net-only gain over `v1_1`. Grand Total vs frozen `v1_1-base`: **`+20.9 ± 13.5 Elo`** (`1T 1,000g`, `342-282-376`, `LOS 99.9%`) and **`+27.9 ± 31.0 Elo`** (`4T 200g`, `62-46-92`, `LOS 96.2%`); vs HCE: **`+511.5 ± 76.8 Elo`** (`1T 400g`, `377-17-6`) and **`+603.9 ± 155.7 Elo`** (`4T 200g`, `192-4-4`).
- **M5 (Next)**: Scaling `.xqnn` training data beyond `50M–100M` high-depth samples and revisiting wider FT (`L1=512` / SIMD bandwidth targets) once `.xqnn` v1 data-scaling saturates.
