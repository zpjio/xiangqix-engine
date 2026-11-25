# xiangqix-engine Architecture & Roadmap

## 1. Design Principles

1. **Clean-room & Zero Dependencies**: Pure Rust `std` only (`MIT OR Apache-2.0`), zero GPL/AGPL contamination, compiles natively across Windows, macOS, Linux, and future WASM targets.
2. **Zero-Allocation Hot Loop**:
   - `u128` bitboards (`90` bits = `9 × 10` board) + transposed `occ_file` (`file * 10 + rank`) for compile-time `.rodata` `O(1)` rank/file sliding tables (`rook_attacks`, `cannon_capture_attacks`) fitting comfortably inside L1/L2 cache (~74 KB).
   - Stack-allocated `MoveList([Move; 128])` and `Copy` `UndoInfo` returned by value from `make_move` / `try_make_move`, plus lightweight board-only pin/check probes (`is_legal_pseudo_move`, `is_legal_and_gives_check`).
   - Compile-time `.rodata` Zobrist keys, incremental main/structural/non-pawn split hashes (`hash`, `struct_hash`, `non_pawn_hash: [u64; 2]`), tapered MG/EG PST totals, and game phase tracking.
3. **Concurrent-Ready Core**:
   - Lockless 64-byte cache-line-aligned 4-way cluster `TranspositionTable` (`TTCluster`, 4 × `AtomicTTEntry`) shared across helper workers via Lazy SMP (`std::thread::scope`) with per-thread `SearchHeuristics` (including boxed 1-ply/2-ply continuation history and multi-key static eval correction history), root PV hint preservation, depth staggering, and low-overhead atomic abort polling.
   - Dedicated UCI worker thread with non-blocking `stop` / `ponderhit` / `isready` / `quit` handling (`<1 ms` stop latency and strict post-`stop`/`ucinewgame` `readyok` barrier ordering) plus `searchmoves` and `banmoves` root filtering.
4. **Tunable Evaluation (`HceEvaluator` + optional NNUE + Endgame Knowledge)**:
   - Parameterized `HceEvaluator` (`HceParams` + `EvalFeatures`) shares incremental MG/EG PST hooks with `Position` and adds `src/endgame.rs` classical Xiangqi fortress scaling (`例胜 / 例和定式`) plus endgame king-assist / pawn-proximity evaluation.
   - Optional Pure NNUE evaluation through `EvalFile`: independently implemented 6-bucket HalfKA SCReLU net (`7560 -> 256x2 -> 8`), dual-perspective lazy `NnueAccumulator` stack + `FinnyTable` king-bucket diff cache in search, `aarch64` NEON / `x86_64` AVX2 / scalar forward passes, `.xqnn` v1 serialization with FNV-1a checksum, and a CPU AdamW `tune-nnue` trainer. No weights are bundled: without a loaded `.xqnn` the engine evaluates with Tapered HCE.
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
- **M3 (Current)**: Self-trained NNUE + NNUE-tuned search — `.xqnn` v1 6-bucket HalfKA SCReLU (`7560 -> 256x2 -> 8`) with lazy accumulator + Finny Table king-bucket diff cache (`aarch64` NEON / `x86_64` AVX2 / scalar fallback), 4-way cluster TT, CPU `tune-nnue` + GPU PyTorch trainers (shared base Factorizer folded at export + SWA, `23.51M` raw / `43.31M` train samples yielding **`+511.5 ± 74.2 Elo`** `1T` / **`+619.4 ± 156.9 Elo`** `4T` over HCE and **`+102.2 ± 15.3 Elo`** overall over `v1.0`), per-side `EvalFile` forwarding in `sprt` / `datagen`, plus Track #1 search upgrades (multi-key static eval correction history, 1-ply/2-ply continuation history + shallow history pruning, ProbCut, enhanced SE, and `cut_node`/TT-capture/bad-capture LMR, **`+49.7 ± 12.8 Elo`**). Weights are trained, not vendored.
- **M4**: Large-scale self-play NNUE/HCE training + continuous SPRT Elo gating; wider L1 / more king buckets once the current net plateaus.
