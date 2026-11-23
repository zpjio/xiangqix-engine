# xiangqix-engine Architecture & Roadmap

## 1. Design Principles

1. **Clean-room & Zero Dependencies**: Pure Rust `std` only (`MIT OR Apache-2.0`), zero GPL/AGPL contamination, compiles natively across Windows, macOS, Linux, and future WASM targets.
2. **Zero-Allocation Hot Loop**:
   - `u128` bitboards (`90` bits = `9 × 10` board) + transposed `occ_file` (`file * 10 + rank`) for branchless `O(1)` rank/file sliding tables (`rook_attacks`, `cannon_capture_attacks`) fitting comfortably inside L1/L2 cache (~74 KB).
   - Stack-allocated `MoveList([Move; 128])` and `Copy` `UndoInfo` returned by value from `make_move`.
   - Incremental Zobrist hashing, tapered MG/EG PST totals, and game phase tracking.
3. **Concurrent-Ready Core**:
   - Lockless 16-byte `AtomicTTEntry` (`key_xor_data: AtomicU64`, `data: AtomicU64`) shared across helper workers via Lazy SMP (`std::thread::scope`) with per-thread `SearchHeuristics`, root PV hint preservation, and depth staggering.
   - Dedicated UCI worker thread with non-blocking `stop` / `ponderhit` / `isready` / `quit` handling (`<1 ms` stop latency and strict post-`stop`/`ucinewgame` `readyok` barrier ordering) plus `searchmoves` and `banmoves` root filtering.
4. **Pluggable & Tunable Evaluation (`Evaluator` trait + optional NNUE + Endgame Knowledge)**:
   - Parameterized `HceEvaluator` (`HceParams` + `EvalFeatures`) shares incremental MG/EG PST hooks with `Position` and adds `src/endgame.rs` classical Xiangqi fortress scaling (`例胜 / 例和定式`) plus endgame king-assist / pawn-proximity evaluation.
   - Optional Pure NNUE evaluation through `EvalFile`: independently implemented 6-bucket HalfKA SCReLU net (`7560 -> 256x2 -> 1`), dual-perspective incremental `NnueAccumulator` stack in search, `aarch64` NEON / scalar forward passes, `.xqnn` v2 serialization with FNV-1a checksum, and a CPU AdamW `tune-nnue` trainer. No weights are bundled: without a loaded `.xqnn` the engine evaluates with Tapered HCE.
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
- **M3 (Current)**: Self-trained NNUE landing — `.xqnn` v2 6-bucket HalfKA SCReLU (`7560 -> 256x2 -> 1`) with incremental accumulator updates (`aarch64` NEON + scalar fallback), CPU `tune-nnue` trainer, and per-side `EvalFile` forwarding in `sprt`. Weights are trained, not vendored.
- **M4**: Large-scale self-play NNUE/HCE training + continuous SPRT Elo gating; wider L1 / more king buckets once the current net plateaus.
