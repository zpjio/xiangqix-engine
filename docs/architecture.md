# xiangqix-engine Architecture & Roadmap

## 1. Design Principles

1. **Clean-room & Zero Dependencies**: Pure Rust `std` only (`MIT OR Apache-2.0`), zero GPL/AGPL contamination, compiles natively across Windows, macOS, Linux, and future WASM targets.
2. **Zero-Allocation Hot Loop**:
   - `u128` bitboards (`90` bits = `9 × 10` board) + transposed `occ_file` (`file * 10 + rank`) for branchless `O(1)` rank/file sliding tables (`rook_attacks`, `cannon_capture_attacks`) fitting comfortably inside L1/L2 cache (~74 KB).
   - Stack-allocated `MoveList([Move; 128])` and `Copy` `UndoInfo` returned by value from `make_move`.
   - Incremental Zobrist hashing, tapered MG/EG PST totals, and game phase tracking.
3. **Concurrent-Ready Core**:
   - Lockless 16-byte `AtomicTTEntry` (`key_xor_data: AtomicU64`, `data: AtomicU64`) allows multi-threaded Lazy SMP in M2/M3 without rewriting the transposition table.
   - Dedicated UCI worker thread with non-blocking `stop` / `isready` / `quit` handling (<1 ms stop latency).
4. **Pluggable Evaluation (`Evaluator` trait)**:
   - `HceEvaluator` (M1) shares incremental MG/EG PST hooks with `Position` and can be swapped or fused with a SIMD-accelerated incremental NNUE evaluator (`NnueEvaluator`) in M3.

## 2. Xiangqi Rules Correctness

- **Stalemate = Loss** (困毙判负): `0` legal moves always scores `-MATE_SCORE + ply` whether in check or not.
- **Flying General** (将帅照面): Enforced inside `is_in_check()` via `kings_facing()`.
- **Perpetual Check & Repetition** (重复与长将): `repetition_status()` distinguishes neutral repetition draws from continuous checking loops (`长将`), penalizing the perpetually checking side.
- **60-Move Rule**: `halfmove_clock >= 120` scores draw (`0`).

## 3. Evolution Roadmap

- **M1 (Current)**: Bitboard core, exact Perft & `xq_rules` Golden Oracle parity, lockless TT, PVS + Aspiration + QSearch + NMP + RFP + LMR + MultiPV, Tapered HCE, Skill Level, async UCI.
- **M2**: Texel tuning on clean self-play / master games, full Chinese chess chase/perpetual-chase adjudication (`长捉`), Lazy SMP multi-threading, Singularity & ProbCut extensions.
- **M3**: Clean-room self-trained NNUE (`768 -> N -> 1` or HalfKA) with AVX2 / NEON SIMD accumulator updates, packaged under `XiangqiX-Asset-1.0`.
- **M4**: SPRT automated Elo gating & distributed self-play tuning pipeline.
