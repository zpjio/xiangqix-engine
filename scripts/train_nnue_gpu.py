#!/usr/bin/env python3
"""
PyTorch CUDA / MPS / CPU GPU Trainer for XiangqiX `.xqnn` v1 HalfKA SCReLU NNUE
(`7560 -> 256x2 -> 8`, 6 king buckets with horizontal symmetry × 8 piece-count output buckets).

Supports:
  - 3-column distillation datasets: `<fen> | <red_cp> | <red_result>`
  - 2-column outcome datasets:      `<fen> | <red_result>`
  - Chunked NumPy parsing + binary `.npz` dataset cache (`--cache`)
  - Leak-free block train/val split with train-only horizontal-flip augmentation
  - Dynamic `--teacher-scale`, `--loss-power`, `--ft-wd`, `--gpu-resident`, and checkpointing

Exports checksum-verified `.xqnn` v1 binary weights (`3,879,500` bytes) directly loadable
by `xiangqix-engine`.
"""

from __future__ import annotations

import argparse
import math
import pathlib
import re
import struct
import subprocess
import sys
import time
from typing import List, Optional, TextIO, Tuple

try:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover
    print(f"error: PyTorch and NumPy are required ({exc})", file=sys.stderr)
    sys.exit(1)


NUM_BUCKETS = 6
NUM_OUTPUT_BUCKETS = 8
NUM_PIECES = 14
NUM_SQUARES = 90
FEATURES_PER_BUCKET = NUM_PIECES * NUM_SQUARES  # 1260
NUM_FEATURES = NUM_BUCKETS * FEATURES_PER_BUCKET  # 7560
L1_SIZE = 256
SUPPORTED_L1_SIZES = (256, 384, 512)
QA = 255
QB = 64
EVAL_SCALE = 400
XQNN_MAGIC = b"XQNN"
XQNN_VERSION = 1


def xqnn_v1_file_len(l1_size: int) -> int:
    return (
        36
        + (l1_size * 2)
        + (NUM_FEATURES * l1_size * 2)
        + (NUM_OUTPUT_BUCKETS * l1_size * 2) * 2
        + (NUM_OUTPUT_BUCKETS * 4)
        + 8
    )


XQNN_V1_FILE_LEN = xqnn_v1_file_len(L1_SIZE)

PIECE_TO_IDX = {
    "K": 0,
    "A": 1,
    "B": 2,
    "N": 3,
    "R": 4,
    "C": 5,
    "P": 6,
    "k": 7,
    "a": 8,
    "b": 9,
    "n": 10,
    "r": 11,
    "c": 12,
    "p": 13,
}


def output_bucket_from_pieces(piece_count: int) -> int:
    b = max(0, piece_count - 2) // 4
    return b if b < NUM_OUTPUT_BUCKETS else NUM_OUTPUT_BUCKETS - 1


def flip_vertical(sq: int) -> int:
    f = sq % 9
    r = sq // 9
    return (9 - r) * 9 + f


def flip_horizontal(sq: int) -> int:
    f = sq % 9
    r = sq // 9
    return r * 9 + (8 - f)


def king_bucket_and_mirror(perspective: int, own_king_sq: int) -> Tuple[int, bool]:
    # NOTE: `own_king_sq` here is an ENGINE-rank index (rank 0 = red bottom, from
    # parse_fen_pieces' `rank = 9 - fen_row`), NOT a FEN row. Kings always sit on
    # palace ranks 0-2 after vertical orientation, so `r = rank` is already in
    # 0..=2 and matches the engine's king_bucket_and_mirror exactly.
    rel_ksq = own_king_sq if perspective == 0 else flip_vertical(own_king_sq)
    r = rel_ksq // 9
    if r > 2:
        r = 0
    f = rel_ksq % 9
    mirror_h = f > 4
    col_bucket = 0 if f == 4 else 1
    return r * 2 + col_bucket, mirror_h


def feature_index(perspective: int, bucket: int, mirror_h: bool, piece: int, sq: int) -> int:
    if perspective == 0:
        rel_piece = piece
        rel_sq = sq
    else:
        rel_piece = piece + 7 if piece < 7 else piece - 7
        rel_sq = flip_vertical(sq)
    if mirror_h:
        rel_sq = flip_horizontal(rel_sq)
    return bucket * FEATURES_PER_BUCKET + rel_piece * NUM_SQUARES + rel_sq


def parse_fen_pieces(fen: str) -> Optional[Tuple[int, int, int, List[Tuple[int, int]]]]:
    """Returns `(stm, red_king_sq, black_king_sq, pieces[(piece_idx, sq_idx)])`."""
    parts = fen.split()
    if not parts:
        return None
    rows = parts[0].split("/")
    if len(rows) != 10:
        return None
    stm_tok = parts[1] if len(parts) > 1 else "w"
    if stm_tok in ("w", "r", "R"):
        stm = 0
    elif stm_tok in ("b", "B"):
        stm = 1
    else:
        return None

    red_ksq = -1
    black_ksq = -1
    pieces: List[Tuple[int, int]] = []

    for fen_row, row_str in enumerate(rows):
        rank = 9 - fen_row
        file = 0
        for ch in row_str:
            if "0" <= ch <= "9":
                file += int(ch)
            else:
                p_idx = PIECE_TO_IDX.get(ch)
                if p_idx is None or file >= 9:
                    return None
                sq = rank * 9 + file
                if p_idx == 0:
                    red_ksq = sq
                elif p_idx == 7:
                    black_ksq = sq
                pieces.append((p_idx, sq))
                file += 1
        if file != 9:
            return None

    if red_ksq < 0 or black_ksq < 0 or len(pieces) > 32:
        return None
    return stm, red_ksq, black_ksq, pieces


def encode_position(
    stm: int, red_ksq: int, black_ksq: int, pieces: List[Tuple[int, int]]
) -> Tuple[List[int], List[int]]:
    red_b, red_m = king_bucket_and_mirror(0, red_ksq)
    black_b, black_m = king_bucket_and_mirror(1, black_ksq)

    red_feats = [feature_index(0, red_b, red_m, p, sq) for p, sq in pieces]
    black_feats = [feature_index(1, black_b, black_m, p, sq) for p, sq in pieces]

    if stm == 0:
        return red_feats, black_feats
    return black_feats, red_feats


def parse_dataset_raw(
    paths: List[pathlib.Path],
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Parses EPD files in chunks into compact NumPy arrays including hflip variants."""
    chunk = 262_144
    us_chunks: List[np.ndarray] = []
    them_chunks: List[np.ndarray] = []
    us_flip_chunks: List[np.ndarray] = []
    them_flip_chunks: List[np.ndarray] = []
    has_flip_chunks: List[np.ndarray] = []
    ob_chunks: List[np.ndarray] = []
    stm_cp_chunks: List[np.ndarray] = []
    stm_res_chunks: List[np.ndarray] = []
    has_cp_chunks: List[np.ndarray] = []

    c_us = np.full((chunk, 32), NUM_FEATURES, dtype=np.int16)
    c_them = np.full((chunk, 32), NUM_FEATURES, dtype=np.int16)
    c_us_f = np.full((chunk, 32), NUM_FEATURES, dtype=np.int16)
    c_them_f = np.full((chunk, 32), NUM_FEATURES, dtype=np.int16)
    c_has_f = np.zeros(chunk, dtype=np.bool_)
    c_ob = np.zeros(chunk, dtype=np.uint8)
    c_cp = np.zeros(chunk, dtype=np.float32)
    c_res = np.zeros(chunk, dtype=np.float32)
    c_has_cp = np.zeros(chunk, dtype=np.bool_)
    pos = 0

    def flush_chunk(count: int) -> None:
        if count <= 0:
            return
        us_chunks.append(c_us[:count].copy())
        them_chunks.append(c_them[:count].copy())
        us_flip_chunks.append(c_us_f[:count].copy())
        them_flip_chunks.append(c_them_f[:count].copy())
        has_flip_chunks.append(c_has_f[:count].copy())
        ob_chunks.append(c_ob[:count].copy())
        stm_cp_chunks.append(c_cp[:count].copy())
        stm_res_chunks.append(c_res[:count].copy())
        has_cp_chunks.append(c_has_cp[:count].copy())

    for p in paths:
        with p.open("r", encoding="utf-8") as fp:
            for raw_line in fp:
                line = raw_line.strip()
                if not line or "|" not in line:
                    continue
                cols = [c.strip() for c in line.split("|")]
                if len(cols) < 2:
                    continue
                parsed = parse_fen_pieces(cols[0])
                if parsed is None:
                    continue
                stm, r_ksq, b_ksq, pieces = parsed

                try:
                    if len(cols) >= 3:
                        red_cp = float(cols[1])
                        red_res = float(cols[2])
                        stm_cp = red_cp if stm == 0 else -red_cp
                        stm_res = red_res if stm == 0 else (1.0 - red_res)
                        has_cp = True
                    else:
                        red_res = float(cols[1])
                        stm_res = red_res if stm == 0 else (1.0 - red_res)
                        stm_cp = 0.0
                        has_cp = False
                except ValueError:
                    continue

                ob = output_bucket_from_pieces(len(pieces))
                uf, tf = encode_position(stm, r_ksq, b_ksq, pieces)
                m = len(uf)
                c_us[pos, :m] = uf
                c_them[pos, :m] = tf
                c_ob[pos] = ob
                c_cp[pos] = stm_cp
                c_res[pos] = stm_res
                c_has_cp[pos] = has_cp

                flipped_pieces = [(pc, flip_horizontal(sq)) for pc, sq in pieces]
                f_uf, f_tf = encode_position(
                    stm, flip_horizontal(r_ksq), flip_horizontal(b_ksq), flipped_pieces
                )
                if f_uf != uf or f_tf != tf:
                    c_us_f[pos, :m] = f_uf
                    c_them_f[pos, :m] = f_tf
                    c_has_f[pos] = True
                else:
                    c_has_f[pos] = False

                pos += 1
                if pos == chunk:
                    flush_chunk(pos)
                    c_us.fill(NUM_FEATURES)
                    c_them.fill(NUM_FEATURES)
                    c_us_f.fill(NUM_FEATURES)
                    c_them_f.fill(NUM_FEATURES)
                    pos = 0

    flush_chunk(pos)
    if not ob_chunks:
        raise RuntimeError("no valid samples loaded")

    return (
        np.concatenate(us_chunks, axis=0),
        np.concatenate(them_chunks, axis=0),
        np.concatenate(us_flip_chunks, axis=0),
        np.concatenate(them_flip_chunks, axis=0),
        np.concatenate(has_flip_chunks, axis=0),
        np.concatenate(ob_chunks, axis=0),
        np.concatenate(stm_cp_chunks, axis=0),
        np.concatenate(stm_res_chunks, axis=0),
        np.concatenate(has_cp_chunks, axis=0),
    )


def load_or_cache_raw(
    data_paths: List[pathlib.Path], cache_path: Optional[pathlib.Path]
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    str,
]:
    if cache_path is not None and cache_path.exists():
        with np.load(cache_path) as z:
            return (
                z["us"],
                z["them"],
                z["us_flip"],
                z["them_flip"],
                z["has_flip"],
                z["ob"],
                z["stm_cp"],
                z["stm_res"],
                z["has_cp"],
                f"cache:{cache_path}",
            )

    if not data_paths:
        raise RuntimeError("no --data files provided and --cache does not exist")

    arrays = parse_dataset_raw(data_paths)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_path,
            us=arrays[0],
            them=arrays[1],
            us_flip=arrays[2],
            them_flip=arrays[3],
            has_flip=arrays[4],
            ob=arrays[5],
            stm_cp=arrays[6],
            stm_res=arrays[7],
            has_cp=arrays[8],
        )
    return (*arrays, "epd")


class HalfKaScreluNet(nn.Module):
    def __init__(self, use_factorizer: bool = False, l1_size: int = L1_SIZE) -> None:
        super().__init__()
        if l1_size not in SUPPORTED_L1_SIZES:
            raise ValueError(f"unsupported l1_size={l1_size}, expected one of {SUPPORTED_L1_SIZES}")
        self.l1_size = l1_size
        self.ft = nn.EmbeddingBag(NUM_FEATURES + 1, l1_size, mode="sum", padding_idx=NUM_FEATURES)
        self.ft_shared: Optional[nn.EmbeddingBag] = (
            nn.EmbeddingBag(
                FEATURES_PER_BUCKET + 1,
                l1_size,
                mode="sum",
                padding_idx=FEATURES_PER_BUCKET,
            )
            if use_factorizer
            else None
        )
        self.l1_bias = nn.Parameter(torch.zeros(l1_size))
        self.l2_us = nn.Parameter(torch.empty(NUM_OUTPUT_BUCKETS, l1_size))
        self.l2_them = nn.Parameter(torch.empty(NUM_OUTPUT_BUCKETS, l1_size))
        self.l2_bias = nn.Parameter(torch.zeros(NUM_OUTPUT_BUCKETS))

        with torch.no_grad():
            if self.ft_shared is not None:
                nn.init.normal_(self.ft.weight[:NUM_FEATURES], mean=0.0, std=0.005)
                nn.init.normal_(self.ft_shared.weight[:FEATURES_PER_BUCKET], mean=0.0, std=0.01)
                self.ft_shared.weight[FEATURES_PER_BUCKET].zero_()
            else:
                nn.init.uniform_(self.ft.weight[:NUM_FEATURES], -0.08, 0.08)
            self.ft.weight[NUM_FEATURES].zero_()
            nn.init.uniform_(self.l2_us, -0.08, 0.08)
            nn.init.uniform_(self.l2_them, -0.08, 0.08)

    def forward(
        self, us_idx: torch.Tensor, them_idx: torch.Tensor, buckets: torch.Tensor
    ) -> torch.Tensor:
        u_acc = self.ft(us_idx) + self.l1_bias
        t_acc = self.ft(them_idx) + self.l1_bias
        if self.ft_shared is not None:
            u_base = torch.where(us_idx < NUM_FEATURES, us_idx % FEATURES_PER_BUCKET, FEATURES_PER_BUCKET)
            t_base = torch.where(them_idx < NUM_FEATURES, them_idx % FEATURES_PER_BUCKET, FEATURES_PER_BUCKET)
            u_acc = u_acc + self.ft_shared(u_base)
            t_acc = t_acc + self.ft_shared(t_base)
        u_act = torch.clamp(u_acc, 0.0, 1.0).square()
        t_act = torch.clamp(t_acc, 0.0, 1.0).square()
        wu = self.l2_us[buckets]
        wt = self.l2_them[buckets]
        b = self.l2_bias[buckets]
        raw = (u_act * wu).sum(dim=-1) + (t_act * wt).sum(dim=-1) + b
        return torch.sigmoid(raw)


def fnv1a_64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x0100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def clamp_to_i16(arr: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(arr), -32768, 32767).astype("<i2")


def export_xqnn_v1(model: HalfKaScreluNet, out_path: pathlib.Path) -> Tuple[np.ndarray, ...]:
    with torch.no_grad():
        l1_b_f = model.l1_bias.detach().cpu().numpy().clip(-120.0, 120.0)
        l1_w_f = model.ft.weight[:NUM_FEATURES].detach().cpu().numpy()
        if model.ft_shared is not None:
            shared_w = model.ft_shared.weight[:FEATURES_PER_BUCKET].detach().cpu().numpy()
            l1_w_f = l1_w_f + np.tile(shared_w, (NUM_BUCKETS, 1))
        l1_w_f = l1_w_f.clip(-120.0, 120.0)
        l2_u_f = model.l2_us.detach().cpu().numpy().clip(-400.0, 400.0)
        l2_t_f = model.l2_them.detach().cpu().numpy().clip(-400.0, 400.0)
        l2_b_f = model.l2_bias.detach().cpu().numpy()

    l1_bias_q = clamp_to_i16(l1_b_f * QA)
    l1_weights_q = clamp_to_i16(l1_w_f * QA)
    l2_us_q = clamp_to_i16(l2_u_f * QB)
    l2_them_q = clamp_to_i16(l2_t_f * QB)
    l2_bias_q = np.rint(l2_b_f * (QA * QB)).astype("<i4")

    header = struct.pack(
        "<4s8I",
        XQNN_MAGIC,
        XQNN_VERSION,
        NUM_BUCKETS,
        NUM_FEATURES,
        model.l1_size,
        NUM_OUTPUT_BUCKETS,
        QA,
        QB,
        EVAL_SCALE,
    )
    payload = (
        header
        + l1_bias_q.tobytes()
        + l1_weights_q.tobytes()
        + l2_us_q.tobytes()
        + l2_them_q.tobytes()
        + l2_bias_q.tobytes()
    )
    checksum = fnv1a_64(payload)
    blob = payload + struct.pack("<Q", checksum)
    expected_len = xqnn_v1_file_len(model.l1_size)
    assert len(blob) == expected_len, f"unexpected size {len(blob)} != {expected_len}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    return l1_bias_q, l1_weights_q, l2_us_q, l2_them_q, l2_bias_q


def quantized_eval_fen(
    fen: str,
    l1_bias_q: np.ndarray,
    l1_weights_q: np.ndarray,
    l2_us_q: np.ndarray,
    l2_them_q: np.ndarray,
    l2_bias_q: np.ndarray,
) -> int:
    parsed = parse_fen_pieces(fen)
    assert parsed is not None
    stm, r_ksq, b_ksq, pieces = parsed
    uf, tf = encode_position(stm, r_ksq, b_ksq, pieces)
    ob = output_bucket_from_pieces(len(pieces))

    u_acc = l1_bias_q.astype(np.int64) + l1_weights_q[uf].sum(axis=0, dtype=np.int64)
    t_acc = l1_bias_q.astype(np.int64) + l1_weights_q[tf].sum(axis=0, dtype=np.int64)
    u_c = np.clip(u_acc, 0, QA)
    t_c = np.clip(t_acc, 0, QA)
    dot = int(
        np.sum(
            u_c * u_c * l2_us_q[ob].astype(np.int64) + t_c * t_c * l2_them_q[ob].astype(np.int64)
        )
    )
    total = (dot // QA if dot >= 0 else -((-dot) // QA)) + int(l2_bias_q[ob])
    scaled = total * EVAL_SCALE
    denom = QA * QB
    return int(scaled // denom if scaled >= 0 else -((-scaled) // denom))


def select_device(req: str) -> torch.device:
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="XiangqiX .xqnn v1 HalfKA SCReLU PyTorch trainer")
    p.add_argument("--data", nargs="*", default=[], help="One or more EPD dataset files")
    p.add_argument("--cache", default="", help="Optional .npz cache path (load if exists, else build)")
    p.add_argument("--out", required=True, help="Output .xqnn v1 file path")
    p.add_argument(
        "--l1-size",
        type=int,
        default=L1_SIZE,
        choices=list(SUPPORTED_L1_SIZES),
        help="Hidden accumulator width L1 per perspective (256, 384, or 512)",
    )
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=16384)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument(
        "--ft-wd",
        type=float,
        default=-1.0,
        help="Optional separate weight decay for EmbeddingBag ft layer (<0 uses --weight-decay)",
    )
    p.add_argument("--lambda", dest="lam", type=float, default=0.75, help="Initial teacher WDL mix")
    p.add_argument(
        "--lambda-end",
        type=float,
        default=-1.0,
        help="Optional cosine/linear target λ at final epoch (negative keeps constant --lambda)",
    )
    p.add_argument(
        "--teacher-scale",
        type=float,
        default=float(EVAL_SCALE),
        help="Sigmoid scale K mapping stm_cp -> teacher WDL (export header stays EVAL_SCALE=400)",
    )
    p.add_argument(
        "--loss-power",
        type=float,
        default=2.0,
        help="Exponent p in |pred - target|^p loss (2.0 = standard MSE)",
    )
    p.add_argument(
        "--balance-buckets",
        action="store_true",
        help="Inverse-frequency sqrt-damped loss weighting across output buckets",
    )
    p.add_argument("--val-split", type=float, default=0.05)
    p.add_argument("--augment-hflip", action="store_true")
    p.add_argument(
        "--gpu-resident",
        action="store_true",
        help="Keep training tensors resident on target device for maximum throughput",
    )
    p.add_argument(
        "--factorizer",
        action="store_true",
        help="Train with shared HalfKA base feature factorizer folded into ft on export",
    )
    p.add_argument(
        "--swa-epochs",
        type=int,
        default=0,
        help="Average model weights over the last K epochs and keep if val_mse improves",
    )
    p.add_argument("--resume", default="", help="Optional .pt state_dict checkpoint to resume/fine-tune")
    p.add_argument("--checkpoint-out", default="", help="Optional .pt path to save best model state_dict")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--verify-bin", default="", help="Optional xiangqix-engine binary for eval parity")
    p.add_argument("--log-file", default="", help="Optional log file path")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = select_device(args.device)

    log_fp: Optional[TextIO] = None
    if args.log_file:
        lp = pathlib.Path(args.log_file)
        lp.parent.mkdir(parents=True, exist_ok=True)
        log_fp = lp.open("w", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        if log_fp is not None:
            log_fp.write(msg + "\n")
            log_fp.flush()

    try:
        data_paths = [pathlib.Path(d) for d in args.data]
        cache_path = pathlib.Path(args.cache) if args.cache else None

        t0 = time.time()
        (
            us_raw,
            them_raw,
            us_flip,
            them_flip,
            has_flip_raw,
            ob_raw,
            stm_cp_raw,
            stm_res_raw,
            has_cp_raw,
            src_tag,
        ) = load_or_cache_raw(data_paths, cache_path)
        n = len(ob_raw)

        z_cp = np.clip(stm_cp_raw.astype(np.float64) / args.teacher_scale, -20.0, 20.0)
        wdl_raw = np.where(has_cp_raw, 1.0 / (1.0 + np.exp(-z_cp)), stm_res_raw).astype(np.float32)

        # Leak-free train/val split on raw positions (contiguous 64-sample blocks)
        if n < 20 or args.val_split <= 0.0:
            val_mask = np.zeros(n, dtype=np.bool_)
        elif n < 320:
            perm = np.random.default_rng(args.seed).permutation(n)
            val_n_tmp = min(max(int(n * args.val_split), 1), max(n // 5, 1))
            val_mask = np.zeros(n, dtype=np.bool_)
            val_mask[perm[:val_n_tmp]] = True
        else:
            block_size = 64
            num_blocks = (n + block_size - 1) // block_size
            val_blocks_n = min(max(int(round(num_blocks * args.val_split)), 1), num_blocks // 5)
            perm_blocks = np.random.default_rng(args.seed).permutation(num_blocks)
            val_block_mask = np.zeros(num_blocks, dtype=np.bool_)
            val_block_mask[perm_blocks[:val_blocks_n]] = True
            val_mask = val_block_mask[np.arange(n) // block_size]

        train_mask = ~val_mask
        val_n = int(np.sum(val_mask))

        us_val_np = us_raw[val_mask]
        them_val_np = them_raw[val_mask]
        ob_val_np = ob_raw[val_mask]
        wdl_val_np = wdl_raw[val_mask]
        res_val_np = stm_res_raw[val_mask]
        hcp_val_np = has_cp_raw[val_mask]

        if args.augment_hflip:
            flip_mask = train_mask & has_flip_raw
            us_train_np = np.concatenate([us_raw[train_mask], us_flip[flip_mask]], axis=0)
            them_train_np = np.concatenate([them_raw[train_mask], them_flip[flip_mask]], axis=0)
            ob_train_np = np.concatenate([ob_raw[train_mask], ob_raw[flip_mask]], axis=0)
            wdl_train_np = np.concatenate([wdl_raw[train_mask], wdl_raw[flip_mask]], axis=0)
            res_train_np = np.concatenate([stm_res_raw[train_mask], stm_res_raw[flip_mask]], axis=0)
            hcp_train_np = np.concatenate([has_cp_raw[train_mask], has_cp_raw[flip_mask]], axis=0)
        else:
            us_train_np = us_raw[train_mask]
            them_train_np = them_raw[train_mask]
            ob_train_np = ob_raw[train_mask]
            wdl_train_np = wdl_raw[train_mask]
            res_train_np = stm_res_raw[train_mask]
            hcp_train_np = has_cp_raw[train_mask]

        sample_check = us_train_np[: min(4096, len(us_train_np))].copy()
        del us_raw, them_raw, us_flip, them_flip, has_flip_raw, ob_raw, stm_cp_raw, stm_res_raw, has_cp_raw, wdl_raw

        train_n = len(ob_train_np)
        log(
            f"loaded raw={n:,} train={train_n:,} val={val_n:,} source={src_tag} "
            f"in {time.time() - t0:.2f}s (device={device}, l1={args.l1_size}, ts={args.teacher_scale}, "
            f"loss_p={args.loss_power}, gpu_res={args.gpu_resident}, "
            f"factorizer={args.factorizer}, swa={args.swa_epochs})"
        )

        us_train = torch.from_numpy(us_train_np)
        them_train = torch.from_numpy(them_train_np)
        ob_train = torch.from_numpy(ob_train_np)
        wdl_train = torch.from_numpy(wdl_train_np)
        res_train = torch.from_numpy(res_train_np)
        has_cp_train = torch.from_numpy(hcp_train_np)

        us_val = torch.from_numpy(us_val_np) if val_n > 0 else None
        them_val = torch.from_numpy(them_val_np) if val_n > 0 else None
        ob_val = torch.from_numpy(ob_val_np) if val_n > 0 else None
        wdl_val = torch.from_numpy(wdl_val_np) if val_n > 0 else None
        res_val = torch.from_numpy(res_val_np) if val_n > 0 else None
        has_cp_val = torch.from_numpy(hcp_val_np) if val_n > 0 else None

        if args.gpu_resident and device.type != "cpu":
            us_train = us_train.to(device)
            them_train = them_train.to(device)
            ob_train = ob_train.to(device)
            wdl_train = wdl_train.to(device)
            res_train = res_train.to(device)
            has_cp_train = has_cp_train.to(device)
            if val_n > 0 and us_val is not None:
                us_val = us_val.to(device)
                them_val = them_val.to(device)
                ob_val = ob_val.to(device)
                wdl_val = wdl_val.to(device)
                res_val = res_val.to(device)
                has_cp_val = has_cp_val.to(device)

        model = HalfKaScreluNet(use_factorizer=args.factorizer, l1_size=args.l1_size).to(device)
        if args.resume:
            try:
                state = torch.load(args.resume, map_location="cpu", weights_only=True)
            except TypeError:
                state = torch.load(args.resume, map_location="cpu")
            model.load_state_dict(state)
            log(f"resumed weights from {args.resume}")

        if args.ft_wd >= 0.0:
            ft_params = [
                p
                for name, p in model.named_parameters()
                if name.startswith("ft.") or name.startswith("ft_shared.")
            ]
            other_params = [
                p
                for name, p in model.named_parameters()
                if not (name.startswith("ft.") or name.startswith("ft_shared."))
            ]
            param_groups = [
                {"params": ft_params, "weight_decay": args.ft_wd},
                {"params": other_params, "weight_decay": args.weight_decay},
            ]
        else:
            param_groups = model.parameters()

        try:
            optimizer = torch.optim.AdamW(
                param_groups,
                lr=args.lr,
                weight_decay=args.weight_decay,
                fused=(device.type == "cuda"),
            )
        except (TypeError, RuntimeError):
            optimizer = torch.optim.AdamW(
                param_groups, lr=args.lr, weight_decay=args.weight_decay
            )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.02
        )

        lam_eval = args.lambda_end if args.lambda_end >= 0.0 else args.lam
        best_val = float("inf")
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        train_bucket_cnt = torch.bincount(
            ob_train.cpu().to(torch.long), minlength=NUM_OUTPUT_BUCKETS
        )
        bucket_w = None
        if args.balance_buckets:
            cnt = train_bucket_cnt.float().clamp(min=1.0)
            w_b = (train_n / (NUM_OUTPUT_BUCKETS * cnt)) ** 0.5
            bucket_w = (w_b / w_b.mean()).to(device=device)

        perm_device = device if (args.gpu_resident and device.type != "cpu") else torch.device("cpu")

        def eval_val_mse() -> Optional[float]:
            if (
                val_n <= 0
                or us_val is None
                or them_val is None
                or ob_val is None
                or wdl_val is None
                or res_val is None
                or has_cp_val is None
            ):
                return None
            model.eval()
            val_loss_sum = 0.0
            with torch.no_grad():
                for start in range(0, val_n, args.batch_size):
                    ub = us_val[start : start + args.batch_size].to(device=device, dtype=torch.long)
                    tb = them_val[start : start + args.batch_size].to(
                        device=device, dtype=torch.long
                    )
                    obb = ob_val[start : start + args.batch_size].to(
                        device=device, dtype=torch.long
                    )
                    wdl_b = wdl_val[start : start + args.batch_size].to(device=device)
                    res_b = res_val[start : start + args.batch_size].to(device=device)
                    hcp_b = has_cp_val[start : start + args.batch_size].to(device=device)
                    yb = torch.where(hcp_b, lam_eval * wdl_b + (1.0 - lam_eval) * res_b, res_b)
                    val_loss_sum += float(
                        F.mse_loss(model(ub, tb, obb), yb, reduction="sum").item()
                    )
            return val_loss_sum / val_n

        swa_sum: Optional[dict[str, torch.Tensor]] = None
        swa_count = 0

        for epoch in range(1, args.epochs + 1):
            if args.lambda_end >= 0.0 and args.epochs > 1:
                frac = (epoch - 1) / (args.epochs - 1)
                lam_t = args.lam + frac * (args.lambda_end - args.lam)
            else:
                lam_t = args.lam

            model.train()
            order = torch.randperm(train_n, device=perm_device)
            train_loss_sum = 0.0
            steps = 0

            for start in range(0, train_n, args.batch_size):
                b = order[start : start + args.batch_size]
                ub = us_train[b].to(device=device, dtype=torch.long, non_blocking=True)
                tb = them_train[b].to(device=device, dtype=torch.long, non_blocking=True)
                obb = ob_train[b].to(device=device, dtype=torch.long, non_blocking=True)
                wdl_b = wdl_train[b].to(device=device, non_blocking=True)
                res_b = res_train[b].to(device=device, non_blocking=True)
                hcp_b = has_cp_train[b].to(device=device, non_blocking=True)
                yb = torch.where(hcp_b, lam_t * wdl_b + (1.0 - lam_t) * res_b, res_b)

                optimizer.zero_grad(set_to_none=True)
                pred = model(ub, tb, obb)
                diff = torch.abs(pred - yb)
                per_sample = diff.square() if args.loss_power == 2.0 else diff.pow(args.loss_power)
                if bucket_w is not None:
                    loss = (per_sample * bucket_w[obb]).mean()
                else:
                    loss = per_sample.mean()
                loss.backward()
                optimizer.step()

                with torch.no_grad():
                    model.ft.weight[:NUM_FEATURES].clamp_(-120.0, 120.0)
                    model.ft.weight[NUM_FEATURES].zero_()
                    if model.ft_shared is not None:
                        model.ft_shared.weight[:FEATURES_PER_BUCKET].clamp_(-120.0, 120.0)
                        model.ft_shared.weight[FEATURES_PER_BUCKET].zero_()
                    model.l1_bias.clamp_(-120.0, 120.0)
                    model.l2_us.clamp_(-400.0, 400.0)
                    model.l2_them.clamp_(-400.0, 400.0)

                train_loss_sum += float(loss.item()) * len(b)
                steps += len(b)

            scheduler.step()
            train_loss = train_loss_sum / max(1, steps)

            measured_val = eval_val_mse()
            val_mse = measured_val if measured_val is not None else train_loss

            if val_mse <= best_val:
                best_val = val_mse
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if args.swa_epochs > 0 and epoch > args.epochs - args.swa_epochs:
                with torch.no_grad():
                    cur_sd = model.state_dict()
                    if swa_sum is None:
                        swa_sum = {
                            k: v.detach().cpu().to(torch.float64) for k, v in cur_sd.items()
                        }
                    else:
                        for k, v in cur_sd.items():
                            swa_sum[k] += v.detach().cpu().to(torch.float64)
                    swa_count += 1

            if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
                log(
                    f"epoch {epoch:3d}/{args.epochs} lr={scheduler.get_last_lr()[0]:.6f} "
                    f"lam={lam_t:.2f} train_loss={train_loss:.6f} val_mse={val_mse:.6f}"
                )

        if swa_sum is not None and swa_count > 0:
            swa_state = {k: (v / swa_count).to(best_state[k].dtype) for k, v in swa_sum.items()}
            model.load_state_dict(swa_state)
            swa_val = eval_val_mse()
            if swa_val is not None:
                log(
                    f"swa summary ({swa_count} epochs): "
                    f"swa_val_mse={swa_val:.6f} best_val_mse={best_val:.6f}"
                )
                if swa_val <= best_val:
                    best_val = swa_val
                    best_state = swa_state
                    log("selected SWA averaged weights")
            else:
                best_state = swa_state
                log(f"selected SWA averaged weights ({swa_count} epochs)")

        model.load_state_dict(best_state)
        if args.checkpoint_out:
            ckpt_p = pathlib.Path(args.checkpoint_out)
            ckpt_p.parent.mkdir(parents=True, exist_ok=True)
            torch.save(best_state, ckpt_p)
            log(f"saved checkpoint {ckpt_p}")

        out_path = pathlib.Path(args.out)
        q_params = export_xqnn_v1(model, out_path)
        l1_b_q, l1_w_q, l2_u_q, l2_t_q, l2_b_q = q_params

        if val_n > 0 and us_val is not None and ob_val is not None:
            model.eval()
            val_b_sum = np.zeros(NUM_OUTPUT_BUCKETS, dtype=np.float64)
            val_b_cnt = np.zeros(NUM_OUTPUT_BUCKETS, dtype=np.int64)
            with torch.no_grad():
                for start in range(0, val_n, args.batch_size):
                    ub = us_val[start : start + args.batch_size].to(device=device, dtype=torch.long)
                    tb = them_val[start : start + args.batch_size].to(
                        device=device, dtype=torch.long
                    )
                    obb = ob_val[start : start + args.batch_size].to(device=device, dtype=torch.long)
                    wdl_b = wdl_val[start : start + args.batch_size].to(device=device)
                    res_b = res_val[start : start + args.batch_size].to(device=device)
                    hcp_b = has_cp_val[start : start + args.batch_size].to(device=device)
                    yb = torch.where(hcp_b, lam_eval * wdl_b + (1.0 - lam_eval) * res_b, res_b)
                    sq_err = (model(ub, tb, obb) - yb).square()
                    ob_np_b = obb.cpu().numpy()
                    sq_np_b = sq_err.cpu().numpy()
                    val_b_sum += np.bincount(ob_np_b, weights=sq_np_b, minlength=NUM_OUTPUT_BUCKETS)
                    val_b_cnt += np.bincount(ob_np_b, minlength=NUM_OUTPUT_BUCKETS)
            bucket_line = " ".join(
                f"b{bi}(tr={int(train_bucket_cnt[bi])},va={int(val_b_cnt[bi])}):"
                f"{(val_b_sum[bi] / val_b_cnt[bi]):.5f}"
                if val_b_cnt[bi] > 0
                else f"b{bi}(tr={int(train_bucket_cnt[bi])},va=0):n/a"
                for bi in range(NUM_OUTPUT_BUCKETS)
            )
            log(f"val_mse_by_bucket: {bucket_line}")

        max_acc = 0
        for row in sample_check:
            feats = row[row < NUM_FEATURES]
            acc = l1_b_q.astype(np.int32) + l1_w_q[feats].sum(axis=0, dtype=np.int32)
            max_acc = max(max_acc, int(np.max(np.abs(acc))))
        file_len = xqnn_v1_file_len(args.l1_size)
        log(
            f"exported {out_path} ({file_len} bytes, l1={args.l1_size}, best_val_mse={best_val:.6f}, max_|acc|={max_acc}/32767)"
        )

        if args.verify_bin:
            test_fens = [
                ("startpos", "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"),
                ("low_mat_bucket0", "4k4/9/9/9/9/9/9/4R4/9/4K4 w - - 0 1"),
            ]
            for label, fen in test_fens:
                py_cp = quantized_eval_fen(fen, l1_b_q, l1_w_q, l2_u_q, l2_t_q, l2_b_q)
                res = subprocess.run(
                    [args.verify_bin, "eval", "--evalfile", str(out_path), *fen.split()],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                m = re.search(r"\bnnue_raw=([+-]?\d+)", res.stdout)
                if m is None:
                    m = re.search(r"\bcp=(-?\d+)", res.stdout)
                assert (
                    "mode=nnue" in res.stdout and m is not None
                ), f"unexpected eval output on {label}: {res.stdout}"
                rust_cp = int(m.group(1))
                log(f"parity check {label}: python_cp={py_cp} rust_cp={rust_cp}")
                if py_cp != rust_cp:
                    print(f"warning: quantized eval parity mismatch on {label}!", file=sys.stderr)
                    return 3

        return 0
    finally:
        if log_fp is not None:
            log_fp.close()


if __name__ == "__main__":
    sys.exit(main())
