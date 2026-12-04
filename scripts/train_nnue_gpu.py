#!/usr/bin/env python3
"""
PyTorch CUDA / MPS / CPU GPU Trainer for XiangqiX HalfKA NNUE (`.xqnn` v1, v2 & v3).

Supports:
  - `.xqnn` v1: 7560 -> L1x2 -> 8 SCReLU (`L1 in {256, 384, 512}`)
  - `.xqnn` v2: 7560 -> L1x2 -> Pairwise Clamp-Mul (>>9) -> 8x16 i8 L2 (>>6)
    -> Dual Activation (16 CReLU || 15 SCReLU >>7 || 1 Linear) -> 8x32 L3 (/8128), with STE QAT (`L1 in {384, 512}`)
  - `.xqnn` v3: `.xqnn` v2 + 8-bucket incremental PSQT + configurable `L2 in {16, 32}`
  - 3-column distillation datasets: `<fen> | <red_cp> | <red_result>`
  - 2-column outcome datasets:      `<fen> | <red_result>`
  - Chunked NumPy parsing + binary `.npz` dataset cache (`--cache`, `--base-cache`)
  - Leak-free block train/val split with train-only horizontal-flip augmentation
  - Dynamic `--teacher-scale`, `--loss-power` / `--loss-power-end`, `--legacy-prefix-weight`,
    `--ft-wd`, `--gpu-resident`, SWA & QAT

Exports checksum-verified `.xqnn` v1/v2/v3 binary weights directly loadable by `xiangqix-engine`.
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
V2_L1_SIZES = (384, 512)
V4_L1_SIZES = (128, 256, 384, 512, 768, 1024)
V2_L2_OUT = 16
V2_L3_IN = V2_L2_OUT * 2
V3_L2_SIZES = (16, 32)
V2_PW_SCALE = (255 * 255) >> 9  # 127
V2_OUT_SCALE = V2_PW_SCALE * 64  # 8128
QA = 255
QB = 64
EVAL_SCALE = 400
XQNN_MAGIC = b"XQNN"
XQNN_VERSION = 1
XQNN_VERSION_V2 = 2
XQNN_VERSION_V3 = 3
XQNN_VERSION_V4 = 4


def xqnn_v1_file_len(l1_size: int) -> int:
    return (
        36
        + (l1_size * 2)
        + (NUM_FEATURES * l1_size * 2)
        + (NUM_OUTPUT_BUCKETS * l1_size * 2) * 2
        + (NUM_OUTPUT_BUCKETS * 4)
        + 8
    )


def xqnn_v2_file_len(l1_size: int) -> int:
    return (
        36
        + (l1_size * 2)
        + (NUM_FEATURES * l1_size * 2)
        + (NUM_OUTPUT_BUCKETS * V2_L2_OUT * l1_size)
        + (NUM_OUTPUT_BUCKETS * V2_L2_OUT * 4)
        + (NUM_OUTPUT_BUCKETS * V2_L3_IN * 2)
        + (NUM_OUTPUT_BUCKETS * 4)
        + 8
    )


def xqnn_v3_file_len(l1_size: int, l2_size: int) -> int:
    return (
        36
        + (l1_size * 2)
        + (NUM_FEATURES * l1_size * 2)
        + (NUM_FEATURES * NUM_OUTPUT_BUCKETS * 2)
        + (NUM_OUTPUT_BUCKETS * l2_size * l1_size)
        + (NUM_OUTPUT_BUCKETS * l2_size * 4)
        + (NUM_OUTPUT_BUCKETS * (l2_size * 2) * 2)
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
    data_paths: List[pathlib.Path],
    cache_path: Optional[pathlib.Path],
    base_cache_path: Optional[pathlib.Path] = None,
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

    base_arrays = None
    src_desc = "epd"
    if base_cache_path is not None:
        if not base_cache_path.exists():
            raise RuntimeError(f"--base-cache does not exist: {base_cache_path}")
        with np.load(base_cache_path) as z:
            base_arrays = (
                z["us"],
                z["them"],
                z["us_flip"],
                z["them_flip"],
                z["has_flip"],
                z["ob"],
                z["stm_cp"],
                z["stm_res"],
                z["has_cp"],
            )
        src_desc = f"base:{base_cache_path}"

    if not data_paths:
        if base_arrays is None:
            raise RuntimeError("no --data files provided and no --cache / --base-cache found")
        arrays = base_arrays
    else:
        epd_arrays = parse_dataset_raw(data_paths)
        if base_arrays is not None:
            arrays = tuple(
                np.concatenate([b_arr, e_arr], axis=0) for b_arr, e_arr in zip(base_arrays, epd_arrays)
            )
            src_desc = f"{src_desc}+epd"
        else:
            arrays = epd_arrays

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
    return (*arrays, src_desc)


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
        self,
        us_idx: torch.Tensor,
        them_idx: torch.Tensor,
        buckets: torch.Tensor,
        qat: bool = False,
    ) -> torch.Tensor:
        _ = qat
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

    def clamp_weights(self) -> None:
        self.ft.weight[:NUM_FEATURES].clamp_(-120.0, 120.0)
        self.ft.weight[NUM_FEATURES].zero_()
        if self.ft_shared is not None:
            self.ft_shared.weight[:FEATURES_PER_BUCKET].clamp_(-120.0, 120.0)
            self.ft_shared.weight[FEATURES_PER_BUCKET].zero_()
        self.l1_bias.clamp_(-120.0, 120.0)
        self.l2_us.clamp_(-400.0, 400.0)
        self.l2_them.clamp_(-400.0, 400.0)


def _ste_quantize(x: torch.Tensor, scale: float) -> torch.Tensor:
    q = torch.round(x * scale) / scale
    return x + (q - x).detach()


def _c_trunc_div(num: torch.Tensor, denom: int) -> torch.Tensor:
    abs_q = torch.div(torch.abs(num), denom, rounding_mode="floor")
    return torch.where(num < 0, -abs_q, abs_q)


def _c_trunc_div_int(num: int, denom: int) -> int:
    return int(num // denom if num >= 0 else -((-num) // denom))


class HalfKaPairwiseMlpNet(nn.Module):
    """`.xqnn` v2/v3: Pairwise Clamp-Mul (>>9) -> 8xL2 i8 (>>6) -> Dual (L2 CReLU || L2-1 SCReLU >>7 || 1 Linear) -> L3 + optional PSQT (/8128)."""

    def __init__(
        self,
        use_factorizer: bool = False,
        l1_size: int = 384,
        l2_size: int = V2_L2_OUT,
        use_psqt: bool = False,
    ) -> None:
        super().__init__()
        if l1_size not in V4_L1_SIZES:
            raise ValueError(f"unsupported deep l1_size={l1_size}, expected one of {V4_L1_SIZES}")
        if l2_size not in V3_L2_SIZES:
            raise ValueError(f"unsupported deep l2_size={l2_size}, expected one of {V3_L2_SIZES}")
        self.l1_size = l1_size
        self.half = l1_size // 2
        self.l2_size = l2_size
        self.l3_in = l2_size * 2
        self.use_psqt = use_psqt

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
        self.psqt: Optional[nn.EmbeddingBag] = (
            nn.EmbeddingBag(
                NUM_FEATURES + 1,
                NUM_OUTPUT_BUCKETS,
                mode="sum",
                padding_idx=NUM_FEATURES,
            )
            if use_psqt
            else None
        )
        self.psqt_shared: Optional[nn.EmbeddingBag] = (
            nn.EmbeddingBag(
                FEATURES_PER_BUCKET + 1,
                NUM_OUTPUT_BUCKETS,
                mode="sum",
                padding_idx=FEATURES_PER_BUCKET,
            )
            if (use_psqt and use_factorizer)
            else None
        )

        self.l1_bias = nn.Parameter(torch.full((l1_size,), 0.25))
        self.l2_weight = nn.Parameter(torch.empty(NUM_OUTPUT_BUCKETS, l2_size, l1_size))
        self.l2_bias = nn.Parameter(torch.full((NUM_OUTPUT_BUCKETS, l2_size), 0.25))
        self.l3_weight = nn.Parameter(torch.empty(NUM_OUTPUT_BUCKETS, self.l3_in))
        self.l3_bias = nn.Parameter(torch.zeros(NUM_OUTPUT_BUCKETS))

        with torch.no_grad():
            if self.ft_shared is not None:
                nn.init.normal_(self.ft.weight[:NUM_FEATURES], mean=0.0, std=0.005)
                nn.init.normal_(self.ft_shared.weight[:FEATURES_PER_BUCKET], mean=0.0, std=0.01)
                self.ft_shared.weight[FEATURES_PER_BUCKET].zero_()
            else:
                nn.init.uniform_(self.ft.weight[:NUM_FEATURES], -0.06, 0.06)
            self.ft.weight[NUM_FEATURES].zero_()
            if self.psqt is not None:
                self.psqt.weight.zero_()
            if self.psqt_shared is not None:
                self.psqt_shared.weight.zero_()
            nn.init.normal_(self.l2_weight, mean=0.0, std=math.sqrt(2.0 / l1_size))
            self.l2_bias[:, l2_size - 1] = 0.0
            nn.init.normal_(self.l3_weight, mean=0.0, std=0.1)
            self.l3_weight[:, self.l3_in - 1] = 0.5

    def raw_forward(
        self,
        us_idx: torch.Tensor,
        them_idx: torch.Tensor,
        buckets: torch.Tensor,
        qat: bool = False,
    ) -> torch.Tensor:
        batch_idx = torch.arange(buckets.size(0), device=buckets.device)
        l2_m1 = self.l2_size - 1
        screlu_end = self.l3_in - 1
        l3_last = self.l3_in - 1

        if qat:
            if self.ft_shared is not None:
                w_fold = (
                    self.ft.weight[:NUM_FEATURES]
                    + self.ft_shared.weight[:FEATURES_PER_BUCKET].repeat(NUM_BUCKETS, 1)
                ).clamp(-120.0, 120.0)
            else:
                w_fold = self.ft.weight[:NUM_FEATURES].clamp(-120.0, 120.0)
            w_fold_q = _ste_quantize(w_fold, float(QA))
            w_table = torch.cat([w_fold_q, self.ft.weight.new_zeros(1, self.l1_size)], dim=0)
            b1_q = _ste_quantize(self.l1_bias.clamp(-120.0, 120.0), float(QA))
            u_acc = F.embedding_bag(us_idx, w_table, mode="sum", padding_idx=NUM_FEATURES) + b1_q
            t_acc = F.embedding_bag(them_idx, w_table, mode="sum", padding_idx=NUM_FEATURES) + b1_q

            u_c = torch.clamp(u_acc, 0.0, 1.0)
            t_c = torch.clamp(t_acc, 0.0, 1.0)
            u_pw_f = u_c[:, : self.half] * u_c[:, self.half :]
            t_pw_f = t_c[:, : self.half] * t_c[:, self.half :]

            ua_int = torch.round(u_c[:, : self.half] * QA)
            ub_int = torch.round(u_c[:, self.half :] * QA)
            ta_int = torch.round(t_c[:, : self.half] * QA)
            tb_int = torch.round(t_c[:, self.half :] * QA)
            u_pw_q = torch.floor((ua_int * ub_int) / 512.0) / float(V2_PW_SCALE)
            t_pw_q = torch.floor((ta_int * tb_int) / 512.0) / float(V2_PW_SCALE)
            pw = torch.cat(
                [u_pw_f + (u_pw_q - u_pw_f).detach(), t_pw_f + (t_pw_q - t_pw_f).detach()],
                dim=-1,
            )

            max_w2 = 127.0 / float(QB)
            w2_q = _ste_quantize(self.l2_weight.clamp(-max_w2, max_w2), float(QB))
            b2_q = _ste_quantize(self.l2_bias, float(V2_OUT_SCALE))
            z_all = F.linear(
                pw,
                w2_q.reshape(NUM_OUTPUT_BUCKETS * self.l2_size, self.l1_size),
                b2_q.reshape(NUM_OUTPUT_BUCKETS * self.l2_size),
            ).view(-1, NUM_OUTPUT_BUCKETS, self.l2_size)
            z_f = z_all[batch_idx, buckets]

            # Exact integer L2 dot product recovers bit-accurate >> 6, >> 7 and final-slot passthrough.
            z_int = torch.round(z_f * float(V2_OUT_SCALE))
            c_int = torch.clamp(torch.floor(z_int / 64.0), 0.0, float(V2_PW_SCALE))
            s_int = torch.floor((c_int[:, :l2_m1] * c_int[:, :l2_m1]) / 128.0)

            c_f = torch.clamp(z_f, 0.0, 1.0)
            s_f = c_f[:, :l2_m1].square()
            c_act = c_f + (c_int / float(V2_PW_SCALE) - c_f).detach()
            s_act = s_f + (s_int / float(V2_PW_SCALE) - s_f).detach()

            w3_q = _ste_quantize(self.l3_weight.clamp(-511.0, 511.0), float(QB))
            b3_q = _ste_quantize(self.l3_bias, float(V2_OUT_SCALE))
            w3_b = w3_q[buckets]
            z_last_i64 = z_int[:, l2_m1].to(torch.int64)
            w3_last_i64 = torch.round(w3_b[:, l3_last] * float(QB)).to(torch.int64)
            pass_q = ((z_last_i64 * w3_last_i64) >> 6).to(z_f.dtype) / float(V2_OUT_SCALE)
            pass_f = z_f[:, l2_m1] * w3_b[:, l3_last]
            pass_term = pass_f + (pass_q - pass_f).detach()

            out = (
                (torch.cat([c_act, s_act], dim=-1) * w3_b[:, :screlu_end]).sum(dim=-1)
                + pass_term
                + b3_q[buckets]
            )
            if self.psqt is not None:
                max_psqt = 32767.0 / float(V2_OUT_SCALE)
                if self.psqt_shared is not None:
                    p_fold = (
                        self.psqt.weight[:NUM_FEATURES]
                        + self.psqt_shared.weight[:FEATURES_PER_BUCKET].repeat(NUM_BUCKETS, 1)
                    ).clamp(-max_psqt, max_psqt)
                else:
                    p_fold = self.psqt.weight[:NUM_FEATURES].clamp(-max_psqt, max_psqt)
                p_fold_q = _ste_quantize(p_fold, float(V2_OUT_SCALE))
                p_table = torch.cat([p_fold_q, self.psqt.weight.new_zeros(1, NUM_OUTPUT_BUCKETS)], dim=0)
                u_p = F.embedding_bag(us_idx, p_table, mode="sum", padding_idx=NUM_FEATURES)[
                    batch_idx, buckets
                ]
                t_p = F.embedding_bag(them_idx, p_table, mode="sum", padding_idx=NUM_FEATURES)[
                    batch_idx, buckets
                ]
                psqt_f = 0.5 * (u_p - t_p)
                u_p_i64 = torch.round(u_p * float(V2_OUT_SCALE)).to(torch.int64)
                t_p_i64 = torch.round(t_p * float(V2_OUT_SCALE)).to(torch.int64)
                psqt_q = _c_trunc_div(u_p_i64 - t_p_i64, 2).to(z_f.dtype) / float(V2_OUT_SCALE)
                out = out + psqt_f + (psqt_q - psqt_f).detach()
            return out

        u_acc = self.ft(us_idx) + self.l1_bias
        t_acc = self.ft(them_idx) + self.l1_bias
        u_base = None
        t_base = None
        if self.ft_shared is not None or self.psqt_shared is not None:
            u_base = torch.where(
                us_idx < NUM_FEATURES, us_idx % FEATURES_PER_BUCKET, FEATURES_PER_BUCKET
            )
            t_base = torch.where(
                them_idx < NUM_FEATURES, them_idx % FEATURES_PER_BUCKET, FEATURES_PER_BUCKET
            )
        if self.ft_shared is not None:
            u_acc = u_acc + self.ft_shared(u_base)
            t_acc = t_acc + self.ft_shared(t_base)

        u_c = torch.clamp(u_acc, 0.0, 1.0)
        t_c = torch.clamp(t_acc, 0.0, 1.0)
        pw = torch.cat(
            [u_c[:, : self.half] * u_c[:, self.half :], t_c[:, : self.half] * t_c[:, self.half :]],
            dim=-1,
        )
        z_all = F.linear(
            pw,
            self.l2_weight.reshape(NUM_OUTPUT_BUCKETS * self.l2_size, self.l1_size),
            self.l2_bias.reshape(NUM_OUTPUT_BUCKETS * self.l2_size),
        ).view(-1, NUM_OUTPUT_BUCKETS, self.l2_size)
        z = z_all[batch_idx, buckets]
        c_act = torch.clamp(z, 0.0, 1.0)
        dual = torch.cat([c_act, c_act[:, :l2_m1].square(), z[:, l2_m1 : self.l2_size]], dim=-1)
        out = (dual * self.l3_weight[buckets]).sum(dim=-1) + self.l3_bias[buckets]
        if self.psqt is not None:
            u_p = self.psqt(us_idx)[batch_idx, buckets]
            t_p = self.psqt(them_idx)[batch_idx, buckets]
            if self.psqt_shared is not None:
                u_p = u_p + self.psqt_shared(u_base)[batch_idx, buckets]
                t_p = t_p + self.psqt_shared(t_base)[batch_idx, buckets]
            out = out + 0.5 * (u_p - t_p)
        return out

    def forward(
        self,
        us_idx: torch.Tensor,
        them_idx: torch.Tensor,
        buckets: torch.Tensor,
        qat: bool = False,
    ) -> torch.Tensor:
        return torch.sigmoid(self.raw_forward(us_idx, them_idx, buckets, qat=qat))

    def clamp_weights(self) -> None:
        self.ft.weight[:NUM_FEATURES].clamp_(-120.0, 120.0)
        self.ft.weight[NUM_FEATURES].zero_()
        if self.ft_shared is not None:
            self.ft_shared.weight[:FEATURES_PER_BUCKET].clamp_(-120.0, 120.0)
            self.ft_shared.weight[FEATURES_PER_BUCKET].zero_()
        max_psqt = 32767.0 / float(V2_OUT_SCALE)
        if self.psqt is not None:
            self.psqt.weight[:NUM_FEATURES].clamp_(-max_psqt, max_psqt)
            self.psqt.weight[NUM_FEATURES].zero_()
        if self.psqt_shared is not None:
            self.psqt_shared.weight[:FEATURES_PER_BUCKET].clamp_(-max_psqt, max_psqt)
            self.psqt_shared.weight[FEATURES_PER_BUCKET].zero_()
        self.l1_bias.clamp_(-120.0, 120.0)
        max_w2 = 127.0 / float(QB)
        self.l2_weight.clamp_(-max_w2, max_w2)
        self.l3_weight.clamp_(-511.0, 511.0)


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
    total = _c_trunc_div_int(dot, QA) + int(l2_bias_q[ob])
    return _c_trunc_div_int(total * EVAL_SCALE, QA * QB)


def export_xqnn_deep(
    model: HalfKaPairwiseMlpNet, out_path: pathlib.Path, version: int
) -> Tuple[np.ndarray, ...]:
    has_psqt = version in (XQNN_VERSION_V3, XQNN_VERSION_V4)
    with torch.no_grad():
        l1_b_f = model.l1_bias.detach().cpu().numpy().clip(-120.0, 120.0)
        l1_w_f = model.ft.weight[:NUM_FEATURES].detach().cpu().numpy()
        if model.ft_shared is not None:
            shared_w = model.ft_shared.weight[:FEATURES_PER_BUCKET].detach().cpu().numpy()
            l1_w_f = l1_w_f + np.tile(shared_w, (NUM_BUCKETS, 1))
        l1_w_f = l1_w_f.clip(-120.0, 120.0)
        max_w2 = 127.0 / float(QB)
        l2_w_f = model.l2_weight.detach().cpu().numpy().clip(-max_w2, max_w2)
        l2_b_f = model.l2_bias.detach().cpu().numpy()
        l3_w_f = model.l3_weight.detach().cpu().numpy().clip(-511.0, 511.0)
        l3_b_f = model.l3_bias.detach().cpu().numpy()
        psqt_q = None
        if has_psqt:
            assert model.psqt is not None
            max_psqt = 32767.0 / float(V2_OUT_SCALE)
            psqt_f = model.psqt.weight[:NUM_FEATURES].detach().cpu().numpy()
            if model.psqt_shared is not None:
                ps_w = model.psqt_shared.weight[:FEATURES_PER_BUCKET].detach().cpu().numpy()
                psqt_f = psqt_f + np.tile(ps_w, (NUM_BUCKETS, 1))
            psqt_q = clamp_to_i16(psqt_f.clip(-max_psqt, max_psqt) * V2_OUT_SCALE)

    l1_bias_q = clamp_to_i16(l1_b_f * QA)
    l1_weights_q = clamp_to_i16(l1_w_f * QA)
    l2_weights_q = np.clip(np.rint(l2_w_f * QB), -127, 127).astype(np.int8)
    l2_bias_q = np.rint(l2_b_f * V2_OUT_SCALE).astype("<i4")
    l3_weights_q = clamp_to_i16(l3_w_f * QB)
    l3_bias_q = np.rint(l3_b_f * V2_OUT_SCALE).astype("<i4")

    out_field = NUM_OUTPUT_BUCKETS | ((model.l2_size << 16) if has_psqt else 0)
    header = struct.pack(
        "<4s8I",
        XQNN_MAGIC,
        version,
        NUM_BUCKETS,
        NUM_FEATURES,
        model.l1_size,
        out_field,
        QA,
        QB,
        EVAL_SCALE,
    )
    payload = (
        header
        + l1_bias_q.tobytes()
        + l1_weights_q.tobytes()
        + (psqt_q.tobytes() if psqt_q is not None else b"")
        + l2_weights_q.astype("<i1").tobytes()
        + l2_bias_q.tobytes()
        + l3_weights_q.tobytes()
        + l3_bias_q.tobytes()
    )
    checksum = fnv1a_64(payload)
    blob = payload + struct.pack("<Q", checksum)
    expected_len = (
        xqnn_v3_file_len(model.l1_size, model.l2_size)
        if has_psqt
        else xqnn_v2_file_len(model.l1_size)
    )
    assert len(blob) == expected_len, f"unexpected size {len(blob)} != {expected_len}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    if has_psqt:
        assert psqt_q is not None
        return l1_bias_q, l1_weights_q, psqt_q, l2_weights_q, l2_bias_q, l3_weights_q, l3_bias_q
    return l1_bias_q, l1_weights_q, l2_weights_q, l2_bias_q, l3_weights_q, l3_bias_q


def export_xqnn_v2(model: HalfKaPairwiseMlpNet, out_path: pathlib.Path) -> Tuple[np.ndarray, ...]:
    return export_xqnn_deep(model, out_path, XQNN_VERSION_V2)


def export_xqnn_v3(model: HalfKaPairwiseMlpNet, out_path: pathlib.Path) -> Tuple[np.ndarray, ...]:
    return export_xqnn_deep(model, out_path, XQNN_VERSION_V3)


def export_xqnn_v4(model: HalfKaPairwiseMlpNet, out_path: pathlib.Path) -> Tuple[np.ndarray, ...]:
    return export_xqnn_deep(model, out_path, XQNN_VERSION_V4)


def quantized_eval_fen_deep(
    fen: str,
    l1_bias_q: np.ndarray,
    l1_weights_q: np.ndarray,
    psqt_q: Optional[np.ndarray],
    l2_weights_q: np.ndarray,
    l2_bias_q: np.ndarray,
    l3_weights_q: np.ndarray,
    l3_bias_q: np.ndarray,
) -> int:
    parsed = parse_fen_pieces(fen)
    assert parsed is not None
    stm, r_ksq, b_ksq, pieces = parsed
    uf, tf = encode_position(stm, r_ksq, b_ksq, pieces)
    ob = output_bucket_from_pieces(len(pieces))
    half = len(l1_bias_q) // 2
    l2_size = l2_weights_q.shape[1]
    l2_m1 = l2_size - 1
    l3_last = l2_size * 2 - 1

    u_acc = l1_bias_q.astype(np.int64) + l1_weights_q[uf].sum(axis=0, dtype=np.int64)
    t_acc = l1_bias_q.astype(np.int64) + l1_weights_q[tf].sum(axis=0, dtype=np.int64)
    ua = np.clip(u_acc[:half], 0, QA)
    ub = np.clip(u_acc[half:], 0, QA)
    ta = np.clip(t_acc[:half], 0, QA)
    tb = np.clip(t_acc[half:], 0, QA)
    pw = np.concatenate([(ua * ub) >> 9, (ta * tb) >> 9])

    dots = l2_bias_q[ob].astype(np.int64) + l2_weights_q[ob].astype(np.int64) @ pw
    c = np.clip(dots >> 6, 0, V2_PW_SCALE)
    s = (c[:l2_m1] * c[:l2_m1]) >> 7
    l3_w = l3_weights_q[ob].astype(np.int64)
    pass_term = (int(dots[l2_m1]) * int(l3_w[l3_last])) >> 6
    psqt_term = 0
    if psqt_q is not None:
        u_p = int(psqt_q[uf, ob].astype(np.int64).sum())
        t_p = int(psqt_q[tf, ob].astype(np.int64).sum())
        psqt_term = _c_trunc_div_int(u_p - t_p, 2)
    l3_sum = (
        int(l3_bias_q[ob])
        + int(np.sum(c * l3_w[:l2_size]))
        + int(np.sum(s * l3_w[l2_size:l3_last]))
        + pass_term
        + psqt_term
    )
    return _c_trunc_div_int(l3_sum * EVAL_SCALE, V2_OUT_SCALE)


def quantized_eval_fen_v2(
    fen: str,
    l1_bias_q: np.ndarray,
    l1_weights_q: np.ndarray,
    l2_weights_q: np.ndarray,
    l2_bias_q: np.ndarray,
    l3_weights_q: np.ndarray,
    l3_bias_q: np.ndarray,
) -> int:
    return quantized_eval_fen_deep(
        fen, l1_bias_q, l1_weights_q, None, l2_weights_q, l2_bias_q, l3_weights_q, l3_bias_q
    )


def quantized_eval_fen_v3(
    fen: str,
    l1_bias_q: np.ndarray,
    l1_weights_q: np.ndarray,
    psqt_q: np.ndarray,
    l2_weights_q: np.ndarray,
    l2_bias_q: np.ndarray,
    l3_weights_q: np.ndarray,
    l3_bias_q: np.ndarray,
) -> int:
    return quantized_eval_fen_deep(
        fen, l1_bias_q, l1_weights_q, psqt_q, l2_weights_q, l2_bias_q, l3_weights_q, l3_bias_q
    )


def evaluate_quantized_val(
    arch: str,
    q_params: Tuple[np.ndarray, ...],
    us_val: torch.Tensor,
    them_val: torch.Tensor,
    ob_val: torch.Tensor,
    yb_val: torch.Tensor,
    cp_val_np: np.ndarray,
    hcp_val_np: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> Tuple[float, Optional[float], Optional[float]]:
    n_val = len(ob_val)
    l1_b_q = q_params[0]
    l1_w_q = q_params[1]
    l1_w_pad = np.vstack([l1_w_q, np.zeros((1, l1_w_q.shape[1]), dtype=l1_w_q.dtype)])
    l1_w_t = torch.from_numpy(l1_w_pad).to(device=device, dtype=torch.float32)
    l1_b_t = torch.from_numpy(l1_b_q).to(device=device, dtype=torch.float32)

    is_deep = arch in ("v2", "v3", "v4")
    psqt_t = None
    if is_deep:
        if arch in ("v3", "v4"):
            _, _, psqt_q, l2_w_q, l2_b_q, l3_w_q, l3_b_q = q_params
            psqt_pad = np.vstack([psqt_q, np.zeros((1, NUM_OUTPUT_BUCKETS), dtype=psqt_q.dtype)])
            psqt_t = torch.from_numpy(psqt_pad).to(device=device, dtype=torch.float32)
        else:
            _, _, l2_w_q, l2_b_q, l3_w_q, l3_b_q = q_params
        l2_w_t = torch.from_numpy(l2_w_q).to(device=device, dtype=torch.float32)
        l2_b_t = torch.from_numpy(l2_b_q).to(device=device, dtype=torch.float32)
        l3_w_t = torch.from_numpy(l3_w_q).to(device=device, dtype=torch.float32)
        l3_b_t = torch.from_numpy(l3_b_q).to(device=device, dtype=torch.float32)
        half = l1_w_q.shape[1] // 2
        l2_size = l2_w_q.shape[1]
        l2_m1 = l2_size - 1
        l3_last = l2_size * 2 - 1
    else:
        _, _, l2_u_q, l2_t_q, l2_b_q = q_params
        l2_u_t = torch.from_numpy(l2_u_q).to(device=device, dtype=torch.float32)
        l2_t_t = torch.from_numpy(l2_t_q).to(device=device, dtype=torch.float32)
        l2_b_t = torch.from_numpy(l2_b_q).to(device=device, dtype=torch.float32)

    sq_sum = 0.0
    pred_cp_parts = []
    with torch.no_grad():
        for start in range(0, n_val, batch_size):
            ub = us_val[start : start + batch_size].to(device=device, dtype=torch.long)
            tb = them_val[start : start + batch_size].to(device=device, dtype=torch.long)
            obb = ob_val[start : start + batch_size].to(device=device, dtype=torch.long)
            yb = yb_val[start : start + batch_size].to(device=device)

            u_acc = F.embedding_bag(ub, l1_w_t, mode="sum", padding_idx=NUM_FEATURES) + l1_b_t
            t_acc = F.embedding_bag(tb, l1_w_t, mode="sum", padding_idx=NUM_FEATURES) + l1_b_t

            if is_deep:
                uc = torch.clamp(torch.round(u_acc), 0, QA)
                tc = torch.clamp(torch.round(t_acc), 0, QA)
                upw = torch.floor((uc[:, :half] * uc[:, half:]) / 512.0)
                tpw = torch.floor((tc[:, :half] * tc[:, half:]) / 512.0)
                pw = torch.cat([upw, tpw], dim=-1)
                batch_idx = torch.arange(obb.size(0), device=obb.device)
                dots_all = F.linear(
                    pw,
                    l2_w_t.reshape(NUM_OUTPUT_BUCKETS * l2_size, l1_w_q.shape[1]),
                    l2_b_t.reshape(NUM_OUTPUT_BUCKETS * l2_size),
                ).view(-1, NUM_OUTPUT_BUCKETS, l2_size)
                dots = dots_all[batch_idx, obb]
                dots_i64 = torch.round(dots).to(torch.int64)
                c = torch.clamp(dots_i64 >> 6, 0, V2_PW_SCALE)
                s = (c[:, :l2_m1] * c[:, :l2_m1]) >> 7
                w3_b = l3_w_t[obb].to(torch.int64)
                pass_i64 = (dots_i64[:, l2_m1] * w3_b[:, l3_last]) >> 6
                psqt_diff = 0
                if psqt_t is not None:
                    u_p = torch.round(
                        F.embedding_bag(ub, psqt_t, mode="sum", padding_idx=NUM_FEATURES)[
                            batch_idx, obb
                        ]
                    ).to(torch.int64)
                    t_p = torch.round(
                        F.embedding_bag(tb, psqt_t, mode="sum", padding_idx=NUM_FEATURES)[
                            batch_idx, obb
                        ]
                    ).to(torch.int64)
                    psqt_diff = _c_trunc_div(u_p - t_p, 2)
                l3_sum = (
                    l3_b_t[obb].to(torch.int64)
                    + (c * w3_b[:, :l2_size]).sum(dim=-1)
                    + (s * w3_b[:, l2_size:l3_last]).sum(dim=-1)
                    + pass_i64
                    + psqt_diff
                )
                pred_cp = _c_trunc_div(l3_sum * EVAL_SCALE, V2_OUT_SCALE)
            else:
                uc = torch.clamp(torch.round(u_acc), 0, QA).to(torch.int64)
                tc = torch.clamp(torch.round(t_acc), 0, QA).to(torch.int64)
                dot = (
                    (uc * uc * l2_u_t[obb].to(torch.int64)).sum(dim=-1)
                    + (tc * tc * l2_t_t[obb].to(torch.int64)).sum(dim=-1)
                )
                total = _c_trunc_div(dot, QA) + torch.round(l2_b_t[obb]).to(torch.int64)
                pred_cp = _c_trunc_div(total * EVAL_SCALE, QA * QB)

            pred_wdl = torch.sigmoid(pred_cp.to(torch.float32) / float(EVAL_SCALE))
            sq_sum += float(F.mse_loss(pred_wdl, yb, reduction="sum").item())
            pred_cp_parts.append(pred_cp.cpu().numpy())

    pred_cp_np = np.concatenate(pred_cp_parts, axis=0).astype(np.float64)
    gt_cp_np = cp_val_np.astype(np.float64)

    def pearson_range(lo: float, hi: float) -> Optional[float]:
        mask = hcp_val_np & (np.abs(gt_cp_np) >= lo) & (np.abs(gt_cp_np) < hi)
        if int(np.sum(mask)) < 3:
            return None
        x = gt_cp_np[mask]
        y = pred_cp_np[mask]
        if float(np.std(x)) < 1e-9 or float(np.std(y)) < 1e-9:
            return None
        return float(np.corrcoef(x, y)[0, 1])

    return sq_sum / n_val, pearson_range(1.0, 50.0), pearson_range(50.0, 200.0)


def select_device(req: str) -> torch.device:
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="XiangqiX .xqnn v1/v2/v3 HalfKA PyTorch GPU trainer")
    p.add_argument("--data", nargs="*", default=[], help="One or more EPD dataset files")
    p.add_argument("--cache", default="", help="Optional .npz cache path (load if exists, else build)")
    p.add_argument(
        "--base-cache",
        default="",
        help="Optional existing .npz cache merged with new --data EPD shards when --cache is absent",
    )
    p.add_argument("--out", required=True, help="Output .xqnn file path")
    p.add_argument(
        "--arch",
        choices=["v1", "v2", "v3", "v4"],
        default="v1",
        help="Network head architecture: v1 (SCReLU), v2 (Pairwise + i8 Dual MLP), v3 (v2 + PSQT + L2∈{16,32}), or v4 (unified L1∈{128..1024} + PSQT + L2∈{16,32})",
    )
    p.add_argument(
        "--l1-size",
        type=int,
        default=L1_SIZE,
        choices=list(V4_L1_SIZES),
        help="Hidden accumulator width L1 per perspective (256/384/512 for v1; 384/512 for v2/v3; 128/256/384/512/768/1024 for v4)",
    )
    p.add_argument(
        "--l2-size",
        type=int,
        default=V2_L2_OUT,
        choices=list(V3_L2_SIZES),
        help="Deep L2 width for --arch v3/v4 (16 or 32; must be 16 for --arch v2)",
    )
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument(
        "--qat-epochs",
        type=int,
        default=0,
        help="For --arch v2/v3, enable integer-exact STE QAT during the final N epochs",
    )
    p.add_argument("--batch-size", type=int, default=16384)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument(
        "--ft-wd",
        type=float,
        default=-1.0,
        help="Optional separate weight decay for EmbeddingBag ft/psqt layers (<0 uses --weight-decay)",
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
        help="Initial exponent p in |pred - target|^p loss (2.0 = standard MSE)",
    )
    p.add_argument(
        "--loss-power-end",
        type=float,
        default=-1.0,
        help="Optional final loss exponent annealed linearly from --loss-power (<0 keeps constant)",
    )
    p.add_argument(
        "--legacy-prefix-weight",
        default="",
        help="Optional N_RAW:WEIGHT multiplier downweighting the first N_RAW raw rows (e.g. 15205096:0.5)",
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
    if args.arch == "v2" and args.l2_size != V2_L2_OUT:
        raise ValueError(f"--arch v2 requires --l2-size {V2_L2_OUT}, got {args.l2_size}")
    if args.arch == "v1" and args.l1_size not in SUPPORTED_L1_SIZES:
        raise ValueError(f"--arch v1 requires --l1-size in {SUPPORTED_L1_SIZES}, got {args.l1_size}")
    if args.arch in ("v2", "v3") and args.l1_size not in V2_L1_SIZES:
        raise ValueError(f"--arch {args.arch} requires --l1-size in {V2_L1_SIZES}, got {args.l1_size}")
    legacy_prefix_n = 0
    legacy_prefix_weight = 1.0
    if args.legacy_prefix_weight:
        parts = args.legacy_prefix_weight.split(":", 1)
        if len(parts) != 2:
            raise ValueError(
                f"invalid --legacy-prefix-weight '{args.legacy_prefix_weight}', expected N:W"
            )
        legacy_prefix_n = int(parts[0])
        legacy_prefix_weight = float(parts[1])
        if legacy_prefix_n < 0 or legacy_prefix_weight < 0.0:
            raise ValueError(f"invalid --legacy-prefix-weight values: {args.legacy_prefix_weight}")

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
        base_cache_path = pathlib.Path(args.base_cache) if args.base_cache else None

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
        ) = load_or_cache_raw(data_paths, cache_path, base_cache_path)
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
        cp_val_np = stm_cp_raw[val_mask]
        res_val_np = stm_res_raw[val_mask]
        hcp_val_np = has_cp_raw[val_mask]

        w_raw: Optional[np.ndarray] = None
        if args.legacy_prefix_weight:
            w_raw = np.ones(n, dtype=np.float32)
            if legacy_prefix_n > 0:
                w_raw[: min(legacy_prefix_n, n)] = legacy_prefix_weight

        if args.augment_hflip:
            flip_mask = train_mask & has_flip_raw
            us_train_np = np.concatenate([us_raw[train_mask], us_flip[flip_mask]], axis=0)
            them_train_np = np.concatenate([them_raw[train_mask], them_flip[flip_mask]], axis=0)
            ob_train_np = np.concatenate([ob_raw[train_mask], ob_raw[flip_mask]], axis=0)
            wdl_train_np = np.concatenate([wdl_raw[train_mask], wdl_raw[flip_mask]], axis=0)
            res_train_np = np.concatenate([stm_res_raw[train_mask], stm_res_raw[flip_mask]], axis=0)
            hcp_train_np = np.concatenate([has_cp_raw[train_mask], has_cp_raw[flip_mask]], axis=0)
            w_train_np = (
                np.concatenate([w_raw[train_mask], w_raw[flip_mask]], axis=0)
                if w_raw is not None
                else None
            )
        else:
            us_train_np = us_raw[train_mask]
            them_train_np = them_raw[train_mask]
            ob_train_np = ob_raw[train_mask]
            wdl_train_np = wdl_raw[train_mask]
            res_train_np = stm_res_raw[train_mask]
            hcp_train_np = has_cp_raw[train_mask]
            w_train_np = w_raw[train_mask] if w_raw is not None else None

        if w_train_np is not None:
            w_mean = float(np.mean(w_train_np, dtype=np.float64))
            if w_mean > 0.0:
                w_train_np = (w_train_np / w_mean).astype(np.float32)

        sample_check = us_train_np[: min(4096, len(us_train_np))].copy()
        del us_raw, them_raw, us_flip, them_flip, has_flip_raw, ob_raw, stm_cp_raw, stm_res_raw, has_cp_raw, wdl_raw, w_raw

        train_n = len(ob_train_np)
        loss_p_desc = (
            f"{args.loss_power}->{args.loss_power_end}"
            if args.loss_power_end >= 0.0
            else f"{args.loss_power}"
        )
        legacy_w_desc = args.legacy_prefix_weight if args.legacy_prefix_weight else "uniform"
        log(
            f"loaded raw={n:,} train={train_n:,} val={val_n:,} source={src_tag} "
            f"in {time.time() - t0:.2f}s (device={device}, arch={args.arch}, l1={args.l1_size}, "
            f"l2={args.l2_size}, qat={args.qat_epochs}, ts={args.teacher_scale}, loss_p={loss_p_desc}, "
            f"legacy_w={legacy_w_desc}, gpu_res={args.gpu_resident}, factorizer={args.factorizer}, swa={args.swa_epochs})"
        )

        us_train = torch.from_numpy(us_train_np)
        them_train = torch.from_numpy(them_train_np)
        ob_train = torch.from_numpy(ob_train_np)
        wdl_train = torch.from_numpy(wdl_train_np)
        res_train = torch.from_numpy(res_train_np)
        has_cp_train = torch.from_numpy(hcp_train_np)
        sample_w_train = torch.from_numpy(w_train_np) if w_train_np is not None else None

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
            if sample_w_train is not None:
                sample_w_train = sample_w_train.to(device)
            if val_n > 0 and us_val is not None:
                us_val = us_val.to(device)
                them_val = them_val.to(device)
                ob_val = ob_val.to(device)
                wdl_val = wdl_val.to(device)
                res_val = res_val.to(device)
                has_cp_val = has_cp_val.to(device)

        if args.arch in ("v2", "v3", "v4"):
            model: nn.Module = HalfKaPairwiseMlpNet(
                use_factorizer=args.factorizer,
                l1_size=args.l1_size,
                l2_size=args.l2_size,
                use_psqt=(args.arch in ("v3", "v4")),
            ).to(device)
        else:
            model = HalfKaScreluNet(use_factorizer=args.factorizer, l1_size=args.l1_size).to(device)
        if args.resume:
            try:
                state = torch.load(args.resume, map_location="cpu", weights_only=True)
            except TypeError:
                state = torch.load(args.resume, map_location="cpu")
            model.load_state_dict(state)
            log(f"resumed weights from {args.resume}")

        if args.ft_wd >= 0.0:
            ft_prefixes = ("ft.", "ft_shared.")
            ft_params = [
                p
                for name, p in model.named_parameters()
                if name.startswith(ft_prefixes)
            ]
            other_params = [
                p
                for name, p in model.named_parameters()
                if not name.startswith(ft_prefixes)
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

        def eval_val_mse(use_qat: bool = False) -> Optional[float]:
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
                        F.mse_loss(model(ub, tb, obb, qat=use_qat), yb, reduction="sum").item()
                    )
            return val_loss_sum / val_n

        swa_sum: Optional[dict[str, torch.Tensor]] = None
        swa_count = 0
        qat_start_epoch = (
            args.epochs - args.qat_epochs + 1
            if (args.arch in ("v2", "v3", "v4") and args.qat_epochs > 0)
            else args.epochs + 1
        )
        final_qat = False

        for epoch in range(1, args.epochs + 1):
            use_qat = epoch >= qat_start_epoch
            if epoch == qat_start_epoch:
                best_val = float("inf")
                swa_sum = None
                swa_count = 0
                log(f"entering QAT STE phase at epoch {epoch}/{args.epochs}")
            final_qat = use_qat

            frac = (epoch - 1) / (args.epochs - 1) if args.epochs > 1 else 0.0
            lam_t = (
                args.lam + frac * (args.lambda_end - args.lam)
                if args.lambda_end >= 0.0 and args.epochs > 1
                else args.lam
            )
            p_t = (
                args.loss_power + frac * (args.loss_power_end - args.loss_power)
                if args.loss_power_end >= 0.0 and args.epochs > 1
                else args.loss_power
            )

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
                pred = model(ub, tb, obb, qat=use_qat)
                diff = torch.abs(pred - yb)
                per_sample = diff.square() if p_t == 2.0 else diff.pow(p_t)
                if bucket_w is not None and sample_w_train is not None:
                    sw_b = sample_w_train[b].to(device=device, non_blocking=True)
                    loss = (per_sample * bucket_w[obb] * sw_b).mean()
                elif bucket_w is not None:
                    loss = (per_sample * bucket_w[obb]).mean()
                elif sample_w_train is not None:
                    sw_b = sample_w_train[b].to(device=device, non_blocking=True)
                    loss = (per_sample * sw_b).mean()
                else:
                    loss = per_sample.mean()
                loss.backward()
                optimizer.step()

                with torch.no_grad():
                    model.clamp_weights()

                train_loss_sum += float(loss.item()) * len(b)
                steps += len(b)

            scheduler.step()
            train_loss = train_loss_sum / max(1, steps)

            measured_val = eval_val_mse(use_qat=use_qat)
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

            if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs or epoch == qat_start_epoch:
                log(
                    f"epoch {epoch:3d}/{args.epochs} qat={int(use_qat)} lr={scheduler.get_last_lr()[0]:.6f} "
                    f"lam={lam_t:.2f} p={p_t:.2f} train_loss={train_loss:.6f} val_mse={val_mse:.6f}"
                )

        if swa_sum is not None and swa_count > 0:
            swa_state = {k: (v / swa_count).to(best_state[k].dtype) for k, v in swa_sum.items()}
            model.load_state_dict(swa_state)
            swa_val = eval_val_mse(use_qat=final_qat)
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
        if args.arch == "v4":
            q_params = export_xqnn_v4(model, out_path)
            file_len = xqnn_v3_file_len(args.l1_size, args.l2_size)
        elif args.arch == "v3":
            q_params = export_xqnn_v3(model, out_path)
            file_len = xqnn_v3_file_len(args.l1_size, args.l2_size)
        elif args.arch == "v2":
            q_params = export_xqnn_v2(model, out_path)
            file_len = xqnn_v2_file_len(args.l1_size)
        else:
            q_params = export_xqnn_v1(model, out_path)
            file_len = xqnn_v1_file_len(args.l1_size)
        l1_b_q, l1_w_q = q_params[0], q_params[1]

        if val_n > 0 and us_val is not None and ob_val is not None and wdl_val is not None and res_val is not None and has_cp_val is not None:
            model.eval()
            val_b_sum = np.zeros(NUM_OUTPUT_BUCKETS, dtype=np.float64)
            val_b_cnt = np.zeros(NUM_OUTPUT_BUCKETS, dtype=np.int64)
            yb_chunks = []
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
                    yb_chunks.append(yb)
                    sq_err = (model(ub, tb, obb, qat=final_qat) - yb).square()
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

            yb_all = torch.cat(yb_chunks, dim=0)
            q_val_mse, r_1_50, r_50_200 = evaluate_quantized_val(
                args.arch,
                q_params,
                us_val,
                them_val,
                ob_val,
                yb_all,
                cp_val_np,
                hcp_val_np,
                args.batch_size,
                device,
            )
            r1_s = f"{r_1_50:.5f}" if r_1_50 is not None else "n/a"
            r2_s = f"{r_50_200:.5f}" if r_50_200 is not None else "n/a"
            log(
                f"quant_val_summary: quant_val_mse={q_val_mse:.6f} "
                f"pearson_r[1,50)={r1_s} pearson_r[50,200)={r2_s}"
            )

        max_acc = 0
        for row in sample_check:
            feats = row[row < NUM_FEATURES]
            acc = l1_b_q.astype(np.int32) + l1_w_q[feats].sum(axis=0, dtype=np.int32)
            max_acc = max(max_acc, int(np.max(np.abs(acc))))
        log(
            f"exported {out_path} ({file_len} bytes, arch={args.arch}, l1={args.l1_size}, "
            f"l2={args.l2_size}, best_val_mse={best_val:.6f}, max_|acc|={max_acc}/32767)"
        )

        if args.verify_bin:
            test_fens = [
                ("b0_pc3", "4k4/9/9/9/9/9/9/4R4/9/4K4 w - - 0 1"),
                ("b1_pc6", "3ak4/9/4b4/9/9/9/4P4/4R4/9/4K4 w - - 0 1"),
                ("b2_pc10", "3ak4/9/4b4/2p1p4/9/4P4/4N4/4C4/4R4/4K4 w - - 0 1"),
                ("b3_pc14", "3ak4/4a4/4b4/p1p1p4/9/P1P1P4/4N4/4C4/4R4/4K4 w - - 0 1"),
                ("b4_pc18", "3aka3/9/1c2b4/p1p1p1p2/9/P1P1P1P2/9/1C2N4/4R4/3AK4 w - - 0 1"),
                ("b5_pc22", "2bakab2/9/1c5c1/p1p1p1p1p/9/P1P1P1P1P/9/1C5C1/9/2BAK4 w - - 0 1"),
                ("b6_pc26", "1rbakab2/9/1cn4c1/p1p1p1p1p/9/P1P1P1P1P/9/1CN4C1/9/1RBAK4 w - - 0 1"),
                ("b7_pc32", "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"),
            ]
            for label, fen in test_fens:
                if args.arch in ("v3", "v4"):
                    py_cp = quantized_eval_fen_v3(fen, *q_params)
                elif args.arch == "v2":
                    py_cp = quantized_eval_fen_v2(fen, *q_params)
                else:
                    py_cp = quantized_eval_fen(fen, *q_params)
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
