#!/usr/bin/env python3
"""
PyTorch CUDA / MPS / CPU GPU Trainer for XiangqiX `.xqnn` v1 HalfKA SCReLU NNUE
(`7560 -> 256x2 -> 8`, 6 king buckets with horizontal symmetry × 8 piece-count output buckets).

Supports:
  - 3-column distillation datasets: `<fen> | <red_cp> | <red_result>`
  - 2-column outcome datasets:      `<fen> | <red_result>`
  - Optional two-stage λ annealing (`--lambda` -> `--lambda-end`)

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
from typing import List, Optional, Tuple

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
QA = 255
QB = 64
EVAL_SCALE = 400
XQNN_MAGIC = b"XQNN"
XQNN_VERSION = 1
XQNN_V1_FILE_LEN = 3_879_500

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


def parse_dataset(
    paths: List[pathlib.Path], eval_scale: float, augment_hflip: bool
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    us_rows: List[List[int]] = []
    them_rows: List[List[int]] = []
    buckets: List[int] = []
    teacher_wdls: List[float] = []
    stm_results: List[float] = []
    has_cp_flags: List[bool] = []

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
                        teacher_wdl = 1.0 / (
                            1.0 + math.exp(-max(-20.0, min(20.0, stm_cp / eval_scale)))
                        )
                        has_cp = True
                    else:
                        red_res = float(cols[1])
                        stm_res = red_res if stm == 0 else (1.0 - red_res)
                        teacher_wdl = stm_res
                        has_cp = False
                except ValueError:
                    continue

                ob = output_bucket_from_pieces(len(pieces))
                uf, tf = encode_position(stm, r_ksq, b_ksq, pieces)
                us_rows.append(uf)
                them_rows.append(tf)
                buckets.append(ob)
                teacher_wdls.append(teacher_wdl)
                stm_results.append(stm_res)
                has_cp_flags.append(has_cp)

                if augment_hflip:
                    flipped_pieces = [(pc, flip_horizontal(sq)) for pc, sq in pieces]
                    f_uf, f_tf = encode_position(
                        stm, flip_horizontal(r_ksq), flip_horizontal(b_ksq), flipped_pieces
                    )
                    if f_uf != uf or f_tf != tf:
                        us_rows.append(f_uf)
                        them_rows.append(f_tf)
                        buckets.append(ob)
                        teacher_wdls.append(teacher_wdl)
                        stm_results.append(stm_res)
                        has_cp_flags.append(has_cp)

    n = len(buckets)
    if n == 0:
        raise RuntimeError("no valid samples loaded")

    us_arr = np.full((n, 32), NUM_FEATURES, dtype=np.uint16)
    them_arr = np.full((n, 32), NUM_FEATURES, dtype=np.uint16)
    for i, (u, t) in enumerate(zip(us_rows, them_rows)):
        us_arr[i, : len(u)] = u
        them_arr[i, : len(t)] = t

    return (
        us_arr,
        them_arr,
        np.asarray(buckets, dtype=np.uint8),
        np.asarray(teacher_wdls, dtype=np.float32),
        np.asarray(stm_results, dtype=np.float32),
        np.asarray(has_cp_flags, dtype=np.bool_),
    )


class HalfKaScreluNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ft = nn.EmbeddingBag(NUM_FEATURES + 1, L1_SIZE, mode="sum", padding_idx=NUM_FEATURES)
        self.l1_bias = nn.Parameter(torch.zeros(L1_SIZE))
        self.l2_us = nn.Parameter(torch.empty(NUM_OUTPUT_BUCKETS, L1_SIZE))
        self.l2_them = nn.Parameter(torch.empty(NUM_OUTPUT_BUCKETS, L1_SIZE))
        self.l2_bias = nn.Parameter(torch.zeros(NUM_OUTPUT_BUCKETS))

        with torch.no_grad():
            nn.init.uniform_(self.ft.weight[:NUM_FEATURES], -0.08, 0.08)
            self.ft.weight[NUM_FEATURES].zero_()
            nn.init.uniform_(self.l2_us, -0.08, 0.08)
            nn.init.uniform_(self.l2_them, -0.08, 0.08)

    def forward(
        self, us_idx: torch.Tensor, them_idx: torch.Tensor, buckets: torch.Tensor
    ) -> torch.Tensor:
        u_acc = self.ft(us_idx) + self.l1_bias
        t_acc = self.ft(them_idx) + self.l1_bias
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
        l1_w_f = model.ft.weight[:NUM_FEATURES].detach().cpu().numpy().clip(-120.0, 120.0)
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
        L1_SIZE,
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
    assert len(blob) == XQNN_V1_FILE_LEN, f"unexpected size {len(blob)}"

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
    p.add_argument("--data", nargs="+", required=True, help="One or more EPD dataset files")
    p.add_argument("--out", required=True, help="Output .xqnn v1 file path")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=16384)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--lambda", dest="lam", type=float, default=0.75, help="Initial teacher WDL mix")
    p.add_argument(
        "--lambda-end",
        type=float,
        default=-1.0,
        help="Optional cosine/linear target λ at final epoch (negative keeps constant --lambda)",
    )
    p.add_argument(
        "--balance-buckets",
        action="store_true",
        help="Inverse-frequency sqrt-damped loss weighting across output buckets",
    )
    p.add_argument("--val-split", type=float, default=0.05)
    p.add_argument("--augment-hflip", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--verify-bin", default="", help="Optional xiangqix-engine binary for eval parity")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = select_device(args.device)

    data_paths = [pathlib.Path(d) for d in args.data]
    t0 = time.time()
    us_np, them_np, ob_np, wdl_np, res_np, has_cp_np = parse_dataset(
        data_paths, float(EVAL_SCALE), args.augment_hflip
    )
    n = len(ob_np)
    print(f"loaded {n:,} samples in {time.time() - t0:.2f}s (device={device})", flush=True)

    perm = np.random.permutation(n)
    val_n = min(max(int(n * args.val_split), 1), max(n // 5, 1)) if n >= 20 else 0
    val_idx = perm[:val_n]
    train_idx = perm[val_n:]

    us_train = torch.from_numpy(us_np[train_idx].astype(np.int32))
    them_train = torch.from_numpy(them_np[train_idx].astype(np.int32))
    ob_train = torch.from_numpy(ob_np[train_idx])
    wdl_train = torch.from_numpy(wdl_np[train_idx])
    res_train = torch.from_numpy(res_np[train_idx])
    has_cp_train = torch.from_numpy(has_cp_np[train_idx])

    us_val = torch.from_numpy(us_np[val_idx].astype(np.int32)) if val_n > 0 else None
    them_val = torch.from_numpy(them_np[val_idx].astype(np.int32)) if val_n > 0 else None
    ob_val = torch.from_numpy(ob_np[val_idx]) if val_n > 0 else None
    wdl_val = torch.from_numpy(wdl_np[val_idx]) if val_n > 0 else None
    res_val = torch.from_numpy(res_np[val_idx]) if val_n > 0 else None
    has_cp_val = torch.from_numpy(has_cp_np[val_idx]) if val_n > 0 else None

    model = HalfKaScreluNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.02
    )

    lam_eval = args.lambda_end if args.lambda_end >= 0.0 else args.lam
    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_n = len(ob_train)

    # Optional inverse-frequency output-bucket loss weighting (sqrt-damped):
    # rare output buckets (e.g. low material) otherwise contribute almost
    # nothing to their l2 layer's gradient at this data scale.
    bucket_w = None
    if args.balance_buckets:
        cnt = torch.bincount(ob_train, minlength=NUM_OUTPUT_BUCKETS).float().clamp(min=1.0)
        w_b = (train_n / (NUM_OUTPUT_BUCKETS * cnt)) ** 0.5
        bucket_w = (w_b / w_b.mean()).to(device=device)

    for epoch in range(1, args.epochs + 1):
        if args.lambda_end >= 0.0 and args.epochs > 1:
            frac = (epoch - 1) / (args.epochs - 1)
            lam_t = args.lam + frac * (args.lambda_end - args.lam)
        else:
            lam_t = args.lam

        model.train()
        order = torch.randperm(train_n)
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
            if bucket_w is not None:
                wb = bucket_w[obb]
                loss = ((pred - yb) ** 2 * wb).mean()
            else:
                loss = F.mse_loss(pred, yb)
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                model.ft.weight[:NUM_FEATURES].clamp_(-120.0, 120.0)
                model.ft.weight[NUM_FEATURES].zero_()
                model.l1_bias.clamp_(-120.0, 120.0)
                model.l2_us.clamp_(-400.0, 400.0)
                model.l2_them.clamp_(-400.0, 400.0)

            train_loss_sum += float(loss.item()) * len(b)
            steps += len(b)

        scheduler.step()
        train_mse = train_loss_sum / max(1, steps)

        val_mse = train_mse
        if (
            val_n > 0
            and us_val is not None
            and them_val is not None
            and ob_val is not None
            and wdl_val is not None
            and res_val is not None
            and has_cp_val is not None
        ):
            model.eval()
            val_loss_sum = 0.0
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
                    val_loss_sum += float(F.mse_loss(model(ub, tb, obb), yb, reduction="sum").item())
            val_mse = val_loss_sum / val_n

        if val_mse <= best_val:
            best_val = val_mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"epoch {epoch:3d}/{args.epochs} lr={scheduler.get_last_lr()[0]:.6f} "
                f"lam={lam_t:.2f} train_mse={train_mse:.6f} val_mse={val_mse:.6f}",
                flush=True,
            )

    model.load_state_dict(best_state)
    out_path = pathlib.Path(args.out)
    q_params = export_xqnn_v1(model, out_path)
    l1_b_q, l1_w_q, l2_u_q, l2_t_q, l2_b_q = q_params

    sample_check = us_np[: min(4096, n)]
    max_acc = 0
    for row in sample_check:
        feats = row[row < NUM_FEATURES]
        acc = l1_b_q.astype(np.int32) + l1_w_q[feats].sum(axis=0, dtype=np.int32)
        max_acc = max(max_acc, int(np.max(np.abs(acc))))
    print(
        f"exported {out_path} ({XQNN_V1_FILE_LEN} bytes, best_val_mse={best_val:.6f}, max_|acc|={max_acc}/32767)",
        flush=True,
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
            print(f"parity check {label}: python_cp={py_cp} rust_cp={rust_cp}", flush=True)
            if py_cp != rust_cp:
                print(f"warning: quantized eval parity mismatch on {label}!", file=sys.stderr)
                return 3

    return 0


if __name__ == "__main__":
    sys.exit(main())
