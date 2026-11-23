#!/usr/bin/env python3
"""
Fairy-Stockfish (CC0 Xiangqi NNUE) UCI distillation datagen.

Plays Fairy vs Fairy with fixed node budget (`go nodes <N>`) and randomized openings,
reusing Fairy's search `score cp` directly (zero extra eval searches) to emit:
  <fen> | <red_cp> | <red_result>

Compatible with `scripts/train_nnue_gpu.py` and `xiangqix-engine tune-nnue --data ...`.
Do NOT ship pikafish.nnue / Fairy weights as the student net — train a self-owned `.xqnn` v2 file.
"""

from __future__ import annotations

import argparse
import pathlib
import random
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple


START_FEN = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"

OPENING_SEEDS: List[List[str]] = [
    # Fairy/Pikafish xiangqi UCI ranks are 1-10 (rank = 10 - FEN row index).
    [],
    ["h3e3"],
    ["h3e3", "h10g8"],
    ["h3e3", "h10g8", "b1c3"],
    ["h3e3", "h10g8", "b1c3", "b10c8"],
    ["h3e3", "b10c8"],
    ["h3e3", "h8e8"],
    ["c4c5"],
    ["g4g5"],
    ["b3e3"],
    ["h3e3", "h10g8", "h1g3"],
    ["h3e3", "h10g8", "a1a2"],
]


_UCI_MOVE_RE = re.compile(r"^([a-i])(\d{1,2})([a-i])(\d{1,2})$")


def parse_uci(mv: str) -> Tuple[int, int, int, int]:
    # Fairy/Pikafish xiangqi ranks run 1-10, so the rank part may be two digits (e.g. "b10a8").
    m = _UCI_MOVE_RE.match(mv)
    if m is None:
        raise ValueError(mv)
    ff, fr, tf, tr = (
        ord(m.group(1)) - ord("a"),
        int(m.group(2)),
        ord(m.group(3)) - ord("a"),
        int(m.group(4)),
    )
    if not (0 <= ff < 9 and 0 <= tf < 9 and 1 <= fr <= 10 and 1 <= tr <= 10):
        raise ValueError(mv)
    return ff, fr, tf, tr


class Board:
    """Minimal Xiangqi board for FEN + UCI make_move."""

    def __init__(self) -> None:
        self.grid: List[List[Optional[str]]] = [[None] * 9 for _ in range(10)]
        self.stm = "w"
        self.halfmove = 0
        self.fullmove = 1
        self.set_fen(START_FEN)

    def set_fen(self, fen: str) -> None:
        parts = fen.split()
        rows = parts[0].split("/")
        if len(rows) != 10:
            raise ValueError(f"bad fen ranks: {fen}")
        self.grid = [[None] * 9 for _ in range(10)]
        for r, row in enumerate(rows):
            f = 0
            for ch in row:
                if ch.isdigit():
                    f += int(ch)
                else:
                    self.grid[r][f] = ch
                    f += 1
        self.stm = parts[1] if len(parts) > 1 else "w"
        self.halfmove = int(parts[4]) if len(parts) > 4 else 0
        self.fullmove = int(parts[5]) if len(parts) > 5 else 1

    def fen(self) -> str:
        rows = []
        for r in range(10):
            empty = 0
            out = []
            for f in range(9):
                p = self.grid[r][f]
                if p is None:
                    empty += 1
                else:
                    if empty:
                        out.append(str(empty))
                        empty = 0
                    out.append(p)
            if empty:
                out.append(str(empty))
            rows.append("".join(out))
        return f"{'/'.join(rows)} {self.stm} - - {self.halfmove} {self.fullmove}"

    def piece_at(self, file: int, rank: int) -> Optional[str]:
        # Fairy/Pikafish xiangqi UCI ranks are 1-10 (rank 1 = FEN bottom row, row index 9).
        return self.grid[10 - rank][file]

    def set_at(self, file: int, rank: int, piece: Optional[str]) -> None:
        self.grid[10 - rank][file] = piece

    def make_uci(self, mv: str) -> bool:
        """Applies move `mv` and returns whether it was a capture."""
        ff, fr, tf, tr = parse_uci(mv)
        piece = self.piece_at(ff, fr)
        if piece is None:
            raise ValueError(f"empty from-square for {mv} fen={self.fen()}")
        captured = self.piece_at(tf, tr)
        self.set_at(ff, fr, None)
        self.set_at(tf, tr, piece)
        if captured is not None:
            self.halfmove = 0
        else:
            self.halfmove += 1
        if self.stm == "b":
            self.fullmove += 1
        self.stm = "b" if self.stm == "w" else "w"
        return captured is not None

    def is_in_check(self, side: str) -> bool:
        """Returns True if `side` ('w' or 'b') currently has its King under attack."""
        own_king = "K" if side == "w" else "k"
        kf = -1
        kr = -1
        for rank in range(1, 11):
            for file in range(9):
                if self.piece_at(file, rank) == own_king:
                    kf, kr = file, rank
                    break
            if kf >= 0:
                break
        if kf < 0:
            return False

        enemy_rook = "r" if side == "w" else "R"
        enemy_king = "k" if side == "w" else "K"
        enemy_cannon = "c" if side == "w" else "C"
        enemy_knight = "n" if side == "w" else "N"
        enemy_pawn = "p" if side == "w" else "P"

        # Orthogonal rays: rook / flying general / cannon
        for df, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            f, r = kf + df, kr + dr
            screen = 0
            while 0 <= f < 9 and 1 <= r <= 10:
                p = self.piece_at(f, r)
                if p is not None:
                    if screen == 0:
                        if p == enemy_rook or p == enemy_king:
                            return True
                        screen = 1
                    else:
                        if p == enemy_cannon:
                            return True
                        break
                f += df
                r += dr

        # Knight jumps with blocking leg adjacent to attacking knight
        for df, dr, ldf, ldr in (
            (1, 2, 1, 1),
            (-1, 2, -1, 1),
            (1, -2, 1, -1),
            (-1, -2, -1, -1),
            (2, 1, 1, 1),
            (2, -1, 1, -1),
            (-2, 1, -1, 1),
            (-2, -1, -1, -1),
        ):
            nf, nr = kf + df, kr + dr
            if 0 <= nf < 9 and 1 <= nr <= 10:
                if self.piece_at(nf, nr) == enemy_knight and self.piece_at(kf + ldf, kr + ldr) is None:
                    return True

        # Enemy pawn attacks (forward + horizontal inside own palace / across river)
        pawn_fr = kr + 1 if side == "w" else kr - 1
        if 1 <= pawn_fr <= 10 and self.piece_at(kf, pawn_fr) == enemy_pawn:
            return True
        if (side == "w" and kr <= 5) or (side == "b" and kr >= 6):
            for df in (-1, 1):
                pf = kf + df
                if 0 <= pf < 9 and self.piece_at(pf, kr) == enemy_pawn:
                    return True

        return False


class UciEngine:
    def __init__(self, path: str, evalfile: str, hash_mb: int = 64, threads: int = 1):
        self.proc = subprocess.Popen(
            [path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdin and self.proc.stdout
        self._send("uci")
        self._wait_for("uciok")
        self._setoption("UCI_Variant", "xiangqi")
        self._setoption("Hash", str(hash_mb))
        self._setoption("Threads", str(threads))
        self._setoption("EvalFile", str(pathlib.Path(evalfile).resolve()))
        self._send("isready")
        self._wait_for("readyok")

    def _send(self, line: str) -> None:
        assert self.proc.stdin
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def _wait_for(self, token: str, timeout_s: float = 180.0) -> None:
        assert self.proc.stdout
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("engine stdout closed")
            if line.strip() == token:
                return
        raise TimeoutError(f"timeout waiting for {token!r}")

    def _setoption(self, name: str, value: str) -> None:
        self._send(f"setoption name {name} value {value}")

    def new_game(self) -> None:
        self._send("ucinewgame")
        self._send("isready")
        self._wait_for("readyok")

    def legal_moves_perft1(self, fen: str) -> List[str]:
        """Queries legal moves via Fairy/Stockfish `go perft 1`, stopping at `Nodes searched:`."""
        self._send(f"position fen {fen}")
        self._send("go perft 1")
        assert self.proc.stdout
        moves: List[str] = []
        deadline = time.time() + 15.0
        while time.time() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                break
            s = line.strip()
            if s.startswith("Nodes searched:"):
                return moves
            if ":" in s:
                mv = s.split(":", 1)[0].strip()
                if _UCI_MOVE_RE.match(mv):
                    moves.append(mv)
        return moves

    def bestmove(
        self, fen: str, nodes: int, movetime_ms: int
    ) -> Tuple[Optional[str], Optional[Tuple[str, int]]]:
        """Returns `(bestmove, (score_kind, score_val))` where `score_kind` is `'cp'` or `'mate'`."""
        self._send(f"position fen {fen}")
        if nodes > 0:
            self._send(f"go nodes {nodes}")
        else:
            self._send(f"go movetime {movetime_ms}")
        assert self.proc.stdout
        last_score: Optional[Tuple[str, int]] = None
        deadline = time.time() + max(15.0, movetime_ms / 1000.0 + 60.0)
        while time.time() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                return None, last_score
            line = line.strip()
            if line.startswith("info ") and " score " in line:
                parts = line.split()
                try:
                    idx = parts.index("score")
                    kind = parts[idx + 1]
                    if kind in ("cp", "mate"):
                        last_score = (kind, int(parts[idx + 2]))
                except (ValueError, IndexError):
                    pass
            elif line.startswith("bestmove "):
                mv = line.split()[1]
                if mv in ("(none)", "0000", "resign"):
                    return None, last_score
                return mv, last_score
        return None, last_score

    def close(self) -> None:
        try:
            self._send("quit")
        except Exception:
            pass
        try:
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


@dataclass
class Candidate:
    fen: str
    red_cp: int


def init_random_opening(eng: UciEngine, board: Board, plies: int, rng: random.Random) -> int:
    if plies <= 0:
        seed_moves = rng.choice(OPENING_SEEDS)
        for mv in seed_moves:
            board.make_uci(mv)
        return len(seed_moves)

    played = 0
    for _ in range(plies):
        moves = eng.legal_moves_perft1(board.fen())
        if not moves:
            # Restart from startpos if a bizarre walk immediately hits terminal
            board.set_fen(START_FEN)
            seed_moves = rng.choice(OPENING_SEEDS)
            for mv in seed_moves:
                board.make_uci(mv)
            return len(seed_moves)
        mv = rng.choice(moves)
        try:
            board.make_uci(mv)
            played += 1
        except ValueError:
            board.set_fen(START_FEN)
            return 0
    return played


def play_one_game(
    eng: UciEngine,
    nodes: int,
    movetime_ms: int,
    max_plies: int,
    opening_plies: int,
    max_samples: int,
    legacy_2col: bool,
    rng: random.Random,
) -> List[str]:
    eng.new_game()
    board = Board()
    opening_len = init_random_opening(eng, board, opening_plies, rng)

    candidates: List[Candidate] = []
    pos_counts: Dict[str, int] = {}
    sampled_keys: Set[str] = set()
    score_streak = 0
    last_sign = 0
    red_result = 0.5

    for ply in range(max_plies):
        if board.halfmove >= 120:
            red_result = 0.5
            break

        fen = board.fen()
        pos_key = f"{fen.split(' ', 1)[0]} {board.stm}"
        pos_counts[pos_key] = pos_counts.get(pos_key, 0) + 1
        if pos_counts[pos_key] >= 3:
            red_result = 0.5
            break

        mv, score_info = eng.bestmove(fen, nodes, movetime_ms)
        if mv is None:
            red_result = 0.0 if board.stm == "w" else 1.0
            break

        pre_stm_red = board.stm == "w"
        in_check = board.is_in_check(board.stm)
        try:
            is_capture = board.make_uci(mv)
        except ValueError:
            return []

        adj_red_cp: Optional[int] = None
        if score_info is not None:
            kind, val = score_info
            if kind == "cp":
                red_cp = val if pre_stm_red else -val
                adj_red_cp = red_cp
                total_ply = opening_len + ply
                if (
                    total_ply >= 6
                    and not is_capture
                    and not in_check
                    and abs(val) <= 1500
                    and pos_key not in sampled_keys
                ):
                    sampled_keys.add(pos_key)
                    candidates.append(Candidate(fen=fen, red_cp=red_cp))
            else:
                if val > 0:
                    adj_red_cp = 29_900 if pre_stm_red else -29_900
                elif val < 0:
                    adj_red_cp = -29_900 if pre_stm_red else 29_900

        if adj_red_cp is not None and abs(adj_red_cp) >= 1200:
            sign = 1 if adj_red_cp > 0 else -1
            if sign == last_sign:
                score_streak += 1
            else:
                last_sign = sign
                score_streak = 1
            if score_streak >= 6:
                red_result = 1.0 if sign > 0 else 0.0
                break
        else:
            score_streak = 0
            last_sign = 0
    else:
        red_result = 0.5

    if len(candidates) > max_samples > 0:
        indices = sorted(rng.sample(range(len(candidates)), max_samples))
        candidates = [candidates[i] for i in indices]

    tag = "1.0" if red_result >= 0.99 else "0.0" if red_result <= 0.01 else "0.5"
    if legacy_2col:
        return [f"{c.fen} | {tag}" for c in candidates]
    return [f"{c.fen} | {c.red_cp} | {tag}" for c in candidates]


def worker_main(
    worker_id: int,
    args: argparse.Namespace,
    games: int,
    out_path: pathlib.Path,
    file_lock: threading.Lock,
    totals: List[int],
) -> None:
    rng = random.Random(args.seed + worker_id * 9973)
    eng = UciEngine(args.engine, args.evalfile, hash_mb=args.hash, threads=1)
    pending: List[str] = []
    local_samples = 0

    def flush_pending() -> None:
        nonlocal pending
        if not pending:
            return
        chunk = "\n".join(pending) + "\n"
        with file_lock:
            with out_path.open("a", encoding="utf-8") as fp:
                fp.write(chunk)
        pending = []

    try:
        for g in range(games):
            lines = play_one_game(
                eng=eng,
                nodes=args.nodes,
                movetime_ms=args.movetime,
                max_plies=args.max_plies,
                opening_plies=args.opening_plies,
                max_samples=args.max_samples_per_game,
                legacy_2col=args.legacy_2col,
                rng=rng,
            )
            pending.extend(lines)
            local_samples += len(lines)
            if (g + 1) % 10 == 0 or g + 1 == games:
                flush_pending()
                print(
                    f"[w{worker_id}] games={g + 1}/{games} samples={local_samples}",
                    flush=True,
                )
    finally:
        flush_pending()
        eng.close()
        with file_lock:
            totals[0] += local_samples


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fairy CC0 Xiangqi teacher distillation datagen")
    p.add_argument("--engine", required=True, help="Fairy-Stockfish binary")
    p.add_argument("--evalfile", required=True, help="CC0 xiangqi .nnue path")
    p.add_argument("--games", type=int, default=100)
    p.add_argument(
        "--nodes",
        type=int,
        default=5000,
        help="Fixed node budget per move (set 0 to fall back to --movetime)",
    )
    p.add_argument("--movetime", type=int, default=80, help="Fallback movetime ms if --nodes 0")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--hash", type=int, default=64)
    p.add_argument("--max-plies", type=int, default=200)
    p.add_argument("--opening-plies", type=int, default=6)
    p.add_argument("--max-samples-per-game", type=int, default=48)
    p.add_argument("--legacy-2col", action="store_true", help="Emit legacy 2-col fen | result")
    p.add_argument("--append", action="store_true", help="Append to existing --out file")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if not pathlib.Path(args.engine).exists():
        print(f"error: engine not found: {args.engine}", file=sys.stderr)
        return 1
    if not pathlib.Path(args.evalfile).exists():
        print(f"error: evalfile not found: {args.evalfile}", file=sys.stderr)
        return 1

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not args.append:
        out.write_text("", encoding="utf-8")

    workers = max(1, args.concurrency)
    base, rem = divmod(args.games, workers)
    quotas = [base + (1 if i < rem else 0) for i in range(workers)]
    file_lock = threading.Lock()
    totals = [0]
    threads: List[threading.Thread] = []
    t0 = time.time()

    for i, n in enumerate(quotas):
        if n <= 0:
            continue
        th = threading.Thread(target=worker_main, args=(i, args, n, out, file_lock, totals))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()

    print(
        f"done: games={args.games} samples={totals[0]} nodes={args.nodes} "
        f"time={int((time.time() - t0) * 1000)}ms out={out}"
    )
    return 0 if totals[0] > 0 else 2


if __name__ == "__main__":
    sys.exit(main())
