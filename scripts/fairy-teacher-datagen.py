#!/usr/bin/env python3
"""
Fairy-Stockfish (CC0 Xiangqi NNUE) UCI teacher datagen.

Plays Fairy vs Fairy and writes:
  <fen> | <red_result>

Compatible with `xiangqix-engine tune-nnue --data ...`.

Use Fairy as a subprocess with the CC0 Xiangqi .nnue. Do NOT ship
pikafish.nnue / Fairy weights as the student net — train .xqnn instead.
"""

from __future__ import annotations

import argparse
import pathlib
import random
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple


START_FEN = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"

OPENING_SEEDS: List[List[str]] = [
    [],
    ["h2e2"],
    ["h2e2", "h9g7"],
    ["h2e2", "h9g7", "b0c2"],
    ["h2e2", "h9g7", "b0c2", "b9c7"],
    ["h2e2", "b9c7"],
    ["h2e2", "h7e7"],
    ["c3c4"],
    ["g3g4"],
    ["b2e2"],
    ["h2e2", "h9g7", "h0g2"],
    ["h2e2", "h9g7", "a0a1"],
]


def parse_uci(mv: str) -> Tuple[int, int, int, int]:
    if len(mv) < 4:
        raise ValueError(mv)
    return ord(mv[0]) - ord("a"), int(mv[1]), ord(mv[2]) - ord("a"), int(mv[3])


class Board:
    """Minimal Xiangqi board for FEN + UCI make_move (no legality checks)."""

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
        return self.grid[9 - rank][file]

    def set_at(self, file: int, rank: int, piece: Optional[str]) -> None:
        self.grid[9 - rank][file] = piece

    def make_uci(self, mv: str) -> None:
        ff, fr, tf, tr = parse_uci(mv)
        piece = self.piece_at(ff, fr)
        if piece is None:
            raise ValueError(f"empty from-square for {mv} fen={self.fen()}")
        captured = self.piece_at(tf, tr)
        self.set_at(ff, fr, None)
        self.set_at(tf, tr, piece)
        self.halfmove = 0 if captured is not None else self.halfmove + 1
        if self.stm == "b":
            self.fullmove += 1
        self.stm = "b" if self.stm == "w" else "w"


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

    def bestmove(self, fen: str, movetime_ms: int) -> Tuple[Optional[str], Optional[int]]:
        self._send(f"position fen {fen}")
        self._send(f"go movetime {movetime_ms}")
        assert self.proc.stdout
        score_cp: Optional[int] = None
        deadline = time.time() + max(8.0, movetime_ms / 1000.0 + 60.0)
        while time.time() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                return None, score_cp
            line = line.strip()
            if line.startswith("info ") and " score cp " in line:
                parts = line.split()
                try:
                    score_cp = int(parts[parts.index("cp") + 1])
                except (ValueError, IndexError):
                    pass
            if line.startswith("bestmove "):
                mv = line.split()[1]
                if mv in ("(none)", "0000", "resign"):
                    return None, score_cp
                return mv, score_cp
        return None, score_cp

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
class Sample:
    fen: str
    red_result: str


def play_one_game(
    eng: UciEngine, movetime_ms: int, max_plies: int, rng: random.Random
) -> List[Sample]:
    eng.new_game()
    board = Board()
    for mv in rng.choice(OPENING_SEEDS):
        board.make_uci(mv)

    candidates: List[str] = []
    score_streak = 0
    last_sign = 0
    red_result = 0.5

    for ply in range(max_plies):
        fen = board.fen()
        mv, score_cp = eng.bestmove(fen, movetime_ms)
        if mv is None:
            red_result = 0.0 if board.stm == "w" else 1.0
            break

        quiet = score_cp is None or abs(score_cp) < 700
        if ply >= 4 and quiet:
            candidates.append(fen)

        try:
            board.make_uci(mv)
        except ValueError:
            return []

        if score_cp is not None:
            pre_stm_was_white = board.stm == "b"
            red_cp = score_cp if pre_stm_was_white else -score_cp
            if abs(red_cp) >= 900:
                sign = 1 if red_cp > 0 else -1
                if sign == last_sign:
                    score_streak += 1
                else:
                    last_sign = sign
                    score_streak = 1
                if score_streak >= 8:
                    red_result = 1.0 if sign > 0 else 0.0
                    break
            else:
                score_streak = 0
                last_sign = 0
    else:
        red_result = 0.5

    tag = "1.0" if red_result >= 0.99 else "0.0" if red_result <= 0.01 else "0.5"
    return [Sample(fen=f, red_result=tag) for f in candidates]


def worker_main(
    worker_id: int,
    args: argparse.Namespace,
    games: int,
    out_lines: List[str],
    lock: threading.Lock,
) -> None:
    rng = random.Random(args.seed + worker_id * 9973)
    eng = UciEngine(args.engine, args.evalfile, hash_mb=args.hash, threads=1)
    local: List[str] = []
    try:
        for g in range(games):
            for s in play_one_game(eng, args.movetime, args.max_plies, rng):
                local.append(f"{s.fen} | {s.red_result}")
            if (g + 1) % 5 == 0 or g + 1 == games:
                print(
                    f"[w{worker_id}] games={g + 1}/{games} samples={len(local)}",
                    flush=True,
                )
    finally:
        eng.close()
    with lock:
        out_lines.extend(local)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fairy CC0 Xiangqi teacher datagen")
    p.add_argument("--engine", required=True, help="Fairy-Stockfish binary")
    p.add_argument("--evalfile", required=True, help="CC0 xiangqi .nnue path")
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--movetime", type=int, default=80)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--hash", type=int, default=64)
    p.add_argument("--max-plies", type=int, default=180)
    p.add_argument("--opening-plies", type=int, default=6, help="CLI compat (seeds used)")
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

    workers = max(1, args.concurrency)
    base, rem = divmod(args.games, workers)
    quotas = [base + (1 if i < rem else 0) for i in range(workers)]
    out_lines: List[str] = []
    lock = threading.Lock()
    threads: List[threading.Thread] = []
    t0 = time.time()
    for i, n in enumerate(quotas):
        if n <= 0:
            continue
        th = threading.Thread(target=worker_main, args=(i, args, n, out_lines, lock))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(out_lines)
    out.write_text(text + ("\n" if text else ""), encoding="utf-8")
    print(
        f"done: games={args.games} samples={len(out_lines)} "
        f"time={int((time.time() - t0) * 1000)}ms out={out}"
    )
    return 0 if out_lines else 2


if __name__ == "__main__":
    sys.exit(main())
