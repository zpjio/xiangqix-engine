#!/usr/bin/env python3
"""
Filter classical / annotated Xiangqi EPD samples with a Fairy (CC0) teacher.

Input / output line format (same as tune-nnue):
  <fen> | <red_result>

Keeps positions that look training-friendly:
  - teacher |cp| within [min_abs_cp, max_abs_cp]
  - optional agreement between teacher eval direction and game result
  - optional FEN dedupe (clock fields stripped)

Does NOT embed Fairy weights into the student net.
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import time
from typing import Optional, Tuple


def fen_key(fen: str) -> str:
    """Dedupe key: board + side-to-move only."""
    parts = fen.strip().split()
    if len(parts) >= 2:
        return f"{parts[0]} {parts[1]}"
    return fen.strip()


class UciEngine:
    def __init__(self, path: str, evalfile: str, hash_mb: int = 64):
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
        self._setoption("Threads", "1")
        self._setoption("EvalFile", str(pathlib.Path(evalfile).resolve()))
        self._send("isready")
        self._wait_for("readyok")

    def _send(self, line: str) -> None:
        assert self.proc.stdin
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def _wait_for(self, token: str, timeout_s: float = 120.0) -> None:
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

    def score_cp(self, fen: str, movetime_ms: int) -> Optional[int]:
        """Return last score cp from STM perspective, or None."""
        self._send(f"position fen {fen}")
        self._send(f"go movetime {movetime_ms}")
        assert self.proc.stdout
        score: Optional[int] = None
        deadline = time.time() + max(5.0, movetime_ms / 1000.0 + 30.0)
        while time.time() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                return score
            line = line.strip()
            if line.startswith("info ") and " score cp " in line:
                parts = line.split()
                try:
                    score = int(parts[parts.index("cp") + 1])
                except (ValueError, IndexError):
                    pass
            if line.startswith("info ") and " score mate " in line:
                parts = line.split()
                try:
                    mate = int(parts[parts.index("mate") + 1])
                    score = 30000 if mate > 0 else -30000
                except (ValueError, IndexError):
                    pass
            if line.startswith("bestmove "):
                return score
        return score

    def close(self) -> None:
        try:
            self._send("quit")
        except Exception:
            pass
        try:
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


def parse_line(line: str) -> Optional[Tuple[str, float]]:
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    if "|" not in line:
        return None
    fen, res = line.split("|", 1)
    fen = fen.strip()
    try:
        red = float(res.strip())
    except ValueError:
        return None
    if not fen or red not in (0.0, 0.5, 1.0) and not (0.0 <= red <= 1.0):
        # allow soft labels in (0,1) but require finite
        if not (0.0 <= red <= 1.0):
            return None
    return fen, red


def stm_is_red(fen: str) -> bool:
    parts = fen.split()
    return len(parts) < 2 or parts[1] == "w"


def agrees(score_cp_stm: int, fen: str, red_result: float, draw_slack: float = 0.15) -> bool:
    """Teacher STM score should not strongly contradict the game result."""
    if abs(red_result - 0.5) <= draw_slack:
        return abs(score_cp_stm) <= 250
    red_cp = score_cp_stm if stm_is_red(fen) else -score_cp_stm
    if red_result >= 0.75:
        return red_cp >= -50  # red won: not clearly lost for red
    if red_result <= 0.25:
        return red_cp <= 50
    return True


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AI-filter classical Xiangqi EPD for NNUE mix-in")
    p.add_argument("--engine", required=True)
    p.add_argument("--evalfile", required=True)
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--movetime", type=int, default=30)
    p.add_argument("--hash", type=int, default=64)
    p.add_argument("--min-abs-cp", type=int, default=30)
    p.add_argument("--max-abs-cp", type=int, default=600)
    p.add_argument("--agree", action="store_true", help="require teacher eval vs result agreement")
    p.add_argument("--dedupe", action="store_true", help="dedupe by board+stm FEN")
    p.add_argument("--limit", type=int, default=0, help="optional max input lines (0=all)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    for path, label in (
        (args.engine, "engine"),
        (args.evalfile, "evalfile"),
        (args.inp, "input"),
    ):
        if not pathlib.Path(path).exists():
            print(f"error: {label} not found: {path}", file=sys.stderr)
            return 1

    raw = pathlib.Path(args.inp).read_text(encoding="utf-8", errors="ignore").splitlines()
    if args.limit > 0:
        raw = raw[: args.limit]

    eng = UciEngine(args.engine, args.evalfile, hash_mb=args.hash)
    kept = []
    seen = set()
    stats = {
        "read": 0,
        "parse_fail": 0,
        "score_fail": 0,
        "abs_cp": 0,
        "disagree": 0,
        "dup": 0,
        "kept": 0,
    }
    t0 = time.time()
    try:
        for i, line in enumerate(raw, 1):
            parsed = parse_line(line)
            if parsed is None:
                if line.strip() and not line.strip().startswith("#"):
                    stats["parse_fail"] += 1
                continue
            stats["read"] += 1
            fen, red = parsed
            key = fen_key(fen)
            if args.dedupe and key in seen:
                stats["dup"] += 1
                continue

            score = eng.score_cp(fen, args.movetime)
            if score is None:
                stats["score_fail"] += 1
                continue
            if abs(score) < args.min_abs_cp or abs(score) > args.max_abs_cp:
                stats["abs_cp"] += 1
                continue
            if args.agree and not agrees(score, fen, red):
                stats["disagree"] += 1
                continue

            if args.dedupe:
                seen.add(key)
            # normalize result tags
            if red >= 0.99:
                tag = "1.0"
            elif red <= 0.01:
                tag = "0.0"
            elif abs(red - 0.5) < 1e-6:
                tag = "0.5"
            else:
                tag = f"{red:.3f}"
            kept.append(f"{fen} | {tag}")
            stats["kept"] += 1
            if i % 50 == 0:
                print(
                    f"progress {i}/{len(raw)} kept={stats['kept']} "
                    f"reject_abs={stats['abs_cp']} reject_agree={stats['disagree']}",
                    flush=True,
                )
    finally:
        eng.close()

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
    print(
        f"done: read={stats['read']} kept={stats['kept']} "
        f"parse_fail={stats['parse_fail']} score_fail={stats['score_fail']} "
        f"abs_cp={stats['abs_cp']} disagree={stats['disagree']} dup={stats['dup']} "
        f"time={int((time.time() - t0) * 1000)}ms out={out}"
    )
    return 0 if kept else 2


if __name__ == "__main__":
    sys.exit(main())
