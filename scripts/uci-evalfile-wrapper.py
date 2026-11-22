#!/usr/bin/env python3
"""
UCI proxy: launch an engine and inject Use NNUE + EvalFile right after `uciok`.

Lets `xiangqix-engine sprt` compare baseline vs a candidate `.xqnn` without rebuild.

Example:
  BASE=./target/release/xiangqix-engine
  CAND="python3 scripts/uci-evalfile-wrapper.py --engine $BASE --evalfile training/nets/gen1.xqnn"
  $BASE sprt --engine1 "$BASE" --engine2 $CAND --games 80 --movetime 80 --concurrency 4
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import threading


def main() -> int:
    p = argparse.ArgumentParser(description="UCI wrapper that sets EvalFile after uciok")
    p.add_argument("--engine", required=True, help="Path to UCI engine binary")
    p.add_argument("--evalfile", required=True, help="Path to .xqnn")
    p.add_argument("--use-nnue", default="true", choices=["true", "false"])
    p.add_argument("engine_args", nargs="*", help="Extra args passed to the engine")
    args = p.parse_args()

    engine = pathlib.Path(args.engine)
    ev = pathlib.Path(args.evalfile).resolve()
    if not engine.exists():
        print(f"error: engine not found: {engine}", file=sys.stderr)
        return 1
    if not ev.exists():
        print(f"error: evalfile not found: {ev}", file=sys.stderr)
        return 1

    proc = subprocess.Popen(
        [str(engine), *args.engine_args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=0,
    )
    assert proc.stdin and proc.stdout

    inject_cmds = [
        f"setoption name Use NNUE value {args.use_nnue}\n",
        f"setoption name EvalFile value {ev}\n",
    ]
    done = {"injected": False}

    def stdout_loop() -> None:
        for raw in iter(proc.stdout.readline, b""):
            sys.stdout.buffer.write(raw)
            sys.stdout.buffer.flush()
            if done["injected"]:
                continue
            line = raw.decode("utf-8", errors="ignore").strip()
            if line == "uciok":
                for cmd in inject_cmds:
                    proc.stdin.write(cmd.encode("utf-8"))
                proc.stdin.flush()
                done["injected"] = True

    t = threading.Thread(target=stdout_loop, daemon=True)
    t.start()

    try:
        for line in sys.stdin.buffer:
            proc.stdin.write(line)
            proc.stdin.flush()
            if line.strip() == b"quit":
                break
    except BrokenPipeError:
        pass
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
