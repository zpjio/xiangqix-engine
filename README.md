# xiangqix-engine

Clean-room, high-performance **Xiangqi (Chinese Chess)** UCI engine written in pure Rust (`MIT OR Apache-2.0`), serving as the built-in analysis & play engine for **象棋X / XiangqiX**.

## Build & Run

```bash
./scripts/check.sh          # fmt, clippy (-D warnings), unit + integration tests, release bench
cargo run --release         # interactive UCI mode
cargo run --release -- bench 6
cargo run --release -- perft 4
```

## UCI Options

- `Hash` (`spin`, default `64`, `1..=4096` MB)
- `Threads` (`spin`, default `1`, `1..=64`; M1 uses 1 thread and keeps the option ready for Lazy SMP)
- `MultiPV` (`spin`, default `1`, `1..=10`)
- `Skill Level` (`spin`, default `20`, `0..=20`)
- `Move Overhead` (`spin`, default `30`, `0..=2000` ms)
- `Clear Hash` (`button`)

## Architecture & Roadmap

See [docs/architecture.md](docs/architecture.md).
