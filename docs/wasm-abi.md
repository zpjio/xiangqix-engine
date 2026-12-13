# `xiangqix_engine.wasm` —— ABI v4 契约

本文件是 wasm 产物与宿主（Web / 小程序 / Node 测试）之间的**唯一契约**。机器可读版本见
[`wasm-abi.json`](./wasm-abi.json)，`tests/wasm_smoke.mjs` 会在发布前逐项比对；两者与
`src/wasm.rs` 不一致时 CI 失败。

- 编译目标：`wasm32-unknown-unknown`（`cargo build --release --lib`），单线程、无 `wasm-bindgen`。
- 变体：`scalar`（默认，兼容性最好）与 `simd128`（`RUSTFLAGS="-C target-feature=+simd128"`）。
  小程序 `WXWebAssembly` 对 simd 的支持不保证，移动端必须用 `scalar`。
- 唯一的 import：`env.xiangqix_now_ms() -> f64`（毫秒，单调）。**这是时间控制的必需项**——
  搜索循环每 256 个节点轮询一次该时钟，静态时钟会让 `movetime` 永不触发。宿主可传
  `() => performance.now()`；传常量会退化为"仅 depth/nodes 生效"。

## 版本策略

| ABI | 状态 | 说明 |
|-----|------|------|
| 1 | 已废弃 | 初版 `xiangqix_wasm_*`（v1 权重格式时代） |
| 2 | 已废弃 | 增加 book / pack / explain / review |
| 3 | 现役（上一版） | 增加 limit-strength，`search_json` 只有 depth+nodes |
| **4** | **当前** | 补齐 movetime / multipv / skill / nnue_state / last_error / request_stop / set_hash_mb，结果带 `lines[]`；移除从未发布的 `xq_*` 原型 ABI |

规则：

1. 任何导出增删或语义变化都必须 bump `abiVersion`，并同步 `docs/wasm-abi.json` 与本文件。
2. 宿主必须在 `instantiate` 后断言 `xiangqix_wasm_abi_version()` 等于自己编译期已知的版本，
   **不匹配要显式报错**，不允许静默降级（静默回退会掩盖版本错配，历史上已踩过）。
3. 已发布 ABI 至少保留一个 minor 版本周期；从未发布的原型接口不享受兼容承诺。

## 编码约定

- 输入字符串：`xiangqix_wasm_alloc(len)` 拿缓冲区，写入 UTF-8，传 `(ptr, len)`，用完
  `xiangqix_wasm_dealloc(ptr, len)`。
- 输出字符串：所有 `*-json` 返回打包值 `(ptr << 32) | len`（`u64`，JS 侧用 `BigInt` 拆包），
  解包后必须 `xiangqix_wasm_dealloc(ptr, len)`。
- 结果信封：成功 `{"ok":true,...}`；失败 `{"ok":false,"code":<i32>,"message":"..."}`。
  错误码：`-1` 空输入、`-2` 非法 UTF-8、`-3` 非法 FEN、`-4` 非法 UCI 走法、`-6` 加载失败。
- 失败原因同时可通过 `xiangqix_wasm_last_error_json()` 读取（JSON 格式，不打包信封）。
- release profile 使用 `panic = "abort"`，因此 ABI 内部不指望 `catch_unwind` 兜底：所有可预期
  失败都转成信封错误返回。若宿主观察到 trap，视为实例已损坏，必须丢弃并重新 `instantiate`。

## 导出清单

| 导出 | 签名 | since | 说明 |
|------|------|-------|------|
| `xiangqix_wasm_abi_version` | `() -> u32` | 1 | 当前为 `4` |
| `xiangqix_wasm_alloc` | `(len) -> *mut u8` | 1 | 输入缓冲区 |
| `xiangqix_wasm_dealloc` | `(ptr, len)` | 1 | 释放输入/输出缓冲 |
| `xiangqix_wasm_set_clock_ms` | `(now_ms: u64)` | 3 | 可选时钟种子，实际时钟取 `max(import, seed)` |
| `xiangqix_wasm_nnue_state` | `() -> u32` | 4 | `1` = 权重已加载且启用 |
| `xiangqix_wasm_new_game` | `()` | 4 | 清空置换表与单局状态（新对局边界） |
| `xiangqix_wasm_last_error_json` | `() -> u64` | 4 | 最近一次失败的 `{code,message}` |
| `xiangqix_wasm_request_stop` | `()` | 4 | 协作式取消；单线程 worker 内为 no-op |
| `xiangqix_wasm_set_hash_mb` | `(mb: u32) -> i32` | 4 | 置换表大小，1..=512 MiB |
| `xiangqix_wasm_set_limit_strength` | `(enabled: i32, elo: u16) -> i32` | 3 | 人类校准强度 |
| `xiangqix_wasm_load_nnue_bytes` | `(ptr, len) -> i32` | 1 | `.xqnn` v1..v4（v6/v7 权重为 v4 格式） |
| `xiangqix_wasm_load_book_bytes` | `(ptr, len) -> i32` | 2 | `.xqbook` v1 |
| `xiangqix_wasm_load_pack_bytes` | `(ptr, len, key_ptr) -> i32` | 2 | `.xqpack` AEAD，key 固定 32 字节 |
| `xiangqix_wasm_search_json` | `(fen_ptr, fen_len, depth, movetime_ms, nodes, multipv, skill) -> u64` | 4 | 同步搜索 |
| `xiangqix_wasm_explain_json` | `(fen_ptr, fen_len) -> u64` | 2 | 静态解释报告 |
| `xiangqix_wasm_review_move_json` | `(fen_ptr, fen_len, uci_ptr, uci_len, depth) -> u64` | 2 | 单步复盘 |

## `search_json` 返回结构

```json
{
  "ok": true,
  "bestmove": "b2e2",
  "ponder": "b9c7",
  "depth": 10,
  "seldepth": 12,
  "scoreCp": 44,
  "mateIn": null,
  "nodes": 50464,
  "elapsedMs": 796,
  "nnue": true,
  "lines": [
    {
      "multipv": 1, "depth": 10, "seldepth": 12, "scoreCp": 44, "mateIn": null,
      "wdl": [512, 430, 58], "nodes": 50464, "nps": 63000,
      "hashfull": 37, "timeMs": 780, "pv": ["b2e2", "b9c7"]
    }
  ]
}
```

- `depth`/`movetime_ms`/`nodes` 传 `0` 表示不限；三者可叠加，先到先停。
- `multipv` 会 clamp 到 `1..=10`，`skill` clamp 到 `0..=20`（20 = 满强度）。
- `nnue` 反映本次搜索是否真的走了 NNUE（`load` 失败或 `use_nnue=false` 时为 `false`）。
- `scoreCp` 为行棋方视角（与 UCI 一致）。
- **强度语义**：`skill`（`search_json` 参数，每次搜索都会写回 session 的 `skill_level`）与
  `set_limit_strength`（`UCI_LimitStrength`/`UCI_Elo`）是**两套正交参数**。引擎内 `limit_strength`
  为真时走 `from_elo(uci_elo)`、否则走 `from_skill_level(skill_level)`，二者互斥。若宿主同时使用
  两者，`search_json` 每次会用 `skill` 覆盖 `skill_level`；推荐宿主只选其一，避免"关掉 limit-strength
  后立刻回到满强度"的意外。

## 配套权重

| 权重 | 体积 | 适用 | 备注 |
|------|------|------|------|
| `xiangqix_v6_0_small.xqnn` | 2,074,060 B | Web / 小程序默认 | `.xqnn` v4，L1=128，wasm 单线程下 d10 ≈ 0.1 s |
| `xiangqix_v7_0.xqnn` | 7,930,060 B | 桌面旗舰 / 移动"深度分析" | `.xqnn` v4，L1=512，未内嵌小网 |

## 校验方式

```bash
cargo build --release --lib --target wasm32-unknown-unknown
XQ_NET=/path/to/xiangqix_v6_0_small.xqnn \
XQ_NET_DEEP=/path/to/xiangqix_v7_0.xqnn \
node tests/wasm_smoke.mjs
```

冒烟测试覆盖：模块 import/export 与本文档一致、`abi_version` 正确、`xq_*` 已移除、HCE 搜索、
`multipv=3` 三线、`movetime` 真实限时（静态时钟会挂死用例）、权重加载与 `nnue_state`、
错误信封、`explain` / `review`。

## ABI v5（`weapp-mvp-i32` 受限宿主变体）

面向微信小程序 `WXWebAssembly` 等对 Post-MVP 指令集与 JS↔Wasm `i64`/`BigInt` 存在兼容问题的宿主环境，提供 `--features weapp-i32` 编译变体（规范文件：[`wasm-abi-weapp.json`](./wasm-abi-weapp.json)）：

- **纯 WebAssembly 1.0 MVP 字节码**：以 `-Z build-std=std,panic_abort` + `-C target-cpu=mvp` 构建并由 `scripts/package-wasm.mjs` 扫描校验，确保 `0xfc`（`bulk-memory` / `nontrapping-fptoint`）、`0xc0..0xc4`（`sign-ext`）、`0xfd`（`simd128`）出现次数严格为 `0`。
- **零 `i64` / 零 `BigInt` 边界**：`xiangqix_wasm_abi_version()` 返回 `5`，`set_clock_ms` 改接 `f64`，4 个 `*_json() -> u64` 替换为调用方复用缓冲区契约 `*_into(..., out_ptr, out_cap) -> i32`（返回写入字节数，或 `-needed` 表示需扩容）。
- **无 `std::fmt` 导出路径**：手写字节序列化输出完全一致的 JSON 信封，共享同一套 `LocalEngineSession` 与 `.xqnn` v1..v4 权重加载器（`v6_0_small` / `v7_0` 及后续权重无缝兼容）。
