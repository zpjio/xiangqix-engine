# 正式发布资产清单（`.xqnn` 权重 / `.xqbook` 开局库 / `.xqtb` 残局库）

权重与引擎数据资产**不进 git 仓库**（避免二进制历史膨胀），统一挂 [GitHub Releases](https://github.com/zpjio/xiangqix-engine/releases) 附件分发。本清单是权重/资产与版本的唯一对应表，发布新版本时在此追加一行并附 SHA256。

## 授权说明

- **源代码**：`MIT OR Apache-2.0` 双协议。
- **权重与数据资产文件**（`.xqnn` 及其 `.xqpack` 打包形态、`.xqbook` 开局库、`.xqtb` 残局库）：按 **CC BY-NC 4.0** 独立授权——非商业用途（研究、测试、引擎开发、UCI 分析）自由使用并署名；**商业使用需向象棋X产品线购买商业授权**（以 `.xqpack` 容器交付，含按 license 的 `key_id` 管理）。详见 README「Weights Licensing」一节。

## 使用方式

```bash
# 权重通过 --evalfile 传入，必须与二进制版本配对（架构参数烧在权重头里）
xiangqix-engine --evalfile xiangqix_v3_1.xqnn
```

下载后请先校验 SHA256：

```bash
sha256sum xiangqix_v3_1.xqnn
```

## 版本清单

| 权重文件 | 大小 (bytes) | SHA256 | 配套二进制 | 说明 |
|---|---|---|---|---|
| `xiangqix_v1_0.xqnn` | 3,879,500 | `df24cecdbcd465ea6510b52a30046731f5bb77c7c9c3b6179d4bd357fac002ce` | v1.0 | 正式基线（所有 Elo 对照的锚点） |
| `xiangqix_v1_1.xqnn` | 3,879,500 | `311e167a01df30d929487d6cb80d50b2e513b59ca53cd9070a1afd967bf9ed45` | v1.1 | Track2 网络（Factorizer + SWA + DAgger R2） |
| `xiangqix_v2.xqnn` | 3,879,500 | `a2f186308386bd86e6c87ae341a6ef06a6f9a0a881799c87f95514066927a77a` | v2.0 | 30M 样本，val_mse 0.006054 |
| `xiangqix_v3.xqnn` | 5,819,212 | `c2adfa1ba834e0a6aee51739d54d292ffabb99925c91828dc70d5b7eb7e6095a` | v3.0 | L1=384，37M 样本，val_mse 0.005790 |
| `xiangqix_v3_1.xqnn` | 5,819,212 | `21f873ce17330c61ea245bae7324082b505a02fb6fefaa51beee894b286064e6` | v3.1 | 55M 样本，val_mse 0.005051 |
| `xiangqix_v4_0.xqnn` | 5,857,100 | `427bbcaf06492262237efe871c481216f3548222932030af1d1c6f9ffd9ecba9` | v4.0 | `.xqnn` v2 架构（L1=384 + Slot-31 passthrough），STE QAT，77M 样本，val_mse 0.003980 |
| `xiangqix_v5_0.xqnn` | 5,978,060 | `c6926eb4d8f112f0d707b27c4ca2b1f15d64b02a9a5d2f3675e76b38ad501f46` | v5.0 / v5.1 | 挂于 `v5.1.0` Release，`.xqnn` v3 架构（L1=384, L2=16 + 8 桶增量 PSQT），STE QAT，102M 样本，quant_val_mse 0.003680 |
| `xiangqix_v6_l384_l2_16_118m.xqnn` | 5,978,060 | `de33d99f65cb42a06185d2cc50959b264990628332106a96bb5d604b7c2789fa` | v6.0 | 挂于 `v6.0.0` Release（轻量 6MB 档），`.xqnn` v4 架构（L1=384, L2=16），STE QAT，118M 样本，quant_val_mse 0.003574 |
| `xiangqix_v6_0.xqnn` | 7,930,060 | `c48c3a8a0c14fef5dd01a0673aa8a848bce3b7db42cd04c969b54a383b761fc6` | v6.0 | 桌面/旗舰正式版（挂于 `v6.0.0` Release），`.xqnn` v4 架构（L1=512, L2=16），STE QAT + SWA，118.56M 样本（215.6M 增强），quant_val_mse 0.003124 |
| `xiangqix_v6_0_small.xqnn` | 2,074,060 | `95cdd76f07c04d04777da08e558321f11e9da517e5e7648b59a79617d1e82172` | v6.0 | 挂于 `v6.0.0` Release（Web/Mobile 极速伴生网），`.xqnn` v4 架构（L1=128, L2=16），STE QAT，102M 样本，quant_val_mse 0.004179 |
| `xiangqix_v7_0.xqnn` | 7,930,060 | `668065445f8c3ec21bc7c40cfc349a5717a114a4e8840d6e3fb168a6039b94c6` | v7.0 | **当前最新旗舰版本**，`.xqnn` v4 架构（L1=512, L2=16），STE QAT + SWA，122.95M 样本（223.58M 增强，含 `48k` Pikafish 与 `40k` `v6_2` DAgger），quant_val_mse 0.002969，相对 `v6_baseline` 2,500 局大满贯与 UHO 600 局胜出（+6.6/+6.9 Elo），对 Pikafish 200 局差距缩窄至 -338.0 Elo |

## 开局库与残局库资产

由纯 Rust 确定性 `tb-gen` 与内置开局谱管线自产（clean-room，不含任何第三方引擎数据），与权重同受 [LICENSE-WEIGHTS](../LICENSE-WEIGHTS)（CC BY-NC 4.0）约束。残局库为 29 个残局族并集（`training/tb` 与 `training/tables` 已去重合并，11 个重叠分片 SHA256 逐字节一致），解压后整目录挂 `TablebasePath` 即用；开局库挂 `BookFile` + `OwnBook true` 即用（UCI）。

| 资产文件 | 大小 (bytes) | SHA256 | 配套二进制 | 说明 |
|---|---|---|---|---|
| `xiangqix_book_v7.xqbook` | 196,544 | `a41e2b15880c99ecba9b44cab15356811243e0a519235156a51bcbb4a36810ce` | v7.0 | Zobrist-keyed 开局库（源自 `master_v7.xqbook`），挂于 `v7.0.0` / `v7.2.0` Release（v7.1/v7.2 未改 tb/book 格式，资产复用） |
| `xiangqix_tb_v7.tar.zst` | 44,967,352 | `5e8f56a44189a783e44e346f18adedf927d3eeff020f29a293cc85a6ae1eff06` | v7.0 | 29 族 `.xqtb` v1 残局库并集（KRvK/KCvK/KNvK/KPvK 及 A/B/E 双守子变体、KRvKC/N/E/EE/AE、KCAvK(、AA)、KPPvK、KPAvK 等），挂于 `v7.0.0` / `v7.2.0` Release（v7.1/v7.2 未改 tb/book 格式，资产复用） |

```bash
# 残局库：解压后整目录挂 TablebasePath；开局库：挂 BookFile 并开启 OwnBook（UCI 会话）
tar --zstd -xf xiangqix_tb_v7.tar.zst
> setoption name TablebasePath value xiangqix_tb_v7
> setoption name BookFile value xiangqix_book_v7.xqbook
> setoption name OwnBook value true
```

## 发版纪律

1. 只有**通过全部 SPRT 门控并采纳**的权重才进本清单（候补区实验网络不发版）。
2. 发布流程：tag 对应二进制 commit → `cargo build --release` → 产物二进制 + `.xqnn` 一起挂 GitHub Release → 在本表追加行。
3. 中间态权重（`*.pt`、实验性 `.xqnn`）保留在本地 `training/nets/`，不发布。
4. 仓库与发布产物保持 clean-room：任何第三方引擎组件（二进制、权重、数据）**永不提交、永不分发**，仅限本地训练管线使用。

## 端侧搭配（wasm / 小程序）

v6 起的 `.xqnn` 都是 **v4 架构**，只有 ≥ v6.0.0 的加载器能读；v1/v2 格式的旧二进制（含早期的
`xq_*` wasm 原型）加载 v4 权重会直接报 `unsupported .xqnn version: 4` 并回退 HCE。

| 场景 | 权重 | 体积 | 依据 |
|---|---|---|---|
| 桌面原生 | `xiangqix_v7_0.xqnn` | 7.93 MB | 旗舰强度，多线程 + AVX2/NEON |
| Web / 小程序默认 | `xiangqix_v6_0_small.xqnn` | 2.07 MB | L1=128，wasm 单线程 d10 ≈ 0.1 s |
| 移动端「深度分析」档 | `xiangqix_v7_0.xqnn` | 7.93 MB | 按需下载；单线程 d10 ≈ 0.8 s、d12 ≈ 2.6 s |

发布的 `xiangqix_v7_0.xqnn` **未内嵌小网**（文件长度精确等于 `L1=512` 单网布局），因此 Dual-Net
lazy gating 在端侧用不上——分档必须用两个文件，不要指望一份权重"既强又快"。ABI 契约见
[`wasm-abi.md`](./wasm-abi.md)。
