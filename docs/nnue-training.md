# NNUE 训练步骤（`.xqnn` v1 自研架构与 Clean-Room 管线）

本文档描述如何使用本引擎自研训练管线生成自对弈 / 蒸馏数据集，并训练可随产品发行的 **`.xqnn` v1** 网络。**引擎不内置默认 NNUE 权重**：未通过 `EvalFile` 加载 `.xqnn` 时，自动按内置 Tapered HCE + 残局规则库评估。

当前架构（`.xqnn` v1）：

- 6 王桶 HalfKA（按己方王位置分桶 + 水平镜像），`7560` 特征 = `6 × 14 × 90`
- `7560 → 256×2 → 8`（按棋盘总子力分 8 个输出桶），SCReLU 激活；搜索内使用 Lazy Accumulator 延迟增量推进 + `FinnyTable` 王桶增量缓存 + 4 累加器 `aarch64` NEON 展开 / `x86_64` AVX2 加速
- 量化：`QA = 255`、`QB = 64`、`EVAL_SCALE = 400`；文件含 8 字节 FNV-1a 校验
- 固定文件长度：`.xqnn` v1 固定为 **`3,879,500` 字节**（`src/eval/nnue.rs` 与 `scripts/train_nnue_gpu.py` 同步）

原则：**先在同一架构上扩量高深度样本并用 SPRT 证明增益，再结合吞吐与相关性指标评估是否升级结构**。

相关代码与入口：

| 步骤 | 入口 | 说明 |
|------|------|------|
| 内置自对弈采数 | `xiangqix-engine datagen` | `src/tuning.rs`，支持 `--evalfile` 引导迭代强化，直接写出 3 列 EPD |
| NNUE 训练（CPU） | `xiangqix-engine tune-nnue` | `src/eval/nnue.rs`，随机初始化 + AdamW，适合小规模冒烟 |
| NNUE 训练（GPU） | `scripts/train_nnue_gpu.py` | PyTorch（CUDA / MPS / CPU），支持 `.npz` 缓存、`--factorizer`、`--swa-epochs` 及一键量化校验 |
| HCE 调参（可选） | `xiangqix-engine tune` | Texel 参数拟合 |
| Elo 验收 | `xiangqix-engine sprt` | `src/matchplay.rs`，支持 `--evalfile1/--evalfile2` 独立指定双方权重或 `none`（纯 HCE） |

---

## 0. 准备

### 0.1 构建与本地工作目录

```bash
cd xiangqix-engine
cargo build --release
./scripts/check.sh          # 可选：fmt / clippy (-D warnings) / 全部单测 / bench 冒烟
mkdir -p training/{data,nets,logs}
```

`training/`、`*.nnue`、`*.xqnn`、`*.epd` 均已加入 `.gitignore`：任何训练数据、模型 checkpoint、实验日志与本地工具产物**都不要提交进 Git 仓库**。

### 0.2 对照标尺建议

实验日志中建议固定记录 `tc`（`movetime` 或 `nodes`）、线程数（`1T`/`4T`）、`games`、五项式（Pentanomial）分布、Elo 差值与 `LOS`：

| 对照场景 | 命令行参数摘要 |
|----------|----------------|
| 新 `.xqnn` vs HCE 基线 | `sprt --evalfile1 training/nets/xiangqix_v2.xqnn --evalfile2 none` |
| 新 `.xqnn` vs 旧 `.xqnn` | `sprt --evalfile1 training/nets/xiangqix_v1_1.xqnn --evalfile2 training/nets/xiangqix_v2.xqnn` |

### 0.3 体积参考（`.xqnn` v1，特征维度固定 `7560`，输出 8 桶）

| L1 | `.xqnn` v1 文件长度 |
|----|----------------------|
| **256（当前默认）** | **~3.70 MiB（3,879,500 B）** |
| 512 | ~7.40 MiB（7,758,956 B） |

> 格式统一为 `.xqnn` v1（8 输出桶，36 字节头 + 量化权重 + 8 字节 FNV-1a 校验）。

---

## 1. 冒烟验证（先通链路）

```bash
# 1) 生成小规模自对弈冒烟数据
./target/release/xiangqix-engine datagen \
  --games 60 --nodes 2000 --concurrency 6 \
  --out training/data/smoke.epd

# 2) CPU 短训冒烟（或使用 scripts/train_nnue_gpu.py）
./target/release/xiangqix-engine tune-nnue \
  --data training/data/smoke.epd \
  --epochs 20 \
  --out training/nets/smoke.xqnn
```

加载自训网检查：

```bash
./target/release/xiangqix-engine eval --evalfile training/nets/smoke.xqnn
```

交互式 UCI 等价命令：

```text
uci
setoption name Use NNUE value true
setoption name EvalFile value training/nets/smoke.xqnn
isready
position startpos
eval
quit
```

`eval` 应输出 `mode=nnue ...`（未加载网或 `--evalfile none` 时为 `mode=hce ...`）；文件长度或 FNV-1a 校验不匹配时引擎会拒绝加载并报错。

---

## 2. 数据格式与迭代采数

### 2.1 统一 3 列 EPD 格式（与 CPU/GPU 训练器对齐）

```text
<fen> | <red_cp> | <red_result>
```

- `<red_cp>`：红方视角评分（centipawn，与本引擎 `EVAL_SCALE=400`、搜索剪枝阈值及 `UCI_ShowWDL` 尺度一致）
- `<red_result>`：`1.0`（红胜）/ `0.0`（黑胜）/ `0.5`（和棋）
- 训练器通过 `--lambda` 混合连续评分目标（经 sigmoid 映射到 WDL）与终局对局结果；`xiangqix-engine tune`（Texel HCE）同步兼容读取该 3 列格式及 2 列旧格式。

### 2.2 自对弈与迭代分布对齐（DAgger / 引导采数）

`xiangqix-engine datagen` 支持通过 `--evalfile` 指定引导网络，按代际逐步加深 `nodes` 并与历史多深度分片混采，以缓解分布偏移、提升中低子力残局桶（Bucket 0–2）的样本覆盖：

```bash
# 示例：用当前最佳学生网跑高深度自对弈补充片（nodes=12000）
./target/release/xiangqix-engine datagen \
  --games 30000 --nodes 12000 --concurrency 16 \
  --evalfile training/nets/xiangqix_v1_1.xqnn \
  --out training/data/selfplay_r3_raw.epd
```

若通过外部授权的离线训练流程生成符合 `<fen> | <red_cp> | <red_result>` 规范的高深度蒸馏/重标 EPD（如按 `--cp-scale` 对齐 `EVAL_SCALE=400` 并保留稀缺低子力残局），可直接传入同一 `scripts/train_nnue_gpu.py` 多分片合并训练。

推荐样本规模（`.xqnn` v1，`L1=256`，8 输出桶）：

| 阶段 | 建议数据量 | 搜索预算参考 | 说明 |
|------|------------|--------------|------|
| 冒烟 | ~1k 样本 | 2000 nodes | 验证格式、导出与量化一致性 |
| 正式起步（v1 门槛） | ~4.5M–5M+ | 5000+ nodes | `.xqnn` v1 含 8 个输出桶，需 ~5M 级样本让低子力桶收敛 |
| v2.0 正式扩量（8 分片） | ~29.6M 原始 / ~54.4M 训练 | 5k–15k nodes + 3 轮 DAgger | 实测在 `v1.1` 基础上纯网再提升 **`+27.2 ± 13.8 Elo`**（100% LOS） |

---

## 3. 训练 NNUE

### 3.1 CPU（`tune-nnue`）

```bash
./target/release/xiangqix-engine tune-nnue \
  --data training/data/smoke.epd \
  --epochs 100 \
  --out training/nets/smoke.xqnn \
  2>&1 | tee training/logs/tune-nnue-smoke.log
```

- 随机初始化，输出量化 `.xqnn` v1，适合百余万样本以内的轻量训练与冒烟。

### 3.2 GPU（`scripts/train_nnue_gpu.py`，推荐正式训练）

已验证的 **`v2.0` 正式训练配方**（8 分片共计 `29,595,149` 原始样本 / `54,414,792` 训练样本，含高深度 `15k` 分片与 3 轮 DAgger；`swa_val_mse=0.006054`；量化一致性 `65==65` / `1149==1149`）：

- **纯网增益**（同引擎对比 `xiangqix_v1_1.xqnn`，`1,000g 1T movetime=80 c8`）：**`+27.2 ± 13.8 Elo`**（`360 - 282 - 358 [0.539]`，`LOS 100.0%`，`LLR = +6.98`）
- **端到端综合增益 vs 冻结基线 `v1.1-base`**：单线程 **`+20.9 ± 13.5 Elo`**（`1,000g`，`342 - 282 - 376`，`LOS 99.9%`），4 线程 Lazy SMP **`+27.9 ± 31.0 Elo`**（`200g`，`62 - 46 - 92`，`LOS 96.2%`）
- **对比内置 HCE**：单线程 **`+511.5 ± 76.8 Elo`**（`400g`，`377 - 17 - 6`，`LOS 100.0%`），4 线程 **`+603.9 ± 155.7 Elo`**（`200g`，`192 - 4 - 4`，`LOS 100.0%`）

> 负向对照结论：曾在上述 30M 权重上使用仅包含高深度 4 个分片（`13.31M` raw，`lr=2e-4`）的窄子集做 8 轮微调（`xiangqix_v2_hd.xqnn`），虽验证集内部 MSE 降至 `0.004300`，但 1,000 局 SPRT 实测回退 **`-8.0 ± 12.9 Elo`**（`274 - 297 - 429`，`LLR = -8.27`）。因此**正式发布网应保持全量多样分片混合训练，避免仅用窄子集后微调**。

```bash
python3 -B scripts/train_nnue_gpu.py \
  --data training/data/shard1.epd training/data/shard2.epd training/data/shard3.epd training/data/dagger_r1.epd training/data/shard4_d8k.epd training/data/dagger_r2.epd training/data/shard5_d15k.epd training/data/dagger_r3_d12k.epd \
  --cache training/data/dataset_30m_v2.npz \
  --epochs 28 \
  --batch-size 16384 \
  --lr 0.001 \
  --lambda 0.92 \
  --loss-power 2.5 \
  --augment-hflip \
  --factorizer \
  --swa-epochs 5 \
  --gpu-resident \
  --checkpoint-out training/nets/xiangqix_v2_30m.pt \
  --out training/nets/xiangqix_v2.xqnn \
  --verify-bin ./target/release/xiangqix-engine \
  --log-file training/logs/train-v2-30m.log
```

关键特性说明：

- **硬件与缓存**：自动选择 CUDA / MPS / CPU；支持多 `--data` 分片合并解析并写入 `--cache <file.npz>`，配合 `--gpu-resident` 显存常驻与 `--resume <path.pt>` 断点续训
- **`--factorizer`**：在 HalfKA 分桶特征之外增设 `1260` 维无王桶共享基特征因子表（`ft_shared`），导出 `.xqnn` v1 时折叠合并入 `ft`，推理零额外开销且固定体积仍为 `3,879,500 B`（同数据集验证 `val_mse` 从 `0.007469` 降至 `0.007093`，600 局 SPRT 净增 `+23.8 ± 18.7 Elo`）
- **`--swa-epochs 5`**：对末 K 个 epoch 权重做均权 SWA 并按无泄漏验证集择优（`v2.0` 30M 实测 `swa_val_mse=0.006054` 优于单轮最佳 `0.006058` 及 `v1.1` 的 `0.006448`）
- **`--lambda 0.92` & `--loss-power 2.5`**：`cp` 目标权重占比 `92%`（亦支持 `--lambda-end` 退火、`--teacher-scale` 调整映射斜率）；幂次损失 `2.5` 在 23M–30M 规模上实测显著优于 `2.0`（配合 `--ft-wd` 可单独控制特征层权重衰减，另提供 `--balance-buckets` 桶平衡选项）
- **`--augment-hflip`**：按 64 样本块切分验证集避免镜像泄漏，仅对训练集做水平镜像增强，并在导出前打印 8 桶独立 `val_mse`
- **`--verify-bin`**：调用 `xiangqix-engine eval --evalfile` 校验 `startpos`（bucket 7）与残局（bucket 0）的 Python ↔ Rust 量化零误差一致性，同时校验 `max_|acc|` 不溢出 `i16` 范围（`v2.0` 实测 `2859/32767`）

可选 HCE Texel 调参（不替代 NNUE）：

```bash
./target/release/xiangqix-engine tune \
  --data training/data/shard1.epd \
  --epochs 200
```

---

## 4. 加载与抽检

```bash
./target/release/xiangqix-engine eval --evalfile training/nets/xiangqix_v2.xqnn
```

1. 起始局面 `eval` 显示 `mode=nnue` 且数值量级正常（如 `v2.0` 实测 `cp=65`）
2. 战术局面 `go depth 12` / `go movetime 1000` 解法稳定
3. 常见例和 / 例胜残局评估与走法合理

---

## 5. SPRT 对局验收

`sprt` 会按 `--evalfile1/--evalfile2` 分别向双方转发 `Use NNUE` + `EvalFile`，可直接完成**新网 vs HCE** 或 **新网 vs 旧网**验收：

```bash
# 新网 vs HCE 基线（--evalfile2 none 表示纯 HCE）
./target/release/xiangqix-engine sprt \
  --engine1 ./target/release/xiangqix-engine \
  --engine2 ./target/release/xiangqix-engine \
  --evalfile1 training/nets/xiangqix_v2.xqnn \
  --evalfile2 none \
  --games 400 --movetime 80 --threads 1 --concurrency 8 \
  2>&1 | tee training/logs/sprt-v2-vs-hce.log

# 新网 vs 旧网
./target/release/xiangqix-engine sprt \
  --engine1 ./target/release/xiangqix-engine \
  --engine2 ./target/release/xiangqix-engine \
  --evalfile1 training/nets/xiangqix_v1_1.xqnn \
  --evalfile2 training/nets/xiangqix_v2.xqnn \
  --games 1000 --movetime 80 --threads 1 --concurrency 8 \
  2>&1 | tee training/logs/sprt-v2-vs-v1_1.log
```

- 通过标准：在目标时间/节点控制下，Elo 增益显著且 `LOS > 95%`（建议以 `1,000` 局 `movetime=80` + 多线程复测确认实盘净收益）。

---

## 6. 何时加宽 L1 / 升级结构（含 v2.0 架构消融实证结论）

v2.0 阶段已在同一 23.51M 训练集及 `1,000` 局 `movetime=80` 实盘天梯上，对三种候选新结构做了严格对照测试：

| 候选架构 | 体积（B） | `swa_val_mse` | `bench 11` NPS 对比 `v1_2-l256` | `1,000g mt80` SPRT | 结论 |
|----------|-----------|---------------|-------------------------------|---------------------|------|
| `512×2 SCReLU + 8-bucket PSQT` (`lp=2.5`) | `8,000,844` | `0.006341` | `1T -10.0%` (`1.58M`), `4T -20.1%` (`4.67M`) | `-8.7 ± 13.4 Elo` (`311-336-353`, `LLR -8.01`)；`n10k +6.1 ± 29.7` | **淘汰**：`b4/b5` 中局过拟合（`0.00815/0.00955` > `v1.1`）且 ARM64 缓存/NPS 损失明显 |
| `deep256_screlu` (`L2(16:15+skip)→Dual(30)→L3(32)→L4(1)+PSQT`, `lp=2.5`) | `4,189,004` | `0.005610` | `1T -3.6%` (`1.69M`), `4T -5.6%` (`5.52M`) | `+2.4 ± 14.4 Elo` (`332-325-343`, `LLR -2.79`)；`n10k -9.6 ± 26.6` | **淘汰**：MLP 瓶颈与极化收敛导致 `[1,500)` 对弈主力区间相关性 `r` 全面下滑（`[1,50) r: 0.488→0.425`）及量化误差放大 |
| `flat256_bilinear + PSQT` (`SCReLU+Pairwise+交叉双线性`, `lp=2.0`) | `4,129,612` | `0.006146` | `1T -9.1%` (`1.59M`), `4T -8.2%` (`5.36M`) | `-18.4 ± 14.5 Elo` (`313-366-321`, `LLR -10.37`) | **淘汰**：`lp=2.0` + 额外乘加与 PSQT 开销导致棋力退化 |

**实证结论**：在当前 ARM64 目标与 23M–30M 训练量级下，**`.xqnn` v1（`7560 → 256×2 SCReLU → 8`，`3,879,500 B`，`loss_power=2.5`）位于精度—速度 Pareto 最优前沿**；直接扩量高深度样本与 DAgger 迭代至 `29.60M` 即可无损斩获 **`+27.2 ± 13.8 Elo`**（`LOS 100.0%`）。

后续升级指引：
1. 建议待 `.xqnn` v1 在 `50M–100M+` 高深度数据上真正出现收敛平台期，或面向更高带宽/更宽 SIMD 目标平台时，再重新评估加宽 `L1=512` 或无量化损失的多层结构。
2. 修改维度需**三处同步**：`src/eval/nnue.rs`（`L1_SIZE`/`NUM_BUCKETS`/`NUM_OUTPUT_BUCKETS`）、`scripts/train_nnue_gpu.py` 对应常量与 `XQNN_V1_FILE_LEN`，以及本文 §0.3 体积表。
3. 改维度后须重新编译引擎并从头重训权重（长度或头校验不匹配会拒绝加载旧网）。

---

## 7. Clean-Room 与合规规范

- **源码纯净**：Rust 引擎代码独立 Clean-room 编写（`MIT OR Apache-2.0`），不链接、不包含或转发任何第三方 GPL 引擎代码。
- **权重隔离**：产品或开源发行包内不捆绑第三方 `.nnue` 文件，始终仅使用自研自训 `.xqnn` v1 权重。
- **仓库边界**：`training/`、`*.nnue`、`*.xqnn`、`*.epd` 与 `__pycache__/` 均位于 `.gitignore`，严禁将训练数据、第三方工具资产或权重文件提交进 Git 仓库。

---

## 8. 工作流清单

```text
[ ] cargo build --release && ./scripts/check.sh 通过
[ ] xiangqix-engine datagen 生成或收集 3 列 EPD（30M+ 多深度分片与多轮自对弈分布对齐）
[ ] GPU 正式训练 → training/nets/xiangqix_v2.xqnn（--epochs 28 --lambda 0.92 --loss-power 2.5 --augment-hflip --factorizer --swa-epochs 5 --gpu-resident --verify-bin）
[ ] eval 抽检 mode=nnue 且 Python↔Rust 量化零误差
[ ] sprt --evalfile1/2 验证相对 HCE 与历史版本均有显著正增益（避免窄子集微调）
[ ] 记录引擎版本、网文件名、bench/sprt 参数与 Elo 结论（不将 training/ 提交入库）
[ ] 50M–100M+ 数据平台期后再评估 L1 加宽或结构升级
```
