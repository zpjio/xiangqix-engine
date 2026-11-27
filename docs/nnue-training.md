# NNUE 训练步骤（`.xqnn` v1 自研架构与 Clean-Room 管线）

本文档描述如何使用本引擎自研训练管线生成自对弈 / 蒸馏数据集，并训练可随产品发行的 **`.xqnn` v1** 网络。**引擎不内置默认 NNUE 权重**：未通过 `EvalFile` 加载 `.xqnn` 时，自动按内置 Tapered HCE + 残局规则库评估。

当前架构（`.xqnn` v1，支持多宽度 `L1 ∈ {256, 384, 512}`）：

- 6 王桶 HalfKA（按己方王位置分桶 + 水平镜像），`7560` 特征 = `6 × 14 × 90`
- `7560 → L1×2 → 8`（默认 `L1=256`，v3.0/v3.1 推荐 **`L1=384`**，支持 `512`；按棋盘总子力分 8 个输出桶），SCReLU 激活；搜索内使用 Lazy Accumulator 延迟增量推进 + `FinnyTable` 王桶增量缓存 + **溢出严格证明的 `i32` `aarch64` NEON & `x86_64` AVX2 SCReLU 内核**（加载时按 output bucket 与 lane 验证不溢出后启用 32-bit 累加快路径，否则自动回退至 `i64` SIMD / scalar）
- 量化：`QA = 255`、`QB = 64`、`EVAL_SCALE = 400`；文件含 8 字节 FNV-1a 校验
- 支持三种 `.xqnn` v1 固定长度（`src/eval/nnue.rs` 与 `scripts/train_nnue_gpu.py` 同步）：`L1=256` 为 **`3,879,500` 字节**、`L1=384`（v3.0 推荐）为 **`5,819,212` 字节**、`L1=512` 为 **`7,758,924` 字节**

原则：**先在同一架构上扩量高深度样本并用 SPRT 证明增益，再结合吞吐、特征正则与相关性指标评估是否加宽 `L1` 或升级结构**。

相关代码与入口：

| 步骤 | 入口 | 说明 |
|------|------|------|
| 内置自对弈采数 | `xiangqix-engine datagen` | `src/tuning.rs`，支持 `--evalfile` 引导迭代强化与 `--seed` 多轮去重采数，直接写出 3 列 EPD |
| NNUE 训练（CPU） | `xiangqix-engine tune-nnue` | `src/eval/nnue.rs`，随机初始化 + AdamW，适合小规模冒烟 |
| NNUE 训练（GPU） | `scripts/train_nnue_gpu.py` | PyTorch（CUDA / MPS / CPU），支持 `.npz` 缓存、`--l1-size {256,384,512}`、`--ft-wd`、`--factorizer`、`--swa-epochs` 及一键量化校验 |
| 搜索超参 SPSA 调优 | `xiangqix-engine spsa` | `src/matchplay.rs` / `src/search/params.rs`，支持 `--group all\|lmr\|pruning\|node_prune\|tactical` 分组低方差进程内成对调参 |
| HCE 调参（可选） | `xiangqix-engine tune` | Texel 参数拟合 |
| Elo 验收 | `xiangqix-engine sprt` | `src/matchplay.rs`，支持 `--movetime` / `--nodes` / `--tc BASE+INC` 及 `--evalfile1/--evalfile2` 独立指定双方权重或 `none` |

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
| 新 `.xqnn` vs HCE 基线 | `sprt --evalfile1 training/nets/xiangqix_v3.xqnn --evalfile2 none --games 400 --movetime 80` |
| 新 `.xqnn` vs 旧 `.xqnn` | `sprt --evalfile1 training/nets/xiangqix_v3.xqnn --evalfile2 training/nets/xiangqix_v2.xqnn --games 1000 --movetime 80` |
| 锦标赛时钟端到端验收 | `sprt --engine1 ./target/release/xiangqix-engine --engine2 training/xiangqix-engine-v2_0-base --evalfile1 training/nets/xiangqix_v3.xqnn --evalfile2 training/nets/xiangqix_v2.xqnn --games 400 --tc 4000+40` |

### 0.3 体积参考（`.xqnn` v1，特征维度固定 `7560`，输出 8 桶）

| L1 | `.xqnn` v1 文件长度 | 适用说明 |
|----|----------------------|----------|
| `256` | `3.70 MiB（3,879,500 B）` | v1–v2 默认紧凑配置 |
| **`384`（v3.0 推荐）** | **`5.55 MiB（5,819,212 B）`** | 配合 `--ft-wd 5e-4` 与 `37M+` 样本 + `i32` NEON SCReLU 实现 **1T 零 NPS 损耗**（`2.02M nps`） |
| `512` | `7.40 MiB（7,758,924 B）` | 高容量上限，需 `50M+` 样本与强特征正则以防过拟合 |

> 格式统一为 `.xqnn` v1（8 输出桶，36 字节头 + 量化权重 + 8 字节 FNV-1a 校验，`from_bytes` 按头部 `l1 ∈ {256, 384, 512}` 自动校验对应长度）。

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
# 示例：用当前最佳学生网跑高深度自对弈补充片（nodes=12000，换 --seed 避免开局重复）
./target/release/xiangqix-engine datagen \
  --games 35000 --nodes 5000 --concurrency 16 --seed 400003 \
  --evalfile training/nets/xiangqix_v2.xqnn \
  --out training/data/selfplay_r4_raw.epd
```

若通过外部授权的离线训练流程生成符合 `<fen> | <red_cp> | <red_result>` 规范的高深度蒸馏/重标 EPD（如按 `--cp-scale` 对齐 `EVAL_SCALE=400` 并保留稀缺低子力残局），可直接传入同一 `scripts/train_nnue_gpu.py` 多分片合并训练。

推荐样本规模（`.xqnn` v1，8 输出桶）：

| 阶段 | 建议数据量 | 搜索预算参考 | 说明 |
|------|------------|--------------|------|
| 冒烟 | ~1k 样本 | 2000 nodes | 验证格式、导出与量化一致性 |
| 正式起步（v1 门槛） | ~4.5M–5M+ | 5000+ nodes | `.xqnn` v1 含 8 个输出桶，需 ~5M 级样本让低子力桶收敛 |
| v2.0 扩量（8 分片） | ~29.6M 原始 / ~54.4M 训练 | 5k–15k nodes + 3 轮 DAgger | 实测在 `v1.1` 基础上纯网再提升 **`+27.2 ± 13.8 Elo`**（100% LOS） |
| v3.0 扩量（10 分片，`L1=384`） | **36.91M 原始 / 67.83M 训练** | 5k–15k nodes + 4 轮 DAgger | `L1=256` 净增 **`+12.2 ± 13.8 Elo`**；配合 `--ft-wd 5e-4` 加宽至 `L1=384` 再增 **`+10.4 ± 13.0 Elo`** |
| **v3.1 扩量（14 分片，`L1=384`）** | **56.32M 原始 / 103.16M 训练** | 5k–15k nodes + 6 轮 DAgger | `swa_val_mse` 从 `0.005659` 降至 **`0.005051`**，`b0`/`b1` 残局桶验证 MSE 降 24–41%，纯网再赢 **`+33.1 ± 13.4 Elo`**（1T）/ **`+29.6 ± 28.8 Elo`**（4T） |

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

已验证的 **`v3.0` 正式训练配方**（10 分片共计 `36,913,591` 原始样本 / `67,829,319` 训练样本 / `1,845,696` 验证样本，新增 5.00M `15k`-node 高深度分片与 2.31M 第 4 轮 DAgger 重标片；`--l1-size 384 --ft-wd 5e-4`，`swa_val_mse=0.005659`；量化一致性 `71==71` / `832==832`）：

- **纯网渐进增益**（同引擎对比，`1,000g 1T movetime=80 c8`）：
  - `v3_l256_37m` vs `xiangqix_v2.xqnn`：**`+12.2 ± 13.8 Elo`**（`328 - 293 - 379 [0.517]`，`LOS 95.8%`，`LLR = +0.88`）
  - `xiangqix_v3.xqnn`（`L1=384`）vs `v3_l256_37m`：**`+10.4 ± 13.0 Elo`**（`338 - 308 - 354 [0.515]`，`LOS 94.2%`，`LLR = +0.20`）
  - 直接实测 `xiangqix_v3.xqnn` vs `xiangqix_v2.xqnn`：**`+12.5 ± 14.1 Elo`**（`355 - 319 - 326 [0.518]`，`LOS 96.0%`，`LLR = +0.98`）
- **端到端综合增益（`v3.0 + xiangqix_v3.xqnn` vs 冻结基线 `v2.0-base + xiangqix_v2.xqnn`）**：
  - `1T 1,000g mt80`：**`+44.0 ± 13.3 Elo`**（`382 - 256 - 362 [0.563]`，`LOS 100.0%`，`LLR = +15.19`）
  - `4T 200g mt80`：**`+43.7 ± 29.6 Elo`**（`67 - 42 - 91 [0.562]`，`LOS 99.8%`，`LLR = +3.04`）
  - `1T 400g --tc 4000+40`：**`+63.2 ± 21.3 Elo`**（`165 - 93 - 142 [0.590]`，`LOS 100.0%`，`LLR = +9.53`）
- **对比内置 HCE**：单线程 **`+530.7 ± 82.8 Elo`**（`400g`，`380 - 16 - 4 [0.955]`，`LOS 100.0%`），4 线程 **`+530.7 ± 109.8 Elo`**（`200g`，`187 - 5 - 8 [0.955]`，`LOS 100.0%`）

> 负向对照结论：曾在上代 30M 权重上使用仅包含高深度 4 个分片（`13.31M` raw，`lr=2e-4`）的窄子集做 8 轮微调（`xiangqix_v2_hd.xqnn`），虽验证集内部 MSE 降至 `0.004300`，但 1,000 局 SPRT 实测回退 **`-8.0 ± 12.9 Elo`**（`274 - 297 - 429`，`LLR = -8.27`）。因此**正式发布网应保持全量多样分片混合从头训练，避免仅用窄子集后微调**。

```bash
python3 -B scripts/train_nnue_gpu.py \
  --data training/data/shard1.epd training/data/shard2.epd training/data/shard3.epd training/data/shard4_d8k.epd training/data/shard5_d15k.epd training/data/shard6_d15k.epd training/data/dagger_r1.epd training/data/dagger_r2.epd training/data/dagger_r3_d12k.epd training/data/dagger_r4_d15k.epd \
  --cache training/data/dataset_37m_v3.npz \
  --l1-size 384 \
  --epochs 30 \
  --batch-size 16384 \
  --lr 0.001 \
  --weight-decay 1e-4 \
  --ft-wd 5e-4 \
  --lambda 0.92 \
  --loss-power 2.5 \
  --augment-hflip \
  --factorizer \
  --swa-epochs 5 \
  --gpu-resident \
  --checkpoint-out training/nets/xiangqix_v3_l384_37m.pt \
  --out training/nets/xiangqix_v3.xqnn \
  --verify-bin ./target/release/xiangqix-engine \
  --log-file training/logs/train-v3-l384-37m.log
```

关键特性说明：

- **硬件与缓存**：自动选择 CUDA / MPS / CPU；支持多 `--data` 分片合并解析并写入 `--cache <file.npz>`，配合 `--gpu-resident` 显存常驻与 `--resume <path.pt>` 断点续训
- **`--l1-size {256,384,512}` 与 `--ft-wd`**：支持加宽隐藏层维度；v3.0 实证表明加宽 `L1` 时需配合更大的特征层权重衰减（如 `--ft-wd 5e-4`）及对应样本规模，防止 `EmbeddingBag` 特征权重膨胀与过拟合
- **`--factorizer`**：在 HalfKA 分桶特征之外增设 `1260` 维无王桶共享基特征因子表（`ft_shared`），导出 `.xqnn` v1 时折叠合并入 `ft`，推理零额外开销（同数据集验证 `val_mse` 从 `0.007469` 降至 `0.007093`，600 局 SPRT 净增 `+23.8 ± 18.7 Elo`）
- **`--swa-epochs 5`**：对末 K 个 epoch 权重做均权 SWA 并按无泄漏验证集择优（`v3.0` 37M 实测 `swa_val_mse=0.005659` 优于单轮最佳 `0.005660` 及 `v2.0` 的 `0.006054`）
- **`--lambda 0.92` & `--loss-power 2.5`**：`cp` 目标权重占比 `92%`（亦支持 `--lambda-end` 退火、`--teacher-scale` 调整映射斜率）；幂次损失 `2.5` 在 23M–37M 规模上实测显著优于 `2.0`（另提供 `--balance-buckets` 桶平衡选项）
- **`--augment-hflip`**：按 64 样本块切分验证集避免镜像泄漏，仅对训练集做水平镜像增强，并在导出前打印 8 桶独立 `val_mse`
- **`--verify-bin`**：调用 `xiangqix-engine eval --evalfile` 校验 `startpos`（bucket 7）与残局（bucket 0）的 Python ↔ Rust 量化零误差一致性，同时校验 `max_|acc|` 不溢出 `i16` 范围（`v3.0` 实测 `3881/32767`）

可选 HCE Texel 调参（不替代 NNUE）：

```bash
./target/release/xiangqix-engine tune \
  --data training/data/shard1.epd \
  --epochs 200
```

---

## 4. 加载与抽检

```bash
./target/release/xiangqix-engine eval --evalfile training/nets/xiangqix_v3.xqnn
```

1. 起始局面 `eval` 显示 `mode=nnue` 且数值量级正常（如 `v3.0` 实测 `cp=71`）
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
  --evalfile1 training/nets/xiangqix_v3.xqnn \
  --evalfile2 none \
  --games 400 --movetime 80 --threads 1 --concurrency 8 \
  2>&1 | tee training/logs/sprt-v3-vs-hce.log

# 新网 vs 旧网
./target/release/xiangqix-engine sprt \
  --engine1 ./target/release/xiangqix-engine \
  --engine2 ./target/release/xiangqix-engine \
  --evalfile1 training/nets/xiangqix_v3.xqnn \
  --evalfile2 training/nets/xiangqix_v2.xqnn \
  --games 1000 --movetime 80 --threads 1 --concurrency 8 \
  2>&1 | tee training/logs/sprt-v3-vs-v2.log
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

**实证结论**：在 ARM64 与 23M–30M 量级下，**`.xqnn` v1（`7560 → 256×2 SCReLU → 8`，`loss_power=2.5`）位于该数据区间的精度—速度 Pareto 最优前沿**。

### v3.0 阶段消融与多宽度扩展实证结论

v3.0 在 `29.60M` 与 `36.91M`（含 `67.83M` 水平镜像增强样本）上对“双王 12 桶 / 无正则直接扩宽至 `L1=512` / 扩量 + 正则化 `L1=384` + `i32` NEON SCReLU”做了系统性消融与实盘 SPRT 门控：

1. **12 王桶 Dual-King GPU 消融（`29.60M` 数据集，15 epochs，均使用 `loss_power=2.0` 控制对照）**：
   - `ctrl_6b_l256_screlu`（6 桶对照）：`swa_val_mse=0.006795`（10k `quant WDL MSE=0.005774`）
   - `dk12_samefile_l256_screlu`（12 桶，判断对方将帅是否同纵线）：`swa_val_mse=0.006879`（10k `quant WDL MSE=0.005870`）
   - `dk12_center_l256_screlu`（12 桶，判断对方将帅是否在中央 5 路）：`swa_val_mse=0.006915`（10k `quant WDL MSE=0.005814`）
   - `dk12_best_l384_screlu`（12 桶 + `L1=384`）：15 epoch `swa_val_mse=0.006762`
   - 结论：**12 桶拆分稀释了每个王桶的样本密度，验证损失劣于 6 桶对照**；而加宽特征维度（`L1=384`）改善了表征容量，同时 `pair_psqt` 分支仍重演 `[1,50)` 胶着局面相关性下滑（`r=0.4198` vs `v2` `0.4764`），因此继续锁定纯 HalfKA SCReLU 结构。
2. **未加强特征正则直接在 30M 上扩宽至 `L1=512`（反面门控验证）**：
   - `xiangqix_v3_l512_30m.xqnn`（`7,758,924 B`，`29.60M` raw，`weight_decay=1e-4`）虽将 `swa_val_mse` 从 `0.006054` 降至 `0.005917`，但出现 `FT` 特征表过拟合（`startpos=97cp`、`low_mat_bucket0=2175cp`，胶着区 `[1,50)` 相关性 `r` 从 `0.4764` 跌至 `0.4477`）及 `-7.8%` 1T NPS，1,000 局 `mt80` SPRT 回退 **`-11.8 ± 14.4 Elo`**（`304-338-358`，`LOS 5.4%`，`LLR = -8.06`），且 `400g --nodes 10000` 固定节点对局仍负 **`-13.9 ± 29.0 Elo`**。
3. **扩量至 `36.91M`（`67.83M` 训练）+ 溢出证明 `i32` NEON + `--ft-wd 5e-4` 正则化 `L1=384`（v3.0 正式胜出方案）**：
   - 将总样本扩增至 `36,913,591` 原始（新增 `5.00M` `15k`-node 高深度分片与 `2.31M` Round-4 DAgger），先验证 `L1=256`（`v3_l256_37m`，`swa_val_mse=0.005790`）相对 `v2` 纯网获得 **`+12.2 ± 13.8 Elo`**（`328-293-379 [0.517]`，`LOS 95.8%`）。
   - 再启用 `compute_l2_fits_i32` + `i32` NEON SCReLU（`v2` `bench 11 1` 从 `1.96M` 提速至 `2.03M nps`）并以 `--ft-wd 5e-4` 训练 `L1=384`（`xiangqix_v3.xqnn`，`5,819,212 B`，`swa_val_mse=0.005659`，`max_|acc|=3881/32767`）：`bench 11 1` 为 **`254,456 nodes / 2.02M nps`**（1T **零 NPS 惩罚**），`bench 11 4` 达 **`402,802 nodes / 66ms / 6.10M nps`**，相对 `v3_l256_37m` 再赢 **`+10.4 ± 13.0 Elo`**（`338-308-354 [0.515]`，`LOS 94.2%`），直接对比 `xiangqix_v2.xqnn` 净增 **`+12.5 ± 14.1 Elo`**（`355-319-326 [0.518]`，`LOS 96.0%`，`LLR = +0.98`）。
   - 端到端对比冻结 `v2.0-base + xiangqix_v2.xqnn`：`1T mt80` **`+44.0 ± 13.3 Elo`**（`1,000g`，`LOS 100.0%`）、`4T mt80` **`+43.7 ± 29.6 Elo`**（`200g`，`LOS 99.8%`）、`1T --tc 4000+40` **`+63.2 ± 21.3 Elo`**（`400g`，`LOS 100.0%`）。

### v3.1（M6）阶段 56.32M 扩量与 `L1=512` 实证结论

v3.1 在原有 `36.91M` 基础上新增第 5/6 轮 DAgger 重标片（`5k`/`8k` → `15k` nodes，合计 `+9.40M`）与 2 个 `15k`-node 高深度对局片（`+10.01M`），总库达 **`56,320,592` 原始样本 / `103,157,818` 训练样本 / `2,816,000` 验证样本**（`b0` 训练量 `33,770 → 69,050`，`b1` 训练量 `1.65M → 2.80M`）：

1. **`xiangqix_v3_1.xqnn`（`L1=384`，`5,819,212 B`，`--ft-wd 5e-4`，28 epochs，`sha256: 21f873ce17330c61ea245bae7324082b505a02fb6fefaa51beee894b286064e6`）**：
   - `swa_val_mse = 0.005051`（较 v3.0 `0.005659` 显著下降；`b0: 0.00537→0.00317`，`b1: 0.00703→0.00536`，`b5: 0.00870→0.00799`），`max_|acc|=3788/32767`，量化一致性 `70==70` / `1375==1375`。
   - **纯网 SPRT（同 `v3_1-search` 引擎对 `xiangqix_v3.xqnn`）**：`1T 1,000g mt80` **`+33.1 ± 13.4 Elo`**（`361-266-373 [0.547]`，`LOS 100.0%`，`LLR = +10.00`），`4T 200g mt80` **`+29.6 ± 28.8 Elo`**（`64-47-89 [0.542]`，`LOS 97.9%`）。
2. **正则化 `L1=512`（`56.32M` + `--ft-wd 8e-4`，26 epochs）严谨门控**：
   - 借助 56M 数据量与 `--ft-wd 8e-4` 特征衰减，`xiangqix_v3_1_l512_55m.xqnn`（`7,758,924 B`）将 `swa_val_mse` 进一步压低至 **`0.004936`**，量化一致性 `78==78` / `1655==1655`，彻底消除了 `30M` 阶段的 `-11.8 Elo` 过拟合回退。
   - 然而 `1,000g 1T mt80` 同库正面对决 `l384_55m` 为 **`-0.7 ± 13.1 Elo`**（`301-303-396 [0.499]`，`LOS 45.9%`，`LLR = -4.75`），且 1T `bench 11 1` 吞吐低 `6.7%`（`1.85M` vs `1.98M nps`）；故 **`L1=384` 在 `56M` 量级仍是精度—速度最优选择并晋升为正式 `xiangqix_v3_1.xqnn`**。
3. **v3.1 完整版本端到端验收（`v3_1 + xiangqix_v3_1.xqnn`）**：
   - vs 冻结 `v3_0 + xiangqix_v3.xqnn`：**`+48.3 ± 14.7 Elo`**（`1T 1,000g mt80`，`396-258-346 [0.569]`，`LOS 100.0%`）、**`+47.2 ± 29.9 Elo`**（`4T 200g mt80`，`72-45-83 [0.568]`，`LOS 99.9%`）、**`+66.8 ± 16.8 Elo`**（`1T 600g --tc 4000+40`，`240-126-234 [0.595]`，`LOS 100.0%`）。
   - vs 内置 HCE：**`+516.1 ± 75.8 Elo`**（`1T 400g mt80`，`376-15-9 [0.951]`）与 **`+619.4 ± 173.3 Elo`**（`4T 200g mt80`，`193-4-3 [0.973]`）。

后续升级指引：
1. 若继续冲击更高棋力，建议将高质量对局扩至 `70M+` 并探索 `.xqnn` v2（Pairwise SCReLU / 轻量深层头），且必须坚持以**实盘 NPS 后的 1,000 局 SPRT ≥ +15 Elo** 作为唯一架构升级门槛。
2. 若扩展新的维度（例如突破 `512` 约束），需同步更新 `src/eval/nnue.rs`（`SUPPORTED_L1_SIZES`/`MAX_L1_SIZE`/`NUM_BUCKETS`/`NUM_OUTPUT_BUCKETS`）、`scripts/train_nnue_gpu.py`（`SUPPORTED_L1_SIZES` 与 `xqnn_v1_file_len`）及本文 §0.3 体积表。
3. 改维度后须重新编译引擎并从头重训权重（长度或头校验不匹配会拒绝加载旧网）。

---

## 7. Clean-Room 与合规规范

- **源码纯净**：Rust 引擎代码独立 Clean-room 编写（`MIT OR Apache-2.0`），不链接、不包含或转发任何第三方 GPL 引擎代码。
- **权重隔离**：产品或开源发行包内不捆绑第三方 `.nnue` 文件，始终仅使用自研自训 `.xqnn` v1 权重。
- **仓库边界**：`training/`、`*.nnue`、`*.xqnn`、`*.epd` 与 `__pycache__/` 均位于 `.gitignore`，严禁将训练数据、第三方工具资产或权重文件提交进 Git 仓库。

---

## 8. 工作流清单

```text
[x] cargo build --release && ./scripts/check.sh 通过（57/57 tests, clippy clean）
[x] xiangqix-engine datagen 生成或收集 3 列 EPD（v3.1 14 分片 56.32M 原始 / 103.16M 训练 + 6 轮自对弈 DAgger）
[x] GPU 正式训练 → training/nets/xiangqix_v3_1.xqnn（--l1-size 384 --epochs 28 --ft-wd 5e-4 --lambda 0.92 --loss-power 2.5 --augment-hflip --factorizer --swa-epochs 5 --gpu-resident --verify-bin）
[x] eval 抽检 mode=nnue 且 Python↔Rust 量化零误差（70==70 / 1375==1375，max_|acc|=3788/32767）
[x] sprt 验证：纯网 vs v3.0 (+33.1 1T / +29.6 4T)、完整 v3.1 vs v3.0 (+48.3 1T / +47.2 4T / +66.8 TC)、vs HCE (+516.1 1T / +619.4 4T)
[x] 完成 56.32M 数据平台 + --ft-wd 8e-4 正则化 L1=512（-0.7 Elo @ mt80）实证门控并更新文档（不将 training/ 提交入库）
```
