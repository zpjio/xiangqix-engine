# NNUE 训练步骤（`.xqnn` v1 / v2 / v3 自研架构与 Clean-Room 管线）

本文档描述如何使用本引擎自研训练管线生成自对弈 / 蒸馏数据集，并训练可随产品发行的 **`.xqnn` v1**、**`.xqnn` v2** 与 **`.xqnn` v3** 网络。**引擎不内置默认 NNUE 权重**：未通过 `EvalFile` 加载 `.xqnn` 时，自动按内置 Tapered HCE + 残局规则库评估。

当前三版本架构：

- **特征编码（v1 / v2 / v3 共用）**：6 王桶 HalfKA（按己方王位置分桶 + 水平镜像），`7560` 特征 = `6 × 14 × 90`；搜索内使用 64 字节展开 Lazy Accumulator 延迟增量推进 + 零拷贝 Null-Move 累加器 + `FinnyTable` 王桶增量缓存
- **`.xqnn` v1（`L1 ∈ {256, 384, 512}`）**：`7560 → L1×2 SCReLU → 8`（按棋盘总子力分 8 个输出桶），溢出严格证明的 `i32` `aarch64` NEON & `x86_64` AVX2 内核；体积 `3,879,500 B` / `5,819,212 B` / `7,758,924 B`
- **`.xqnn` v2（`L1 ∈ {384, 512}`）**：`7560 → L1×2（Pairwise CReLU >> 9）→ 16 → 32（16 CReLU ∥ 15 SCReLU >> 7 ∥ 1 unclamped Linear passthrough >> 6）→ L3(/8128) × 8 桶`；集成预转置 SDOT tile + 寄存器分块 **`aarch64` `vdotq_laneq_s32` / 基线 NEON** 与 **`x86_64` AVX2 `_mm256_maddubs_epi16`** 整数点积内核（自动回退标量路径）；体积 **`5,857,100 B`**（`L1=384`）/ **`7,809,100 B`**（`L1=512`）
- **`.xqnn` v3（v5.0 默认推荐，`L1 ∈ {384, 512}`, `L2 ∈ {16, 32}`）**：在 v2 深层头上新增 **8 输出桶增量 `i32` PSQT**（`psqt_weights: [7560][8]` `i16`，NEON `vaddw_s16` / AVX2 `_mm256_cvtepi16_epi32` 随 `NnueAccumulator` 与 `FinnyEntry` 零开销增量维护，输出项 `(us_psqt[ob] - them_psqt[ob]) / 2` 与 `l3_sum` 同尺度相加后 `/ 8128`）；`L1=384, L2=16` 体积 **`5,978,060 B`（`5.70 MiB`）**，常驻 `8 MiB` L3 缓存
- **量化**：v1 使用 `QA = 255`、`QB = 64`、`EVAL_SCALE = 400`；v2 / v3 在训练末期启用 bit-exact STE **QAT（`--qat-epochs 6`）** 对齐导出量化边界（`>> 9`、`>> 7`、`>> 6`、`/ 2`、`/ 8128`），文件末尾均含 8 字节 FNV-1a 校验

原则：**先在同一架构上扩量高深度样本并用 SPRT 证明增益，再结合吞吐、量化验证相关性与特征正则评估加宽 `L1` 或升级网络结构**。

相关代码与入口：

| 步骤 | 入口 | 说明 |
|------|------|------|
| 内置自对弈采数 | `xiangqix-engine datagen` | `src/tuning.rs`，支持 `--evalfile` 引导迭代强化、`--openings <path.epd>` UHO 多样化开局与 `--seed` 多轮去重采数，直接写出 3 列 EPD |
| NNUE 训练（CPU） | `xiangqix-engine tune-nnue` | `src/eval/nnue.rs`，随机初始化 + AdamW，输出 `.xqnn` v1，适合小规模冒烟 |
| NNUE 训练（GPU） | `scripts/train_nnue_gpu.py` | PyTorch（CUDA / MPS / CPU），支持 `--arch {v1,v2,v3}`、`--l2-size {16,32}`、`--qat-epochs`、`--base-cache`、`--l1-size`、`--ft-wd`、`--loss-power-end`、`--legacy-prefix-weight`、`--factorizer`、`--swa-epochs` 及 8 桶零误差校验 |
| 搜索超参 SPSA 调优 | `xiangqix-engine spsa` | `src/matchplay.rs` / `src/search/params.rs`，支持 `--group all\|lmr\|pruning\|node_prune\|tactical` 与 `--openings <path.epd>` UHO 成对调参 |
| HCE 调参（可选） | `xiangqix-engine tune` | Texel 参数拟合 |
| Elo 验收 | `xiangqix-engine sprt` | `src/matchplay.rs`，支持 `--movetime` / `--nodes` / `--tc BASE+INC`、`--openings <path.epd>` 及 `--evalfile1/--evalfile2` 独立指定权重或 `none` |

---

## 0. 准备

### 0.1 构建与本地工作目录

```bash
cd xiangqix-engine
cargo build --release
./scripts/check.sh          # 可选：fmt / clippy (-D warnings) / 全部单测 / bench 冒烟
mkdir -p training/{data,nets,logs,openings}
```

`training/`、`*.nnue`、`*.xqnn`、`*.epd` 均已加入 `.gitignore`：任何训练数据、模型 checkpoint、实验日志与本地工具产物**都不要提交进 Git 仓库**。

### 0.2 对照标尺建议

实验日志中建议固定记录 `tc`（`movetime` 或 `nodes`）、线程数（`1T`/`4T`）、开局套书（标准或 UHO `--openings`）、`games`、五项式（Pentanomial）分布、Elo 差值与 `LOS`：

| 对照场景 | 命令行参数摘要 |
|----------|----------------|
| 新 `.xqnn` vs HCE 基线 | `sprt --evalfile1 training/nets/xiangqix_v4_0.xqnn --evalfile2 none --games 400 --movetime 80` |
| 新 `.xqnn` vs 旧 `.xqnn` | `sprt --evalfile1 training/nets/xiangqix_v4_0.xqnn --evalfile2 training/nets/xiangqix_v3_1.xqnn --games 1000 --movetime 80` |
| 锦标赛时钟与 UHO 端到端验收 | `sprt --engine1 ./training/xiangqix-engine-v4_0 --engine2 ./training/xiangqix-engine-v3_1-frozen --evalfile1 training/nets/xiangqix_v4_0.xqnn --evalfile2 training/nets/xiangqix_v3_1.xqnn --games 600 --tc 4000+40`（可附 `--openings training/openings/uho_v4_2000.epd`） |

### 0.3 体积参考（`.xqnn` v1 / v2 / v3，特征维度固定 `7560`，输出 8 桶）

| 格式 | L1 / L2 | 文件长度 | 适用说明 |
|------|---------|----------|----------|
| `.xqnn` v1 | `256` | `3.70 MiB（3,879,500 B）` | v1–v2 默认紧凑配置 |
| `.xqnn` v1 | `384` | `5.55 MiB（5,819,212 B）` | v3.0–v3.1 SCReLU 配置 |
| `.xqnn` v1 | `512` | `7.40 MiB（7,758,924 B）` | v1 高容量上限，需强 `--ft-wd` 防过拟合 |
| `.xqnn` v2 | `384 / 16` | `5.59 MiB（5,857,100 B）` | v4.0 Pairwise + `16→32`（Slot-31 Passthrough）+ STE QAT |
| `.xqnn` v2 | `512 / 16` | `7.45 MiB（7,809,100 B）` | v2 高容量上限 |
| **`.xqnn` v3（v5.0 推荐）** | **`384 / 16`** | **`5.70 MiB（5,978,060 B）`** | v2 + 8 桶增量 PSQT，常驻 `8 MiB` L3；同 `77M` 库对比 v2 净胜 `+8.3`（1T）/ `+25.5`（4T），`102M` 实测纯网再赢 `+23.7`（1T）/ `+26.7`（4T） |
| `.xqnn` v3 | `384 / 32` | `5.75 MiB（6,028,236 B）` | 加宽 L2 消融项：验证 MSE 更低但受 L2 寄存器与 4T `-9.2%` NPS 拖累，1T SPRT 劣于 `L2=16`（`-18.4 Elo`） |

> `from_bytes` 根据头部的 `version ∈ {1, 2, 3}`、`l1` 与 `out_buckets | (l2_out << 16)` 自动校验严格文件长度与 8 字节 FNV-1a 校验和。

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
| v3.1 扩量（14 分片，`L1=384`） | `56.32M` 原始 / `103.16M` 训练 | 5k–15k nodes + 6 轮 DAgger | `swa_val_mse` 从 `0.005659` 降至 `0.005051`，纯网再赢 `+33.1 ± 13.4 Elo`（1T）/ `+29.6 ± 28.8 Elo`（4T） |
| v4.0 扩量（18 分片，`.xqnn` v2 `L1=384`） | `77.04M` 原始 / `140.50M` 训练 | 5k–20k nodes + 9 轮 DAgger + 残局专项片 | `swa_val_mse` 降至 `0.003980`（`quant_val_mse=0.003979`），同搜索框架对比 `v3_1` 纯网再赢 `+46.5 ± 13.8 Elo`（1T） |
| **v5.0 扩量（23 分片，`.xqnn` v3 `L1=384, L2=16`）** | **`102.15M` 原始 / `185.97M` 训练** | 5k–25k nodes + 12 轮 DAgger（含 3 轮 UHO 引导）+ 2 个 `22k–25k` 高深度片 | `quant_val_mse` 降至 **`0.003680`**（`b0=0.00047`, `r[1,50)=0.47396`, `r[50,200)=0.76092`），同搜索框架对比 `v4_0` 纯网再赢 **`+23.7 ± 13.4 Elo`**（1T）/ **`+26.7 ± 24.6 Elo`**（4T） |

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

- **硬件与缓存**：自动选择 CUDA / MPS / CPU；支持多 `--data` 分片合并解析并写入 `--cache <file.npz>`（亦可通过 `--base-cache` 在既有 `.npz` 上增量合并新分片），配合 `--gpu-resident` 显存常驻与 `--resume <path.pt>` 断点续训
- **`.xqnn` v2 与 `--qat-epochs`**：指定 `--arch v2` 训练 Pairwise CReLU (`>> 9`) + `16→32`（`16 CReLU ∥ 15 SCReLU >> 7 ∥ 1 Linear` Slot-31 passthrough）深层头（`HalfKaPairwiseMlpNet`），通过 `--qat-epochs K` 在末 K 个 epoch 启用 bit-exact STE 量化感知训练与量化验证集评估（`quant_val_mse`、`pearson_r`）
- **`--l1-size {256,384,512}` 与 `--ft-wd`**：v2 当前支持 `L1 ∈ {384, 512}`（v1 支持 `{256, 384, 512}`）；实证表明加宽 `L1` 时需配合 `--ft-wd 5e-4` 及充足样本规模，防止特征权重膨胀与过拟合
- **`--factorizer`**：在 HalfKA 分桶特征之外增设 `1260` 维无王桶共享基特征因子表（`ft_shared`），导出 `.xqnn` 时折叠合并入 `ft`，推理零额外开销
- **`--swa-epochs 5`**：对末 K 个 epoch 权重做均权 SWA 并按无泄漏验证集择优（`v4.0` 77M 实测 `swa_val_mse=0.003980` / `quant_val_mse=0.003979`）
- **`--lambda 0.92` & `--loss-power 2.5`**：`cp` 目标权重占比 `92%`（亦支持 `--lambda-end` 退火、`--teacher-scale` 调整映射斜率）；幂次损失 `2.5` 在多阶段实测均稳定占优（另提供 `--balance-buckets` 桶平衡选项）
- **`--augment-hflip`**：按 64 样本块切分验证集避免镜像泄漏，仅对训练集做水平镜像增强，并在导出前打印 8 桶独立 `val_mse`
- **`--verify-bin`**：调用 `xiangqix-engine eval --evalfile` 在全 8 个子力桶（`b0_pc3..b7_pc32`）上校验 Python ↔ Rust 量化 `0 cp` 零误差一致性，同时校验 `max_|acc|` 不溢出 `i16` 范围（`v4.0` 实测 `2743/32767`）

`v4.0`（`.xqnn` v2 + `--qat-epochs 4`）增量合并训练参考命令：

```bash
python3 -B scripts/train_nnue_gpu.py \
  --arch v2 \
  --base-cache training/data/dataset_55m_v3_1.npz \
  --data training/data/dagger_r7.epd training/data/dagger_r8.epd training/data/shard9_d20k.epd training/data/dagger_r9.epd \
  --cache training/data/dataset_77m_v4.npz \
  --l1-size 384 \
  --epochs 28 \
  --qat-epochs 4 \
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
  --checkpoint-out training/nets/xiangqix_v4_v2_l384_76m.pt \
  --out training/nets/xiangqix_v4_0.xqnn \
  --verify-bin ./target/release/xiangqix-engine \
  --log-file training/logs/train-v4-v2-l384-76m.log
```

`v5.0`（`.xqnn` v3 + `--qat-epochs 6` + `102.15M` 高深度 UHO 增量合并）训练参考命令：

```bash
python3 -B scripts/train_nnue_gpu.py \
  --arch v3 \
  --l1-size 384 \
  --l2-size 16 \
  --base-cache training/data/dataset_77m_v4.npz \
  --data training/data/dagger_r10.epd training/data/dagger_r11.epd training/data/dagger_r12.epd training/data/shard10_d22k.epd training/data/shard11_d25k.epd \
  --cache training/data/dataset_102m_v5.npz \
  --epochs 30 \
  --qat-epochs 6 \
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
  --checkpoint-out training/nets/xiangqix_v5_102m_w10.pt \
  --out training/nets/xiangqix_v5_0.xqnn \
  --verify-bin ./target/release/xiangqix-engine \
  --log-file training/logs/train-v5-102m-w10.log
```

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

`sprt` 会按 `--evalfile1/--evalfile2` 分别向双方转发 `Use NNUE` + `EvalFile`，并可通过 `--openings <path.epd>` 加载自定义 / UHO 开局套书，直接完成**新网 vs HCE** 或 **新网 vs 旧网**验收：

```bash
# 新网 vs HCE 基线（--evalfile2 none 表示纯 HCE）
./target/release/xiangqix-engine sprt \
  --engine1 ./target/release/xiangqix-engine \
  --engine2 ./target/release/xiangqix-engine \
  --evalfile1 training/nets/xiangqix_v4_0.xqnn \
  --evalfile2 none \
  --games 400 --movetime 80 --threads 1 --concurrency 18 \
  2>&1 | tee training/logs/sprt-v4-vs-hce.log

# 新网 vs 旧网（可选附 --openings training/openings/uho_v4_2000.epd）
./target/release/xiangqix-engine sprt \
  --engine1 ./target/release/xiangqix-engine \
  --engine2 ./target/release/xiangqix-engine \
  --evalfile1 training/nets/xiangqix_v4_0.xqnn \
  --evalfile2 training/nets/xiangqix_v3_1.xqnn \
  --games 1000 --movetime 80 --threads 1 --concurrency 18 \
  2>&1 | tee training/logs/sprt-v4-vs-v3_1.log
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

### v4.0（M7）阶段 `.xqnn` v2 架构升级、STE QAT 与 `77.04M` 实证结论

v4.0 在原有 `56.32M` 库基础上新增 3 轮自对弈重标 DAgger 片（`8k/12k → 15k/20k` nodes）与 1 个 `20k`-node 残局专项对局片（合计 `+20,720,920`），总库扩增至 **`77,041,512` 原始样本 / `140,504,068` 训练样本 / `3,852,096` 验证样本**：

1. **`55M` 控制对照前置验证（架构单因素门控）**：
   - 先在同一 `55M` 库上以 `--arch v2 --qat-epochs 4` 训练 `xiangqix_v4_v2_l384_55m.xqnn`（`5,857,100 B`）：`swa_val_mse=0.004521`（较 `v3_1` `0.005051` 下降 `10.5%`）、`quant_val_mse=0.004519`、`pearson_r[1,50)=0.44108`、`pearson_r[50,200)=0.73867`，全 8 桶 `0 cp` 误差，`bench 11 1 = 1.89M nps`（对比 v1 `-1.0%`）；同搜索核心 `1T 1,000g mt80` SPRT 直接击败 `xiangqix_v3_1.xqnn` **`+14.6 ± 14.1 Elo`**（`335-293-372 [0.521]`，`LOS 97.9%`，`LLR = +1.79`）。
2. **`77.04M` 控制三角对比与正式晋升门控（`xiangqix_v4_0.xqnn`）**：
   - **`xiangqix_v4_0.xqnn`（`.xqnn` v2 `L1=384`，`5,857,100 B`，`sha256: 427bbcaf06492262237efe871c481216f3548222932030af1d1c6f9ffd9ecba9`）**：`swa_val_mse=0.003980`、`quant_val_mse=0.003979`、`pearson_r[1,50)=0.46238`、`pearson_r[50,200)=0.75255`；分桶 MSE `b0=0.00119, b1=0.00276, b2=0.00252, b3=0.00289, b4=0.00524, b5=0.00690, b6=0.00565, b7=0.00262`；`max_|acc|=2743/32767`，全 8 桶（`b0=1364..b7=47`）Python ↔ Rust `0 cp` 一致；`bench 11 1 = 274,388 (2.00M nps)`。
   - **同库 `.xqnn` v2 vs `.xqnn` v1 架构门控**：同 `77.04M` 库 `.xqnn` v1（`v4_v1_l384_76m.xqnn`，`swa_val_mse=0.004513`、`quant_val_mse=0.004535`）虽单核 NPS 略高（`2.14M` vs `2.00M`），但 `v4_v2_l384_76m` 在 `1T 1,000g mt80` 净胜 **`+9.0 ± 13.2 Elo`**（`311-285-404 [0.513]`，`LOS 91.0%`），`4T 200g mt80` 净胜 **`+5.2 ± 28.7 Elo`**（`62-59-79 [0.507]`，`LOS 63.9%`）。
   - **同库 `L1=512` vs `L1=384` 宽度门控**：`v4_v2_l512_76m.xqnn`（`7,809,100 B`，`swa_val_mse=0.003900`、`quant_val_mse=0.003899`、`11 1 = 1.82M nps`）对比 `v4_v2_l384_76m` 在 `1T 1,000g mt80` 录得 **`-1.4 ± 12.6 Elo`**（`291-295-414 [0.498]`，`LOS 41.5%`，`LLR = -5.47`），故晋升 `l384` 为 **`xiangqix_v4_0.xqnn`**。
   - **纯网 SPRT（同搜索核心对比 `xiangqix_v3_1.xqnn`）**：`1T 1,000g mt80` **`+46.5 ± 13.8 Elo`**（`380-247-373 [0.567]`，`LOS 100.0%`，`LLR = +15.08`）。
3. **v4.0（`v0.3.0`）完整版本端到端验收与配对 UHO / 分组 SPSA**：
   - 使用 `--openings training/openings/uho_v4_2000.epd`（2,000 个 depth-7 验证 `[25, 95]` cp 均衡开局）对 `--group tactical` / `pruning` / `lmr` 执行 250 轮 SPSA（`36g/iter @ 30ms c18`）：门控实盘 SPRT 分别为 `+2.1 ± 11.4 Elo`（`LOS 64.0% < 75%`）、`-6.9 ± 11.2 Elo`（`LOS 11.2%`）与 `-8.7 ± 11.7 Elo`（`LOS 7.3%`），全部依严苛门控规则回退，保留已收敛搜索默认参数。
   - **Final `bench`（`bench-v4_0-final.log`）**：`bench 8 1 = 56,196 nodes / 1.61M nps`、`bench 11 1 = 274,388 nodes / 1.78M nps`、`bench 11 4 = 459,107 nodes / 5.67M nps`、`bench 11 8 = 1,093,936 nodes / 10.52M nps`。
   - **四项 Grand SPRT Matrix（`xiangqix-engine-v4_0 + xiangqix_v4_0.xqnn` vs 冻结 `v3.1 + xiangqix_v3_1.xqnn`）**：
     - `1T 标准开局 mt80 (1,000g)`：**`+42.2 ± 13.4 Elo`**（`363-242-395 [0.560]`，`LOS 100.0%`，`LLR = +14.19`）
     - `4T Lazy SMP mt80 (300g)`：**`+62.0 ± 23.3 Elo`**（`112-59-129 [0.588]`，`LOS 100.0%`，`LLR = +7.79`）
     - `1T 锦标赛时钟 --tc 4000+40 (600g)`：**`+48.4 ± 14.6 Elo`**（`207-124-269 [0.569]`，`LOS 100.0%`，`LLR = +14.17`）
     - `1T UHO 套书 mt80 (600g)`：**`+38.4 ± 18.9 Elo`**（`177-111-312 [0.555]`，`LOS 100.0%`，`LLR = +6.20`）

### v5.0（M8）阶段 `.xqnn` v3 增量 PSQT、`102.15M` 高深度 UHO 语料与聚焦 LMR SPSA 实证结论

v5.0 先在内核与搜索层完成预转置 `vdotq_laneq_s32` SDOT、64 字节展开累加器、Lemire 128-bit 精确容量 TT（`4T +32.5 ± 17.9 Elo`）与 `1024` 精度分数 LMR + 子节点 `cutoff_cnt`（`+7.3 ± 12.3 Elo`），随后在评估与数据端开展严格单因素门控：

1. **`77.04M` 控制消融（锁定 `.xqnn` v3 最佳结构与配方）**：
   - **L2 宽度门控（`L2=32` vs `L2=16`）**：同库加宽 `L2=32`（`6,028,236 B`）虽将 `quant_val_mse` 从 `0.003911` 压至 `0.003889`，但 `4T` NPS 下降 `9.2%`（`4.60M` vs `5.07M`），`1T 1,000g mt80` UHO 实盘回退 **`-18.4 ± 13.9 Elo`**（`194-247-559 [0.473]`，`LOS 0.5%`，`LLR = -11.32`），淘汰 `L2=32`。
   - **损失幂次与 PSQT 正则单因素验证**：`--loss-power-end 2.1` + `--qat-epochs 4` + 对线性 `psqt` 施加 `ft-wd 5e-4` 虽数值拉低 `p=2` 验证 MSE，但导致 `[1,50)` 相关性跌至 `0.43828` 且 `1T` 对 `v4_0` 回退 `-3.8 ± 13.3 Elo`；恢复恒定 `--loss-power 2.5 --qat-epochs 6 --swa-epochs 5` 并将线性 `psqt`/`psqt_shared` 归入标准 `--weight-decay 1e-4` 后，同 `77.04M` 库下 `quant_val_mse`（`0.003967` vs `0.003979`）、`r[1,50)`（`0.46280` vs `0.46238`）、`r[50,200)`（`0.75389` vs `0.75255`）全面超越 `v4_0`，实盘 UHO SPRT 净胜 **`+8.3 ± 13.9 Elo`**（`1T 1,000g`，`LOS 88.0%`）与 **`+25.5 ± 23.2 Elo`**（`4T 300g`，`LOS 98.5%`，`LLR = +2.24`）。
2. **`102.15M` 高深度 UHO 语料扩量与权重门控（`xiangqix_v5_0.xqnn`）**：
   - 在 `77.04M` 基础上新增 3 轮 UHO 引导自对弈 DAgger 重标片（`10k/11k/12k → 20k/22k/25k` nodes，合计 `+15,114,900`）与 2 个 `22k/25k`-node 高深度对局片（`+9,995,368`），总库达 **`102,151,780` 原始样本 / `185,966,709` 训练样本 / `5,107,584` 验证样本**。
   - **旧分片降权对照**：`--legacy-prefix-weight 15205096:0.5`（`w05`，`r[1,50)=0.46850`）对均匀权重（`w10`，`r[1,50)=0.47396`）在 `1T 1,000g mt80` UHO 录得 **`-4.2 ± 13.5 Elo`**（`207-219-574 [0.494]`，`LOS 27.3%`），表明保留完整开中局广度更优；故晋升均匀全量 **`xiangqix_v5_0.xqnn`**（`.xqnn` v3 `L1=384, L2=16`，`5,978,060 B`，`sha256: c6926eb4d8f112f0d707b27c4ca2b1f15d64b02a9a5d2f3675e76b38ad501f46`）：`quant_val_mse=0.003680`、`r[1,50)=0.47396`、`r[50,200)=0.76092`、`b0=0.00047`、`max_|acc|=3282/32767`，全 8 桶（`b0=1611..b7=63`）`0 cp` 一致。
   - **纯网 SPRT（同 `v5_0-search` 引擎对比 `xiangqix_v4_0.xqnn`）**：`1T 1,000g mt80` UHO **`+23.7 ± 13.4 Elo`**（`256-188-556 [0.534]`，`LOS 100.0%`，`LLR = +5.87`），`4T 300g mt80` UHO **`+26.7 ± 24.6 Elo`**（`78-55-167 [0.538]`，`LOS 98.4%`，`LLR = +2.15`）。
3. **v5.0（`v0.4.0`）聚焦 LMR SPSA 与四项 Grand SPRT Matrix**：
   - 在 `xiangqix_v5_0.xqnn` 上以 `--group lmr --iters 200 --games-per-iter 48 --movetime 50` 调优分数 LMR 参数，收敛至 `lmr_base_x100=96, lmr_div_x100=278, lmr_hist_div=10613, lmr_deeper_base=39`，`1T 1,000g mt80` UHO 门控净胜 **`+14.3 ± 12.0 Elo`**（`194-153-653 [0.520]`，`LOS 99.0%`，`LLR = +2.27`）并合入正式版。
   - **Final `bench`（`bench-v5_0-final.log`）**：`bench 8 1 = 48,185 (1.61M nps)`、`bench 11 1 = 337,318 (1.88M nps)`、`bench 11 4 = 326,261 (5.72M nps)`、`bench 11 8 = 738,464 (9.72M nps)`。
   - **四项 Grand SPRT Matrix（`xiangqix-engine-v5_0 + xiangqix_v5_0.xqnn` vs 冻结 `v4.0 + xiangqix_v4_0.xqnn`）**：
     - `1T 标准开局 mt80 (1,000g)`：**`+19.1 ± 13.7 Elo`**（`330-275-395 [0.527]`，`LOS 99.7%`，`LLR = +3.75`）
     - `4T Lazy SMP mt80 (300g)`：**`+16.2 ± 20.2 Elo`**（`93-79-128 [0.523]`，`LOS 94.3%`，`LLR = +1.18`）
     - `1T 锦标赛时钟 --tc 4000+40 (600g)`：**`+17.4 ± 14.8 Elo`**（`184-154-262 [0.525]`，`LOS 98.9%`，`LLR = +2.60`）
     - `1T UHO 套书 mt80 (600g)`：**`+27.3 ± 16.8 Elo`**（`151-104-345 [0.539]`，`LOS 99.9%`，`LLR = +4.76`）

后续升级指引：
1. 若继续冲击更高棋力，建议将高深度 UHO DAgger 语料扩至 `130M+` 并持续跟踪残局桶（`b0..b2`）与 `[1,50)` 胶着区间相关性；结构升级继续坚持**实盘 NPS 后 1,000 局 SPRT 显著正收益**的单一门控准绳。
2. 若扩展新的维度或格式版本，需同步更新 `src/eval/nnue.rs`（`SUPPORTED_L1_SIZES` / `V2_L1_SIZES` / `V3_L2_SIZES` / `MAX_L1_SIZE`）、`scripts/train_nnue_gpu.py` 及本文 §0.3 体积表。
3. 改维度后须重新编译引擎并从头重训权重（长度或头校验不匹配会拒绝加载旧网）。

---

## 7. Clean-Room 与合规规范

- **源码纯净**：Rust 引擎代码独立 Clean-room 编写（`MIT OR Apache-2.0`），不链接、不包含或转发任何第三方 GPL 引擎代码。
- **权重隔离**：产品或开源发行包内不捆绑第三方 `.nnue` 文件，始终仅使用自研自训 `.xqnn` v1/v2/v3 权重。
- **仓库边界**：`training/`、`*.nnue`、`*.xqnn`、`*.epd` 与 `__pycache__/` 均位于 `.gitignore`，严禁将训练数据、第三方工具资产或权重文件提交进 Git 仓库。

---

## 8. 工作流清单

```text
[x] cargo build --release && ./scripts/check.sh 通过（65/65 tests, clippy clean）
[x] 多深度自对弈 / UHO DAgger 采数（v5.0 共 23 分片 102.15M 原始 / 185.97M 训练 + 12 轮 DAgger）
[x] GPU 正式训练 → training/nets/xiangqix_v5_0.xqnn（--arch v3 --l1-size 384 --l2-size 16 --epochs 30 --qat-epochs 6 --ft-wd 5e-4 --lambda 0.92 --loss-power 2.5 --augment-hflip --factorizer --swa-epochs 5 --gpu-resident --verify-bin）
[x] eval 全 8 桶抽检 mode=nnue 且 Python↔Rust 量化零误差（b0..b7 全部 0 cp 误差，max_|acc|=3282/32767）
[x] sprt 验证：77M v3 vs v2 (+8.3 1T / +25.5 4T)、L2=32 vs 16 (-18.4 淘汰)、102M w05 vs w10 (-4.2 保留均匀)、纯网 vs v4.0 (+23.7 1T / +26.7 4T)、聚焦 LMR SPSA (+14.3 1T)、完整 v5.0 vs v4.0 (+19.1 1T / +16.2 4T / +17.4 TC / +27.3 UHO)
[x] 更新文档并通过 Clean-Room 审计（不将 training/ 提交入库）
```
