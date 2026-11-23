# NNUE 训练步骤（Fairy CC0 老师优先）

本文档描述如何训练可发行的自训 `.xqnn` 网络。**引擎不再内置默认 NNUE 权重**：未通过 `EvalFile` 加载 `.xqnn` 时按 Tapered HCE 评估。

**推荐主路径**：用 **Fairy-Stockfish + 其官方 CC0 象棋网** 当 UCI 老师生成对局样本，再用 `tune-nnue`（CPU）或 `scripts/train_nnue_gpu.py`（GPU）训出**你们自己的**网络。  
**不要**把 Fairy/Pikafish 的 `.nnue` 塞进内置引擎（格式不兼容）；发行物始终是自训 `.xqnn`。

当前架构（`.xqnn` v3，向下兼容 `.xqnn` v2）：

- 6 王桶 HalfKA（按己方王位置分桶 + 水平镜像），`7560` 特征 = `6 × 14 × 90`
- `7560 → 256×2 → 8`（按棋盘总子力分 8 个输出桶），SCReLU 激活，搜索内使用 Lazy Accumulator 延迟增量推进
- 量化：`QA = 255`、`QB = 64`、`EVAL_SCALE = 400`；文件含 FNV-1a 校验
- 固定文件长度：v3 为 `3_879_500` 字节，v2 兼容加载为 `3_872_300` 字节（`src/eval/nnue.rs` 与 `scripts/train_nnue_gpu.py` 同步）

原则：**先训满现网并用 SPRT 证明增益，再考虑加宽 L1 / 增加桶**。

| 路径 | 用途 | 合规要点 |
|------|------|----------|
| **A. Fairy 老师（推荐）** | 高质量对局 → 标签数据 | 为 Fairy-Stockfish **xiangqi 变体**训练的网为 **CC0**；Fairy 引擎为 **GPL-3.0**，仅作**子进程工具**，不链接、不随仓库或安装包分发 |
| B. 内置自对弈 | 无 Fairy 时冒烟 / 保底 | 干净（自有代码）但样本效率低 |
| ❌ Pikafish `pikafish.nnue` | 老师或内置权重 | **未授权禁止商用**；由其派生的权重同样受限 |

相关代码 / 脚本：

| 步骤 | 入口 | 说明 |
|------|------|------|
| Fairy 老师采数 | `scripts/fairy-teacher-datagen.py` | UCI 子进程驱动 Fairy 自对弈，写出 EPD（默认 3 列蒸馏格式） |
| 内置自对弈采数 | `xiangqix-engine datagen` | `src/tuning.rs`（保底） |
| NNUE 训练（CPU） | `xiangqix-engine tune-nnue` | `src/eval/nnue.rs`，随机初始化 + AdamW |
| NNUE 训练（GPU） | `scripts/train_nnue_gpu.py` | PyTorch（CUDA / MPS / CPU），可直接导出 `.xqnn` v2 |
| HCE 调参（可选） | `xiangqix-engine tune` | Texel |
| Elo 验收 | `xiangqix-engine sprt` | `src/matchplay.rs`，支持 `--evalfile1/--evalfile2` |

---

## 0. 准备

### 0.1 本引擎

```bash
cd xiangqix-engine
cargo build --release
./scripts/check.sh          # 可选
mkdir -p training/{data,nets,logs,teacher}
```

`training/`、`*.nnue`、`*.xqnn`、`*.epd` 均已加入 `.gitignore`：**老师二进制、第三方网、自训网都不要进仓库**。

### 0.2 下载 Fairy 老师（CC0 网）

| 资源 | 地址 |
|------|------|
| **CC0 依据**（Fairy xiangqi 权重许可说明） | https://github.com/official-pikafish/Networks （README 的 `NNUE-License` 段） |
| CC0 LICENSE 正文 | https://github.com/official-stockfish/networks/blob/master/LICENSE |
| Fairy NNUE 列表页 | https://fairy-stockfish.github.io/nnue/ |
| 权重仓库 | https://github.com/fairy-stockfish/Fairy-Stockfish-NNUE |
| 引擎源码 / Release（**GPL-3.0**） | https://github.com/fairy-stockfish/Fairy-Stockfish |
| Pikafish 自有权重许可（**对照，非 CC0**） | https://www.pikafish.com/en/list.html |

> **CC0 只覆盖「为 Fairy-Stockfish xiangqi 变体训练的权重」。** Pikafish Networks README 明确写道：这些网虽由 Pikafish 训练数据派生，但 "are licensed under CC0 license … they are not constrained by this license"。  
> `pikafish.nnue` 本体仍**禁止未授权商用**（`pikafish.com/en/list.html` 是商用授权名单与违约公示页，不是 CC0 声明），两者不要混为一谈。  
> Fairy-Stockfish 可执行文件是 GPL-3.0：仅本地下载、作为子进程调用；**不要**提交到仓库或打进安装包。

当前列表中的象棋网示例（以列表页最新为准）：

- `xiangqi-c07e94a5c7cb.nnue`

建议目录：

```text
training/teacher/
  fairy-stockfish          # 可执行文件（自行按平台编译或下 Release）
  xiangqi-c07e94a5c7cb.nnue
```

UCI 握手后加载老师网：

```
uci
setoption name UCI_Variant value xiangqi
setoption name EvalFile value /abs/path/to/xiangqi-c07e94a5c7cb.nnue
isready
```

> Fairy 的 `EvalFile` 是 **HalfKA 系 `.nnue`**，只给老师进程用。  
> 你们引擎的 `EvalFile` 认自有 **`.xqnn` v3 / v2**，二者不可互换。

### 0.3 对照标尺（两套不要混）

开源象棋「谁更强」常见两套数字，**标尺不同，禁止直接横比**。实验日志里请写明用的是哪一套。

#### 标尺 A — 引擎天梯（整引擎对打）

- 代表：卡卡「时间联赛」非平衡开局天梯（持续更新）
- 参考入口：[Pikafish Wiki · vs commercial](https://www.pikafish.com/wiki/en/faq/vs-commercial-engines.html)、皮卡鱼论坛天梯帖
- 测的是：**引擎二进制 + 其默认/配套网 + 搜索** 的综合棋力
- 快照示例（第三方数据，**以论坛最新为准**，本仓库不对此背书；2026-10 附近）：

| 排名 | 引擎 | 约 Elo | 备注 |
|------|------|--------|------|
| 1 | 皮卡鱼（如 2026-09-25） | ~4021 | 开源引擎；**权重未授权不得商用** |
| 2 | 旋风 NN 等 | ~4004 | 闭源商业 |
| … | … | … | … |

用途：外挂天花板、产品「跟最强差多少」的体感对照。  
**不要**把天梯 Elo 当成 Fairy 列表里的 +914。

#### 标尺 B — Fairy 公开 `.nnue` 列表（相对古典评估）

- 入口：https://fairy-stockfish.github.io/nnue/
- 测的是：同一 Fairy 引擎下，**某 `.nnue` 相对内置古典评估** 的 Elo 增益（不是引擎互打天梯）
- 标准中国象棋相关条目（第三方数据，以列表页最新为准）：

| 变体 | 网络文件 | vs classical | 日期 | 许可/备注 |
|------|----------|--------------|------|-----------|
| **xiangqi** | `xiangqi-c07e94a5c7cb.nnue` | **+914** | 2025-10-31 | 为 Fairy-Stockfish 训练；**CC0**；老师主锚点 |
| minixiangqi | `minixiangqi-….nnue` | +604 | 2022-04-26 | 小棋盘，不作标准对照 |
| xiangqihouse | `xiangqihouse-….nnue` | +535 | 2022-06-13 | 混合变体，不作标准对照 |

用途：可复现、可商用叙事下的**开源老师锚点**。  
公开列表里标准象棋 CC0 网实质就是这一颗，没有一长串「开源网天梯」可排。

#### 我们自己的第三套（产品验收）

| 对照 | 怎么测 |
|------|--------|
| 旧网 vs 新 `.xqnn` | `sprt --evalfile1 old.xqnn --evalfile2 new.xqnn` |
| 自训网 vs Fairy 老师 | 外挂 Fairy+CC0 与加载 `.xqnn` 的 xiangqix-engine 对打（固定 movetime/nodes） |
| 自训网 vs Pikafish | 仅外挂对照；权重不进训练与内置包 |

记录模板（建议写入 `training/logs/`）：

```text
date:
student_net: genN.xqnn
teacher: fairy-stockfish <version> + xiangqi-c07e94a5c7cb.nnue
scale: A-engine-ladder | B-fairy-vs-classical | C-self-sprt
tc: movetime=80 / nodes=...
result: ...
```

### 0.4 体积参考（`.xqnn` v3，特征维度固定 7560，输出 8 桶）

| L1 | `.xqnn` v3 约 |
|----|----------------|
| **256（当前）** | **~3.70 MiB（3,879,500 B）** |
| 512 | ~7.40 MiB（7,758,956 B） |

> 旧版 `.xqnn` v2（L1=256，单输出桶，`3,872,300 B`）引擎仍直接兼容加载。

---

## 1. 冒烟（先通链路）

无 Fairy 时可用内置自对弈冒烟；有 Fairy 时直接用老师小规模采数。

```bash
# --- 方案 A：Fairy 老师冒烟（推荐）---
python3 scripts/fairy-teacher-datagen.py \
  --engine training/teacher/fairy-stockfish \
  --evalfile training/teacher/xiangqi-c07e94a5c7cb.nnue \
  --games 20 \
  --nodes 5000 \
  --out training/data/smoke-fairy.epd

# --- 方案 B：内置自对弈冒烟（无老师时）---
./target/release/xiangqix-engine datagen \
  --games 60 --nodes 2000 --concurrency 6 \
  --out training/data/smoke.epd

# 短训（两种数据格式相同）
./target/release/xiangqix-engine tune-nnue \
  --data training/data/smoke-fairy.epd \
  --epochs 20 \
  --out training/nets/smoke.xqnn
```

UCI 加载自训网检查：

```
uci
setoption name Use NNUE value true
setoption name EvalFile value training/nets/smoke.xqnn
isready
position startpos
eval
quit
```

`eval` 应打印 `mode=nnue ...`（未加载网时为 `mode=hce ...`）。架构不匹配或校验失败会报错。命令行等价写法：

```bash
./target/release/xiangqix-engine eval --evalfile training/nets/smoke.xqnn
```

---

## 2. 正式采数（主路径：Fairy 老师）

### 2.1 数据格式（与两个训练器对齐）

**3 列蒸馏格式（脚本默认、推荐）：**

```text
<fen> | <red_cp> | <red_result>
```

- `red_cp`：老师搜索的评分，红方视角（cp）
- `red_result`：`1.0` 红胜 / `0.0` 黑胜 / `0.5` 和棋
- 训练器按 `λ` 混合老师 WDL 与对局结果（默认 `λ = 0.75`）

**2 列结果格式（`--legacy-2col` 或旧数据）：**

```text
<fen> | <red_result>
```

标签来自**整局结果**（老师对局），不是把 Fairy 的 `.nnue` 拷进学生网。

### 2.2 老师采数命令

```bash
python3 scripts/fairy-teacher-datagen.py \
  --engine training/teacher/fairy-stockfish \
  --evalfile training/teacher/xiangqi-c07e94a5c7cb.nnue \
  --games 2000 \
  --nodes 5000 \
  --concurrency 4 \
  --opening-plies 6 \
  --out training/data/gen1-fairy.epd \
  2>&1 | tee training/logs/fairy-datagen-gen1.log
```

> `--nodes 0` 时回退到 `--movetime <ms>`；网络太慢时可改用固定 movetime。

推荐规模（L1=256）：

| 阶段 | 老师局数 | 节点/movetime | 说明 |
|------|----------|---------------|------|
| 冒烟 | 20–50 | 3000–5000 nodes | 通链路 |
| 第一代 | 1k–4k | 5000 nodes 或 60–100ms | 通常已明显强于纯自对弈同量级 |
| 加数据 | 累计 1万+ | 5000–20000 nodes | 平台期再加 |

老师路径相对自对弈：**同等局数样本质量更高**，一般不必先堆到自对弈那种「数万弱局」。

### 2.3 老师协议要点（与实现一致）

`scripts/fairy-teacher-datagen.py` 按下列约定工作：

1. 每个 worker 启动 Fairy 子进程：`uci` → `UCI_Variant=xiangqi` → `EvalFile=<cc0.nnue>` → `isready`
2. 每局：随机走若干合法开局手（`--opening-plies`，或内置开局种子）→ 双方均由 **同一 Fairy+CC0 网** 应手（老师自对弈）
3. 采样：累计手数 `>= 6` 且**非吃子**、`|cp| <= 1500` 的安静局面，记录该局面老师 `score cp`
4. 终局裁定：`|红方 cp| >= 1200` 连续 6 手即判胜负；`halfmove >= 120` 判和；其余按 max-plies 判和
5. 写出 `fen | red_cp | red_result`（`--legacy-2col` 时退化为 `fen | result`），供 `tune-nnue` / GPU 训练器直接使用

可选增强（后续可做，非必须）：

- 学生（xiangqix-engine）vs 老师，只采学生走子后的局面
- 过滤被将军局面，或按 WDL 分桶采样

### 2.4 保底：内置自对弈

无 Fairy 或只想验证工具链时：

```bash
./target/release/xiangqix-engine datagen \
  --games 4000 --nodes 8000 --concurrency 8 \
  --out training/data/gen1-self.epd
```

可与老师数据按行合并（格式相同），但**正式提强以老师数据为主**。

---

## 3. 训练 NNUE

### 3.1 CPU（`tune-nnue`）

```bash
./target/release/xiangqix-engine tune-nnue \
  --data training/data/gen1-fairy.epd \
  --epochs 100 \
  --out training/nets/gen1.xqnn \
  2>&1 | tee training/logs/tune-nnue-gen1.log
```

- **随机初始化**（不再有内置默认网），输出量化 `.xqnn` v3（引擎同时兼容 v2）
- 命令行 `tune-nnue` 适合冒烟与小数据；百万级样本请用 GPU 脚本
- 对局时引擎使用 **Pure NNUE**（`evaluate_pure_nnue_acc`）或以 HCE 为兜底

### 3.2 GPU（`scripts/train_nnue_gpu.py`，推荐正式训练）

```bash
python3 scripts/train_nnue_gpu.py \
  --data training/data/gen1-fairy.epd \
  --epochs 60 \
  --batch-size 16384 \
  --lambda 0.75 --lambda-end 0.50 \
  --augment-hflip \
  --out training/nets/gen1.xqnn \
  --verify-bin ./target/release/xiangqix-engine
```

- 自动选择 CUDA / MPS / CPU
- 支持 2 列与 3 列数据，`--lambda` / `--lambda-end` 控制老师 WDL 与对局结果的混合及两阶段退火
- `--verify-bin` 会调用 `xiangqix-engine eval --evalfile` 同时校验 `startpos`（bucket 7）与残局（bucket 0）的 Python ↔ Rust 量化一致性
- 导出前会打印 `max_|acc|` 以确认 i16 不溢出

可选 HCE Texel（不替代 NNUE）：

```bash
./target/release/xiangqix-engine tune \
  --data training/data/gen1-fairy.epd \
  --epochs 200
```

---

## 4. 加载与抽检

```text
setoption name Use NNUE value true
setoption name EvalFile value training/nets/gen1.xqnn
```

1. 起始局面 `eval` 显示 `mode=nnue` 且量级正常
2. 战术局面 `go depth 12` / `go movetime 1000`
3. 常见例和 / 例胜残局不胡闹

桌面端也可在引擎设置里指定 `.xqnn` 做人机抽检。

---

## 5. SPRT / 验收

`sprt` 现在会按 `--evalfile1/--evalfile2` 分别向两个引擎转发 `Use NNUE` + `EvalFile`，因此可以直接做**新网 vs 旧网**：

```bash
./target/release/xiangqix-engine sprt \
  --engine1 ./target/release/xiangqix-engine \
  --engine2 ./target/release/xiangqix-engine \
  --evalfile1 training/nets/gen0.xqnn \
  --evalfile2 training/nets/gen1.xqnn \
  --games 80 --movetime 80 --threads 1 --concurrency 6 \
  2>&1 | tee training/logs/sprt-gen1.log
```

- 用 `--evalfileX none`（或 `hce`）可让该侧走纯 HCE，用于「网 vs HCE」对照
- 同一个 `EvalFile` 时输出标签里会带上网络路径，便于日志区分
- 通过标准（经验）：固定时限、单线程，Elo 区间下界 > 0 且 LOS 明显

---

## 6. 何时加宽 L1 / 加桶

1. L1=256 + **老师数据**加大后仍平台 → 加宽到 **512**（或调整王桶 / 输出桶）
2. 改尺寸需要**三处同步**：`src/eval/nnue.rs` 的 `L1_SIZE`/`NUM_BUCKETS`/`NUM_OUTPUT_BUCKETS`、`scripts/train_nnue_gpu.py` 的对应常量与 `XQNN_V3_FILE_LEN`、以及文档 0.4 体积表
3. 必须重编、重训（旧 `.xqnn` 版本/尺寸不兼容，`from_bytes` 会直接报错）

---

## 7. 发行与合规（必读）

**可以：**

- 用 Fairy **子进程** + **CC0 象棋 `.nnue`** 生成训练样本
- 发行**自训** `.xqnn`（训练数据/权重来源按本文留档）
- 产品里继续允许用户**外挂**任意 UCI 引擎（含 Pikafish），与内置权重分离

**不可以 / 不要：**

- 把 `pikafish.nnue` 当老师或内置权重（未授权商用 + 衍生限制）
- 把 Fairy 的 `.nnue` 当作本引擎 `EvalFile`（格式不是 `.xqnn`）
- 把 GPL 的 Fairy 源码/二进制链进或打进 `xiangqix-engine` 仓库与发行包
- 把 `training/`、`*.nnue`、`*.xqnn` 提交进 git（已在 `.gitignore` 中）

**举证要点（对外审计时按此说明）：**

- 代码：Rust 实现为独立编写，未链接/内联任何 GPL 引擎代码
- 权重：自训 `.xqnn`；老师为 **CC0** 的 Fairy-Stockfish xiangqi 网（出处见 §0.2）
- 老师进程：GPL-3.0 程序仅以 UI 子进程方式调用，不随产品分发

法务建议：上线前对「CC0 老师网 + 蒸馏学生网」再确认一版；本文不构成法律意见。

---

## 8. 工作流清单

```text
[ ] 下载 Fairy 可执行文件 + CC0 象棋 .nnue（放 training/teacher/，不要提交）
[ ] fairy-teacher-datagen 冒烟 → smoke-fairy.epd
[ ] tune-nnue / train_nnue_gpu 冒烟 → smoke.xqnn，eval 显示 mode=nnue
[ ] 正式 Fairy 采数 → genN-fairy.epd
[ ] GPU 正式训练 → genN.xqnn（记录 λ / batch / epochs）
[ ] 抽检 + sprt --evalfile1/2 相对基线有增益
[ ] 记录引擎版本、网文件名、games/nodes/epochs/Elo，并标明标尺 A/B/C
[ ] 平台期再议 L1 加宽 / 加桶
```

一句话口令：**Fairy（CC0）当老师出数据 → 训自己的 `.xqnn` → 验收发行；Pikafish 权重不进训练与内置包。对照时天梯与 Fairy+914 两套标尺不要混。**
