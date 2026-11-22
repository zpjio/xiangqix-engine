# NNUE 训练步骤（Fairy CC0 老师优先）

本文档描述如何把默认的「手工结构化 NNUE」训成可发行的 `.xqnn`。

**推荐主路径**：用 **Fairy-Stockfish + 官方 CC0 象棋网** 当 UCI 老师生成对局样本，再 `tune-nnue` 训出**你们自己的**小网。  
**可选辅料**：经 AI 筛选后的古谱 / 名局 EPD，按比例混入（见 §2.5）。  
**不要**把 Fairy/Pikafish 的 `.nnue` 塞进内置引擎（格式不兼容）；发行物始终是自训 `.xqnn`。

目标架构（当前）：`1260 → 32×2 → 1`（`piece×square` 双视角，L1=32）。  
原则：**先训满现网并证明增益，再考虑加宽 L1 / HalfKA**。

| 路径 | 用途 | 合规要点 |
|------|------|----------|
| **A. Fairy 老师（推荐）** | 高质量对局 → 主训练集 | Fairy 象棋网 **CC0**；引擎 GPL 仅作**子进程工具**，不链进本 crate |
| B. 古谱 EPD（辅料） | 开局/风格多样性 | 先 AI 筛选再混入；注意棋谱版权来源 |
| C. 内置自对弈 | 无 Fairy 时冒烟 / 保底 | 干净但样本效率低 |
| ❌ Pikafish `pikafish.nnue` | 老师或内置权重 | **未授权禁止商用**；且衍生权重也受限 |

相关代码 / 脚本：

| 步骤 | 入口 | 说明 |
|------|------|------|
| Fairy 老师采数 | `scripts/fairy-teacher-datagen.py` | UCI 子进程驱动 Fairy 自对弈，写出 EPD |
| 古谱 AI 筛选 | `scripts/filter-classical-epd.py` | 用 Fairy 对候选局面打分/过滤后再混入 |
| 内置自对弈采数 | `xiangqix-engine datagen` | `src/tuning.rs`（保底） |
| NNUE 训练 | `xiangqix-engine tune-nnue` | `src/eval/nnue.rs` |
| HCE 调参（可选） | `xiangqix-engine tune` | Texel |
| Elo 验收 | `xiangqix-engine sprt` | `src/matchplay.rs` |

---

## 0. 准备

### 0.1 本引擎

```bash
cd xiangqix-engine
cargo build --release
./scripts/check.sh          # 可选
mkdir -p training/{data,nets,logs,teacher,classical}
```

### 0.2 下载 Fairy 老师（CC0 网）

| 资源 | 地址 |
|------|------|
| 许可说明（Fairy 象棋网 = CC0） | https://www.pikafish.com/en/list.html |
| 同上（GitHub） | https://github.com/official-pikafish/Networks |
| NNUE 列表页 | https://fairy-stockfish.github.io/nnue/ |
| 权重仓库 | https://github.com/fairy-stockfish/Fairy-Stockfish-NNUE |
| 引擎源码 / Release | https://github.com/fairy-stockfish/Fairy-Stockfish |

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
> 你们引擎的 `EvalFile` 只认自有 **`.xqnn`**，二者不可互换。

### 0.3 对照标尺（两套不要混）

开源象棋「谁更强」常见两套数字，**标尺不同，禁止直接横比**。实验日志里请写明用的是哪一套。

#### 标尺 A — 引擎天梯（整引擎对打）

- 代表：卡卡「时间联赛」非平衡开局天梯（持续更新）
- 参考入口：[Pikafish Wiki · vs commercial](https://www.pikafish.com/wiki/en/faq/vs-commercial-engines.html)、皮卡鱼论坛天梯帖
- 测的是：**引擎二进制 + 其默认/配套网 + 搜索** 的综合棋力
- 快照示例（2026-10 附近，以论坛最新为准）：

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
- 标准中国象棋相关条目（以列表页最新为准）：

| 变体 | 网络文件 | vs classical | 日期 | 许可/备注 |
|------|----------|--------------|------|-----------|
| **xiangqi** | `xiangqi-c07e94a5c7cb.nnue` | **+914** | 2025-10-31 | Pikafish 团队为 Fairy 训；**官方称 CC0**；老师主锚点 |
| minixiangqi | `minixiangqi-….nnue` | +604 | 2022-04-26 | 小棋盘，不作标准对照 |
| xiangqihouse | `xiangqihouse-….nnue` | +535 | 2022-06-13 | 混合变体，不作标准对照 |

用途：可复现、可商用叙事下的**开源老师锚点**。  
公开列表里标准象棋 CC0 网实质就是这一颗，没有一长串「开源网天梯」可排。

#### 我们自己的第三套（产品验收）

| 对照 | 怎么测 |
|------|--------|
| 旧默认网 vs 新 `.xqnn` | 本仓库 `sprt --evalfile1/2`（同二进制换网） |
| 自训网 vs Fairy 老师 | 外挂 Fairy+CC0 与加载 `.xqnn` 的 xiangqix-engine 对打（固定 movetime/nodes） |
| 自训网 vs Pikafish | 仅外挂对照；权重不进训练与内置包 |

记录模板（建议写入 `training/logs/`）：

```text
date:
student_net: genN.xqnn
teacher: fairy-stockfish <version> + xiangqi-c07e94a5c7cb.nnue
scale: A-engine-ladder | B-fairy-vs-classical | C-self-sprt
tc: movetime=80 / nodes=...
classical_mix_pct: 0.15
result: ...
```

### 0.4 体积参考（自训 `.xqnn`）

| L1 | `.xqnn` 约 |
|----|------------|
| 32（当前） | ~80 KiB |
| 128 | ~316 KiB |
| 256 | ~630 KiB |

加宽到 128/256 对桌面安装包可忽略；**HalfKA 大网**才会到十几～几十 MiB，应作为独立资源，不要塞进主程序默认二进制。

---

## 1. 冒烟（先通链路）

无 Fairy 时可用内置自对弈冒烟；有 Fairy 时直接用老师小规模采数。

```bash
# --- 方案 A：Fairy 老师冒烟（推荐）---
python3 scripts/fairy-teacher-datagen.py \
  --engine training/teacher/fairy-stockfish \
  --evalfile training/teacher/xiangqi-c07e94a5c7cb.nnue \
  --games 20 \
  --movetime 50 \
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

`eval` 应打印 `hce=… nnue=…`。架构不匹配或校验失败会报错。

---

## 2. 正式采数（主路径：Fairy 老师）

### 2.1 数据格式（与 `tune-nnue` 对齐）

每行：

```text
<fen> | <red_result>
```

- `red_result`：`1.0` 红胜 / `0.0` 黑胜 / `0.5` 和棋  
- 标签来自**整局结果**（老师对局或古谱结局），不是把 Fairy 的 `.nnue` 拷进学生网

### 2.2 老师采数命令

```bash
python3 scripts/fairy-teacher-datagen.py \
  --engine training/teacher/fairy-stockfish \
  --evalfile training/teacher/xiangqi-c07e94a5c7cb.nnue \
  --games 2000 \
  --movetime 80 \
  --concurrency 4 \
  --opening-plies 6 \
  --out training/data/gen1-fairy.epd \
  2>&1 | tee training/logs/fairy-datagen-gen1.log
```

推荐规模（L1=32）：

| 阶段 | 老师局数 | movetime | 说明 |
|------|----------|----------|------|
| 冒烟 | 20–50 | 30–50ms | 通链路 |
| 第一代 | 1k–4k | 60–100ms | 通常已明显强于纯自对弈同量级 |
| 加数据 | 累计 1万+ | 80–200ms | 平台期再加 |

老师路径相对自对弈：**同等局数样本质量更高**，一般不必先堆到自对弈那种「数万弱局」。

### 2.3 老师协议要点（实现约定）

`scripts/fairy-teacher-datagen.py` 按下列约定工作：

1. 每个 worker 启动 Fairy 子进程：`uci` → `UCI_Variant=xiangqi` → `EvalFile=<cc0.nnue>` → `isready`
2. 每局：随机开局种子 → 双方均由 **同一 Fairy+CC0 网** 应手（老师自对弈）
3. 中局采样安静局面，对局结束后用红方结果打标签
4. 写出 `fen | result`，供 `tune-nnue` 直接使用

### 2.4 保底：内置自对弈

```bash
./target/release/xiangqix-engine datagen \
  --games 4000 --nodes 8000 --concurrency 8 \
  --out training/data/gen1-self.epd
```

可与老师数据按行合并（格式相同），但**正式提强以老师数据为主**。

### 2.5 可选：古谱 / 名局 EPD 混入（先 AI 筛选）

古谱适合当**配菜**（开局与风格多样性），不适合当主粮。混入前应用 Fairy 老师做筛选，丢掉对训练有害的样本。

#### 为什么要先筛

| 问题 | 不筛的后果 |
|------|------------|
| 人类错着 / 缓着 | 结局标签与局面「真实好坏」不一致 |
| 开局重复、残局枯燥 | 过拟合少数定式 |
| 已决胜负的一边倒 | 梯度噪声大、学不到细微差 |
| 来源版权不清 | 商用发行风险 |

#### 输入准备

把古谱转成与主集相同的行格式（需自备转换；本仓库不内置古谱文件）：

```text
training/classical/raw.epd
# 每行: <fen> | <red_result>
```

`red_result` 取该谱最终结果（红胜 1.0 / 黑胜 0.0 / 和 0.5）。无法判定结局的谱直接丢弃。

#### AI 筛选（Fairy 打分）

```bash
python3 scripts/filter-classical-epd.py \
  --engine training/teacher/fairy-stockfish \
  --evalfile training/teacher/xiangqi-c07e94a5c7cb.nnue \
  --in training/classical/raw.epd \
  --out training/classical/filtered.epd \
  --movetime 30 \
  --min-abs-cp 30 \
  --max-abs-cp 600 \
  --agree \
  --dedupe \
  2>&1 | tee training/logs/filter-classical.log
```

筛选规则（脚本默认，可调）：

| 规则 | 含义 | 训练动机 |
|------|------|----------|
| `min-abs-cp` / `max-abs-cp` | 老师 \|cp\| 落在区间内 | 去掉「已杀穿」与「完全平淡无信息」 |
| `--agree` | 老师评估方向与 `red_result` 一致（和棋放宽） | 丢掉明显「结果与局面不符」的错着谱 |
| 跳过将军中 / 可选跳过刚吃子后 | 更偏安静评估局面 | 与主 datagen 采样习惯对齐 |
| `--dedupe` | 按 FEN（去时钟字段）去重 | 避免古谱重复局面刷权重 |
| 开局手数过滤（可选） | 丢掉极早开局复读 | 开局多样性交给 OwnBook / 老师种子 |

> 筛选用的是 **Fairy 静态搜索分**，不是把 Fairy 网写进学生；学生仍只看 `fen \| result`。

#### 混入比例与合并

建议第一代：

| 来源 | 占比 |
|------|------|
| Fairy 老师 EPD | **80–90%** |
| 筛选后古谱 EPD | **10–20%** |

```bash
# 例：老师 9 份 + 古谱筛选 1 份（按行数近似，而非文件数）
python3 - <<'PY'
from pathlib import Path
import random
random.seed(1)
teacher = Path("training/data/gen1-fairy.epd").read_text().splitlines()
classic = Path("training/classical/filtered.epd").read_text().splitlines()
# 目标混入 15% 古谱
n_c = min(len(classic), max(1, int(len(teacher) * 0.15 / 0.85)))
classic = random.sample(classic, n_c) if len(classic) > n_c else classic
merged = teacher + classic
random.shuffle(merged)
Path("training/data/gen1-mixed.epd").write_text("\n".join(merged) + "\n")
print(f"teacher={len(teacher)} classic={len(classic)} total={len(merged)}")
PY

./target/release/xiangqix-engine tune-nnue \
  --data training/data/gen1-mixed.epd \
  --epochs 100 \
  --out training/nets/gen1.xqnn
```

对照实验建议：同老师数据下跑 **0% vs 15% 古谱** 各一版 `sprt`，确认混入有增益或至少不掉分，再固定比例。

#### 合规

- 只使用你有权用于训练的棋谱来源；不确定的不要进发行训练集  
- 古谱筛选日志保留来源清单，便于审计  

---

## 3. 训练 NNUE（tune-nnue）

```bash
./target/release/xiangqix-engine tune-nnue \
  --data training/data/gen1-mixed.epd \
  --epochs 100 \
  --out training/nets/gen1.xqnn \
  2>&1 | tee training/logs/tune-nnue-gen1.log
```

- 从手工默认网初始化，输出量化 `.xqnn`
- 对局时引擎仍是 **HCE + 残局 + NNUE** 混合（`evaluate_hybrid`）
- `--epochs` 默认 100；以抽检 / SPRT 为准，勿盲加

可选 HCE Texel（不替代 NNUE）：

```bash
./target/release/xiangqix-engine tune \
  --data training/data/gen1-mixed.epd \
  --epochs 200
```

---

## 4. 验收总览（训练完成后做什么）

训练结束产出 `training/nets/genN.xqnn` 后，按 **四级门禁** 验收；前两级不过就不要进 SPRT。

| 级别 | 目的 | 通过标准（经验） |
|------|------|------------------|
| L0 文件 | 网能加载 | `EvalFile` 无报错，`isready` → `readyok` |
| L1 抽检 | 局面/战术不崩 | 开局 eval 量级正常；战术/残局不胡闹 |
| L2 SPRT | 相对内置默认网有增益 | 固定时限、单线程；Elo 下界 > 0 且 LOS ≳ 95% |
| L3 对照（可选） | 混古谱 / 相对老师天花板 | 0% vs 15% 古谱；或桌面端 vs Fairy 体感 |

日志建议统一落在 `training/logs/`，文件名带代数与时限，便于回溯。

---

## 5. L0 / L1：加载与抽检

```text
setoption name Use NNUE value true
setoption name EvalFile value training/nets/gen1.xqnn
isready
```

交互抽检清单：

1. 起始局面 `eval`：分值量级正常（不要离谱爆炸或恒 0）  
2. 战术局面 `go depth 12` / `go movetime 1000`：能抓明显得子/杀  
3. 常见例和 / 例胜残局：不乱送、不无意义长将  

桌面端：引擎设置里指定 `.xqnn`，用人机「入门 / 大师」各打几局做体感抽检。

---

## 6. L2：SPRT（候选网 vs 默认网）

`sprt` 支持 `--evalfile1` / `--evalfile2`，可在**同一二进制**上对比内置默认网与候选 `.xqnn`：

```bash
BASE=./target/release/xiangqix-engine
CAND=training/nets/gen1.xqnn

# 默认网 (engine1) vs 候选网 (engine2)
$BASE sprt \
  --engine1 "$BASE" \
  --engine2 "$BASE" \
  --evalfile2 "$CAND" \
  --games 80 --movetime 80 --threads 1 --concurrency 6 \
  2>&1 | tee training/logs/sprt-gen1-vs-default-mt80.log
```

读结果时注意符号：

- 输出是 **engine1 相对 engine2** 的胜/负/和与 Elo  
- 上例里候选在 engine2：若候选更强，会看到 engine1 **负 Elo**（或把候选放 `--engine1` + `--evalfile1`，正 Elo 更直观）

推荐固定条件：

- `--threads 1`（避免线程噪声）  
- 同一 `movetime`（或 `--nodes`）做整代对比  
- 至少 40–80 局起；接近 0 Elo 时加到 200+ 再下结论  

通过标准（经验）：Elo 95% 区间下界 > 0，且 LOS 明显（≳ 95%）；LLR 越过上界可提前停。

可选：外部工具也可用包装脚本注入 `EvalFile`：

```bash
python3 scripts/uci-evalfile-wrapper.py \
  --engine ./target/release/xiangqix-engine \
  --evalfile training/nets/gen1.xqnn
```

---

## 7. L3：对照实验（可选但建议）

1. **古谱混入**：同老师数据下 `0%` vs `15%` 古谱各训一版，再各跑一轮 L2 SPRT，确认混入有增益或不掉分后再固定比例。  
2. **相对老师天花板**：桌面端外挂 Fairy-Stockfish + CC0 象棋网 vs 内置加载候选 `.xqnn`，短时限小样本；用于估「还差老师多少」，不进发行判决。  
3. **发行前包装对打**：把候选网打进新包，旧发行包 vs 新包再 SPRT 一次，确认打包路径无回归。

---



## 8. 何时加宽 L1

1. L1=32 + **老师数据**加大后仍平台 → 加宽到 **128**（必要时 256）  
2. 改 `L1_SIZE` 后必须重编、重训（旧 `.xqnn` 不兼容）  
3. HalfKA 特征放到加宽且闭环稳定之后（路线图 M3）

---

## 9. 发行与合规（必读）

**可以：**

- 用 Fairy **子进程** + **CC0 象棋 `.nnue`** 生成训练样本  
- 用 Fairy 筛选后的古谱 EPD **按比例混入**  
- 发行自训 **`.xqnn`**（及手工 clean-room 默认网）  
- 产品里继续允许用户**外挂**任意 UCI 引擎（含 Pikafish），与内置权重分离  

**不可以 / 不要：**

- 把 `pikafish.nnue` 当老师或内置权重（未授权商用 + 衍生限制）  
- 把 Fairy 的 `.nnue` 当作本引擎 `EvalFile`（格式不是 `.xqnn`）  
- 把 GPL 的 Fairy 源码链进 `xiangqix-engine` crate  
- 未授权棋谱直接进商用训练集  

法务建议：上线前对「CC0 老师网 + 蒸馏学生网 + 古谱来源」再确认一版；本文不构成法律意见。

---

## 10. 工作流清单

```text
[ ] 下载 Fairy 可执行文件 + CC0 象棋 .nnue
[ ] fairy-teacher-datagen 冒烟 → smoke-fairy.epd
[ ] tune-nnue 冒烟 → smoke.xqnn + EvalFile eval 通过
[ ] 正式 Fairy 采数 → genN-fairy.epd
[ ] （可选）古谱 raw.epd → filter-classical-epd → filtered.epd → 10–20% 混入
[ ] tune-nnue → genN.xqnn
[ ] L0 加载 + L1 抽检通过
[ ] L2 SPRT：候选网 vs 默认网有增益（--evalfile2）
[ ] （建议）L3：0% vs 15% 古谱对照；可选 vs Fairy 体感
[ ] 记录引擎版本、网文件名、games/movetime/epochs/Elo，并标明标尺 A/B/C
[ ] 平台期再议 L1 加宽；勿过早 HalfKA
```

一句话口令：**Fairy（CC0）当老师出主数据 → 古谱先 AI 筛选再少量混入 → 训自己的 `.xqnn` → 验收发行；Pikafish 权重不进训练与内置包。对照时天梯与 Fairy+914 两套标尺不要混。**
