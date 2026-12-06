# Pingshui-GPT（平水韵古典诗词小模型）

<p align="center">
  <strong>从零实现的字符级中文古典诗词 GPT（29.4M 参数）+ 平水韵严格律约束解码 + 多维重排序</strong>
</p>

<p align="center">
  <a href="https://github.com/saudademjj/pingshui-gpt/releases"><img src="https://img.shields.io/github/v/release/saudademjj/pingshui-gpt?label=GitHub%20Release" alt="Release"></a>
  <a href="https://huggingface.co/lixdj/pingshui-gpt"><img src="https://img.shields.io/badge/Hugging%20Face-lixdj%2Fpingshui--gpt-yellow?logo=huggingface" alt="Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"></a>
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg" alt="PyTorch">
  <img src="https://img.shields.io/badge/Params-29.4M-blue.svg" alt="Params">
</p>

**Pingshui-GPT** 是一个不依赖 `transformers` 等高层封装、纯 PyTorch 从零手写的字符级古典诗词生成系统，历经 **v1 → v10** 十轮迭代：

- **现代轻量主干（`src/model.py`）**：手写 Pre-Norm Transformer、RoPE、RMSNorm、SwiGLU、QK-Norm、Weight Tying、KV-Cache 与句末平仄/韵部辅助头；冠军模型 **`v10_sm_hq`** 仅 **29.4M 参数**，普通笔记本 CPU / Apple Silicon MPS 即可秒级推理。
- **千万字级多体裁语料**：基于全唐诗 + 全宋诗 + 全宋词去重清洗后的 **320,756 首 / 2,233 万字** 语料训练，支持五言绝句（`5jj`）、七言绝句（`7jj`）、五言律诗（`5lv`）、七言律诗（`7lv`）以及古体诗与宋词词牌（`[CIPAI]`）。
- **神经 + 符号混合格律控制**：
  - **平水韵严口径**（含入声字与多音字真实映射，避免普通话新韵误判）；
  - **解码协议 v2**（`src/constrained_decode.py`）：首句韵部预定 + 多音字候选集交集锁韵 + 禁重韵 + 禁同句重字 + 阶梯放松兜底；
  - **多维重排序 v2**（`src/coherence_ranker.py`）：天气/昼夜/季节逻辑矛盾检测 + 同义场合掌检测 + 雅俗 OOD bigram 先验 + 起承转合打分。
- **开箱即用**：内置命令行生成脚本、FastAPI Web 写诗界面（含历史与收藏持久化）以及 150+ 单元测试。

---

## 精选生成样例（`v10_sm_hq`，29.4M）

以下均为 `v10_sm_hq` 在平水韵严格律约束下直出（摘自 [`docs/blind_ab_v9_vs_v10.md`](docs/blind_ab_v9_vs_v10.md) 与 [`docs/v10_v9_head2head.json`](docs/v10_v9_head2head.json)）：

| 体裁 | 题目 / 词牌 | 生成作品 |
| --- | --- | --- |
| **五言绝句** (`5jj`) | 《山中》 | 松窗四面开，风露入诗材。不问人间事，何如醉里杯。 |
| **五言绝句** (`5jj`) | 《明月》 | 明月照高楼，清光入酒瓯。此中无限景，都下几多愁。 |
| **七言绝句** (`7jj`) | 《寒山》 | 一掬清泉漱玉潺，石梁横路到云间。白云只在松梢上，留个人闲住此山。 |
| **五言律诗** (`5lv`) | 《千里》 | 十载别沧浪，今朝过故乡。客心伤旅鬓，春色近行装。江远潮犹在，天寒草半黄。离魂不可问，归棹隔潇湘。 |
| **七言律诗** (`7lv`) | 《明月》 | 明月清风万里秋，月华如水夜中流。人从海上来云表，人在天涯独树头。未有一尘容我老，何须三叠送君愁。西风更待吹残烛，明夕清光共上楼。 |
| **宋词** (`ci`) | 《浣溪沙·春游》 | 雨歇云收暝绿，风回麦弄新红。谁知倦客不归否，又见满天风露中。短发萧疏霜后鬓，旧醅浓淡酒边风。 |

---

## 快速开始

### 1. 安装依赖

```bash
git clone https://github.com/saudademjj/pingshui-gpt.git
cd pingshui-gpt
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 下载预训练权重

仓库已自带词表（`checkpoints/tokenizer_v10.json`）、平水韵静态表（`data/v9/pingshui_table.json`）与同义场词典。权重同时托管在 **GitHub Releases** 与 **Hugging Face Hub（[lixdj/pingshui-gpt](https://huggingface.co/lixdj/pingshui-gpt)）**，运行脚本自动下载并校验 SHA256：

```bash
# 默认从 GitHub Releases 下载冠军模型 v10_sm_hq.pt (~115 MB)
python scripts/download_weights.py

# 或从 Hugging Face Hub 下载（国内可加 HF_ENDPOINT=https://hf-mirror.com）
python scripts/download_weights.py --source hf

# 如需全部权重（v10_sm_hq + v10_sm_dpo + v9）
python scripts/download_weights.py --all
```

> GitHub 源若较慢，可传入镜像前缀：`python scripts/download_weights.py --mirror https://gh-proxy.com/`（或设置 `GITHUB_PROXY`）；Hugging Face 源支持 `HF_ENDPOINT=https://hf-mirror.com`。

### 3. 写诗（CLI & Web UI）

**命令行生成（自动加载 `checkpoints/v10_sm_hq.pt`）：**

```bash
# 五言绝句（启用平水韵约束解码，prompt 作为诗题）
python src/generate.py --prompt "孤舟" --format 5jj --constrained --n 3

# 五言律诗
python src/generate.py --prompt "千里" --format 5lv --constrained

# 七言绝句 / 七言律诗
python src/generate.py --prompt "明月" --format 7jj --constrained
python src/generate.py --prompt "寒山" --format 7lv --constrained
```

**启动 Web 界面：**

```bash
python src/server.py --host 0.0.0.0 --port 8088
# 浏览器访问 http://127.0.0.1:8088
```

---

## 核心实验结果

### 1. 容量扫描：数据决定模型上限（A100-40GB，32 万首 / 2,233 万字语料）

在统一 192-token 公平验证集上对比三档容量，**29.4M 的 `v10_sm` 取得最优验证集困惑度**；继续放大到 46.1M 时开始出现轻微过拟合：

| 候选 | 结构（层 / 头 / 维 / block） | 参数量 | Fair Val Loss (192) | Fair Val PPL | 结论 |
| --- | --- | ---: | ---: | ---: | --- |
| `v10_s` | 8 / 8 / 384 / 192 | 18.45M | 3.7003 | 40.46 | 偏欠拟合 |
| **`v10_sm`** | **10 / 8 / 448 / 256** | **29.39M** | **3.6699** | **39.25** | **胜出（容量甜蜜点）** |
| `v10_m` | 12 / 12 / 512 / 384 | 46.06M | 3.6767 | 39.52 | 开始过拟合 |

随后在 `v10_sm` 全量训练模型上，利用平水韵严口径 + 无合掌 + 低 OOD 筛选出的 **148,476 首高质量子集**进行低学习率课程微调，产出最终冠军 **`v10_sm_hq`**（Holdout Loss = **3.6162**，Holdout PPL = **37.20**）。

### 2. `v9` vs `v10_sm_hq` 同台严口径评测

所有指标均采用**平水韵严口径**（含首句入韵校验与多音字救场上限；每体裁 10 首共 40 首，见 [`docs/v10_v9_head2head.json`](docs/v10_v9_head2head.json)）：

| 模型 | 解码模式 | 格式合规 | 严口径完全合律 | 严口径出韵 | 重韵率 | 合掌率 | 雅俗 OOD ↓ | 起承转合 ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v9` (5.65M) | Baseline | 95.0% | 55.0% | 27.5% | 17.5% | 2.5% | 0.0307 | 0.840 |
| **`v10_sm_hq` (29.4M)** | **Baseline** | **100.0%** | **75.0%** | **5.0%** | **12.5%** | 2.5% | **0.0200** | **0.870** |
| `v9` (5.65M) | Constrained | 100.0% | 97.5% | 2.5% | 0.0% | 2.5% | 0.0396 | 0.840 |
| **`v10_sm_hq` (29.4M)** | **Constrained** | **100.0%** | **100.0%** | **0.0%** | **0.0%** | 2.5% | **0.0307** | **0.890** |
| `v9` (5.65M) | Rerank (N=5) | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0122 | 0.970 |
| **`v10_sm_hq` (29.4M)** | **Rerank (N=5)** | **100.0%** | **100.0%** | **0.0%** | **0.0%** | **0.0%** | **0.0070** | **0.970** |

> 即使完全关闭约束解码（纯 Baseline 直出），`v10_sm_hq` 的严口径完全合律率也比 `v9` 提升了 **+20.0pp**（55% → 75%，五言律诗单体裁达 90%），严口径出韵率从 **27.5% 降至 5.0%**。

---

## 可用权重（[GitHub Releases `v10.0`](https://github.com/saudademjj/pingshui-gpt/releases/tag/v10.0) / [Hugging Face Hub](https://huggingface.co/lixdj/pingshui-gpt)）

| 权重文件 | 参数量 | 架构要点 | 说明 |
| --- | ---: | --- | --- |
| `v10_sm_hq.pt` | 29.39M | 10L/8H/448D, RoPE, RMSNorm, SwiGLU, QK-Norm, Prosody Head | **默认推荐**：v10 冠军模型（全量预训练 + HQ 课程微调） |
| `v10_sm_dpo.pt` | 29.39M | 同上 | v10 DPO 偏好对齐对照版本 |
| `mini_gpt_v9.pt` | 5.65M | 6L/6H/240D, RoPE, RMSNorm, GELU | 轻量级 v9 基线模型（搭配 `tokenizer_v9.json`） |

---

## 从零复现训练与测试

```bash
# 运行单元测试
python -m unittest discover -s tests -p "test_*.py"

# 1. 拉取并清洗全唐诗 + 全宋诗 + 全宋词（约 32 万首 / 2233 万字）
python src/prepare_data_v10.py
python src/build_diction_ngram.py --poems data/v10/poems.jsonl

# 2. 训练 v10 预训练模型（带格律辅助损失）
python src/train_5090_v10.py --variant v10_sm --aux_loss

# 3. 高质量子集课程微调 & DPO 对齐
python src/finetune_v10_hq.py --ckpt checkpoints/v10/v10_sm_final.pt --out checkpoints/v10/v10_sm_hq.pt
python src/dpo_v10.py build-pairs --ckpt checkpoints/v10/v10_sm_hq.pt --out data/v10/pref_pairs.jsonl
python src/dpo_v10.py train --ckpt checkpoints/v10/v10_sm_hq.pt --pairs data/v10/pref_pairs.jsonl --out checkpoints/v10/v10_sm_dpo.pt

# 4. 统一严口径评测
python src/eval_v10_models.py --ckpt checkpoints/v10_sm_hq.pt --tokenizer checkpoints/tokenizer_v10.json --mode rerank --per_format 100
```

---

## 目录结构

```text
pingshui-gpt/
├── src/
│   ├── model.py                 # 从零实现 MiniGPT（RoPE / RMSNorm / SwiGLU / QK-Norm / KV-Cache / 辅助头）
│   ├── config.py                # 模型与训练配置
│   ├── tokenizer.py             # 字符级词表与 PUA 控制 token（向后兼容 v5–v10）
│   ├── pingshui.py              # 平水韵表构建与多音字查询
│   ├── prosody_pingshui.py      # 平水韵严口径格律检测
│   ├── constrained_decode.py    # 格律约束解码 v2（首句预定 + 交集锁韵 + 阶梯兜底）
│   ├── coherence_ranker.py      # 多维重排序（逻辑一致 / 合掌 / 雅俗 OOD / 起承转合）
│   ├── prepare_data_v10.py      # 多体裁 32 万首语料构建管线
│   ├── train_5090_v10.py        # v10 预训练（含格律辅助损失与梯度检查点）
│   ├── finetune_v10_hq.py       # 高质量子集课程微调
│   ├── dpo_v10.py               # DPO 偏好对齐与连贯判别头训练
│   ├── eval_v10_models.py       # 统一严口径评测脚本
│   ├── generate.py              # CLI 写诗入口
│   └── server.py                # FastAPI 后端与 Web UI 服务
├── web/                         # 前端写诗界面
├── scripts/
│   ├── download_weights.py      # 一键下载 Release 权重并校验 SHA256
│   └── ...                      # 远端显存探测、CV 编排与解码验证脚本
├── checkpoints/                 # 静态词表（.pt 权重通过 download_weights.py 下载）
├── data/                        # 平水韵静态表与同义场词典
├── deploy/                      # 脱敏的 systemd / Nginx 部署示例模板
├── docs/                        # v8 → v10 设计计划、迭代进度与盲测结果
└── tests/                       # 150+ 单元测试
```

---

## 演进与设计文档

- [`docs/V10_PLAN.md`](docs/V10_PLAN.md) — v10 六主线总体设计（语料扩容、容量升级、格律辅助损失、解码根治、多维重排序、DPO）
- [`docs/V10_PROGRESS.md`](docs/V10_PROGRESS.md) — v10 实施进度、96GB/40GB 显存策略与耗时校准
- [`docs/V9_PLAN.md`](docs/V9_PLAN.md) / [`docs/V9_PROGRESS.md`](docs/V9_PROGRESS.md) — v9 平水韵校准、平仄谱条件与约束解码
- [`docs/blind_ab_v9_vs_v10.md`](docs/blind_ab_v9_vs_v10.md) — v9 vs v10 20 组盲测诗作对照

---

## 致谢与协议

- **代码协议**：[MIT License](LICENSE)
- **数据来源**：古典诗词语料来自开源项目 [chinese-poetry/chinese-poetry](https://github.com/chinese-poetry/chinese-poetry)（MIT，公有领域古籍文本）；平水韵表来自公有领域韵书整理（详见 [`data/v9/raw/SOURCE.md`](data/v9/raw/SOURCE.md) 与 [`data/v10/SOURCE.md`](data/v10/SOURCE.md)）。
