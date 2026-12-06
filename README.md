<p align="center">
  <img src="figures/banner_hero.png" alt="Pingshui-GPT Banner" width="100%">
</p>

<p align="center">
  <a href="https://github.com/saudademjj/pingshui-gpt/releases"><img src="https://img.shields.io/github/v/release/saudademjj/pingshui-gpt?label=GitHub%20Release&color=b83b2a" alt="Release"></a>
  <a href="https://huggingface.co/lixdj/pingshui-gpt"><img src="https://img.shields.io/badge/Hugging%20Face-lixdj%2Fpingshui--gpt-d99b26?logo=huggingface" alt="Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-3f6d52.svg" alt="License"></a>
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg" alt="PyTorch">
  <img src="https://img.shields.io/badge/Params-29.4M-2e5a78.svg" alt="Params">
  <img src="https://img.shields.io/badge/Strict%20Prosody-100%25-3f6d52.svg" alt="Strict Prosody">
</p>

<p align="center">
  <strong>不依赖高层封装、纯 PyTorch 从零手写的 29.4M 字符级中文古典诗词 GPT</strong><br>
  融合 <strong>平水韵严口径约束解码 v2</strong> 与 <strong>多维篇章重排序 v2</strong>，普通笔记本 CPU / Apple Silicon MPS 秒级成诗
</p>

---

## 为什么做 Pingshui-GPT？

大多数开源古诗小模型只做到「能吐出五言/七言字数」，但在真正读诗时常常露馅：**按普通话押韵把入声字判错、首句和尾句隐性出韵、对仗句语义合掌、遣词口语生造、上下文逻辑矛盾**。

**Pingshui-GPT** 历经 **v1 → v10** 十轮完整实验迭代，用「**轻量现代小模型 + 传统平水韵符号约束 + 多维篇章重排序**」的神经符号路线逐一拆解这些痛点：

- **纯手写现代小主干（[`src/model.py`](src/model.py)）**：RoPE + RMSNorm + SwiGLU + QK-Norm + Weight Tying + KV-Cache + 句末平仄/韵部辅助头，无 `transformers` 黑盒依赖，代码干净可读。
- **数据驱动的容量升级**：先用 407 万字语料实测验证盲目扩参数是负收益，再将语料扩充 5 倍至 **320,756 首 / 2,233 万字**（全唐诗 + 全宋诗 + 全宋词），通过公平验证选出 **29.4M 甜蜜点冠军 `v10_sm_hq`**。
- **平水韵严口径（非普通话新韵）**：内置 **8,079 字静态平水韵表**（保留入声字与多音字全部读音），对真实语料近体诗的合律识别率从普通话新韵的 **45.5%** 校准回真实的 **86.7%**。
- **开箱即用的完整生态**：提供 CLI 写诗脚本、宣纸/玄夜/黛青诗笺导出 Web UI（`诗成`）、一键 Docker 部署与 150+ 单元测试。

---

## 手绘系统架构总览

<p align="center">
  <img src="figures/handdrawn_architecture.png" alt="Pingshui-GPT v10 手绘架构总览" width="100%">
</p>

> 图解：输入端通过 PUA 区控制 token（`[FMT]` / `[RHYME]` / `[TONE]` / `[TITLE]` / `[CIPAI]`）向后兼容 v5–v10；推理期由 29.4M 主干生成概率分布，经平水韵约束解码 v2 实时屏蔽越界 logits（首句韵部预定 + 多音字候选集交集锁韵 + 禁重韵/同句重字 + 阶梯放松兜底），最后由多维重排序 v2 从 N 候选中择优。

---

## 精选生成样例（`v10_sm_hq`，29.4M）

以下均为 `v10_sm_hq` 在平水韵严格律约束下直出（完整 20 组盲测对照见 [`docs/blind_ab_v9_vs_v10.md`](docs/blind_ab_v9_vs_v10.md) 与 [`docs/v10_v9_head2head.json`](docs/v10_v9_head2head.json)）：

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

### 方式一：本地 Python 运行（推荐，3 步上手）

```bash
# 1. 克隆仓库并安装依赖
git clone https://github.com/saudademjj/pingshui-gpt.git
cd pingshui-gpt
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. 下载冠军模型权重 v10_sm_hq.pt (~115 MB，自动校验 SHA256)
python scripts/download_weights.py               # GitHub Releases 源
# 或使用 Hugging Face Hub 源（国内可加 HF_ENDPOINT=https://hf-mirror.com）
# python scripts/download_weights.py --source hf

# 3. 命令行写诗（默认自动加载 v10_sm_hq.pt 与 tokenizer_v10.json）
python src/generate.py --prompt "孤舟" --format 5jj --constrained --n 3
python src/generate.py --prompt "千里" --format 5lv --constrained
python src/generate.py --prompt "明月" --format 7jj --constrained
python src/generate.py --prompt "寒山" --format 7lv --constrained
```

启动宣纸风 Web 写诗界面（支持横竖排切换、钤印动画、历史收藏与高清诗笺导出）：

```bash
python src/server.py --host 0.0.0.0 --port 8088
# 浏览器打开 http://127.0.0.1:8088
```

### 方式二：Docker 一键启动 Web 写诗服务

仓库内置轻量化 CPU 版 [`Dockerfile`](Dockerfile)（构建时自动从 Hugging Face Hub 拉取 `v10_sm_hq.pt`，开箱即用）：

```bash
docker build -t pingshui-gpt .
docker run --rm -p 7860:7860 pingshui-gpt
# 浏览器打开 http://127.0.0.1:7860
```

> 若从 GitHub 下载较慢，可传入代理前缀：`python scripts/download_weights.py --mirror https://gh-proxy.com/`（或设置 `GITHUB_PROXY`）；Hugging Face 源支持 `HF_ENDPOINT=https://hf-mirror.com`。

---

## 实验笔记与实测数据

### 1. 容量扫描：数据决定模型上限

<p align="center">
  <img src="figures/handdrawn_scaling_law.png" alt="手绘实验笔记：数据与容量甜蜜点" width="100%">
</p>

- **v9 阶段（407 万字）**：`v9_base` (5.65M) 最优（CV Loss `3.7590`）；盲目放大到 `v9_deep` (14.3M) 时 Loss 反升至 `3.8001`。
- **v10 阶段（2,233 万字，A100-40GB）**：在统一 192-token 公平验证集上，**`v10_sm` (29.39M)** 拿下最优 `3.6699`（PPL `39.25`），击败欠拟合的 `v10_s` (18.45M, `3.7003`) 与开始轻微过拟合的 `v10_m` (46.06M, `3.6767`)。
- **高质量子集课程微调**：用平水韵严口径 + 无合掌 + 低 OOD 筛出 **148,476 首高质量子集**低 lr 微调后，冠军模型 **`v10_sm_hq`** Holdout Loss 进一步降至 **`3.6162`（PPL = `37.20`）**。

### 2. `v9` vs `v10_sm_hq` 同台严口径对比

<p align="center">
  <img src="figures/handdrawn_v9_vs_v10.png" alt="手绘评测对比：v9 vs v10_sm_hq" width="100%">
</p>

所有指标均采用**平水韵严口径**（含首句入韵校验与多音字救场上限；每体裁 10 首共 40 首，完整数据见 [`docs/v10_v9_head2head.json`](docs/v10_v9_head2head.json)）：

| 模型 | 解码模式 | 格式合规 | 严口径完全合律 | 严口径出韵 ↓ | 重韵率 ↓ | 合掌率 ↓ | 雅俗 OOD ↓ | 起承转合 ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v9` (5.65M) | Baseline | 95.0% | 55.0% | 27.5% | 17.5% | 2.5% | 0.0307 | 0.840 |
| **`v10_sm_hq` (29.4M)** | **Baseline** | **100.0%** | **75.0%** | **5.0%** | **12.5%** | 2.5% | **0.0200** | **0.870** |
| `v9` (5.65M) | Constrained | 100.0% | 97.5% | 2.5% | 0.0% | 2.5% | 0.0396 | 0.840 |
| **`v10_sm_hq` (29.4M)** | **Constrained** | **100.0%** | **100.0%** | **0.0%** | **0.0%** | 2.5% | **0.0307** | **0.890** |
| `v9` (5.65M) | Rerank (N=5) | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0122 | 0.970 |
| **`v10_sm_hq` (29.4M)** | **Rerank (N=5)** | **100.0%** | **100.0%** | **0.0%** | **0.0%** | **0.0%** | **0.0070** | **0.970** |

> 即使完全关闭约束解码（纯 Baseline 直出），`v10_sm_hq` 的严口径完全合律率也比 `v9` 暴涨 **+20.0pp**（55% → 75%，五言律诗单体裁达 **90%**），严出韵率从 **27.5% 降至 5.0%**，雅俗 OOD 全链路大幅降低。

---

## 预训练权重（双源托管）

权重同步托管于 **[GitHub Releases `v10.0`](https://github.com/saudademjj/pingshui-gpt/releases/tag/v10.0)** 与 **[Hugging Face Hub (`lixdj/pingshui-gpt`)](https://huggingface.co/lixdj/pingshui-gpt)**：

| 权重文件 | 参数量 | 架构要点 | 推荐用途 |
| --- | ---: | --- | --- |
| **`v10_sm_hq.pt`** | 29.39M | 10L/8H/448D, RoPE, RMSNorm, SwiGLU, QK-Norm, Prosody Head | **默认推荐**：v10 冠军模型（全量预训练 + HQ 课程微调） |
| `v10_sm_dpo.pt` | 29.39M | 同上 | v10 DPO 偏好对齐对照版本 |
| `mini_gpt_v9.pt` | 5.65M | 6L/6H/240D, RoPE, RMSNorm, GELU | 极致轻量基线（配 `tokenizer_v9.json`） |

下载全部权重：`python scripts/download_weights.py --all`（或加 `--source hf`）。

---

## 从零复现训练与测试

```bash
# 运行单元测试（覆盖平水韵、严口径检测、合掌重排序、分词器、约束解码与模型辅助头）
python -m unittest discover -s tests -p "test_*.py"

# 1. 拉取并清洗全唐诗 + 全宋诗 + 全宋词（约 32 万首 / 2,233 万字）
python src/prepare_data_v10.py
python src/build_diction_ngram.py --poems data/v10/poems.jsonl

# 2. 预训练 v10_sm（含句末平仄/韵部辅助损失）
python src/train_5090_v10.py --variant v10_sm --aux_loss

# 3. 高质量子集课程微调 & DPO 对齐
python src/finetune_v10_hq.py --ckpt checkpoints/v10/v10_sm_final.pt --out checkpoints/v10/v10_sm_hq.pt
python src/dpo_v10.py build-pairs --ckpt checkpoints/v10/v10_sm_hq.pt --out data/v10/pref_pairs.jsonl
python src/dpo_v10.py train --ckpt checkpoints/v10/v10_sm_hq.pt --pairs data/v10/pref_pairs.jsonl --out checkpoints/v10/v10_sm_dpo.pt

# 4. 统一严口径评测 & 重新绘制手绘可视化图表
python src/eval_v10_models.py --ckpt checkpoints/v10_sm_hq.pt --tokenizer checkpoints/tokenizer_v10.json --mode rerank --per_format 100
python scripts/render_handdrawn_figures.py
```

---

## 目录结构

```text
pingshui-gpt/
├── Dockerfile                   # 轻量化 CPU 版 Docker 镜像（7860 端口一键启 Web 服务）
├── src/
│   ├── model.py                 # 从零实现 MiniGPT（RoPE / RMSNorm / SwiGLU / QK-Norm / KV-Cache / 辅助头）
│   ├── config.py                # 模型与训练配置
│   ├── tokenizer.py             # 字符级词表与 PUA 控制 token（向后兼容 v5–v10）
│   ├── pingshui.py              # 平水韵表构建与多音字查询
│   ├── prosody_pingshui.py      # 平水韵严口径格律检测
│   ├── constrained_decode.py    # 格律约束解码 v2（首句预定 + 交集锁韵 + 阶梯兜底）
│   ├── coherence_ranker.py      # 多维重排序 v2（逻辑一致 / 合掌 / 雅俗 OOD / 起承转合）
│   ├── prepare_data_v10.py      # 多体裁 32 万首语料构建管线
│   ├── train_5090_v10.py        # v10 预训练（含格律辅助损失与梯度检查点）
│   ├── finetune_v10_hq.py       # 高质量子集课程微调
│   ├── dpo_v10.py               # DPO 偏好对齐与连贯判别头训练
│   ├── eval_v10_models.py       # 统一严口径评测脚本
│   ├── generate.py              # CLI 写诗入口
│   └── server.py                # FastAPI 后端与 Web UI 服务
├── web/                         # 「诗成」宣纸风 Web 写诗前端
├── scripts/
│   ├── download_weights.py      # 双源（GitHub / HF）权重下载 + SHA256 校验
│   ├── render_handdrawn_figures.py  # 手绘宣纸风可视化图表生成脚本
│   └── ...                      # 远端显存探测、CV 编排与解码验证脚本
├── figures/                     # 水墨 Banner + 手绘架构/容量/评测对比图
├── checkpoints/                 # 静态词表（.pt 权重通过 download_weights.py 下载）
├── data/                        # 平水韵静态表（8,079 字）与 31 语义场同义词典
├── deploy/                      # 脱敏的 systemd / Nginx 部署示例模板
├── docs/                        # v8 → v10 升级计划、实施进度与盲测对照
└── tests/                       # 150+ 单元测试
```

---

## 演进与设计文档

- [`docs/V10_PLAN.md`](docs/V10_PLAN.md) — v10 六主线总体设计（语料扩容、容量升级、格律辅助损失、解码根治、多维重排序、DPO）
- [`docs/V10_PROGRESS.md`](docs/V10_PROGRESS.md) — v10 实施进度、显存策略与训练耗时校准
- [`docs/V9_PLAN.md`](docs/V9_PLAN.md) / [`docs/V9_PROGRESS.md`](docs/V9_PROGRESS.md) — v9 平水韵校准、平仄谱条件与约束解码
- [`docs/blind_ab_v9_vs_v10.md`](docs/blind_ab_v9_vs_v10.md) — v9 vs v10 20 组盲测诗作对照

---

## 致谢与协议

- **代码与权重协议**：[MIT License](LICENSE)
- **数据来源**：古典诗词语料来自开源项目 [chinese-poetry/chinese-poetry](https://github.com/chinese-poetry/chinese-poetry)（MIT，公有领域古籍文本）；平水韵表来自公有领域韵书整理（详见 [`data/v9/raw/SOURCE.md`](data/v9/raw/SOURCE.md) 与 [`data/v10/SOURCE.md`](data/v10/SOURCE.md)）。
