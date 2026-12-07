<div align="center">

# Pingshui-GPT

**从零用 PyTorch 实现的 29.4M / 103.2M 字符级中文古典诗词 GPT。**

[English](README.md) · **简体中文**

[![CI](https://img.shields.io/github/actions/workflow/status/saudademjj/pingshui-gpt/ci.yml?branch=main&style=flat-square&label=CI&labelColor=09090B)](https://github.com/saudademjj/pingshui-gpt/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/saudademjj/pingshui-gpt?style=flat-square&color=0066CC&labelColor=09090B)](https://github.com/saudademjj/pingshui-gpt/releases/latest)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-lixdj%2Fpingshui--gpt-09090B?style=flat-square&logo=huggingface&logoColor=fff&labelColor=09090B)](https://huggingface.co/lixdj/pingshui-gpt)
![PyTorch](https://img.shields.io/badge/PyTorch-09090B?style=flat-square&logo=pytorch&logoColor=fff)
[![License](https://img.shields.io/github/license/saudademjj/pingshui-gpt?style=flat-square&color=09090B&labelColor=09090B)](LICENSE)

**[版本下载](https://github.com/saudademjj/pingshui-gpt/releases/latest)** · **[Hugging Face](https://huggingface.co/lixdj/pingshui-gpt)** · [架构](#架构) · [评测](#评测) · [快速开始](#快速开始) · [v12 评测报告](docs/V12_RESULTS.md)

</div>

Pingshui-GPT 可在普通 CPU 或 Apple Silicon GPU 上生成五绝（`5jj`）、七绝（`7jj`）、五律（`5lv`）、七律（`7lv`）、古体诗与宋词。项目基于 320,756 首去重诗词（2,233 万字）从零训练，现发布两套 GRPO 对齐 SafeTensors 冠军权重：**`v11_sm_grpo`**（29.4M，115 MB）在无任何解码约束下直出严口径合律率达 **93.5%**；**`v12_modern_100m_grpo`**（103.2M，404 MB）引入 GQA、Hybrid Muon + AdamW、Logit Z-Loss 与 WSD 退火，将预训练 Holdout PPL 压至 **30.91**（GRPO 后 **35.75**），宋词精确合谱率提升至 **26.56%**。

## 架构

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/rough/architecture-zh-dark.svg" />
  <img src="figures/rough/architecture-zh-light.svg" alt="Pingshui-GPT v11 与 v12-Modern 架构：条件前缀、29.4M 与 103.2M GQA 主干、DPO 与 GRPO 对齐、平水韵约束解码 v3" width="100%" />
</picture>

- **模型主干（`src/model.py`、`src/train_v12_modern.py`）**：
  - `v11`（29.39M）：10 层、8 头、448 维、上下文 256、词表 11,137 字，手写 RoPE、RMSNorm、SwiGLU、QK-Norm、Weight Tying、KV-Cache 与句末平仄/韵部辅助头。
  - `v12-Modern`（103.16M）：18 层、16Q:4KV 分组查询注意力（GQA）、704 维、上下文 384，采用 Hybrid Muon（5 步 Newton-Schulz）+ AdamW、Logit Z-Loss（`1e-4`）与两阶段 WSD HQ 退火 + Weight EMA。
- **后训练对齐（`src/build_v11_pref_pairs.py`、`src/dpo_v10.py`、`src/grpo_v11.py`）**：30,000+ 条由复合格律/词牌规则与 `Qwen2.5-32B-Instruct`（Apache-2.0）裁判构建的偏好对，关闭 dropout 执行 DPO 与多步 GRPO（`mu=2`）并加入组内防折叠惩罚。
- **约束解码 v3 与重排序（`src/constrained_decode.py`、`src/prosody_inner.py`、`src/coherence_ranker.py`）**：8,079 字静态平水韵表、首句交集锁韵、句内 2/4/6 字平仄硬锁、零三平调、16 个主流词牌谱校验与多维重排序。

## 评测

### 突破 30M 参数瓶颈（`v9` → `v12-Modern`）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/rough/scaling-zh-dark.svg" />
  <img src="figures/rough/scaling-zh-light.svg" alt="v9、v10 AdamW 与 v12-Modern Muon GQA WSD 退火的验证集 Loss 对比曲线" width="100%" />
</picture>

在 2,233 万字语料上使用标准 AdamW（`v10`）时，模型在 29.39M 处触底（`v10_sm` Loss `3.6699`，`v10_sm_hq` `3.6162` / PPL `37.20`），扩至 46.06M（`v10_m`）反而回升至 `3.6767`。`v12-Modern`（103.16M GQA + Hybrid Muon + Z-Loss + WSD 退火 + EMA，[训练曲线](docs/v12_pretrain_metrics.json)）打破该上限，Phase 1 Holdout Loss 降至 **`3.5430`**（PPL `34.57`），Phase 2 HQ 退火 + EMA 进一步降至 **`3.4051`**（PPL **`30.12`**；统一评测 PPL **`30.91`**）。

### 八模型演进与 `Qwen2.5-32B-Instruct` 同题盲测（无约束直出）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/rough/benchmark-zh-dark.svg" />
  <img src="figures/rough/benchmark-zh-light.svg" alt="Qwen2.5-32B、v10_sm_hq、v11_sm_grpo 与 v12_modern_grpo 在无约束直出下的严口径合律、句内平仄、出韵率与综合规则分对比" width="100%" />
</picture>

在无任何解码约束的 200 首近体诗（`5jj`、`7jj`、`5lv`、`7lv`）与 64 首宋词同题测试中（[八模型完整对比](docs/v9_to_v12_comparison.json)，[Qwen2.5-32B 盲测](docs/qwen32b_showdown.json)）：

| 模型 | 参数量 | Holdout PPL | 格式合规 | 严口径合律 ↑ | 严口径出韵 ↓ | 句内平仄 ↑ | 犯孤平 ↓ | 雅俗 OOD ↓ | `R_rule` ↑ | 宋词精确合谱 ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v9` | 5.65M | — | 99.5% | 52.5% | 31.5% | 93.43% | 6.5% | 0.0282 | 0.8214 | — |
| `v10_sm_hq` | 29.39M | 37.24 | 99.5% | 72.0% | 15.5% | 92.96% | 8.0% | 0.0253 | 0.8698 | 3.12% |
| `v11_sm_dpo` | 29.39M | 43.81 | 100.0% | 76.0% | 3.5% | 86.97% | 3.5% | 0.0265 | 0.8862 | 12.50% |
| **`v11_sm_grpo`** | **29.39M** | 45.27 | **100.0%** | **93.5%** | **1.0%** | **99.82%** | **0.5%** | **0.0055** | **0.9795** | 18.75% |
| `v12_modern_base` | 103.16M | 34.83 | 99.5% | 49.5% | 24.5% | 86.82% | 8.5% | 0.0238 | 0.8051 | 10.94% |
| `v12_modern_hq` | 103.16M | **30.91** | 100.0% | 64.0% | 19.5% | 92.43% | 8.5% | 0.0228 | 0.8538 | 12.50% |
| `v12_modern_dpo` | 103.16M | 33.50 | 100.0% | 85.0% | 4.5% | 96.61% | 6.5% | 0.0265 | 0.9173 | 14.06% |
| **`v12_modern_grpo`** | **103.16M** | **35.75** | **100.0%** | **89.5%** | **2.0%** | **98.95%** | **1.5%** | **0.0083** | **0.9613** | **26.56%** |
| `Qwen2.5-32B-Instruct` | 32,760M | — | 90.0% | 52.0% | 41.0% | 84.65% | 8.5% | 0.0406 | 0.7523 | 56.25% |

叠加 **约束解码 v3 + 多维重排序（`N=5`）** 后，`v11_sm_grpo` 与 `v12_modern_grpo` 均达到 **100.0%** 格式合规、**100.0%** 严口径合律、**0.0%** 出韵、**100.0%** 句内平仄与 **0.0%** 孤平/三平调，综合规则分分别达 **0.9997**（`v11_sm_grpo`，OOD `0.0005`）与 **0.9988**（`v12_modern_grpo`，OOD `0.0021`）。完整分析见 [docs/V12_RESULTS.md](docs/V12_RESULTS.md)。

## 无约束直出样例

以下样例均原文摘自 [docs/v9_to_v12_comparison.json](docs/v9_to_v12_comparison.json)（无任何解码约束）：

| 模型 | 体裁 | 题目 / 词牌 | 生成结果 |
| :--- | :--- | :--- | :--- |
| `v12_modern_grpo` | `7jj` | 秋夜 | 一曲新愁满太清，西风吹雁又关情。不知何处无人在，山影秋空月正明。 |
| `v12_modern_grpo` | `7jj` | 送别 | 故人相遇总成非，莫恨长江水不飞。明日西风无限好，不须回首恋庭闱。 |
| `v12_modern_grpo` | `5lv` | 孤舟 | 回首一长吟，凄凉岁月深。江湖如许事，天地独无心。山影秋何在，梅花晚更侵。孤舟不堪处，愁绝暮云阴。 |
| `v12_modern_grpo` | `ci` | 浣溪沙 · 春风 | 桃李争妍暖欲飞。一年心事有谁知。不堪重上小楼危。山色淡供歌舞地，江流平展画图时。莫教心事更分离。 |
| `v11_sm_grpo` | `7lv` | 登楼 | 曾向空城望一州，西楼长是为人愁。烟霞不复江东路，山水无情水上流。红叶自吟无处所，白云相伴自夷犹。此心莫问西楼月，且向云间与我游。 |
| `v11_sm_grpo` | `ci` | 鹧鸪天 · 秋夜 | 玉宇空寒影自流，一时人世此生浮。不堪云水无情外，且看霜花得意留。知有酒，莫悠头。从教心事自夷犹。此身何处无消息，且向云山最上头。 |

## 快速开始

### Python 命令行与 Web 界面

```bash
git clone https://github.com/saudademjj/pingshui-gpt.git
cd pingshui-gpt
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 下载默认轻量冠军权重 v11_sm_grpo.safetensors（115 MB，自动校验 SHA256）
python scripts/download_weights.py
# 或下载 103.2M 现代架构旗舰 v12_modern_100m_grpo.safetensors（404 MB）：
# python scripts/download_weights.py --model v12_modern_grpo
# 或从 Hugging Face Hub 下载：
# python scripts/download_weights.py --source hf --model v12_modern_grpo

# 命令行写诗（支持 Decode v3 句内平仄、多维重排序与宋词词牌）
python src/generate.py --prompt "孤舟" --format 5jj --constrained --rerank 5
python src/generate.py --prompt "秋夜" --format 7jj --ckpt checkpoints/v12_modern_100m_grpo.safetensors
python src/generate.py --prompt "春风" --format ci --cipai 浣溪沙 --ckpt checkpoints/v12_modern_100m_grpo.safetensors

# 或直接通过 Hugging Face Hub 单脚本一键推理
python examples/hf_quickstart.py --model v12_modern_grpo --format 7jj --title 秋夜 --constrained

# 启动 Web 界面（http://127.0.0.1:8088）
python src/server.py --host 0.0.0.0 --port 8088
```

### Docker

```bash
# 默认构建 29.4M v11_sm_grpo 轻量镜像
docker build -t pingshui-gpt .
# 可选构建 103.2M v12-Modern 旗舰镜像：
# docker build --build-arg MODEL=v12_modern_grpo --build-arg MODEL_FILE=v12_modern_100m_grpo.safetensors -t pingshui-gpt:v12 .
docker run --rm -p 7860:7860 pingshui-gpt
```

## 预训练权重

全部权重以 SafeTensors 格式同时托管在 [GitHub Releases（`v12.0` / `v10.0`）](https://github.com/saudademjj/pingshui-gpt/releases) 与 [Hugging Face Hub（`lixdj/pingshui-gpt`）](https://huggingface.co/lixdj/pingshui-gpt)。

| 文件 | 参数量 | 体积 | 配套词表 | 说明 |
| :--- | ---: | ---: | :--- | :--- |
| `v11_sm_grpo.safetensors` | 29.39M | 115 MB | `checkpoints/tokenizer_v10.json` | **默认轻量冠军** — DPO+GRPO，无约束严合律 93.5%，出韵 1.0%，CPU 秒出诗 |
| `v12_modern_100m_grpo.safetensors` | 103.16M | 404 MB | `checkpoints/tokenizer_v10.json` | **100M 现代架构旗舰** — GQA+Muon+WSD+GRPO，PPL 35.75，宋词精确合谱 26.56% |
| `v10_sm_hq.safetensors` | 29.39M | 115 MB | `checkpoints/tokenizer_v10.json` | v10 预训练 + HQ 课程微调基线（Holdout PPL 37.24） |
| `v10_sm_dpo.safetensors` | 29.39M | 115 MB | `checkpoints/tokenizer_v10.json` | v10 DPO 偏好对齐对照权重 |
| `mini_gpt_v9.safetensors` | 5.65M | 23 MB | `checkpoints/tokenizer_v9.json` | 轻量 v9 基线权重 |

执行 `python scripts/download_weights.py --all` 可下载全部五个权重。下载较慢时，Hugging Face 源可设环境变量 `HF_ENDPOINT=https://hf-mirror.com`，GitHub 源可传 `--mirror <前缀>`。

## 训练与测试

```bash
# 运行单元测试
python -m unittest discover -s tests -p "test_*.py"

# 构建 320,756 首多体裁语料
python src/prepare_data_v10.py
python src/build_diction_ngram.py --poems data/v10/poems.jsonl

# v12-Modern 103.2M 预训练 + WSD HQ 退火（Hybrid Muon + AdamW + Z-Loss + EMA）
python src/train_v12_modern.py --preset v12_modern_100m --pretrain-steps 1800 --anneal-steps 400

# v11/v12 万级 DPO + 多步 GRPO 对齐（MI300X 分时编排）
bash scripts/run_v11_mi300x.sh

# 重新生成纯代码手绘 SVG 图表
python scripts/render_rough_charts.py
```

## 文档

- [docs/V12_RESULTS.md](docs/V12_RESULTS.md)：v11 与 v12-Modern 完整评测报告、八模型演进与 Qwen2.5-32B 盲测分析
- [docs/V11_PLAN.md](docs/V11_PLAN.md)：v11 MI300X 192GB 升级计划（句内平仄、词牌谱、32B/70B 裁判对齐与 GRPO）
- [docs/V10_PLAN.md](docs/V10_PLAN.md) 与 [docs/V10_PROGRESS.md](docs/V10_PROGRESS.md)：v10 六主线工程计划与训练记录
- [docs/V9_PLAN.md](docs/V9_PLAN.md) 与 [docs/V9_PROGRESS.md](docs/V9_PROGRESS.md)：平水韵校准与约束解码 v1
- 原始评测数据：[v9_to_v12_comparison.json](docs/v9_to_v12_comparison.json) · [qwen32b_showdown.json](docs/qwen32b_showdown.json) · [v12_pretrain_metrics.json](docs/v12_pretrain_metrics.json)
- 更新日志与贡献指南：[CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md)

## 引用

如果你在研究或项目中使用了 Pingshui-GPT 的权重、约束解码或评测数据，欢迎引用（[CITATION.cff](CITATION.cff)）：

```bibtex
@software{pingshui_gpt_2026,
  author       = {saudademjj},
  title        = {Pingshui-GPT: From-Scratch Character-Level Chinese Classical Poetry GPTs with Pingshui Prosody Alignment},
  year         = {2026},
  version      = {12.0},
  url          = {https://github.com/saudademjj/pingshui-gpt}
}
```

## 协议与数据来源

代码与模型权重采用 [MIT 协议](LICENSE)（由同一维护者 `saudademjj` 在 GitHub 与 Hugging Face Hub [`lixdj/pingshui-gpt`](https://huggingface.co/lixdj/pingshui-gpt) 同步维护），第三方代码、数据、裁判模型与字体许可声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。训练语料来自开源项目 [chinese-poetry/chinese-poetry](https://github.com/chinese-poetry/chinese-poetry)（MIT，公有领域古籍文本，本仓库不直接再分发原文）；平水韵表整理自公有领域韵书（`charlesix59/chinese_word_rhyme`，MIT，见 [data/v9/raw/SOURCE.md](data/v9/raw/SOURCE.md) 与 [data/v10/SOURCE.md](data/v10/SOURCE.md)）。偏好对打分与评测对照均采用 `Qwen/Qwen2.5-32B-Instruct`（Apache-2.0）。
