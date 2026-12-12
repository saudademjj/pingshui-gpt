<div align="center">

# Pingshui-GPT

**从零用 PyTorch 实现的 29.4M – 185.1M 字符级中文古典诗词 GPT。**

[English](README.md) · **简体中文**

[![CI](https://img.shields.io/github/actions/workflow/status/saudademjj/pingshui-gpt/ci.yml?branch=main&style=flat-square&label=CI&labelColor=09090B)](https://github.com/saudademjj/pingshui-gpt/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/saudademjj/pingshui-gpt?style=flat-square&color=0066CC&labelColor=09090B)](https://github.com/saudademjj/pingshui-gpt/releases/latest)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-lixdj%2Fpingshui--gpt-09090B?style=flat-square&logo=huggingface&logoColor=fff&labelColor=09090B)](https://huggingface.co/lixdj/pingshui-gpt)
![PyTorch](https://img.shields.io/badge/PyTorch-09090B?style=flat-square&logo=pytorch&logoColor=fff)
[![License](https://img.shields.io/github/license/saudademjj/pingshui-gpt?style=flat-square&color=09090B&labelColor=09090B)](LICENSE)

**[版本下载](https://github.com/saudademjj/pingshui-gpt/releases/latest)** · **[Hugging Face](https://huggingface.co/lixdj/pingshui-gpt)** · [架构](#架构) · [评测](#评测) · [快速开始](#快速开始) · [v20 评测报告](docs/V20_FRONTIER_REPORT.md)

</div>

Pingshui-GPT 可在普通 CPU、Apple Silicon GPU 或 CUDA GPU 上生成五绝（`5jj`）、七绝（`7jj`）、五律（`5lv`）、七律（`7lv`）、古体诗与宋词（16 词牌）。项目基于 321,015 首去重诗词（2,235 万字）纯 PyTorch 从零训练，无任何外部大模型基座套壳；`v20.0` 在保留轻量 CPU 冠军 **`v11_sm_grpo`**（29.4M，115 MB，无约束严合律 **93.5%**）的基础上，推出全新满血合体总冠军 **`v20-Apex-Ultra`**（**`v20_ultra_gspo_r1`**，185.1M 总参 / 约 102M 激活，715 MB FP32），融合 **Diff-Gated-GQA + DeepSeek-V3 细粒度 MoE + 4-Stream Birkhoff mHC + 双哈希古典二字词 Engram**，实现无约束近体诗严合律 **90.0%**（出韵 **1.5%**、句内平仄 **98.94%**、零三平调/零合掌）与宋词精确合谱 **71.88%**（12 个语料一致词牌高达 **46/48 = 95.83%**，领先 `Qwen2.5-32B` 整整 **+15.6%**）。

## 架构

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/rough/architecture-zh-dark.svg" />
  <img src="figures/rough/architecture-zh-light.svg" alt="Pingshui-GPT v11 与 v12-Modern 架构：条件前缀、29.4M 与 103.2M GQA 主干、DPO 与 GRPO 对齐、平水韵约束解码 v3" width="100%" />
</picture>

- **模型主干（`src/model.py`、`src/train_v12_modern.py`、`src/train_v13_frontier.py`）**：
  - `v11`（29.39M）：10 层、8 头、448 维、上下文 256、词表 11,137 字，手写 RoPE、RMSNorm、SwiGLU、QK-Norm、Weight Tying、KV-Cache 与句末平仄/韵部辅助头。
  - `v12-Modern`（103.16M）：18 层、16Q:4KV GQA、704 维、上下文 384，采用 Hybrid Muon（5 步 Newton-Schulz）+ AdamW、Logit Z-Loss 与两阶段 WSD HQ 退火 + Weight EMA。
  - **`v20-Apex-Ultra`**（185.14M 总参 / 约 102M 激活）：16 层、10Q:2KV **Diff-Gated-GQA**（Differential + Gated 注意力）、**DeepSeek-V3 细粒度 MoE**（2 共享 + 8 路由专家 Top-2、无辅助损失动态偏置均衡、逐专家 3D `CautiousMuon`）、**4-Stream Birkhoff mHC**（Sinkhorn-Knopp 双随机流形超连接）、**双哈希古典二字词 Engram 记忆**（第 1 & 8 层注入）、Value Residual、x0 Skip、Sandwich Post-Norm、Logit Softcap（30.0）、DropPath、MTP-2 与 GPU 平水韵辅助监督。
- **后训练对齐（`src/distill_v18_gkd.py`、`src/rl_v13_dapo.py`、`src/rl_v19_gspo.py`、`src/model_soup.py`）**：`v13`–`v20` 全程使用纯规则/平水韵/词林正韵/对仗验证器对齐（无任何外部大模型蒸馏）：5 教师多架构集成 On-Policy GKD（Reverse-KL + Forward-KL + Ensemble-PTX）→ Decode-v3 自蒸馏均衡 DPO → Surgical DAPO/Dr.GRPO → 2 轮 Qwen3 序列级 GSPO → Pareto Model Soup。
- **约束解码 v3 与重排序（`src/constrained_decode.py`、`src/prosody_inner.py`、`src/prosody_cilin_antithesis.py`、`src/coherence_ranker.py`）**：8,079 字静态平水韵表、清代《词林正韵》宋词韵部校验、颔联/颈联对仗评分、首句交集锁韵、句内 2/4/6 字平仄硬锁、零三平调、16 个主流词牌谱校验与多维重排序。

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
| **`v12_modern_grpo`** | **103.16M** | 35.75 | **100.0%** | 89.5% | 2.0% | 98.95% | 1.5% | 0.0083 | 0.9613 | 26.56% |
| `v16_mhc_dapo` | 150.80M | 34.94 | 99.5% | 88.0% | 4.0% | 98.14% | 2.5% | 0.0214 | 0.9379 | 70.31% |
| **`v20_apex_frontier`** | **132.50M** | **33.44** | 99.0% | 77.0% | 8.5% | 97.14% | 3.5% | 0.0193 | 0.9058 | 67.19% |
| **`v20_apex_ultra_crown`** | **185.14M (~102M)** | 35.15 | 99.0% | 89.5% | 3.0% | 98.20% | 3.5% | 0.0147 | 0.9487 | 70.31% |
| **`v20_ultra_gspo_r1`（总冠军）** | **185.14M (~102M)** | 35.71 | 99.5% | **90.0%** | **1.5%** | **98.94%** | 2.5% | 0.0140 | **0.9563** | **71.88%** *(12 词牌 95.8%)* |
| `Qwen2.5-32B-Instruct` | 32,760M | — | 90.0% | 52.0% | 41.0% | 84.65% | 8.5% | 0.0406 | 0.7523 | 56.25% |

> **宋词 `71.88%`（`46/64`）口径说明**：全量审计《全宋词》非留出集 17,876 首后发现，历史冻结词牌表 `CIPAI_SPECS` 中 4 首长调（`满江红`/`念奴娇`/`永遇乐`/`沁园春`）字数口径在真实《全宋词》精确匹配数为 `0/1,258`。为保证与 `v12` 及 `Qwen2.5-32B` 严格同口径未改动词牌表；在其余 **12 个语料一致词牌**上，`v20_ultra_gspo_r1` 精确合谱达 **`46/48 = 95.83%`**（11 个词牌 `4/4` 满分），词林正韵 `0.8181`，宋词 OOD 仅 `1.69%`。

叠加 **约束解码 v3 + 多维重排序（`N=5`）** 后，`v20_apex_ultra_crown`、`v16_mhc_dapo`、`v12_modern_grpo` 与 `v11_sm_grpo` 均达到 **100.0%** 格式合规、**100.0%** 严口径合律、**0.0%** 出韵、**100.0%** 句内平仄与 **0.0%** 孤平/三平调，其中 `v20_apex_ultra_crown` 生造词率低至 **`0.0009`**，综合规则分达 **`0.9995`**。`v13`→`v20-Apex-Ultra` 完整演进分析见 [docs/V20_FRONTIER_REPORT.md](docs/V20_FRONTIER_REPORT.md) 与 [docs/V13_TO_V20_LEDGER.md](docs/V13_TO_V20_LEDGER.md)。

## 无约束直出样例

以下样例均原文摘自 [docs/v20_ultra_gspo_r1_eval.json](docs/v20_ultra_gspo_r1_eval.json) 与 [docs/v9_to_v12_comparison.json](docs/v9_to_v12_comparison.json)（无任何解码约束）：

| 模型 | 体裁 | 题目 / 词牌 | 生成结果 |
| :--- | :--- | :--- | :--- |
| **`v20_ultra_gspo_r1`** | `7lv` | 登楼 | 楼角寒云暮霭凝，此时怀古亦伤兴。一川风月应无尽，万里江山别有僧。北望关河惊落日，西来天地失孤灯。登临不用多惆怅，且共高吟醉曲肱。 |
| **`v20_ultra_gspo_r1`** | `5lv` | 孤舟 | 寒水满前洲，渔歌对去愁。远山云未散，芳草雨才收。旅食空多味，乡书不到头。何如沙上鸟，伴我向孤舟。 |
| **`v20_ultra_gspo_r1`** | `ci` | 水调歌头 · 明月 | 今夕是何夕，天地一团秋。金波万顷澄澈，人在广寒楼。独倚高寒长啸，浩荡清风千里，不尽古今愁。欲尽此宵景，谁为惜淹留。对清影，频徘徊，莫迟留。人间有梦，犹自无语但搔头。我已醉吟应倒，君自病来方起，谁复识公由。此兴无人会，惟月共高楼。 |
| **`v20_ultra_gspo_r1`** | `ci` | 蝶恋花 · 江南 | 春色无情寒尚峭。雪里精神，不管人间早。天与多才人自好。风流可是知音少。只恐花飞无处讨。一片轻云，点破江山小。寄语东君须早早。莫教容易催人老。 |
| `v12_modern_grpo` | `7jj` | 秋夜 | 一曲新愁满太清，西风吹雁又关情。不知何处无人在，山影秋空月正明。 |
| `v11_sm_grpo` | `7lv` | 登楼 | 曾向空城望一州，西楼长是为人愁。烟霞不复江东路，山水无情水上流。红叶自吟无处所，白云相伴自夷犹。此心莫问西楼月，且向云间与我游。 |

## 快速开始

### Python 命令行与 Web 界面

```bash
git clone https://github.com/saudademjj/pingshui-gpt.git
cd pingshui-gpt
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 下载 v20-Apex-Ultra 终极总冠军（185.1M / 约 102M 激活，715 MB FP32，自动校验 SHA256）
python scripts/download_weights.py --model v20_ultra_gspo_r1
# 或下载默认轻量 CPU 冠军 v11_sm_grpo.safetensors（115 MB）：
python scripts/download_weights.py
# 或直接从 Hugging Face Hub 拉取：
# python scripts/download_weights.py --source hf --model v20_ultra_gspo_r1

# 命令行写诗（支持 Decode v3 句内平仄、多维重排序与宋词 16 词牌）
python src/generate.py --prompt "登楼" --format 7lv --ckpt checkpoints/v20_ultra_gspo_r1.safetensors
python src/generate.py --prompt "明月" --format ci --cipai 水调歌头 --ckpt checkpoints/v20_ultra_gspo_r1.safetensors
python src/generate.py --prompt "孤舟" --format 5jj --constrained --rerank 5

# 或直接通过 Hugging Face Hub 单脚本一键推理
python examples/hf_quickstart.py --model v20_ultra_gspo_r1 --format ci --cipai 水调歌头 --title 明月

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

全部权重以 SafeTensors 格式同时托管在 [GitHub Releases（`v20.0` / `v12.0` / `v10.0`）](https://github.com/saudademjj/pingshui-gpt/releases) 与 [Hugging Face Hub（`lixdj/pingshui-gpt`）](https://huggingface.co/lixdj/pingshui-gpt)。

| 文件 | 参数量（激活） | 体积 | 配套词表 | 说明 |
| :--- | ---: | ---: | :--- | :--- |
| **`v20_ultra_gspo_r1.safetensors`** | **185.14M (~102M)** | 715 MB | `checkpoints/tokenizer_v10.json` | **v20-Apex-Ultra 终极总冠军（FP32）** — Diff-GQA+DS3-MoE+4-mHC+Engram+5T-GKD+DPO+DAPO+GSPO；**90.0%** 近体严合律，**1.5%** 出韵，**71.88%** 宋词合谱（12 词牌 95.8%） |
| **`v20_apex_ultra_crown.safetensors`** | **185.14M (~102M)** | 715 MB | `checkpoints/tokenizer_v10.json` | **v20-Apex-Ultra DPO 均衡冠（FP32）** — 89.5% 严合律，70.31% 宋词，1.50% OOD；Decode-v3 Rerank **6/6 全 100%**（`0.9995` / OOD `0.0009`） |
| **`v20_apex_frontier.safetensors`** | **132.50M** | 274 MB | `checkpoints/tokenizer_v10.json` | **轻量化低 PPL 稠密冠军（BF16）** — Diff-GQA Pareto Soup（`v18+v19`）；**Holdout PPL 33.44**，67.19% 宋词 |
| `v16_mhc_engram_140m_dapo.safetensors` | 150.80M | 585 MB | `checkpoints/tokenizer_v10.json` | **v16 稠密 mHC+Engram 里程碑（FP32）** — 4-Stream mHC + Bigram Engram；PPL 34.94，88.0% 严合律，70.31% 宋词 |
| `v11_sm_grpo.safetensors` | 29.39M | 115 MB | `checkpoints/tokenizer_v10.json` | **默认轻量 CPU 冠军** — DPO+GRPO，无约束严合律 93.5%，出韵 1.0%，CPU 秒出诗 |
| `v12_modern_100m_grpo.safetensors` | 103.16M | 404 MB | `checkpoints/tokenizer_v10.json` | v12 100M GQA+Muon+WSD+GRPO 基线（PPL 35.75，89.5% 严合律，26.56% 宋词） |
| `v10_sm_hq.safetensors` | 29.39M | 115 MB | `checkpoints/tokenizer_v10.json` | v10 预训练 + HQ 课程微调基线（Holdout PPL 37.24） |
| `v10_sm_dpo.safetensors` | 29.39M | 115 MB | `checkpoints/tokenizer_v10.json` | v10 DPO 偏好对齐对照权重 |
| `mini_gpt_v9.safetensors` | 5.65M | 23 MB | `checkpoints/tokenizer_v9.json` | 轻量 v9 基线权重 |

执行 `python scripts/download_weights.py --all` 可下载全部权重。下载较慢时，Hugging Face 源可设环境变量 `HF_ENDPOINT=https://hf-mirror.com`，GitHub 源可传 `--mirror <前缀>`。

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

- [docs/V20_FRONTIER_REPORT.md](docs/V20_FRONTIER_REPORT.md) 与 [docs/V13_TO_V20_LEDGER.md](docs/V13_TO_V20_LEDGER.md)：`v13`→`v20-Apex-Ultra` 前沿演进报告、消融分析与 Modal H100 总冠军实测
- [docs/V12_RESULTS.md](docs/V12_RESULTS.md)：v11 与 v12-Modern 完整评测报告、八模型演进与 Qwen2.5-32B 盲测分析
- [docs/V11_PLAN.md](docs/V11_PLAN.md)：v11 MI300X 192GB 升级计划（句内平仄、词牌谱、32B/70B 裁判对齐与 GRPO）
- [docs/V10_PLAN.md](docs/V10_PLAN.md) 与 [docs/V10_PROGRESS.md](docs/V10_PROGRESS.md)：v10 六主线工程计划与训练记录
- [docs/V9_PLAN.md](docs/V9_PLAN.md) 与 [docs/V9_PROGRESS.md](docs/V9_PROGRESS.md)：平水韵校准与约束解码 v1
- 原始评测数据：[v20_ultra_gspo_r1_eval.json](docs/v20_ultra_gspo_r1_eval.json) · [v20_apex_ultra_crown_eval.json](docs/v20_apex_ultra_crown_eval.json) · [v20_apex_ultra_summary.json](docs/v20_apex_ultra_summary.json) · [v9_to_v12_comparison.json](docs/v9_to_v12_comparison.json) · [qwen32b_showdown.json](docs/qwen32b_showdown.json) · [v12_pretrain_metrics.json](docs/v12_pretrain_metrics.json)
- 更新日志与贡献指南：[CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md)

## 引用

如果你在研究或项目中使用了 Pingshui-GPT 的权重、约束解码或评测数据，欢迎引用（[CITATION.cff](CITATION.cff)）：

```bibtex
@software{pingshui_gpt_2026,
  author       = {saudademjj},
  title        = {Pingshui-GPT: From-Scratch Character-Level Chinese Classical Poetry GPTs with Pingshui Prosody Alignment},
  year         = {2026},
  version      = {20.0},
  url          = {https://github.com/saudademjj/pingshui-gpt}
}
```

## 协议与数据来源

代码与模型权重采用 [MIT 协议](LICENSE)（由同一维护者 `saudademjj` 在 GitHub 与 Hugging Face Hub [`lixdj/pingshui-gpt`](https://huggingface.co/lixdj/pingshui-gpt) 同步维护），第三方代码、数据、裁判模型与字体许可声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。训练语料来自开源项目 [chinese-poetry/chinese-poetry](https://github.com/chinese-poetry/chinese-poetry)（MIT，公有领域古籍文本，本仓库不直接再分发原文）；平水韵表整理自公有领域韵书（`charlesix59/chinese_word_rhyme`，MIT，见 [data/v9/raw/SOURCE.md](data/v9/raw/SOURCE.md) 与 [data/v10/SOURCE.md](data/v10/SOURCE.md)）。偏好对打分与评测对照均采用 `Qwen/Qwen2.5-32B-Instruct`（Apache-2.0）。
