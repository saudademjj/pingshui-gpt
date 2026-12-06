<div align="center">

# Pingshui-GPT

**从零用 PyTorch 实现的 29.4M 字符级中文古典诗词 GPT。**

[English](README.md) · **简体中文**

[![CI](https://img.shields.io/github/actions/workflow/status/saudademjj/pingshui-gpt/ci.yml?branch=main&style=flat-square&label=CI&labelColor=09090B)](https://github.com/saudademjj/pingshui-gpt/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/saudademjj/pingshui-gpt?style=flat-square&color=0066CC&labelColor=09090B)](https://github.com/saudademjj/pingshui-gpt/releases/latest)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-lixdj%2Fpingshui--gpt-09090B?style=flat-square&logo=huggingface&logoColor=fff&labelColor=09090B)](https://huggingface.co/lixdj/pingshui-gpt)
![PyTorch](https://img.shields.io/badge/PyTorch-09090B?style=flat-square&logo=pytorch&logoColor=fff)
[![License](https://img.shields.io/github/license/saudademjj/pingshui-gpt?style=flat-square&color=09090B&labelColor=09090B)](LICENSE)

**[版本下载](https://github.com/saudademjj/pingshui-gpt/releases/latest)** · **[Hugging Face](https://huggingface.co/lixdj/pingshui-gpt)** · [架构](#架构) · [评测](#评测) · [快速开始](#快速开始) · [设计文档](docs/V10_PLAN.md)

</div>

Pingshui-GPT 可在普通 CPU 或 Apple Silicon GPU 上生成五绝（`5jj`）、七绝（`7jj`）、五律（`5lv`）、七律（`7lv`）、古体诗与宋词。模型使用手写的 29.4M 字符级 Transformer，基于 320,756 首诗词（2,233 万字）训练；推理阶段结合 8,079 字静态平水韵表做句末 logits 约束，再由多维重排序选出最优候选。

## 架构

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/rough/architecture-zh-dark.svg" />
  <img src="figures/rough/architecture-zh-light.svg" alt="Pingshui-GPT v10 架构：条件前缀、29.4M MiniGPT、平水韵约束解码与多维重排序" width="100%" />
</picture>

- **模型主干（`src/model.py`）**：10 层、8 头、448 维、上下文长度 256、词表 11,137 字。手写实现 RoPE、RMSNorm、SwiGLU、QK-Norm、Weight Tying、KV-Cache 与句末平仄/韵部辅助头。
- **约束解码（`src/constrained_decode.py`）**：首句韵部预定并与第二句取交集锁韵，保留多音字全部读音，实时屏蔽越界句末 logits，禁止重韵与同句重字，候选为空时按阶梯放松兜底。
- **多维重排序（`src/coherence_ranker.py`）**：对 `N` 条候选检测晴雨/昼夜/季节矛盾、31 组同义场合掌、相邻字组 OOD 比例与起承转合结构。

## 评测

### 参数量与语料规模

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/rough/scaling-zh-dark.svg" />
  <img src="figures/rough/scaling-zh-light.svg" alt="v9（407 万字）与 v10（2,233 万字）在不同参数量下的验证集 Loss 曲线" width="100%" />
</picture>

在 407 万字的 `v9` 语料上，将参数量从 5.65M 扩大到 14.3M 后，验证集 Loss 从 `3.7590` 上升至 `3.8001`。语料扩充至 2,233 万字后，最优规模移至 29.39M（`v10_sm`，公平验证 Loss `3.6699`，PPL `39.25`）。随后在 148,476 首严口径合律子集上做课程微调，得到 `v10_sm_hq`，Holdout Loss 降至 `3.6162`（PPL `37.20`）。

### 平水韵严口径对比（`v9` vs. `v10_sm_hq`）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/rough/benchmark-zh-dark.svg" />
  <img src="figures/rough/benchmark-zh-light.svg" alt="v9 与 v10_sm_hq 在平水韵严口径下的合律率与出韵率对比" width="100%" />
</picture>

在 40 首近体诗（`5jj`、`7jj`、`5lv`、`7lv` 各 10 首）上采用平水韵严口径评测（[完整数据](docs/v10_v9_head2head.json)）：

| 模型 | 模式 | 格式合规 | 严口径合律 | 严口径出韵 | 重韵率 | 合掌率 | 雅俗 OOD | 起承转合 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v9` (5.65M) | Baseline | 95.0% | 55.0% | 27.5% | 17.5% | 2.5% | 0.0307 | 0.840 |
| `v10_sm_hq` (29.4M) | Baseline | **100.0%** | **75.0%** | **5.0%** | **12.5%** | 2.5% | **0.0200** | **0.870** |
| `v9` (5.65M) | Constrained | 100.0% | 97.5% | 2.5% | 0.0% | 2.5% | 0.0396 | 0.840 |
| `v10_sm_hq` (29.4M) | Constrained | **100.0%** | **100.0%** | **0.0%** | **0.0%** | 2.5% | **0.0307** | **0.890** |
| `v9` (5.65M) | Rerank (`N=5`) | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0122 | 0.970 |
| `v10_sm_hq` (29.4M) | Rerank (`N=5`) | **100.0%** | **100.0%** | **0.0%** | **0.0%** | **0.0%** | **0.0070** | **0.970** |

## 生成样例（`v10_sm_hq`）

以下样例摘自 [docs/blind_ab_v9_vs_v10.md](docs/blind_ab_v9_vs_v10.md) 与 [docs/v10_v9_head2head.json](docs/v10_v9_head2head.json)。

| 体裁 | 题目 / 词牌 | 生成结果 |
| :--- | :--- | :--- |
| `5jj` | 山中 | 松窗四面开，风露入诗材。不问人间事，何如醉里杯。 |
| `7jj` | 寒山 | 一掬清泉漱玉潺，石梁横路到云间。白云只在松梢上，留个人闲住此山。 |
| `5lv` | 千里 | 十载别沧浪，今朝过故乡。客心伤旅鬓，春色近行装。江远潮犹在，天寒草半黄。离魂不可问，归棹隔潇湘。 |
| `7lv` | 明月 | 明月清风万里秋，月华如水夜中流。人从海上来云表，人在天涯独树头。未有一尘容我老，何须三叠送君愁。西风更待吹残烛，明夕清光共上楼。 |
| `ci` | 浣溪沙 · 春游 | 雨歇云收暝绿，风回麦弄新红。谁知倦客不归否，又见满天风露中。短发萧疏霜后鬓，旧醅浓淡酒边风。 |

## 快速开始

### Python 命令行与 Web 界面

```bash
git clone https://github.com/saudademjj/pingshui-gpt.git
cd pingshui-gpt
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 下载默认权重 v10_sm_hq.safetensors（约 115 MB，自动校验 SHA256）
python scripts/download_weights.py
# 或从 Hugging Face Hub 下载：
# python scripts/download_weights.py --source hf

# 命令行写诗
python src/generate.py --prompt "孤舟" --format 5jj --constrained --n 3
python src/generate.py --prompt "千里" --format 5lv --constrained

# 启动 Web 界面（http://127.0.0.1:8088）
python src/server.py --host 0.0.0.0 --port 8088
```

### Docker

```bash
docker build -t pingshui-gpt .
docker run --rm -p 7860:7860 pingshui-gpt
```

## 预训练权重

权重同时托管在 [GitHub Releases（`v10.0`）](https://github.com/saudademjj/pingshui-gpt/releases/tag/v10.0) 与 [Hugging Face Hub（`lixdj/pingshui-gpt`）](https://huggingface.co/lixdj/pingshui-gpt)。

| 文件 | 参数量 | 配套词表 | 说明 |
| :--- | ---: | :--- | :--- |
| `v10_sm_hq.safetensors` | 29.39M | `checkpoints/tokenizer_v10.json` | 默认冠军权重（SafeTensors，全量预训练 + HQ 课程微调） |
| `v10_sm_dpo.safetensors` | 29.39M | `checkpoints/tokenizer_v10.json` | DPO 偏好对齐对照权重（SafeTensors） |
| `mini_gpt_v9.safetensors` | 5.65M | `checkpoints/tokenizer_v9.json` | 轻量 v9 基线权重（SafeTensors，23 MB） |

执行 `python scripts/download_weights.py --all` 可下载全部三个权重。下载较慢时，Hugging Face 源可设环境变量 `HF_ENDPOINT=https://hf-mirror.com`，GitHub 源可传 `--mirror <前缀>`。

## 训练与测试

```bash
# 运行单元测试
python -m unittest discover -s tests -p "test_*.py"

# 构建 320,756 首多体裁语料
python src/prepare_data_v10.py
python src/build_diction_ngram.py --poems data/v10/poems.jsonl

# 预训练、HQ 微调与 DPO 对齐
python src/train_5090_v10.py --variant v10_sm --aux_loss
python src/finetune_v10_hq.py --ckpt checkpoints/v10/v10_sm_final.pt --out checkpoints/v10/v10_sm_hq.pt
python src/dpo_v10.py build-pairs --ckpt checkpoints/v10/v10_sm_hq.pt --out data/v10/pref_pairs.jsonl
python src/dpo_v10.py train --ckpt checkpoints/v10/v10_sm_hq.pt --pairs data/v10/pref_pairs.jsonl --out checkpoints/v10/v10_sm_dpo.pt

# 重新生成纯代码手绘 SVG 图表
python scripts/render_rough_charts.py
```

## 文档

- [docs/V11_PLAN.md](docs/V11_PLAN.md)：v11 MI300X 192GB 升级计划（句中平仄、词牌谱、70B 裁判万级对齐与 GRPO）
- [docs/V10_PLAN.md](docs/V10_PLAN.md)：v10 六主线工程计划
- [docs/V10_PROGRESS.md](docs/V10_PROGRESS.md)：训练记录、显存方案与耗时校准
- [docs/V9_PLAN.md](docs/V9_PLAN.md) 与 [docs/V9_PROGRESS.md](docs/V9_PROGRESS.md)：平水韵校准与约束解码 v1
- [docs/blind_ab_v9_vs_v10.md](docs/blind_ab_v9_vs_v10.md)：`v9` 与 `v10_sm_hq` 20 组盲测对照

## 协议与数据来源

代码与模型权重采用 [MIT 协议](LICENSE)，第三方数据许可声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。训练语料来自开源项目 [chinese-poetry/chinese-poetry](https://github.com/chinese-poetry/chinese-poetry)（MIT，公有领域古籍文本）；平水韵表整理自公有领域韵书（见 [data/v9/raw/SOURCE.md](data/v9/raw/SOURCE.md) 与 [data/v10/SOURCE.md](data/v10/SOURCE.md)）。
