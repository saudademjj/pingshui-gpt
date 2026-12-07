<div align="center">

# Pingshui-GPT

**From-scratch 29.4M & 103.2M character-level Chinese classical poetry GPTs in PyTorch.**

**English** · [简体中文](README.zh-CN.md)

[![CI](https://img.shields.io/github/actions/workflow/status/saudademjj/pingshui-gpt/ci.yml?branch=main&style=flat-square&label=CI&labelColor=09090B)](https://github.com/saudademjj/pingshui-gpt/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/saudademjj/pingshui-gpt?style=flat-square&color=0066CC&labelColor=09090B)](https://github.com/saudademjj/pingshui-gpt/releases/latest)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-lixdj%2Fpingshui--gpt-09090B?style=flat-square&logo=huggingface&logoColor=fff&labelColor=09090B)](https://huggingface.co/lixdj/pingshui-gpt)
![PyTorch](https://img.shields.io/badge/PyTorch-09090B?style=flat-square&logo=pytorch&logoColor=fff)
[![License](https://img.shields.io/github/license/saudademjj/pingshui-gpt?style=flat-square&color=09090B&labelColor=09090B)](LICENSE)

**[Releases](https://github.com/saudademjj/pingshui-gpt/releases/latest)** · **[Hugging Face](https://huggingface.co/lixdj/pingshui-gpt)** · [Architecture](#architecture) · [Benchmarks](#benchmarks) · [Quick Start](#quick-start) · [v12 Report](docs/V12_RESULTS.md)

</div>

Pingshui-GPT generates classical Chinese regulated verse (`5jj`, `7jj`, `5lv`, `7lv`), ancient-style verse, and Song Ci on a CPU or Apple Silicon GPU. Trained from scratch on 320,756 poems (22.33M characters), the project ships two GRPO-aligned SafeTensors champions: **`v11_sm_grpo`** (29.4M, 115 MB) reaching **93.5%** strict Pingshui prosody without any decoding mask, and **`v12_modern_100m_grpo`** (103.2M, 404 MB) combining GQA, Hybrid Muon + AdamW, Logit Z-Loss, and WSD annealing for **30.91** pre-RL holdout PPL (**35.75** post-GRPO) and **26.56%** exact Song Ci.

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/rough/architecture-dark.svg" />
  <img src="figures/rough/architecture-light.svg" alt="Pingshui-GPT v11 and v12-Modern architecture: prefix tokens, 29.4M and 103.2M GQA backbones, DPO and GRPO alignment, and Pingshui decode v3" width="100%" />
</picture>

- **Backbones (`src/model.py`, `src/train_v12_modern.py`)**:
  - `v11` (29.39M): 10 layers, 8 heads, 448 dim, 256 context, 11,137-character vocab, RoPE, RMSNorm, SwiGLU, QK-Norm, weight tying, KV-Cache, prosody auxiliary heads.
  - `v12-Modern` (103.16M): 18 layers, 16 query heads / 4 KV heads (GQA), 704 dim, 384 context, Hybrid Muon (5-step Newton-Schulz) + AdamW, Logit Z-Loss (`1e-4`), WSD HQ annealing + Weight EMA.
- **Post-Training (`src/build_v11_pref_pairs.py`, `src/dpo_v10.py`, `src/grpo_v11.py`)**: 30K+ preference pairs scored with composite prosody/cipai rules and `Qwen2.5-32B-Instruct` (Apache-2.0) judge, followed by dropout-free DPO and multi-step prompt-batched GRPO (`mu=2`) with anti-collapse diversity penalties.
- **Decode v3 & Reranking (`src/constrained_decode.py`, `src/prosody_inner.py`, `src/coherence_ranker.py`)**: Static 8,079-character Pingshui rhyme table, first-line rhyme lock, inner-line 2/4/6 tone enforcement, zero sanping tails, 16 Song Ci cipai specs, and multi-dimensional reranking.

## Benchmarks

### Breaking the 30M Scaling Wall (`v9` → `v12-Modern`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/rough/scaling-dark.svg" />
  <img src="figures/rough/scaling-light.svg" alt="Holdout validation loss vs parameter count from v9 through v10 AdamW to v12-Modern Muon GQA WSD annealing" width="100%" />
</picture>

With standard AdamW on 22.33M characters (`v10`), validation loss plateaued at 29.39M (`v10_sm`: `3.6699`; `v10_sm_hq`: `3.6162`, PPL `37.20`) and regressed at 46.06M (`v10_m`: `3.6767`). Switching to `v12-Modern` (103.16M GQA + Hybrid Muon + Logit Z-Loss + WSD HQ annealing + EMA, [metrics](docs/v12_pretrain_metrics.json)) pushed holdout loss down to **`3.5430`** (PPL `34.57`) in Phase 1 and **`3.4051`** (PPL **`30.12`**; unified eval PPL **`30.91`**) after Phase 2 annealing.

### 8-Model Evolution vs. `Qwen2.5-32B-Instruct` (Unconstrained)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/rough/benchmark-dark.svg" />
  <img src="figures/rough/benchmark-light.svg" alt="Unconstrained strict Pingshui prosody, inner-line tone, out-of-rhyme rate, and composite rule score across Qwen2.5-32B, v10_sm_hq, v11_sm_grpo, and v12_modern_grpo" width="100%" />
</picture>

Measured without decoding constraints across 200 regulated-verse prompts (`5jj`, `7jj`, `5lv`, `7lv`) and 64 Song Ci prompts ([8-model report](docs/v9_to_v12_comparison.json), [Qwen2.5-32B showdown](docs/qwen32b_showdown.json)):

| Model | Params | Holdout PPL | Format OK | Strict Prosody ↑ | Out-of-Rhyme ↓ | Inner Tone ↑ | Guping ↓ | OOD Bigram ↓ | `R_rule` ↑ | Song Ci Exact ↑ |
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

With **Decode v3 + Multi-Dim Rerank (`N=5`)**, both `v11_sm_grpo` and `v12_modern_grpo` reach **100.0%** format compliance, **100.0%** strict Pingshui prosody, **0.0%** out-of-rhyme, **100.0%** inner-line tone, **0.0%** guping/sanping, and `R_rule` of **0.9997** (`v11_sm_grpo`, OOD `0.0005`) and **0.9988** (`v12_modern_grpo`, OOD `0.0021`). Full tables and analysis are in [docs/V12_RESULTS.md](docs/V12_RESULTS.md).

## Sample Outputs (Unconstrained)

All samples below are verbatim unconstrained outputs from [docs/v9_to_v12_comparison.json](docs/v9_to_v12_comparison.json):

| Model | Form | Prompt | Output |
| :--- | :--- | :--- | :--- |
| `v12_modern_grpo` | `7jj` | 秋夜 | 一曲新愁满太清，西风吹雁又关情。不知何处无人在，山影秋空月正明。 |
| `v12_modern_grpo` | `7jj` | 送别 | 故人相遇总成非，莫恨长江水不飞。明日西风无限好，不须回首恋庭闱。 |
| `v12_modern_grpo` | `5lv` | 孤舟 | 回首一长吟，凄凉岁月深。江湖如许事，天地独无心。山影秋何在，梅花晚更侵。孤舟不堪处，愁绝暮云阴。 |
| `v12_modern_grpo` | `ci` | 浣溪沙 · 春风 | 桃李争妍暖欲飞。一年心事有谁知。不堪重上小楼危。山色淡供歌舞地，江流平展画图时。莫教心事更分离。 |
| `v11_sm_grpo` | `7lv` | 登楼 | 曾向空城望一州，西楼长是为人愁。烟霞不复江东路，山水无情水上流。红叶自吟无处所，白云相伴自夷犹。此心莫问西楼月，且向云间与我游。 |
| `v11_sm_grpo` | `ci` | 鹧鸪天 · 秋夜 | 玉宇空寒影自流，一时人世此生浮。不堪云水无情外，且看霜花得意留。知有酒，莫悠头。从教心事自夷犹。此身何处无消息，且向云山最上头。 |

## Quick Start

### Python CLI and Web UI

```bash
git clone https://github.com/saudademjj/pingshui-gpt.git
cd pingshui-gpt
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Download the lightweight 29.4M champion v11_sm_grpo.safetensors (115 MB, SHA256 verified)
python scripts/download_weights.py
# Or download the 103.2M flagship v12_modern_100m_grpo.safetensors (404 MB):
# python scripts/download_weights.py --model v12_modern_grpo
# Or pull from Hugging Face Hub:
# python scripts/download_weights.py --source hf --model v12_modern_grpo

# Generate poems from the command line (Decode v3 + optional multi-dim rerank)
python src/generate.py --prompt "孤舟" --format 5jj --constrained --rerank 5
python src/generate.py --prompt "秋夜" --format 7jj --ckpt checkpoints/v12_modern_100m_grpo.safetensors
python src/generate.py --prompt "春风" --format ci --cipai 浣溪沙 --ckpt checkpoints/v12_modern_100m_grpo.safetensors

# Or pull and run directly from Hugging Face Hub in one script
python examples/hf_quickstart.py --model v12_modern_grpo --format 7jj --title 秋夜 --constrained

# Start the web interface at http://127.0.0.1:8088
python src/server.py --host 0.0.0.0 --port 8088
```

### Docker

```bash
# Default: 29.4M v11_sm_grpo CPU image
docker build -t pingshui-gpt .
# Optional: 103.2M v12-Modern image
# docker build --build-arg MODEL=v12_modern_grpo --build-arg MODEL_FILE=v12_modern_100m_grpo.safetensors -t pingshui-gpt:v12 .
docker run --rm -p 7860:7860 pingshui-gpt
```

## Checkpoints

All checkpoints are hosted in SafeTensors format on [GitHub Releases (`v12.0` / `v10.0`)](https://github.com/saudademjj/pingshui-gpt/releases) and [Hugging Face Hub (`lixdj/pingshui-gpt`)](https://huggingface.co/lixdj/pingshui-gpt).

| File | Params | Size | Tokenizer | Description |
| :--- | ---: | ---: | :--- | :--- |
| `v11_sm_grpo.safetensors` | 29.39M | 115 MB | `checkpoints/tokenizer_v10.json` | **Default lightweight champion** — DPO+GRPO, 93.5% unconstrained strict prosody, 1.0% OOR |
| `v12_modern_100m_grpo.safetensors` | 103.16M | 404 MB | `checkpoints/tokenizer_v10.json` | **100M flagship** — GQA+Muon+WSD+GRPO, PPL 35.75, 89.5% strict prosody, 26.56% exact Song Ci |
| `v10_sm_hq.safetensors` | 29.39M | 115 MB | `checkpoints/tokenizer_v10.json` | v10 pre-trained + HQ fine-tuned baseline (Holdout PPL 37.24) |
| `v10_sm_dpo.safetensors` | 29.39M | 115 MB | `checkpoints/tokenizer_v10.json` | v10 DPO-aligned variant |
| `mini_gpt_v9.safetensors` | 5.65M | 23 MB | `checkpoints/tokenizer_v9.json` | Lightweight v9 baseline |

Run `python scripts/download_weights.py --all` to fetch all five files. Set `HF_ENDPOINT=https://hf-mirror.com` with `--source hf` or pass `--mirror <prefix>` with `--source github` if direct downloads are slow.

## Training and Tests

```bash
# Run unit tests
python -m unittest discover -s tests -p "test_*.py"

# Build the 320,756-poem dataset
python src/prepare_data_v10.py
python src/build_diction_ngram.py --poems data/v10/poems.jsonl

# v12-Modern 103.2M pre-training + WSD HQ annealing (Hybrid Muon + AdamW + Z-Loss + EMA)
python src/train_v12_modern.py --preset v12_modern_100m --pretrain-steps 1800 --anneal-steps 400

# v11/v12 DPO + multi-step GRPO alignment (MI300X staged pipeline)
bash scripts/run_v11_mi300x.sh

# Regenerate the rough-sketch SVG charts
python scripts/render_rough_charts.py
```

## Documentation

- [docs/V12_RESULTS.md](docs/V12_RESULTS.md): v11 & v12-Modern full benchmark report, 8-model comparison, and Qwen2.5-32B showdown
- [docs/V11_PLAN.md](docs/V11_PLAN.md): v11 MI300X 192GB plan (inner-line prosody, cipai specs, 32B/70B judge pairs, GRPO)
- [docs/V10_PLAN.md](docs/V10_PLAN.md) and [docs/V10_PROGRESS.md](docs/V10_PROGRESS.md): v10 six-track engineering plan and training log
- [docs/V9_PLAN.md](docs/V9_PLAN.md) and [docs/V9_PROGRESS.md](docs/V9_PROGRESS.md): Pingshui rhyme calibration and constrained decoding v1
- Raw benchmark JSONs: [v9_to_v12_comparison.json](docs/v9_to_v12_comparison.json) · [qwen32b_showdown.json](docs/qwen32b_showdown.json) · [v12_pretrain_metrics.json](docs/v12_pretrain_metrics.json)
- Project history & contributing: [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md)

## Citation

If you use Pingshui-GPT checkpoints, decoding rules, or benchmarks in your work, please cite ([CITATION.cff](CITATION.cff)):

```bibtex
@software{pingshui_gpt_2026,
  author       = {saudademjj},
  title        = {Pingshui-GPT: From-Scratch Character-Level Chinese Classical Poetry GPTs with Pingshui Prosody Alignment},
  year         = {2026},
  version      = {12.0},
  url          = {https://github.com/saudademjj/pingshui-gpt}
}
```

## License and Data

Code and weights use the [MIT License](LICENSE) (maintained on GitHub as `saudademjj` and on Hugging Face Hub as [`lixdj/pingshui-gpt`](https://huggingface.co/lixdj/pingshui-gpt)). Third-party code, dataset, judge-model, and font notices are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Training texts come from [chinese-poetry/chinese-poetry](https://github.com/chinese-poetry/chinese-poetry) (MIT, public-domain classical texts; not redistributed in this repository). The static rhyme table comes from public-domain Pingshui rhyme records via `charlesix59/chinese_word_rhyme` (MIT; see [data/v9/raw/SOURCE.md](data/v9/raw/SOURCE.md) and [data/v10/SOURCE.md](data/v10/SOURCE.md)). Preference-pair judging and showdown evaluation used `Qwen/Qwen2.5-32B-Instruct` (Apache-2.0).
