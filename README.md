<div align="center">

# Pingshui-GPT

**From-scratch 29.4M – 185.1M character-level Chinese classical poetry GPTs in PyTorch.**

**English** · [简体中文](README.zh-CN.md)

[![CI](https://img.shields.io/github/actions/workflow/status/saudademjj/pingshui-gpt/ci.yml?branch=main&style=flat-square&label=CI&labelColor=09090B)](https://github.com/saudademjj/pingshui-gpt/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/saudademjj/pingshui-gpt?style=flat-square&color=0066CC&labelColor=09090B)](https://github.com/saudademjj/pingshui-gpt/releases/latest)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-lixdj%2Fpingshui--gpt-09090B?style=flat-square&logo=huggingface&logoColor=fff&labelColor=09090B)](https://huggingface.co/lixdj/pingshui-gpt)
![PyTorch](https://img.shields.io/badge/PyTorch-09090B?style=flat-square&logo=pytorch&logoColor=fff)
[![License](https://img.shields.io/github/license/saudademjj/pingshui-gpt?style=flat-square&color=09090B&labelColor=09090B)](LICENSE)

**[Releases](https://github.com/saudademjj/pingshui-gpt/releases/latest)** · **[Hugging Face](https://huggingface.co/lixdj/pingshui-gpt)** · [Architecture](#architecture) · [Benchmarks](#benchmarks) · [Quick Start](#quick-start) · [v20 Report](docs/V20_FRONTIER_REPORT.md)

</div>

Pingshui-GPT generates classical Chinese regulated verse (`5jj`, `7jj`, `5lv`, `7lv`), ancient-style verse, and Song Ci (16 cipai) on a CPU, Apple Silicon GPU, or CUDA GPU. Trained from scratch in pure PyTorch on 321,015 deduplicated poems (22.35M characters) with zero external base LLM, the `v20.0` release pairs the lightweight **`v11_sm_grpo`** (29.4M, 115 MB, **93.5%** unconstrained strict regulated Shi) with the new **`v20-Apex-Ultra`** Grand Unified Crown (**`v20_ultra_gspo_r1`**, 185.1M total / ~102M active, 715 MB FP32) uniting **Diff-Gated-GQA + DeepSeek-V3 Fine-Grained MoE + 4-Stream Birkhoff mHC + Dual-Hash Bigram Engram** — achieving **90.0%** unconstrained strict Pingshui prosody (**1.5%** out-of-rhyme, **98.94%** inner tone, **0.0%** sanping/hezhang) and **71.88%** unconstrained exact Song Ci (**46/48 = 95.83%** across the 12 corpus-consistent cipai; **+15.6 pp** over `Qwen2.5-32B-Instruct`).

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/rough/architecture-dark.svg" />
  <img src="figures/rough/architecture-light.svg" alt="Pingshui-GPT v11 and v12-Modern architecture: prefix tokens, 29.4M and 103.2M GQA backbones, DPO and GRPO alignment, and Pingshui decode v3" width="100%" />
</picture>

- **Backbones (`src/model.py`, `src/train_v12_modern.py`, `src/train_v13_frontier.py`)**:
  - `v11` (29.39M): 10 layers, 8 heads, 448 dim, 256 context, 11,137-character vocab, RoPE, RMSNorm, SwiGLU, QK-Norm, weight tying, KV-Cache, prosody auxiliary heads.
  - `v12-Modern` (103.16M): 18 layers, 16Q:4KV GQA, 704 dim, 384 context, Hybrid Muon (5-step Newton-Schulz) + AdamW, Logit Z-Loss, WSD HQ annealing + Weight EMA.
  - **`v20-Apex-Ultra`** (185.14M total / ~102M active): 16 layers, 10Q:2KV **Diff-Gated-GQA** (Differential Attention + Gated Attention), **DeepSeek-V3 Fine-Grained MoE** (2 shared + 8 routed experts Top-2, aux-loss-free dynamic bias balancing, per-expert 3D `CautiousMuon`), **4-Stream Birkhoff mHC** (Sinkhorn-Knopp doubly stochastic hyper-connections), **Dual-Hash Classical Bigram Engram** (layers 1 & 8), Value Residual, x0 Skip, Sandwich Post-Norm, Logit Softcap (30.0), DropPath, MTP-2, and dense GPU prosody supervision.
- **Post-Training (`src/distill_v18_gkd.py`, `src/rl_v13_dapo.py`, `src/rl_v19_gspo.py`, `src/model_soup.py`)**:
  - `v13`–`v20` align strictly via pure rule/prosody/Cilin/antithesis verifiers (no external LLM distillation): 5-Teacher Multi-Architecture On-Policy GKD (Reverse-KL + Forward-KL + Ensemble-PTX) → Decode-v3 Self-Distilled Balanced DPO → Surgical DAPO/Dr.GRPO → 2-Round Qwen3 Sequence-Level GSPO → Pareto Model Soup.
- **Decode v3 & Reranking (`src/constrained_decode.py`, `src/prosody_inner.py`, `src/prosody_cilin_antithesis.py`, `src/coherence_ranker.py`)**: Static 8,079-character Pingshui rhyme table, Qing-dynasty *Cilin Zhengyun* Song Ci rhyme verifier, couplet antithesis scorer, first-line rhyme lock, inner-line 2/4/6 tone enforcement, zero sanping tails, 16 Song Ci cipai specs, and multi-dimensional reranking.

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
| **`v12_modern_grpo`** | **103.16M** | 35.75 | **100.0%** | 89.5% | 2.0% | 98.95% | 1.5% | 0.0083 | 0.9613 | 26.56% |
| `v16_mhc_dapo` | 150.80M | 34.94 | 99.5% | 88.0% | 4.0% | 98.14% | 2.5% | 0.0214 | 0.9379 | 70.31% |
| **`v20_apex_frontier`** | **132.50M** | **33.44** | 99.0% | 77.0% | 8.5% | 97.14% | 3.5% | 0.0193 | 0.9058 | 67.19% |
| **`v20_apex_ultra_crown`** | **185.14M (~102M)** | 35.15 | 99.0% | 89.5% | 3.0% | 98.20% | 3.5% | 0.0147 | 0.9487 | 70.31% |
| **`v20_ultra_gspo_r1` (Grand Crown)** | **185.14M (~102M)** | 35.71 | 99.5% | **90.0%** | **1.5%** | **98.94%** | 2.5% | 0.0140 | **0.9563** | **71.88%** *(95.8% / 12)* |
| `Qwen2.5-32B-Instruct` | 32,760M | — | 90.0% | 52.0% | 41.0% | 84.65% | 8.5% | 0.0406 | 0.7523 | 56.25% |

> **Note on Song Ci `71.88%` (`46/64`)**: Auditing all 17,876 non-holdout Song Ci poems in `全宋词` showed that 4 legacy entries in the frozen `CIPAI_SPECS` (`满江红`/`念奴娇`/`永遇乐`/`沁园春`) have `0/1,258` exact matches in authentic `全宋词`. Keeping `CIPAI_SPECS` frozen ensures apples-to-apples comparison with `v12` and `Qwen2.5-32B`; across the **12 corpus-consistent cipai**, `v20_ultra_gspo_r1` scores **`46/48 = 95.83%`** (11/12 cipai at `4/4` = 100%) with `Cilin = 0.8181` and `Ci OOD = 0.0169`.

With **Decode v3 + Multi-Dim Rerank (`N=5`)**, `v20_apex_ultra_crown`, `v16_mhc_dapo`, `v12_modern_grpo`, and `v11_sm_grpo` all reach **100.0%** format compliance, **100.0%** strict Pingshui prosody, **0.0%** out-of-rhyme, **100.0%** inner-line tone, and **0.0%** guping/sanping, with `v20_apex_ultra_crown` achieving `avg_ood = 0.0009` and `R_rule = 0.9995`. Full `v13`→`v20-Apex-Ultra` tables and ablations are in [docs/V20_FRONTIER_REPORT.md](docs/V20_FRONTIER_REPORT.md) and [docs/V13_TO_V20_LEDGER.md](docs/V13_TO_V20_LEDGER.md).

## Sample Outputs (Unconstrained)

All samples below are verbatim unconstrained outputs from [docs/v20_ultra_gspo_r1_eval.json](docs/v20_ultra_gspo_r1_eval.json) and [docs/v9_to_v12_comparison.json](docs/v9_to_v12_comparison.json):

| Model | Form | Prompt | Output |
| :--- | :--- | :--- | :--- |
| **`v20_ultra_gspo_r1`** | `7lv` | 登楼 | 楼角寒云暮霭凝，此时怀古亦伤兴。一川风月应无尽，万里江山别有僧。北望关河惊落日，西来天地失孤灯。登临不用多惆怅，且共高吟醉曲肱。 |
| **`v20_ultra_gspo_r1`** | `5lv` | 孤舟 | 寒水满前洲，渔歌对去愁。远山云未散，芳草雨才收。旅食空多味，乡书不到头。何如沙上鸟，伴我向孤舟。 |
| **`v20_ultra_gspo_r1`** | `ci` | 水调歌头 · 明月 | 今夕是何夕，天地一团秋。金波万顷澄澈，人在广寒楼。独倚高寒长啸，浩荡清风千里，不尽古今愁。欲尽此宵景，谁为惜淹留。对清影，频徘徊，莫迟留。人间有梦，犹自无语但搔头。我已醉吟应倒，君自病来方起，谁复识公由。此兴无人会，惟月共高楼。 |
| **`v20_ultra_gspo_r1`** | `ci` | 蝶恋花 · 江南 | 春色无情寒尚峭。雪里精神，不管人间早。天与多才人自好。风流可是知音少。只恐花飞无处讨。一片轻云，点破江山小。寄语东君须早早。莫教容易催人老。 |
| `v12_modern_grpo` | `7jj` | 秋夜 | 一曲新愁满太清，西风吹雁又关情。不知何处无人在，山影秋空月正明。 |
| `v11_sm_grpo` | `7lv` | 登楼 | 曾向空城望一州，西楼长是为人愁。烟霞不复江东路，山水无情水上流。红叶自吟无处所，白云相伴自夷犹。此心莫问西楼月，且向云间与我游。 |

## Quick Start

### Python CLI and Web UI

```bash
git clone https://github.com/saudademjj/pingshui-gpt.git
cd pingshui-gpt
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Download the v20-Apex-Ultra Grand Crown (185.1M / ~102M active, 715 MB FP32, SHA256 verified)
python scripts/download_weights.py --model v20_ultra_gspo_r1
# Or download the lightweight 29.4M CPU champion v11_sm_grpo.safetensors (115 MB):
python scripts/download_weights.py
# Or pull directly from Hugging Face Hub:
# python scripts/download_weights.py --source hf --model v20_ultra_gspo_r1

# Generate poems from the command line (Decode v3 + optional multi-dim rerank)
python src/generate.py --prompt "登楼" --format 7lv --ckpt checkpoints/v20_ultra_gspo_r1.safetensors
python src/generate.py --prompt "明月" --format ci --cipai 水调歌头 --ckpt checkpoints/v20_ultra_gspo_r1.safetensors
python src/generate.py --prompt "孤舟" --format 5jj --constrained --rerank 5

# Or pull and run directly from Hugging Face Hub in one script
python examples/hf_quickstart.py --model v20_ultra_gspo_r1 --format ci --cipai 水调歌头 --title 明月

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

All checkpoints are hosted in SafeTensors format on [GitHub Releases (`v20.0` / `v12.0` / `v10.0`)](https://github.com/saudademjj/pingshui-gpt/releases) and [Hugging Face Hub (`lixdj/pingshui-gpt`)](https://huggingface.co/lixdj/pingshui-gpt).

| File | Params (Active) | Size | Tokenizer | Description |
| :--- | ---: | ---: | :--- | :--- |
| **`v20_ultra_gspo_r1.safetensors`** | **185.14M (~102M)** | 715 MB | `checkpoints/tokenizer_v10.json` | **v20-Apex-Ultra Grand Crown (FP32)** — Diff-GQA+DS3-MoE+4-mHC+Engram+5T-GKD+DPO+DAPO+GSPO; **90.0%** Shi, **1.5%** OOR, **71.88%** Ci (95.8% / 12) |
| **`v20_apex_ultra_crown.safetensors`** | **185.14M (~102M)** | 715 MB | `checkpoints/tokenizer_v10.json` | **v20-Apex-Ultra DPO Crown (FP32)** — 89.5% Shi, 70.31% Ci, 1.50% Ci OOD; Decode-v3 Rerank **6/6 100%** (`0.9995`, OOD `0.0009`) |
| **`v20_apex_frontier.safetensors`** | **132.50M** | 274 MB | `checkpoints/tokenizer_v10.json` | **Compact Low-PPL Dense (BF16)** — Diff-GQA Pareto Soup (`v18+v19`); **PPL 33.44**, 67.19% Ci |
| `v16_mhc_engram_140m_dapo.safetensors` | 150.80M | 585 MB | `checkpoints/tokenizer_v10.json` | **v16 Dense mHC+Engram Landmark (FP32)** — 4-Stream mHC + Bigram Engram; PPL 34.94, 88.0% Shi, 70.31% Ci |
| `v11_sm_grpo.safetensors` | 29.39M | 115 MB | `checkpoints/tokenizer_v10.json` | **Default lightweight CPU champion** — DPO+GRPO, 93.5% unconstrained strict prosody, 1.0% OOR |
| `v12_modern_100m_grpo.safetensors` | 103.16M | 404 MB | `checkpoints/tokenizer_v10.json` | v12 100M GQA+Muon+WSD+GRPO baseline (PPL 35.75, 89.5% Shi, 26.56% Ci) |
| `v10_sm_hq.safetensors` | 29.39M | 115 MB | `checkpoints/tokenizer_v10.json` | v10 pre-trained + HQ fine-tuned baseline (Holdout PPL 37.24) |
| `v10_sm_dpo.safetensors` | 29.39M | 115 MB | `checkpoints/tokenizer_v10.json` | v10 DPO-aligned variant |
| `mini_gpt_v9.safetensors` | 5.65M | 23 MB | `checkpoints/tokenizer_v9.json` | Lightweight v9 baseline |

Run `python scripts/download_weights.py --all` to fetch all checkpoints. Set `HF_ENDPOINT=https://hf-mirror.com` with `--source hf` or pass `--mirror <prefix>` with `--source github` if direct downloads are slow.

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

- [docs/V20_FRONTIER_REPORT.md](docs/V20_FRONTIER_REPORT.md) and [docs/V13_TO_V20_LEDGER.md](docs/V13_TO_V20_LEDGER.md): `v13`→`v20-Apex-Ultra` evolution report, ablations, and Modal H100 crown results
- [docs/V12_RESULTS.md](docs/V12_RESULTS.md): v11 & v12-Modern full benchmark report, 8-model comparison, and Qwen2.5-32B showdown
- [docs/V11_PLAN.md](docs/V11_PLAN.md): v11 MI300X 192GB plan (inner-line prosody, cipai specs, 32B/70B judge pairs, GRPO)
- [docs/V10_PLAN.md](docs/V10_PLAN.md) and [docs/V10_PROGRESS.md](docs/V10_PROGRESS.md): v10 six-track engineering plan and training log
- [docs/V9_PLAN.md](docs/V9_PLAN.md) and [docs/V9_PROGRESS.md](docs/V9_PROGRESS.md): Pingshui rhyme calibration and constrained decoding v1
- Raw benchmark JSONs: [v20_ultra_gspo_r1_eval.json](docs/v20_ultra_gspo_r1_eval.json) · [v20_apex_ultra_crown_eval.json](docs/v20_apex_ultra_crown_eval.json) · [v20_apex_ultra_summary.json](docs/v20_apex_ultra_summary.json) · [v9_to_v12_comparison.json](docs/v9_to_v12_comparison.json) · [qwen32b_showdown.json](docs/qwen32b_showdown.json) · [v12_pretrain_metrics.json](docs/v12_pretrain_metrics.json)
- Project history & contributing: [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md)

## Citation

If you use Pingshui-GPT checkpoints, decoding rules, or benchmarks in your work, please cite ([CITATION.cff](CITATION.cff)):

```bibtex
@software{pingshui_gpt_2026,
  author       = {saudademjj},
  title        = {Pingshui-GPT: From-Scratch Character-Level Chinese Classical Poetry GPTs with Pingshui Prosody Alignment},
  year         = {2026},
  version      = {20.0},
  url          = {https://github.com/saudademjj/pingshui-gpt}
}
```

## License and Data

Code and weights use the [MIT License](LICENSE) (maintained on GitHub as `saudademjj` and on Hugging Face Hub as [`lixdj/pingshui-gpt`](https://huggingface.co/lixdj/pingshui-gpt)). Third-party code, dataset, judge-model, and font notices are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Training texts come from [chinese-poetry/chinese-poetry](https://github.com/chinese-poetry/chinese-poetry) (MIT, public-domain classical texts; not redistributed in this repository). The static rhyme table comes from public-domain Pingshui rhyme records via `charlesix59/chinese_word_rhyme` (MIT; see [data/v9/raw/SOURCE.md](data/v9/raw/SOURCE.md) and [data/v10/SOURCE.md](data/v10/SOURCE.md)). Preference-pair judging and showdown evaluation used `Qwen/Qwen2.5-32B-Instruct` (Apache-2.0).
