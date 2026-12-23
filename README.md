<div align="center">

# Pingshui-GPT

**From-scratch 29.4M – 185.1M character-level Chinese classical poetry GPTs in pure PyTorch.**

**English** · [简体中文](README.zh-CN.md)

[![CI](https://img.shields.io/github/actions/workflow/status/saudademjj/pingshui-gpt/ci.yml?branch=main&style=flat-square&label=CI&labelColor=09090B)](https://github.com/saudademjj/pingshui-gpt/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/saudademjj/pingshui-gpt?style=flat-square&color=0066CC&labelColor=09090B)](https://github.com/saudademjj/pingshui-gpt/releases/latest)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-lixdj%2Fpingshui--gpt-09090B?style=flat-square&logo=huggingface&logoColor=fff&labelColor=09090B)](https://huggingface.co/lixdj/pingshui-gpt)
![PyTorch](https://img.shields.io/badge/PyTorch-09090B?style=flat-square&logo=pytorch&logoColor=fff)
[![License](https://img.shields.io/github/license/saudademjj/pingshui-gpt?style=flat-square&color=09090B&labelColor=09090B)](LICENSE)

**[Releases](https://github.com/saudademjj/pingshui-gpt/releases/latest)** · **[Hugging Face](https://huggingface.co/lixdj/pingshui-gpt)** · [Architecture](#architecture) · [Benchmarks](#benchmarks) · [Samples](#sample-outputs-unconstrained) · [Quick Start](#quick-start) · [v20 Report](docs/V20_FRONTIER_REPORT.md)

</div>

Pingshui-GPT generates classical Chinese regulated verse (`5jj`, `7jj`, `5lv`, `7lv`), ancient-style verse, and Song Ci (16 cipai) on a CPU, Apple Silicon GPU, or CUDA GPU. Trained from scratch in pure PyTorch on **321,015 deduplicated poems** (22.35M characters) with zero external base LLM, `v20.0` pairs the lightweight CPU champion **`v11_sm_grpo`** (29.4M, 115 MB, **93.5%** unconstrained strict regulated Shi) with the new **`v20-Apex-Ultra`** Grand Unified Crown (**`v20_ultra_gspo_r1`**, 185.1M total / ~102M active, 715 MB FP32) uniting **Diff-Gated-GQA + DeepSeek-V3 Fine-Grained MoE + 4-Stream Birkhoff mHC + Dual-Hash Bigram Engram** — reaching **90.0%** unconstrained strict Pingshui prosody (**1.5%** out-of-rhyme, **98.94%** inner tone, **0.0%** sanping/hezhang) and **71.88%** unconstrained exact Song Ci (**46/48 = 95.83%** across the 12 corpus-consistent cipai; **+15.6 pp** over `Qwen2.5-32B-Instruct`).

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/rough/architecture-dark.svg" />
  <img src="figures/rough/architecture-light.svg" alt="Pingshui-GPT v20-Apex-Ultra architecture: prefix tokens, 185M Diff-Gated-GQA + DS3 MoE + 4-Stream mHC + Bigram Engram backbone, 6-stage rule-verified alignment, and Decode v3" width="100%" />
</picture>

- **Backbones (`src/model.py`, `src/train_v12_modern.py`, `src/train_v13_frontier.py`)**:
  - `v11` (29.39M): 10 layers, 8 heads, 448 dim, 256 context, 11,137-character vocab, RoPE, RMSNorm, SwiGLU, QK-Norm, weight tying, KV-Cache, prosody auxiliary heads.
  - `v12-Modern` (103.16M): 18 layers, 16Q:4KV GQA, 704 dim, 384 context, Hybrid Muon (5-step Newton-Schulz) + AdamW, Logit Z-Loss, WSD HQ annealing + Weight EMA.
  - **`v20-Apex-Ultra`** (185.14M total / ~102M active): 16 layers, 10Q:2KV **Diff-Gated-GQA** (Differential + Gated Attention), **DeepSeek-V3 Fine-Grained MoE** (2 shared + 8 routed experts Top-2, aux-loss-free dynamic bias balancing, per-expert 3D `CautiousMuon`), **4-Stream Birkhoff mHC** (Sinkhorn-Knopp doubly stochastic hyper-connections), **Dual-Hash Classical Bigram Engram** (layers 1 & 8), Value Residual, x0 Skip, Sandwich Post-Norm, Logit Softcap (30.0), DropPath, MTP-2, and dense GPU prosody supervision.
- **Post-Training (`src/distill_v18_gkd.py`, `src/rl_v13_dapo.py`, `src/rl_v19_gspo.py`, `src/model_soup.py`)**:
  - `v13`–`v20` align exclusively via deterministic rule/prosody/Cilin/antithesis verifiers (no external LLM distillation): 5-Teacher Multi-Architecture On-Policy GKD (Reverse-KL + Forward-KL + Ensemble-PTX) → Decode-v3 Self-Distilled Balanced DPO → Surgical DAPO/Dr.GRPO → Qwen3 Sequence-Level GSPO → Pareto Model Soup.
- **Decode v3 & Reranking (`src/constrained_decode.py`, `src/prosody_inner.py`, `src/prosody_cilin_antithesis.py`, `src/coherence_ranker.py`)**: Static 8,079-character Pingshui rhyme table, Qing-dynasty *Cilin Zhengyun* Song Ci rhyme verifier, couplet antithesis scorer, first-line rhyme lock, inner-line 2/4/6 tone enforcement, zero sanping tails, 16 Song Ci cipai specs, and multi-dimensional reranking.

## Benchmarks

### Frontier Evolution: Regulated Shi & Song Ci (`v10` → `v20-Apex-Ultra`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/rough/scaling-dark.svg" />
  <img src="figures/rough/scaling-light.svg" alt="Unconstrained Regulated Shi strict prosody and Song Ci 16-cipai exact match evolution from v10 through v20-Apex-Ultra compared against Qwen2.5-32B" width="100%" />
</picture>

Across the frozen 321,015-poem (22.35M-character) corpus, `v12-Modern` broke the 30M AdamW scaling wall (`PPL 37.24 → 30.91`), and the `v13`→`v20-Apex-Ultra` architectural progression pushed unconstrained Song Ci exact structure **23× higher** (`3.12% → 71.88%`, **`95.83%`** across the 12 corpus-consistent cipai) while reaching **`90.0%`** unconstrained strict regulated Shi prosody.

### Generation Benchmark vs. `Qwen2.5-32B-Instruct` (Unconstrained)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/rough/benchmark-dark.svg" />
  <img src="figures/rough/benchmark-light.svg" alt="Unconstrained strict Pingshui prosody, inner-line tone, out-of-rhyme rate, and Song Ci exact match across Qwen2.5-32B, v12_modern_grpo, v16_mhc_dapo, and v20_ultra_gspo_r1" width="100%" />
</picture>

Measured without decoding constraints on identical prompts: 200 regulated-verse (`5jj`, `7jj`, `5lv`, `7lv`) + 64 Song Ci across 16 cipai ([v20 summary](docs/v20_apex_ultra_summary.json), [v9–v12 comparison](docs/v9_to_v12_comparison.json), [Qwen2.5-32B showdown](docs/qwen32b_showdown.json)):

| Model | Params (Active) | PPL ↓ | Strict Shi ↑ | OOR ↓ | Inner ↑ | OOD ↓ | `R_rule` ↑ | Song Ci ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v9` | 5.65M | — | 52.5% | 31.5% | 93.43% | 0.0282 | 0.8214 | — |
| `v10_sm_hq` | 29.39M | 37.24 | 72.0% | 15.5% | 92.96% | 0.0253 | 0.8698 | 3.12% |
| `v11_sm_dpo` | 29.39M | 43.81 | 76.0% | 3.5% | 86.97% | 0.0265 | 0.8862 | 12.50% |
| **`v11_sm_grpo`** | **29.39M** | 45.27 | **93.5%** | **1.0%** | **99.82%** | **0.0055** | **0.9795** | 18.75% |
| `v12_modern_hq` | 103.16M | **30.91** | 64.0% | 19.5% | 92.43% | 0.0228 | 0.8538 | 12.50% |
| **`v12_modern_grpo`** | **103.16M** | 35.75 | 89.5% | 2.0% | 98.95% | 0.0083 | 0.9613 | 26.56% |
| `v16_mhc_dapo` | 150.80M | 34.94 | 88.0% | 4.0% | 98.14% | 0.0214 | 0.9379 | 70.31% |
| **`v20_apex_frontier`** | **132.50M** | **33.44** | 77.0% | 8.5% | 97.14% | 0.0193 | 0.9058 | 67.19% |
| **`v20_apex_ultra_crown`** | **185.14M (~102M)** | 35.15 | 89.5% | 3.0% | 98.20% | 0.0147 | 0.9487 | 70.31% |
| **`v20_ultra_gspo_r1`** ★ | **185.14M (~102M)** | 35.71 | **90.0%** | **1.5%** | **98.94%** | 0.0140 | **0.9563** | **71.88%** † |
| `Qwen2.5-32B-Instruct` | 32,760M | — | 52.0% | 41.0% | 84.65% | 0.0406 | 0.7523 | 56.25% |

> **† Song Ci `71.88%` (`46/64`) & Format / Guping**: Format compliance is `99.5%–100.0%` across aligned Pingshui-GPT checkpoints (vs. `90.0%` for `Qwen2.5-32B`), with guping at `0.5%–2.5%` (vs. `8.5%`) and `0.0%` sanping. Auditing all 17,876 non-holdout poems in `全宋词` showed that 4 legacy entries in frozen `CIPAI_SPECS` (`满江红`/`念奴娇`/`永遇乐`/`沁园春`) have `0/1,258` exact matches in authentic `全宋词`. Keeping `CIPAI_SPECS` frozen preserves apples-to-apples comparison with `v12` and `Qwen2.5-32B`; across the **12 corpus-consistent cipai**, `v20_ultra_gspo_r1` reaches **`46/48 = 95.83%`** (11/12 at `4/4` = 100%) with `Cilin = 0.8181` and `Ci OOD = 0.0169`.

With **Decode v3 + Multi-Dim Rerank (`N=5`)**, `v20_apex_ultra_crown`, `v16_mhc_dapo`, `v12_modern_grpo`, and `v11_sm_grpo` all reach **100.0%** format compliance, **100.0%** strict Pingshui prosody, **0.0%** out-of-rhyme, **100.0%** inner-line tone, and **0.0%** guping/sanping, with `v20_apex_ultra_crown` achieving `avg_ood = 0.0009` and `R_rule = 0.9995`. Full `v13`→`v20-Apex-Ultra` tables and ablations are in [docs/V20_FRONTIER_REPORT.md](docs/V20_FRONTIER_REPORT.md) and [docs/V13_TO_V20_LEDGER.md](docs/V13_TO_V20_LEDGER.md).

## Sample Outputs (Unconstrained)

All samples below are verbatim unconstrained outputs from [docs/v20_ultra_gspo_r1_eval.json](docs/v20_ultra_gspo_r1_eval.json) and [docs/v9_to_v12_comparison.json](docs/v9_to_v12_comparison.json):

| Model | Form | Prompt | Output |
| :--- | :--- | :--- | :--- |
| **`v20_ultra_gspo_r1`** | `7lv` | 登楼 | 楼角寒云暮霭凝，此时怀古亦伤兴。<br>一川风月应无尽，万里江山别有僧。<br>北望关河惊落日，西来天地失孤灯。<br>登临不用多惆怅，且共高吟醉曲肱。 |
| **`v20_ultra_gspo_r1`** | `5lv` | 孤舟 | 寒水满前洲，渔歌对去愁。<br>远山云未散，芳草雨才收。<br>旅食空多味，乡书不到头。<br>何如沙上鸟，伴我向孤舟。 |
| **`v20_ultra_gspo_r1`** | `ci` | 水调歌头 · 明月 | 今夕是何夕，天地一团秋。金波万顷澄澈，人在广寒楼。独倚高寒长啸，浩荡清风千里，不尽古今愁。欲尽此宵景，谁为惜淹留。<br>对清影，频徘徊，莫迟留。人间有梦，犹自无语但搔头。我已醉吟应倒，君自病来方起，谁复识公由。此兴无人会，惟月共高楼。 |
| **`v20_ultra_gspo_r1`** | `ci` | 蝶恋花 · 江南 | 春色无情寒尚峭。雪里精神，不管人间早。天与多才人自好。风流可是知音少。<br>只恐花飞无处讨。一片轻云，点破江山小。寄语东君须早早。莫教容易催人老。 |
| `v12_modern_grpo` | `7jj` | 秋夜 | 一曲新愁满太清，西风吹雁又关情。<br>不知何处无人在，山影秋空月正明。 |
| `v11_sm_grpo` | `7lv` | 登楼 | 曾向空城望一州，西楼长是为人愁。<br>烟霞不复江东路，山水无情水上流。<br>红叶自吟无处所，白云相伴自夷犹。<br>此心莫问西楼月，且向云间与我游。 |

## Quick Start

### Python CLI and Web UI

```bash
git clone https://github.com/saudademjj/pingshui-gpt.git
cd pingshui-gpt
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Download the v20-Apex-Ultra Grand Crown (185.1M / ~102M active, 715 MB FP32, SHA-256 verified)
python scripts/download_weights.py --model v20_ultra_gspo_r1
# Or download the lightweight 29.4M CPU champion v11_sm_grpo.safetensors (115 MB)
python scripts/download_weights.py
# Or pull directly from Hugging Face Hub:
# python scripts/download_weights.py --source hf --model v20_ultra_gspo_r1

# Generate poems from the command line (Decode v3 + optional multi-dim rerank)
python src/generate.py --prompt "登楼" --format 7lv --ckpt checkpoints/v20_ultra_gspo_r1.safetensors
python src/generate.py --prompt "明月" --format ci --cipai 水调歌头 --ckpt checkpoints/v20_ultra_gspo_r1.safetensors
python src/generate.py --prompt "孤舟" --format 5jj --constrained --rerank 5

# Or pull and run directly from Hugging Face Hub in one command
python examples/hf_quickstart.py --model v20_ultra_gspo_r1 --format ci --cipai 水调歌头 --title 明月

# Start the web interface at http://127.0.0.1:8088 (use --host 0.0.0.0 to allow other devices on your network)
python src/server.py --host 127.0.0.1 --port 8088
```

### Docker

```bash
# Default: 29.4M v11_sm_grpo CPU image
docker build -t pingshui-gpt .
# Optional: v20-Apex-Frontier (274 MB BF16) or v20-Apex-Ultra (715 MB FP32)
# docker build --build-arg MODEL=v20_apex_frontier --build-arg MODEL_FILE=v20_apex_frontier.safetensors -t pingshui-gpt:v20-frontier .
# docker build --build-arg MODEL=v20_ultra_gspo_r1 --build-arg MODEL_FILE=v20_ultra_gspo_r1.safetensors -t pingshui-gpt:v20-ultra .
docker run --rm -p 7860:7860 pingshui-gpt
```

## Checkpoints

All checkpoints ship in pickle-free SafeTensors format with verified SHA-256 checksums on [GitHub Releases (`v20.0` / `v12.0` / `v10.0`)](https://github.com/saudademjj/pingshui-gpt/releases) and [Hugging Face Hub (`lixdj/pingshui-gpt`)](https://huggingface.co/lixdj/pingshui-gpt).

| Checkpoint | Params (Active) | Size | Best For | Highlights |
| :--- | ---: | ---: | :--- | :--- |
| **`v20_ultra_gspo_r1.safetensors`** ★ | **185.14M (~102M)** | 715 MB | **Best overall (Shi + Song Ci)** | FP32 Grand Crown — **90.0%** Shi, **1.5%** OOR, **71.88%** Ci (95.8% / 12), Cilin `0.8181` |
| **`v20_apex_ultra_crown.safetensors`** | **185.14M (~102M)** | 715 MB | **Decode v3 + Rerank production** | FP32 DPO Crown — **6/6 100%** Decode v3 (`R_rule 0.9995`, OOD `0.0009`), 70.31% Ci |
| **`v20_apex_frontier.safetensors`** | **132.50M** | 274 MB | **Compact low-PPL dense** | BF16 Pareto Soup (`v18+v19`) — **PPL 33.44**, 67.19% Ci, Song Ci Score `0.8979` |
| `v16_mhc_engram_140m_dapo.safetensors` | 150.80M | 585 MB | **Dense mHC + Engram reference** | FP32 4-Stream mHC + Bigram Engram — PPL `34.94`, 88.0% Shi, 70.31% Ci |
| **`v11_sm_grpo.safetensors`** | **29.39M** | 115 MB | **Instant CPU / regulated Shi** | Default lightweight CPU champion — **93.5%** unconstrained Shi, **1.0%** OOR |
| `v12_modern_100m_grpo.safetensors` | 103.16M | 404 MB | Legacy v12 GQA baseline | GQA + Muon + WSD + GRPO — PPL `35.75`, 89.5% Shi, 26.56% Ci |
| `v10_sm_hq.safetensors` | 29.39M | 115 MB | Pre-RL baseline | v10 pre-trained + HQ fine-tuned — Holdout PPL `37.24` |
| `v10_sm_dpo.safetensors` | 29.39M | 115 MB | DPO ablation | v10 DPO-aligned variant |
| `mini_gpt_v9.safetensors` | 5.65M | 23 MB | Minimal educational baseline | Uses `checkpoints/tokenizer_v9.json` (all v10+ checkpoints use `tokenizer_v10.json`) |

Run `python scripts/download_weights.py --all` to fetch all checkpoints. Set `HF_ENDPOINT=https://hf-mirror.com` with `--source hf` or pass `--mirror <prefix>` with `--source github` if direct downloads are slow.

## Training and Tests

```bash
# Run unit & compliance tests
python -m unittest discover -s tests -p "test_*.py"

# Build the 321,015-poem multi-genre dataset & classical bigram lexicon
python src/prepare_data_v10.py
python src/build_diction_ngram.py --poems data/v10/poems.jsonl

# v20-Apex-Ultra (185.1M / ~102M active) full 6-stage pipeline on NVIDIA H100 via Modal
modal run scripts/modal_v20_ultra.py

# Or train individual frontier stages locally (PyTorch CUDA / ROCm):
#   Pretrain + WSD:  src/train_v13_frontier.py
#   5-Teacher GKD:   src/distill_v18_gkd.py
#   DAPO / GSPO RL:  src/rl_v13_dapo.py  &  src/rl_v19_gspo.py
#   Pareto Soup:     src/model_soup.py

# Legacy v12-Modern 103.2M pre-training + WSD HQ annealing
python src/train_v12_modern.py --preset v12_modern_100m --pretrain-steps 1800 --anneal-steps 400

# Regenerate the pure-code rough-sketch SVG charts
python scripts/render_rough_charts.py
```

## Documentation

- [docs/V20_FRONTIER_REPORT.md](docs/V20_FRONTIER_REPORT.md) and [docs/V13_TO_V20_LEDGER.md](docs/V13_TO_V20_LEDGER.md): `v13`→`v20-Apex-Ultra` evolution report, ablations, and Modal H100 crown results
- [docs/V12_RESULTS.md](docs/V12_RESULTS.md): v11 & v12-Modern full benchmark report, 8-model comparison, and Qwen2.5-32B showdown
- [docs/V11_PLAN.md](docs/V11_PLAN.md): v11 MI300X 192GB plan (inner-line prosody, cipai specs, 32B/70B judge pairs, GRPO)
- [docs/V10_PLAN.md](docs/V10_PLAN.md) and [docs/V10_PROGRESS.md](docs/V10_PROGRESS.md): v10 six-track engineering plan and training log
- [docs/V9_PLAN.md](docs/V9_PLAN.md) and [docs/V9_PROGRESS.md](docs/V9_PROGRESS.md): Pingshui rhyme calibration and constrained decoding v1
- Raw benchmark JSONs: [v20_ultra_gspo_r1_eval.json](docs/v20_ultra_gspo_r1_eval.json) · [v20_apex_ultra_crown_eval.json](docs/v20_apex_ultra_crown_eval.json) · [v20_apex_ultra_summary.json](docs/v20_apex_ultra_summary.json) · [v9_to_v12_comparison.json](docs/v9_to_v12_comparison.json) · [qwen32b_showdown.json](docs/qwen32b_showdown.json) · [v12_pretrain_metrics.json](docs/v12_pretrain_metrics.json)
- Project history & policies: [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md)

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

Code and weights use the [MIT License](LICENSE) (maintained on GitHub as `saudademjj` and on Hugging Face Hub as [`lixdj/pingshui-gpt`](https://huggingface.co/lixdj/pingshui-gpt)). Third-party code, dataset, judge-model, and font notices are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Training texts come from [chinese-poetry/chinese-poetry](https://github.com/chinese-poetry/chinese-poetry) (MIT, public-domain classical texts; not redistributed in this repository). The static rhyme table comes from public-domain Pingshui rhyme records via `charlesix59/chinese_word_rhyme` (MIT; see [data/v9/raw/SOURCE.md](data/v9/raw/SOURCE.md) and [data/v10/SOURCE.md](data/v10/SOURCE.md)). Preference-pair judging (v11/v12) and showdown evaluation used `Qwen/Qwen2.5-32B-Instruct` (Apache-2.0).
