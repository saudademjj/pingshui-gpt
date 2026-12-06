<div align="center">

# Pingshui-GPT

**A 29.4M character-level Chinese classical poetry GPT written from scratch in PyTorch.**

**English** · [简体中文](README.zh-CN.md)

[![CI](https://img.shields.io/github/actions/workflow/status/saudademjj/pingshui-gpt/ci.yml?branch=main&style=flat-square&label=CI&labelColor=09090B)](https://github.com/saudademjj/pingshui-gpt/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/saudademjj/pingshui-gpt?style=flat-square&color=0066CC&labelColor=09090B)](https://github.com/saudademjj/pingshui-gpt/releases/latest)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-lixdj%2Fpingshui--gpt-09090B?style=flat-square&logo=huggingface&logoColor=fff&labelColor=09090B)](https://huggingface.co/lixdj/pingshui-gpt)
![PyTorch](https://img.shields.io/badge/PyTorch-09090B?style=flat-square&logo=pytorch&logoColor=fff)
[![License](https://img.shields.io/github/license/saudademjj/pingshui-gpt?style=flat-square&color=09090B&labelColor=09090B)](LICENSE)

**[Releases](https://github.com/saudademjj/pingshui-gpt/releases/latest)** · **[Hugging Face](https://huggingface.co/lixdj/pingshui-gpt)** · [Architecture](#architecture) · [Benchmarks](#benchmarks) · [Quick Start](#quick-start) · [Docs](docs/V10_PLAN.md)

</div>

Pingshui-GPT generates classical Chinese poems (`5jj`, `7jj`, `5lv`, `7lv`, ancient-style verse, and Song Ci) on a CPU or Apple Silicon GPU. The model uses a custom 29.4M Transformer trained on 320,756 poems (22.33M characters). At inference time, a static 8,079-character Pingshui rhyme table constrains line-end tokens, and a multi-dimensional ranker selects the best candidate.

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/rough/architecture-dark.svg" />
  <img src="figures/rough/architecture-light.svg" alt="Pingshui-GPT v10 architecture: prefix tokens, 29.4M MiniGPT, Pingshui constrained decoding, and multi-dimensional reranking" width="100%" />
</picture>

- **Model (`src/model.py`)**: 10 layers, 8 heads, 448 embedding dimension, 256 context length, 11,137-character vocabulary. Uses RoPE, RMSNorm, SwiGLU, QK-Norm, weight tying, KV-Cache, and optional line-end tone/rhyme auxiliary heads.
- **Constrained decoding (`src/constrained_decode.py`)**: Locks rhyme groups across the first and second lines, preserves all polyphone readings, masks illegal line-end logits, blocks duplicate rhymes and in-line character repeats, and relaxes constraints in steps if a mask becomes empty.
- **Reranking (`src/coherence_ranker.py`)**: Scores `N` candidates on weather/season/time consistency, 31 synonym fields for semantic parallelism, bigram out-of-distribution rate, and four-part poem structure.

## Benchmarks

### Capacity vs. Corpus Size

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/rough/scaling-dark.svg" />
  <img src="figures/rough/scaling-light.svg" alt="Validation loss versus model parameter count for v9 (4.07M chars) and v10 (22.33M chars)" width="100%" />
</picture>

On the 4.07M-character `v9` corpus, increasing model size from 5.65M to 14.3M raised validation loss from `3.7590` to `3.8001`. Expanding the corpus to 22.33M characters moved the optimal size to 29.39M (`v10_sm`, fair validation loss `3.6699`, PPL `39.25`). Curriculum fine-tuning on 148,476 strict-prosody poems produced `v10_sm_hq` with a holdout loss of `3.6162` (PPL `37.20`).

### Strict Pingshui Evaluation (`v9` vs. `v10_sm_hq`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/rough/benchmark-dark.svg" />
  <img src="figures/rough/benchmark-light.svg" alt="Strict Pingshui prosody and out-of-rhyme comparison between v9 and v10_sm_hq" width="100%" />
</picture>

Measured on 40 poems (10 per format across `5jj`, `7jj`, `5lv`, `7lv`) under strict Pingshui rhyme rules ([full data](docs/v10_v9_head2head.json)):

| Model | Mode | Format OK | Strict Prosody | Out-of-Rhyme | Dup Rhyme | Parallelism | OOD Bigram | Structure |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v9` (5.65M) | Baseline | 95.0% | 55.0% | 27.5% | 17.5% | 2.5% | 0.0307 | 0.840 |
| `v10_sm_hq` (29.4M) | Baseline | **100.0%** | **75.0%** | **5.0%** | **12.5%** | 2.5% | **0.0200** | **0.870** |
| `v9` (5.65M) | Constrained | 100.0% | 97.5% | 2.5% | 0.0% | 2.5% | 0.0396 | 0.840 |
| `v10_sm_hq` (29.4M) | Constrained | **100.0%** | **100.0%** | **0.0%** | **0.0%** | 2.5% | **0.0307** | **0.890** |
| `v9` (5.65M) | Rerank (`N=5`) | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0122 | 0.970 |
| `v10_sm_hq` (29.4M) | Rerank (`N=5`) | **100.0%** | **100.0%** | **0.0%** | **0.0%** | **0.0%** | **0.0070** | **0.970** |

## Sample Outputs (`v10_sm_hq`)

All samples below come from [docs/blind_ab_v9_vs_v10.md](docs/blind_ab_v9_vs_v10.md) and [docs/v10_v9_head2head.json](docs/v10_v9_head2head.json).

| Form | Prompt | Output |
| :--- | :--- | :--- |
| `5jj` | 山中 | 松窗四面开，风露入诗材。不问人间事，何如醉里杯。 |
| `7jj` | 寒山 | 一掬清泉漱玉潺，石梁横路到云间。白云只在松梢上，留个人闲住此山。 |
| `5lv` | 千里 | 十载别沧浪，今朝过故乡。客心伤旅鬓，春色近行装。江远潮犹在，天寒草半黄。离魂不可问，归棹隔潇湘。 |
| `7lv` | 明月 | 明月清风万里秋，月华如水夜中流。人从海上来云表，人在天涯独树头。未有一尘容我老，何须三叠送君愁。西风更待吹残烛，明夕清光共上楼。 |
| `ci` | 浣溪沙 · 春游 | 雨歇云收暝绿，风回麦弄新红。谁知倦客不归否，又见满天风露中。短发萧疏霜后鬓，旧醅浓淡酒边风。 |

## Quick Start

### Python CLI and Web UI

```bash
git clone https://github.com/saudademjj/pingshui-gpt.git
cd pingshui-gpt
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Download the default v10_sm_hq.safetensors checkpoint (~115 MB, SHA256 verified)
python scripts/download_weights.py
# Or download from Hugging Face Hub:
# python scripts/download_weights.py --source hf

# Generate poems from the command line
python src/generate.py --prompt "孤舟" --format 5jj --constrained --n 3
python src/generate.py --prompt "千里" --format 5lv --constrained

# Start the web interface at http://127.0.0.1:8088
python src/server.py --host 0.0.0.0 --port 8088
```

### Docker

```bash
docker build -t pingshui-gpt .
docker run --rm -p 7860:7860 pingshui-gpt
```

## Checkpoints

All checkpoints are hosted on [GitHub Releases (`v10.0`)](https://github.com/saudademjj/pingshui-gpt/releases/tag/v10.0) and [Hugging Face Hub (`lixdj/pingshui-gpt`)](https://huggingface.co/lixdj/pingshui-gpt).

| File | Params | Tokenizer | Description |
| :--- | ---: | :--- | :--- |
| `v10_sm_hq.safetensors` | 29.39M | `checkpoints/tokenizer_v10.json` | Default champion checkpoint (SafeTensors, pre-trained + HQ fine-tuned) |
| `v10_sm_dpo.safetensors` | 29.39M | `checkpoints/tokenizer_v10.json` | DPO preference-aligned variant (SafeTensors) |
| `mini_gpt_v9.safetensors` | 5.65M | `checkpoints/tokenizer_v9.json` | Lightweight v9 baseline (SafeTensors, 23 MB) |

Run `python scripts/download_weights.py --all` to fetch all three files. Set `HF_ENDPOINT=https://hf-mirror.com` with `--source hf` or pass `--mirror <prefix>` with `--source github` if direct downloads are slow.

## Training and Tests

```bash
# Run unit tests
python -m unittest discover -s tests -p "test_*.py"

# Build the 320,756-poem dataset
python src/prepare_data_v10.py
python src/build_diction_ngram.py --poems data/v10/poems.jsonl

# Pre-train, HQ fine-tune, and align with DPO
python src/train_5090_v10.py --variant v10_sm --aux_loss
python src/finetune_v10_hq.py --ckpt checkpoints/v10/v10_sm_final.pt --out checkpoints/v10/v10_sm_hq.pt
python src/dpo_v10.py build-pairs --ckpt checkpoints/v10/v10_sm_hq.pt --out data/v10/pref_pairs.jsonl
python src/dpo_v10.py train --ckpt checkpoints/v10/v10_sm_hq.pt --pairs data/v10/pref_pairs.jsonl --out checkpoints/v10/v10_sm_dpo.pt

# Regenerate the rough-sketch SVG charts
python scripts/render_rough_charts.py
```

## Documentation

- [docs/V11_PLAN.md](docs/V11_PLAN.md): v11 MI300X 192GB plan (inner-line prosody, cipai specs, 70B judge pairs, GRPO)
- [docs/V10_PLAN.md](docs/V10_PLAN.md): v10 six-track engineering plan
- [docs/V10_PROGRESS.md](docs/V10_PROGRESS.md): training log, memory profile, and throughput notes
- [docs/V9_PLAN.md](docs/V9_PLAN.md) and [docs/V9_PROGRESS.md](docs/V9_PROGRESS.md): Pingshui rhyme calibration and constrained decoding v1
- [docs/blind_ab_v9_vs_v10.md](docs/blind_ab_v9_vs_v10.md): 20 blind A/B pairs comparing `v9` and `v10_sm_hq`

## License and Data

Code and weights use the [MIT License](LICENSE). Third-party dataset notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Training texts come from [chinese-poetry/chinese-poetry](https://github.com/chinese-poetry/chinese-poetry) (MIT, public-domain classical texts). The rhyme table comes from public-domain Pingshui rhyme records (see [data/v9/raw/SOURCE.md](data/v9/raw/SOURCE.md) and [data/v10/SOURCE.md](data/v10/SOURCE.md)).
