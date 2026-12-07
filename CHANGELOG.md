# Changelog

All notable releases and modeling milestones for Pingshui-GPT are documented here.

## [v12.0] — 2026-12-07

### Added
- **v12-Modern 103.2M Flagship (`v12_modern_100m_grpo.safetensors`, 404 MB)**:
  - 18 layers, 16Q:4KV Grouped-Query Attention (`n_kv_head=4`), 704 dim, 384 context length, RoPE, RMSNorm, SwiGLU, QK-Norm.
  - From-scratch pretraining (`src/train_v12_modern.py`) with Hybrid Muon (5-step Newton-Schulz) + AdamW, Logit Z-Loss (`1e-4`), label smoothing (`0.05`), and two-phase WSD HQ annealing + Weight EMA (`0.99`), lowering holdout PPL to **30.91** (pre-RL) / **35.75** (post-GRPO).
  - Unconstrained baseline reaches **89.5%** strict Pingshui prosody, **2.0%** out-of-rhyme, **98.95%** inner-line tone, and **26.56%** exact Song Ci (`ci_score` **0.7877**).
- **v11 29.4M Prosody Champion (`v11_sm_grpo.safetensors`, 115 MB)**:
  - 30K-pair DPO + dropout-free multi-step prompt-batched GRPO (`mu=2`) with inner-line prosody, cipai, coherence, diction, and anti-collapse diversity rewards.
  - Unconstrained baseline reaches **93.5%** strict Pingshui prosody (+41.5 pp over `Qwen2.5-32B-Instruct`), **1.0%** out-of-rhyme, **99.82%** inner-line tone, **0.5%** guping, **0.0%** sanping, OOD **0.0055**, and `R_rule` **0.9795**.
  - Decode v3 + Rerank (`N=5`) reaches **100.0%** strict prosody, **100.0%** inner-line tone, **0.0%** out-of-rhyme, and `R_rule` **0.9997**.
- **Evaluation Reports & Visuals**:
  - Archived `docs/v9_to_v12_comparison.json`, `docs/qwen32b_showdown.json`, `docs/v12_pretrain_metrics.json`, and `docs/V12_RESULTS.md`.
  - Updated pure-code rough-sketch SVG charts and social preview.
- **CLI, Server & HF Quickstart**:
  - `src/generate.py` now supports Song Ci `--cipai`, Decode v3 `--inner-tone`, and `--rerank N`.
  - `src/server.py` detects `v11`/`v12` GQA checkpoints and enables Decode v3 by default.
  - Added `examples/hf_quickstart.py`, `CITATION.cff`, `CONTRIBUTING.md`, and parameterized `Dockerfile` (`ARG MODEL`).

## [v10.0] — 2026-12-07

### Added
- Scaled corpus to 320,756 deduplicated poems & Song Ci (22.33M characters) with 11,137-character vocabulary (`checkpoints/tokenizer_v10.json`).
- Upgraded MiniGPT to 29.39M parameters (`v10_sm_hq`, 10L / 8H / 448D / ctx 256) with SwiGLU, QK-Norm, prosody auxiliary heads, and HQ curriculum fine-tuning (Holdout PPL **37.24**).
- Migrated all distributed checkpoints to pickle-free SafeTensors (`src/checkpoint.py`, `scripts/convert_to_safetensors.py`) with SHA-256 verification (`scripts/download_weights.py`).
- Added FastAPI Web UI, CPU Dockerfile, GitHub Actions CI, and rough-sketch SVG charts.

## [v9.0] — 2026-05-30

### Added
- Calibrated 8,079-character static Pingshui rhyme table (`data/v9/pingshui_table.json`) preserving all polyphone readings.
- Introduced constrained decoding v1 (`src/constrained_decode.py`), `[TONE]` pattern tokens, `[TITLE]` conditioning slot, and multi-dimensional coherence reranking (`src/coherence_ranker.py`).
- Released lightweight 5.65M baseline (`mini_gpt_v9.safetensors`, 23 MB).
