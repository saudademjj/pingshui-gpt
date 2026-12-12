# Changelog

All notable releases and modeling milestones for Pingshui-GPT are documented here.

## [v20.0] — 2026-12-12

### Added
- **`v20-Apex-Ultra` Grand Unified Crown (`v20_ultra_gspo_r1.safetensors`, 185.1M total / ~102M active, 715 MB FP32)**:
  - Unites **Microsoft Diff-Gated-GQA** (`10Q:2KV`), **DeepSeek-V3 Fine-Grained MoE** (`2` shared + `8` routed Top-2, aux-loss-free dynamic bias balancing, per-expert 3D `CautiousMuon`), **DeepSeek 2026 4-Stream Birkhoff mHC** (Sinkhorn-Knopp doubly stochastic residual mixing), **Dual-Hash Classical Bigram Engram** (layers 1 & 8), **Value Residual**, **x0 Skip**, **Sandwich Post-Norm**, **Logit Softcap**, **DropPath**, **MTP-2**, **Dense Pingshui Prosody Head**, and **Inverse-Frequency Rare-Cipai Balancing** — trained from scratch in pure PyTorch (`src/train_v13_frontier.py`, `scripts/modal_v20_ultra.py`).
  - Full 6-stage post-training pipeline: WSD Pretraining (`62.5%` unaligned Shi Strict, beating `Qwen2.5-32B` before any alignment) → 5-Teacher Multi-Architecture Ensemble On-Policy GKD (`src/distill_v18_gkd.py`, Holdout PPL `33.54`) → Decode-v3 Self-Distilled Balanced DPO (`src/rl_v13_dapo.py`) → Surgical Cilin/Antithesis DAPO → 2-Round Qwen3 Sequence-Level GSPO (`src/rl_v19_gspo.py`) → Pareto Model Soup (`src/model_soup.py`).
  - **All-Time Unconstrained Records (`v20_ultra_gspo_r1`)**: **90.0%** strict Pingshui prosody (+38.0 pp over `Qwen2.5-32B`), **1.5%** out-of-rhyme (27× lower than 32B), **98.94%** inner-line tone, **0.0%** sanping, **0.0%** hezhang, **0.9563** `R_rule`, **71.88%** frozen 16-cipai Song Ci exact (**46/48 = 95.83%** across the 12 corpus-consistent cipai, with 11/12 at `4/4`), **0.8181** Cilin Zhengyun, and **1.69%** Song Ci OOD.
- **Additional Curated `v20.0` Release Checkpoints**:
  - **`v20_apex_ultra_crown.safetensors`** (185.1M / ~102M active, 715 MB FP32): Balanced DPO Crown (`89.5%` Shi / `70.31%` Ci / `1.50%` Ci OOD); achieves **6/6 100.0%** Decode-v3 Rerank (`N=5`) with `avg_ood=0.0009` and `avg_r_rule=0.9995`.
  - **`v20_apex_frontier.safetensors`** (132.5M Dense Diff-Gated-GQA Pareto Soup, 274 MB BF16): Compact low-PPL dense champion (**Holdout PPL `33.44`**, `67.19%` Song Ci exact, `0.8979` Song Ci score).
  - **`v16_mhc_engram_140m_dapo.safetensors`** (150.8M Dense 4-Stream mHC + Bigram Engram, 585 MB FP32): Pure dense mHC+Engram landmark (`34.94` PPL, `88.0%` Shi / `70.31%` Ci).
- **Evolution Reports, Verifiers & SafeTensors Hardening**:
  - Added `src/prosody_cilin_antithesis.py` (Qing-dynasty *Cilin Zhengyun* rhyme + 5lv/7lv couplet antithesis verifiers), `src/eval_v13_unified.py`, `docs/V20_FRONTIER_REPORT.md`, `docs/V13_TO_V20_LEDGER.md`, and raw `v20_ultra` benchmark JSONs.
  - Fixed 0-D scalar SafeTensors serialization in `src/checkpoint.py` (`MHCMixer` / `BigramEngram` scalars round-trip with `0.00e+00` error).
  - Extended `src/server.py`, `src/generate.py`, `scripts/download_weights.py`, and `examples/hf_quickstart.py` for full `v13`–`v20` support.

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
