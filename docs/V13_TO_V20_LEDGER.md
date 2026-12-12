# Pingshui-GPT v13 → v20 Frontier Evolution Ledger

All models from `v13` onward are trained from scratch in pure PyTorch on the exact same frozen `321,015`-poem corpus (`data/v10/cv_train.txt` + `data/v10/holdout.txt`, `checkpoints/tokenizer_v10.json`, `11,137` chars) and evaluated under the identical unified harness (`src/eval_v13_unified.py`: `200` unconstrained regulated Shi + `64` unconstrained Song Ci across all 16 `CIPAI_SPECS` + unseen Holdout PPL + Decode v3 Rerank).

## Master Roadmap

- **v13-Frontier**: Gated-GQA (NeurIPS 2025 Best Paper) + Value Residual (ResFormer) + x0 Token-Identity Skip + Sandwich Post-RMSNorm + Logit Soft-Capping + DeepSeek-V3 MTP-2 + Dense GPU Prosody Head + Cautious Muon + 3-Way WSD Annealing + Balanced DPO + DAPO/Dr.GRPO/PTX + Surgical Shi Grand-Slam Polish.
- **v14-Diff**: Microsoft ICLR 2025 Differential Gated Attention (`softmax(Q1 K1) - λ softmax(Q2 K2)`) + DropPath/Stochastic Depth + Anti-Overfit Regularization (`dropout=0.18`, `wd=0.08`) + SWA Checkpoint Soup.
- **v15-MoE**: DeepSeek-V3 Fine-Grained MoE (`2` Shared + `8` Routed Experts, Top-2 active, Aux-Loss-Free Dynamic Bias Load Balancing, `167.2M` total / `84.6M` active) + Gated-GQA + Value Residual + MTP-2.
- **v16-mHC-Engram**: DeepSeek 2026 Manifold-Constrained Hyper-Connections (`mHC`, 4-stream Birkhoff Sinkhorn-Knopp doubly-stochastic mixing) + Classical 2-Char Bigram Engram Memory (`Engram`).
- **v17-Plan**: Explicit Metrical Blueprint Planning (`谱：`) + Inverse-Frequency Rare-Cipai Upsampling + Self-Refinement SFT (`改：`) + GSPO.
- **v18-GKD**: On-Policy Knowledge Distillation (Reverse-KL + Forward-KL + Ensemble-PTX) from the verified `v15`+`v16`+`v17` multi-architecture ensemble.
- **v19-GSPO**: Upgraded deterministic verifiers (*Cilin Zhengyun* 19-group Song Ci rhyme + Classical Couplet Antithesis + Imagery Novelty) + Qwen3 2025 Sequence-Level GSPO.
- **v20-Apex-Ultra**: Grand Unified Crown Architecture (`185.14M` total / `~102M` active) combining every empirically verified winner (`v13`–`v19`) with full-budget Modal H100 pretraining, 5-Teacher GKD, Decode-v3 DPO, Surgical DAPO, Qwen3 GSPO, and Pareto Soup.

## Results Ledger (Apples-to-Apples Unconstrained Baseline)

| Version | Arch / Params (Active) | PPL ↓ | Shi Strict ↑ | OOR ↓ | Inner ↑ | Guping ↓ | `R_rule` ↑ | Song Ci ↑ | Ci Score ↑ | Milestone |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `v12_modern_grpo` *(ref)* | 103.2M Dense GQA + Muon | 35.75 \* | 85.5% \* | 2.5% | 99.13% | 2.0% | 0.9501 | 28.12% | 0.8088 | Reference |
| `Qwen2.5-32B-Instruct` *(ref)* | 32,760M General LLM | — | 52.0% | 41.0% | 84.65% | 8.5% | 0.7523 | 56.25% | 0.8313 | Reference |
| `v13_frontier_hq` | 123.7M Frontier Dense | 35.39 | 63.0% | 15.5% | 84.66% | 8.0% | 0.8078 | 34.38% | 0.7969 | Pre-RL |
| `v13_frontier_dapo` | 123.7M Frontier Dense | 36.96 | 80.0% | 6.5% | 96.00% | 7.5% | 0.9126 | 60.94% | 0.8658 | First >60% Ci |
| `v13_grandslam_s100` | 123.7M Frontier Dense | 37.18 | 81.5% | 5.0% | 97.36% | 4.5% | 0.9179 | 59.38% | 0.8674 | Polish s100 |
| `v13_grandslam_s200` | 123.7M Frontier Dense | 37.15 | 84.0% | 4.5% | 97.78% | 3.5% | 0.9262 | 57.81% | 0.8601 | Polish s200 |
| `v14_diff_base` | 132.5M Diff-Gated-GQA | 35.28 | 50.0% | 27.5% | 83.24% | 7.0% | 0.7861 | 35.94% | 0.7935 | Pretrain |
| `v14_diff_hq` | 132.5M Diff-Gated-GQA + Soup | **33.34** | 56.0% | 23.0% | 86.49% | 7.0% | 0.8001 | 31.25% | 0.7798 | Pre-RL PPL record |
| `v14_diff_dpo` | 132.5M + Decode-v3 DPO | 35.23 | 80.5% | 7.0% | 90.88% | 8.5% | 0.8817 | 53.12% | 0.8356 | DPO |
| **`v14_diff_dapo`** | 132.5M Diff-Gated + DAPO | 34.56 | 86.0% | 3.5% | 98.33% | 4.5% | 0.9408 | 64.06% | 0.8814 | Diff-GQA Crown |
| `v15_moe_base` | 167.2M (84.6M Act) DS3-MoE | 36.26 | 42.0% | 32.0% | 77.33% | — | 0.7379 | 45.31% | 0.7933 | Pretrain |
| `v15_moe_hq` | 167.2M (84.6M Act) + WSD | 33.82 | 58.5% | 16.5% | 83.93% | — | 0.7958 | 51.56% | 0.8176 | Pre-RL Ci jump |
| `v15_moe_dpo` | 167.2M + Decode-v3 DPO | 35.34 | 73.5% | 10.0% | 87.00% | — | 0.8394 | 57.81% | 0.8312 | DPO |
| **`v15_moe_dapo`** | 167.2M (84.6M Act) MoE + DAPO | 35.24 | 77.5% | 8.0% | 97.40% | 4.0% | 0.9005 | 65.62% | 0.8855 | MoE Crown |
| `v16_mhc_base` | 150.8M 4-Stream mHC + Engram | 35.14 | 53.5% | 25.5% | 85.02% | — | 0.7932 | 53.12% | 0.8434 | Base record |
| `v16_mhc_hq` | 150.8M mHC + Engram + WSD | 33.50 | 58.0% | 20.5% | 87.36% | — | 0.8079 | 56.25% | 0.8500 | WSD |
| `v16_mhc_dpo` | 150.8M + Decode-v3 DPO | 35.97 | 77.0% | 12.0% | 91.37% | — | 0.8700 | 62.50% | 0.8728 | DPO |
| **`v16_mhc_dapo`** | 150.8M mHC + Engram + DAPO | 34.94 | 88.0% | 4.0% | 98.14% | **2.5%** | 0.9379 | 70.31% | 0.8885 | Dense Crown (Released) |
| `v17_plan_sft` | 132.5M Blueprint + Rare-Ci SFT | 33.82 | 70.0% | 11.0% | 93.49% | — | 0.8619 | 60.94% | 0.8803 | SFT |
| **`v17_plan_rl`** | 132.5M Blueprint + GSPO | 33.99 | 77.5% | 7.5% | 97.66% | **2.5%** | 0.9009 | 68.75% | **0.9017** | Ci Score record |
| **`v18_gkd`** | 132.5M 3-Arch On-Policy GKD | **33.38** | 75.5% | 10.5% | 98.22% | 3.0% | 0.9064 | 64.06% | 0.8834 | Aligned PPL record |
| **`v19_gspo_final`** | 132.5M Qwen3 Sequence GSPO | 33.48 | 76.5% | 6.5% | 98.18% | 3.0% | 0.9090 | 65.62% | 0.8838 | Sub-2% Ci OOD |
| **`v20_apex_frontier`** | 132.5M Pareto Soup (`v18+v19`) | **33.44** | 77.0% | 8.5% | 97.14% | 3.5% | 0.9058 | 67.19% | 0.8979 | Compact Dense (Released) |
| `v20_apex_balanced` | 132.5M Pareto Soup (`v17+18+19`) | **33.44** | 75.0% | 8.5% | 97.93% | 4.0% | 0.9085 | 65.62% | 0.8858 | Dense Shi OOD `0.0170` |
| `v20_ultra_hq` | 185.1M (~102M Act) Grand Unified | 36.01 | 62.5% | 15.0% | 84.64% | 8.5% | 0.8022 | 37.50% | 0.8055 | Pre-RL Shi record |
| `v20_ultra_gkd` | 185.1M + 5-Teacher GKD | 33.54 | 82.5% | 3.5% | 96.52% | 8.0% | 0.9249 | 57.81% | 0.8382 | 5T-GKD peak PPL |
| `v20_ultra_gkd_final` | 185.1M + 5T-GKD Final | 33.67 | 84.0% | 2.5% | 97.60% | 5.5% | 0.9299 | 64.06% | 0.8644 | Lowest Shi OOD (`0.0139`) |
| **`v20_apex_ultra_crown`** | 185.1M + 5T-GKD + Decode-v3 DPO | 35.15 | 89.5% | 3.0% | 98.20% | 3.5% | 0.9487 | 70.31% | 0.8925 | Decode v3 `0.9995` (Released) |
| **`v20_ultra_soup_d`** | 185.1M Soup (`0.50 DPO + 0.50 DAPO`) | 35.31 | 89.5% | 2.0% | 97.90% | 3.0% | 0.9483 | 70.31% | 0.8870 | Lowest Ci OOD (`0.0139`) |
| `v20_ultra_dapo` | 185.1M + 5T-GKD + DPO + DAPO | 35.64 | 88.5% | 2.0% | 98.81% | 3.0% | 0.9505 | 70.31% | 0.8952 | Surgical DAPO |
| **`v20_ultra_gspo_r1`** ★ | **185.1M (~102M Act) + GKD + DPO + DAPO + GSPO** | 35.71 | **90.0%** | **1.5%** | **98.94%** | **2.5%** | **0.9563** | **71.88%** † | **0.8970** | **Grand Crown (Released)** |

> **\* `v12_modern_grpo` note**: `35.75` is post-GRPO PPL (pre-RL `v12_modern_hq` reached `30.91`); `85.5%` / `28.12%` reflects the unified `eval_v13_unified.py` sampling harness (vs. `89.5%` / `26.56%` in `docs/v9_to_v12_comparison.json`).
> **† Song Ci 12 Corpus-Consistent Cipai**: `v20_ultra_gspo_r1` reaches **`46/48 = 95.83%`** (`11/12` cipai at `4/4`).

## Published `v20.0` Release Checkpoints

Curated `v20.0` SafeTensors checkpoints (all verified with SHA-256 checksums) are published on both [GitHub Releases (`v20.0`)](https://github.com/saudademjj/pingshui-gpt/releases/tag/v20.0) and [Hugging Face Hub (`lixdj/pingshui-gpt`)](https://huggingface.co/lixdj/pingshui-gpt):

| File | Precision | Size | SHA-256 Prefix | Role |
| :--- | :--- | ---: | :--- | :--- |
| `v20_ultra_gspo_r1.safetensors` | FP32 | 715.3 MiB | `4f5288a982b699de` | All-Time Grand Crown (`90.0%` Shi / `71.88%` Ci / `95.83%` 12-cipai) |
| `v20_apex_ultra_crown.safetensors` | FP32 | 715.3 MiB | `db5f2f619565ef52` | Balanced DPO Crown + `0.9995` Decode v3 Rerank (`OOD 0.0009`) |
| `v20_apex_frontier.safetensors` | BF16 | 274.0 MiB | `cb9938f351061a0b` | Compact Low-PPL Dense (`132.5M`, Holdout PPL `33.44`) |
| `v16_mhc_engram_140m_dapo.safetensors` | FP32 | 585.4 MiB | `a735f9ae80753efe` | Dense 4-Stream mHC + Engram Landmark (`88.0%` Shi / `70.31%` Ci) |
