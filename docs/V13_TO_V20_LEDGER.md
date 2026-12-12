# Pingshui-GPT v13 → v20 Frontier Evolution Ledger

All models from `v13` onward are trained from scratch in pure PyTorch on the exact same frozen 321,015-poem corpus (`data/v10/cv_train.txt` + `data/v10/holdout.txt`, `checkpoints/tokenizer_v10.json`, 11,137 chars) and evaluated on the identical unified benchmark (`200` unconstrained regulated Shi + `64` unconstrained Song Ci across all 16 `CIPAI_SPECS` + unseen Holdout PPL + Decode v3 Rerank).

## Master Roadmap

- **v13-Frontier**: Gated-GQA (NeurIPS 2025 Best Paper) + Value Residual (ResFormer) + x0 Token-Identity Skip + Sandwich Post-RMSNorm + Logit Soft-Capping + DeepSeek-V3 MTP-2 + Dense GPU Prosody Head + Cautious Muon + 3-Way WSD Annealing + Balanced DPO + DAPO/Dr.GRPO/PTX + Surgical Shi Grand-Slam Polish.
- **v14-Diff**: Microsoft ICLR 2025 Differential Gated Attention (`softmax(Q1 K1) - λ softmax(Q2 K2)`) + DropPath/Stochastic Depth + Optimal Anti-Overfit Regularization (`dropout=0.18`, `wd=0.08`) + SWA Checkpoint Soup -> slash Holdout PPL and boost attention precision across couplets/cipai.
- **v15-MoE**: DeepSeek-V3 Fine-Grained MoE (`2` Shared Experts + `8` Routed Experts, Top-2 active, Aux-Loss-Free Dynamic Bias Load Balancing, ~210M total / ~85M active) + Gated-GQA + Value Residual + MTP-2 -> genre-specialized experts for Shi vs 16 Song Ci cipai.
- **v16-mHC-Engram**: DeepSeek 2026 Manifold-Constrained Hyper-Connections (`mHC`, 4-stream Birkhoff Sinkhorn-Knopp doubly-stochastic mixing) + Classical 2-Char Bigram Engram Memory (`Engram`) -> ultra-low OOD bigram rate & deeper classical literary texture.
- **v17-Plan**: Compact Explicit Metrical Blueprint Planning (`<PLAN>` rhyme/structure/cadence latent-explicit conditioning) + Self-Refinement SFT + DAPO -> pushing unconstrained long-form Song Ci (`水调歌头`/`满江红`/`念奴娇`/`沁园春`) toward 80%+ exact structure.
- **v18-GKD**: On-Policy Knowledge Distillation (GKD / Reverse-KL + Forward-KL) from the verified `v13–v17` multi-architecture rejection-sampled ensemble + learned Coherence/Literary Critic -> distilling ensemble intelligence into a sleek single checkpoint.
- **v19-GSPO**: Upgraded Verifiers (`词林正韵` 19-group Song Ci rhyme verifier + Classical Couplet Antithesis `对仗` verifier + Imagery Novelty) + Qwen3 2025 **GSPO (Group Sequence Policy Optimization)** + Iterated Self-Play RL.
- **v20-Apex**: Grand Unified Crown Architecture combining every empirically verified winner from `v13–v19` + Full-Budget Multi-Stage Pretraining + WSD + GKD + Balanced DPO + GSPO/DAPO Self-Play + Checkpoint Soup.

## Live Results Table (Apples-to-Apples Unconstrained Baseline)

| Version | Arch / Params (Active) | Holdout PPL ↓ | Shi Strict ↑ | OOR ↓ | Inner ↑ | Guping ↓ | `R_rule` ↑ | Song Ci Exact ↑ | Song Ci Score ↑ | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `v12_modern_grpo` *(ref)* | 103.2M Dense GQA+Muon | 35.75* | 85.5% | 2.5% | 99.13% | 2.0% | 0.9501 | 28.12% | 0.8088 | Reference |
| `Qwen2.5-32B-Instruct` *(ref)* | 32,760M Dense LLM | — | 52.0% | 41.0% | 84.65% | 8.5% | 0.7523 | 56.25% | 0.8313 | Reference |
| `v13_frontier_hq` | 123.7M Frontier Dense | 35.39 | 63.0% | 15.5% | 84.66% | 8.0% | 0.8078 | 34.38% | 0.7969 | Done |
| `v13_frontier_dapo` | 123.7M Frontier Dense | 36.96 | 80.0% | 6.5% | 96.00% | 7.5% | 0.9126 | **60.94%** | **0.8658** | Done (Backed up) |
| `v13_grandslam_s100` | 123.7M Frontier Dense | 37.18 | 81.5% | 5.0% | 97.36% | 4.5% | 0.9179 | 59.38% | **0.8674** | Done |
| `v13_grandslam_s200` | 123.7M Frontier Dense | 37.15 | 84.0% | 4.5% | 97.78% | 3.5% | 0.9262 | 57.81% | 0.8601 | Done (Backed up) |
| `v14_diff_base` | 132.5M Diff-Gated-GQA | 35.28 | 50.0% | 27.5% | 83.24% | 7.0% | 0.7861 | 35.94% | 0.7935 | Done |
| `v14_diff_hq` | 132.5M Diff-Gated-GQA + Soup | **33.34** | 56.0% | 23.0% | 86.49% | 7.0% | 0.8001 | 31.25% | 0.7798 | Done |
| `v14_diff_dpo` | 132.5M + Decode-v3 DPO | 35.23 | 80.5% | 7.0% | 90.88% | 8.5% | 0.8817 | 53.12% | 0.8356 | Done |
| **`v14_diff_dapo`** | **132.5M Diff-Gated + DAPO** | **34.56** | **86.0%** | **3.5%** | **98.33%** | **4.5%** | **0.9408** | 64.06% | 0.8814 | **Shi+PPL Crown (SHA-256 Backed up)** |
| `v15_moe_base` | 167.2M (84.6M Active) DS3-MoE | 36.26 | 42.0% | 32.0% | 77.33% | — | 0.7379 | 45.31% | 0.7933 | Done |
| `v15_moe_hq` | 167.2M (84.6M Active) + WSD | 33.82 | 58.5% | 16.5% | 83.93% | — | 0.7958 | 51.56% | 0.8176 | Done |
| `v15_moe_dpo` | 167.2M + Decode-v3 DPO | 35.34 | 73.5% | 10.0% | 87.00% | — | 0.8394 | 57.81% | 0.8312 | Done |
| **`v15_moe_dapo`** | **167.2M (84.6M Act) MoE + Cilin DAPO** | 35.24 | 77.5% | 8.0% | 97.40% | 4.0% | 0.9005 | 65.62% | 0.8855 | Done (SHA-256 Backed up) |
| `v16_mhc_base` | 150.8M 4-Stream mHC + Bigram Engram | **35.14** | 53.5% | 25.5% | 85.02% | — | 0.7932 | 53.12% | 0.8434 | Done (Base Record!) |
| `v16_mhc_hq` | 150.8M mHC + Engram + 3-Way WSD | 33.50 | 58.0% | 20.5% | 87.36% | — | 0.8079 | 56.25% | 0.8500 | Done |
| `v16_mhc_dpo` | 150.8M + Decode-v3 Balanced DPO | 35.97 | 77.0% | 12.0% | 91.37% | — | 0.8700 | 62.50% | 0.8728 | Done |
| **`v16_mhc_dapo`** | **150.8M mHC + Engram + Cilin DAPO** | **34.94** | **88.0%** | 4.0% | **98.14%** | **2.5%** | 0.9379 | **70.31%** | **0.8885** | **NEW ALL-AROUND CROWN (SHA-256 Backed up)** |
| `v17_plan_sft` | 132.5M Blueprint + Rare-Ci + Refine SFT | **33.82** | 70.0% | 11.0% | 93.49% | — | 0.8619 | 60.94% | 0.8803 | Done |
| **`v17_plan_rl`** | **132.5M Blueprint + GSPO (Cilin 0.805)** | **33.99** | 77.5% | 7.5% | 97.66% | **2.5%** | 0.9009 | 68.75% | **0.9017** | **PPL + Ci-Score + Cilin Crown (Backed up)** |
| **`v18_gkd`** | **132.5M 3-Arch On-Policy GKD** | **33.38** | 75.5% | 10.5% | **98.22%** | 3.0% | 0.9064 | 64.06% | 0.8834 | **NEW ALIGNED PPL CROWN** |
| **`v19_gspo_final`** | **132.5M Qwen3 Sequence-Level GSPO** | 33.48 | 76.5% | 6.5% | 98.18% | 3.0% | 0.9090 | 65.62% | 0.8838 | **NEW CI-OOD CROWN (`0.0197`)** |
| **`v20_apex_frontier`** | **132.5M Pareto Soup (v18+v19r1+v19)** | **33.44** | 77.0% | 8.5% | 97.14% | 3.5% | 0.9058 | **67.19%** | **0.8979** | **Best Pareto Balance (Beats v18 & v19!)** |
| `v20_apex_balanced` | 132.5M Pareto Soup (v17+v18+v19) | **33.44** | 75.0% | 8.5% | 97.93% | 4.0% | 0.9085 | 65.62% | 0.8858 | Best Shi OOD (`0.0170`) & Antithesis (`0.6575`) |
| `v20_ultra_hq` | 185.1M (~102M Act) **Diff-GQA+DS3-MoE+4-mHC+Engram** | 36.01 | 62.5% | 15.0% | 84.64% | 8.5% | 0.8022 | 37.50% | 0.8055 | Done (**Unaligned Base Record!**) |
| `v20_ultra_gkd` | 185.1M (~102M Act) + 5-Teacher On-Policy GKD | 33.54 | 82.5% | 3.5% | 96.52% | 8.0% | 0.9249 | 57.81% | 0.8382 | Done (SHA-256 Backed up) |
| `v20_ultra_gkd_final` | 185.1M (~102M Act) + 5T-GKD Final | 33.67 | 84.0% | 2.5% | 97.60% | 5.5% | 0.9299 | 64.06% | 0.8644 | Done (**Lowest Shi OOD `0.0139`, Anti `0.6803`**) |
| **`v20_apex_ultra_crown`** | **185.1M + 5T-GKD + Decode-v3 DPO** | 35.15 | 89.5% | 3.0% | 98.20% | 3.5% | 0.9487 | 70.31% | 0.8925 | **Decode-v3 Rerank `0.9995` / OOD `0.0009` (Backed up)** |
| **`v20_ultra_soup_d`** | **185.1M Pareto Soup (`0.50 DPO + 0.50 DAPO`)** | 35.31 | 89.5% | 2.0% | 97.90% | 3.0% | 0.9483 | 70.31% | 0.8870 | **Lowest Ci OOD `0.0139` (SHA-256 Backed up)** |
| `v20_ultra_dapo` | 185.1M + 5T-GKD + DPO + Surgical DAPO | 35.64 | 88.5% | 2.0% | 98.81% | 3.0% | 0.9505 | 70.31% | 0.8952 | Done |
| **`v20_ultra_gspo_r1`** | **185.1M (~102M Act) Grand Unified + 5T-GKD + DPO + DAPO + GSPO** | 35.71 | **90.0%** | **1.5%** | **98.94%** | **2.5%** | **0.9563** | **71.88%** | **0.8970** | **ALL-TIME GRAND CROWN (SHA-256 Backed up)** |

## Verified Local Backups & Artifacts (Safe on Mac)

- `checkpoints/v20_ultra/v20_ultra_gspo_r1.safetensors` (`715 MiB` fp32, `sha256=4f5288a982b699de...`, **ALL-TIME GRAND CROWN**: `90.0%` Shi / `1.5%` OOR / `98.94%` Inner / `71.88%` Ci [`95.83%` on 12 corpus-consistent cipai])
- `checkpoints/v20_ultra/v20_apex_ultra_crown.safetensors` (`715 MiB` fp32, `sha256=db5f2f619565ef52...`, DPO Pareto Crown + `0.9995` Decode-v3 Rerank)
- `checkpoints/v20_ultra/v20_ultra_soup_d_dpo_dapo.safetensors` (`743 MiB` fp32, `sha256=af57a413c0858040...`, Lowest Ci OOD `0.0139`)
- `checkpoints/v20_ultra/v20_ultra_gkd.safetensors` (`715 MiB` fp32, `sha256=cfdb9a4d4107df4c...`, Low-PPL 5-Teacher GKD `33.54`)
- `outputs/v20_ultra/` (all 18 stage eval JSONs, `golden_5teacher.jsonl`, `v20_ultra_dpo_pairs.jsonl`, `v20_apex_ultra_summary.json`)
- `checkpoints/v13/v13_frontier_120m_dapo.safetensors` (`483 MB`, SHA-256 verified)
- `checkpoints/v13/v13_frontier_120m_grandslam.safetensors` (`483 MB`, SHA-256 verified)
- `checkpoints/v14/v14_diff_130m_dapo.safetensors` (`516 MB`, `sha256=bc39fc2c13b146c7...`, SHA-256 verified)
- `outputs/v13/{v12_vs_v13_comparison.json, grandslam_eval.json, v13_pretrain_metrics.json}`
- `checkpoints/v20/v20_apex_frontier.safetensors` (`287.5 MB` bf16, `sha256=cb9938f351061a0b...`, SHA-256 verified)
- `outputs/v20/v20_eval.json` & `docs/V20_FRONTIER_REPORT.md`
- `checkpoints/v19/v19_gspo_final.safetensors` (`270.4 MB` bf16, `sha256=c53255f4962f8643...`, SHA-256 verified)
- `outputs/v19/v19_eval.json`
- `checkpoints/v18/v18_gkd_student.safetensors` (`287.5 MB` bf16, `sha256=53a2f2ed411bb416...`, SHA-256 verified)
- `outputs/v18/v18_eval.json`
- `checkpoints/v17/v17_plan_rl.safetensors` (`540.7 MB`, `sha256=7d71bc20b2750304...`, SHA-256 verified)
- `outputs/v17/v17_eval.json`
- `checkpoints/v16/v16_mhc_engram_140m_dapo.safetensors` (`613.8 MB`, `sha256=a735f9ae80753efe...`, SHA-256 verified)
- `outputs/v16/{v16_eval.json, v16_pretrain_metrics.json}`
- `checkpoints/v15/v15_moe_200m_dapo.safetensors` (`678 MB`, `sha256=9f2eb405a410fe8c...`, SHA-256 verified)
- `outputs/v15/{v15_eval.json, v15_pretrain_metrics.json}`
- `outputs/v14/{v14_eval.json, v14_pretrain_metrics.json}`

## Completion Note (2026-12-12)

- All 8 architectural generations (`v13` through `v20-Apex-Frontier`) plus the full from-scratch Grand Unified Crown (`v20-Apex-Ultra`, trained end-to-end on NVIDIA H100 80GB HBM3 via `scripts/modal_v20_ultra.py`) have completed, passed `pytest` regression tests, and been verified with SHA-256 checksums.
- Curated `v20.0` release checkpoints (`v20_ultra_gspo_r1`, `v20_apex_ultra_crown`, `v20_apex_frontier`, `v16_mhc_engram_140m_dapo`) are published on both GitHub Releases (`v20.0`) and Hugging Face Hub (`lixdj/pingshui-gpt`).
