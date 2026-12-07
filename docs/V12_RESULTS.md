# Pingshui-GPT v11 & v12-Modern Evaluation Report

All metrics and verbatim samples below come directly from:
- [`docs/v12_pretrain_metrics.json`](v12_pretrain_metrics.json) — v12-Modern pretraining and WSD HQ annealing curve
- [`docs/v9_to_v12_comparison.json`](v9_to_v12_comparison.json) — 8-model Pingshui-GPT benchmark (`v9` through `v12_modern_grpo`)
- [`docs/qwen32b_showdown.json`](qwen32b_showdown.json) — same-prompt unconstrained showdown against `Qwen2.5-32B-Instruct`

---

## 1. Dual Champion Checkpoints

| Checkpoint | Params | File Size | Architecture & Training | Best For |
| :--- | ---: | ---: | :--- | :--- |
| `v11_sm_grpo.safetensors` | 29.39M | 115 MB | 10L / 8H / 448D / ctx 256, RoPE + SwiGLU + QK-Norm + Prosody Head, 30K-pair DPO + multi-step GRPO | Highest unconstrained strict prosody (**93.5%**), lowest OOR (**1.0%**), instant CPU inference |
| `v12_modern_100m_grpo.safetensors` | 103.16M | 404 MB | 18L / 16Q:4KV GQA / 704D / ctx 384, RoPE + SwiGLU + QK-Norm, Hybrid Muon + AdamW, Z-Loss, WSD HQ Annealing + EMA, DPO + GRPO | Lowest post-alignment perplexity (**PPL 35.75**), best Song Ci structure (**26.56%** exact), richer diction |

Both checkpoints use `checkpoints/tokenizer_v10.json` (11,137 characters) and SafeTensors format (no pickle).

---

## 2. Breaking the 30M Scaling Wall: v12-Modern Pretraining + WSD Annealing

On the 22.33M-character corpus with standard AdamW (`v10`), validation loss bottomed out at 29.39M (`v10_sm`: 3.6699, `v10_sm_hq`: 3.6162 / PPL 37.20) and regressed at 46.06M (`v10_m`: 3.6767).

`src/train_v12_modern.py` upgrades the architecture and optimization stack to `103.16M` parameters:
- **Grouped-Query Attention (GQA)**: 16 query heads, 4 KV heads (`n_kv_head=4`), 18 layers, 704 dim, 384 context length
- **Hybrid Muon + AdamW**: 5-step Newton-Schulz orthogonalized momentum on 2D hidden matrices + fused AdamW on embeddings/norms
- **Regularization & stability**: Logit Z-Loss (`1e-4`), label smoothing (`0.05`), dropout (`0.16`), and Weight EMA (`0.99`)
- **Two-phase WSD schedule** (`1,109.5s` total on MI300X):
  - **Phase 1** (1,800 steps full corpus): Holdout loss `4.5962` (step 150, PPL `99.11`) → **`3.5430`** (step 1800, PPL **`34.57`**)
  - **Phase 2** (400 steps 70% strict-prosody HQ + 30% full corpus cosine annealing + EMA): Holdout loss drops further to **`3.4051`** (step 375, PPL **`30.12`**; unified eval PPL **`30.91`**)

---

## 3. Full 8-Model Evolution vs. Qwen2.5-32B-Instruct

### Unconstrained Baseline (No Decoding Constraints)

Evaluated across `5jj`, `7jj`, `5lv`, `7lv` regulated verse (`200` prompts) and Song Ci (`64` prompts across 16 cipai):

| Model | Params | Holdout PPL | Format OK | Strict Prosody ↑ | Out-of-Rhyme ↓ | Inner Tone ↑ | Guping ↓ | Sanping ↓ | OOD Bigram ↓ | `R_rule` ↑ | Song Ci Exact ↑ | Song Ci Score ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v9` | 5.65M | — | 99.5% | 52.5% | 31.5% | 93.43% | 6.5% | 1.5% | 0.0282 | 0.8214 | — | — |
| `v10_sm_hq` | 29.39M | 37.24 | 99.5% | 72.0% | 15.5% | 92.96% | 8.0% | 1.0% | 0.0253 | 0.8698 | 3.12% | 0.5642 |
| `v11_sm_dpo` | 29.39M | 43.81 | 100.0% | 76.0% | 3.5% | 86.97% | 3.5% | 0.0% | 0.0265 | 0.8862 | 12.50% | 0.7356 |
| **`v11_sm_grpo`** | **29.39M** | 45.27 | **100.0%** | **93.5%** | **1.0%** | **99.82%** | **0.5%** | **0.0%** | **0.0055** | **0.9795** | 18.75% | 0.7774 |
| `v12_modern_base` | 103.16M | 34.83 | 99.5% | 49.5% | 24.5% | 86.82% | 8.5% | 4.5% | 0.0238 | 0.8051 | 10.94% | 0.7096 |
| `v12_modern_hq` | 103.16M | **30.91** | 100.0% | 64.0% | 19.5% | 92.43% | 8.5% | 2.0% | 0.0228 | 0.8538 | 12.50% | 0.7248 |
| `v12_modern_dpo` | 103.16M | 33.50 | 100.0% | 85.0% | 4.5% | 96.61% | 6.5% | 0.0% | 0.0265 | 0.9173 | 14.06% | 0.7661 |
| **`v12_modern_grpo`** | **103.16M** | **35.75** | **100.0%** | **89.5%** | **2.0%** | **98.95%** | **1.5%** | **0.0%** | **0.0083** | **0.9613** | **26.56%** | **0.7877** |
| `Qwen2.5-32B-Instruct` | 32,760M | — | 90.0% | 52.0% | 41.0% | 84.65% | 8.5% | 0.0% | 0.0406 | 0.7523 | 56.25% | 0.8313 |

### With Decode v3 + Multi-Dim Rerank (`N=5`)

| Model | Params | Format OK | Strict Prosody ↑ | Out-of-Rhyme ↓ | Inner Tone ↑ | Guping ↓ | Sanping ↓ | OOD Bigram ↓ | `R_rule` ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v9` | 5.65M | 100.0% | 100.0% | 0.0% | 99.25% | 3.75% | 0.0% | 0.0135 | 0.9866 |
| `v10_sm_hq` | 29.39M | 100.0% | 100.0% | 0.0% | 99.85% | 0.0% | 0.0% | 0.0099 | 0.9893 |
| **`v11_sm_grpo`** | **29.39M** | **100.0%** | **100.0%** | **0.0%** | **100.00%** | **0.0%** | **0.0%** | **0.0005** | **0.9997** |
| **`v12_modern_grpo`** | **103.16M** | **100.0%** | **100.0%** | **0.0%** | **100.00%** | **0.0%** | **0.0%** | **0.0021** | **0.9988** |

---

## 4. Key Findings

1. **Domain-specialized RL beats 300×–1,100× parameter scaling on classical prosody**: Without any decoding mask, `v11_sm_grpo` (29.4M) beats `Qwen2.5-32B-Instruct` (32.8B) by **+41.5 pp** on strict Pingshui prosody (`93.5%` vs `52.0%`), cuts out-of-rhyme errors from `41.0%` to `1.0%`, and lifts inner-line prosody from `84.65%` to `99.82%`.
2. **Modern 100M architecture preserves linguistic richness under RL**: `v12_modern_grpo` achieves `89.5%` unconstrained strict prosody and `26.56%` exact Song Ci while keeping holdout PPL at `35.75` — still lower than pre-RL `v10_sm_hq` (`37.24`) and 9.5 points below `v11_sm_grpo` (`45.27`).
3. **Zero memorization verbatim copying**: On 《水调歌头 · 明月》, `Qwen2.5-32B-Instruct` recited Su Shi's canonical text verbatim (`明月几时有，把酒问青天…`), whereas `v11_sm_grpo` and `v12_modern_grpo` generated 100% novel compositions (`unique_rate = 1.0`).

---

## 5. Verbatim Unconstrained Showcase Samples

Selected verbatim from [`docs/v9_to_v12_comparison.json`](v9_to_v12_comparison.json) (all generated without decoding constraints):

| Model | Form | Title | Output | `strict_ok` / `inner` / `R_rule` |
| :--- | :--- | :--- | :--- | :--- |
| `v12_modern_grpo` | `7jj` | 秋夜 | 一曲新愁满太清，西风吹雁又关情。不知何处无人在，山影秋空月正明。 | `true` / `1.00` / `1.000` |
| `v12_modern_grpo` | `7jj` | 送别 | 故人相遇总成非，莫恨长江水不飞。明日西风无限好，不须回首恋庭闱。 | `true` / `1.00` / `0.975` |
| `v12_modern_grpo` | `5lv` | 孤舟 | 回首一长吟，凄凉岁月深。江湖如许事，天地独无心。山影秋何在，梅花晚更侵。孤舟不堪处，愁绝暮云阴。 | `true` / `0.94` / `0.988` |
| `v12_modern_grpo` | `5lv` | 山中 | 幽怀可共寻，何处一身心。静夜泉千古，清秋月几岑。山空秋更冷，云尽暮常阴。无复尘中客，相看自短吟。 | `true` / `1.00` / `0.981` |
| `v12_modern_grpo` | `ci` | 浣溪沙 · 春风 | 桃李争妍暖欲飞。一年心事有谁知。不堪重上小楼危。山色淡供歌舞地，江流平展画图时。莫教心事更分离。 | `exact=true` / `ci_score=1.00` |
| `v11_sm_grpo` | `7lv` | 登楼 | 曾向空城望一州，西楼长是为人愁。烟霞不复江东路，山水无情水上流。红叶自吟无处所，白云相伴自夷犹。此心莫问西楼月，且向云间与我游。 | `true` / `1.00` / `1.000` |
| `v11_sm_grpo` | `7jj` | 送别 | 孤云空谷水悠悠，一叶轻舟去不收。莫是相思无处著，月华清更满江流。 | `true` / `1.00` / `1.000` |
| `v11_sm_grpo` | `ci` | 鹧鸪天 · 秋夜 | 玉宇空寒影自流，一时人世此生浮。不堪云水无情外，且看霜花得意留。知有酒，莫悠头。从教心事自夷犹。此身何处无消息，且向云山最上头。 | `exact=true` / `ci_score=1.00` |
