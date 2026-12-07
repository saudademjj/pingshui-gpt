# v11 升级计划：MI300X 192GB 驱动的「句内全律 + 分时 32B/70B 裁判万级对齐 + 多步 GRPO」

> `v10_sm_hq`（29.4M）已将严口径合律与遣词雅俗推上新台阶（Holdout PPL 37.20，Baseline 严合律 75%，Constrained 100%）。
> 但在真实诗作复盘中仍存在三类可攻克的短板：
> 1. **偶发“似通非通”语义组合**（如「圆缺不圆缺」「相留向楚囚」），受限于仅 37 对 DPO 数据与纯 MLE 预训练；
> 2. **句中平仄与忌讳未硬锁**（仅锁了句末韵脚与白脚，未约束句内 2/4/6 字平仄、孤平与三平调）；
> 3. **宋词长调句式未纳入对齐**（《水调歌头》《念奴娇》等长调偶发字数走样）。
>
> **v11 的核心原则**：**不盲目扩大从零训练参数量**（2,233 万字下 29M–50M 已是容量甜蜜点），而是利用 **AMD Instinct MI300X（192GB HBM3）** 采用**分时三阶段**执行：
> `Stage 1 大 Batch 采样落盘 -> Stage 2 独占显存跑 32B/70B 诗学裁判打分 -> Stage 3 独占显存跑万级 DPO + 多步 Prompt-Batched GRPO`，
> 彻底规避同卡 OOM、batch=1 吞吐瓶颈与 dropout 噪声，在不牺牲「~30M 体积、SafeTensors、CPU 秒出诗」定位的前提下，把诗词平均成色抬升一个大维度。

---

## 1. 四条主线总览

| 主线 | 交付物 | 解决的问题 | 硬件需求 |
| --- | --- | --- | --- |
| **I. 符号层 v3（句中平仄 + 词牌谱）** | `src/prosody_inner.py`、`src/constrained_decode.py` (`enforce_inner_tone=True`) | 句中 2/4/6 字平仄失律、孤平、三平调、16 个主流词牌句读校验 | 零训练，CPU 即可验证 |
| **J. 分时大 Batch 采样 + 32B/70B 裁判** | `src/build_v11_pref_pairs.py` (`sample` / `judge`) | 用大 batch 无约束采样（50× 提速）+ 少量约束正样本构造 30,000+ 优劣对（含 15% 宋词），用 JSON Schema 约束裁判输出 | MI300X 192GB（分时独占显存，零 OOM） |
| **K. 万级 DPO + 多步 GRPO** | `src/dpo_v10.py`（支持 SafeTensors/`[TONE]`/`[CIPAI]`/关 dropout）、`src/grpo_v11.py` | 关 dropout 消除 KL/ratio 噪声，真多步 PPO（`mu=2`）+ Prompt Batching（8 题 × 8 候选）+ 组内防折叠惩罚 | MI300X（bf16，显存 <16GB） |
| **L. ROCm 一键分时编排与 SafeTensors** | `scripts/bootstrap_mi300x_rocm.sh`、`scripts/run_v11_mi300x.sh` | 自动补齐 32 万首标题库与 OOD 表（杜绝 40 题退化），全链路 SafeTensors 无缝评测 | MI300X 192GB |

---

## 2. MI300X 192GB 分时显存与耗时预算（经校准）

| 阶段 | 显存占用 | 预计墙钟时间 | 关键工程要点 |
| --- | ---: | ---: | --- |
| **Stage 0** 数据与 OOD 资产自检 | 0 GB | ~2–5 min（仅首次） | 自动构建 `data/v10/poems.jsonl` 与 `diction_ngram.json`，防止新机静默退化 |
| **Stage 1 (`sample`)** 4,000 题 × (6 大 Batch 自由 + 2 约束) | ~6 GB | ~15–25 min | 75% 候选走批量前向加速并产生真实负样本；含 15% 宋词词牌 |
| **Stage 2 (`judge`)** 32B/70B vLLM 独占打分 | ~64 GB (`Qwen3-32B`) / ~148 GB (`Qwen2.5-72B`) | ~30–90 min | 推荐 Apache-2.0 的 **`Qwen3-32B`**（快 2.5×，中文古诗语感强）；若选用 `Qwen2.5-72B-Instruct`（Qwen License Agreement），下游文档须按 §5.b 标注 `"Improved using Qwen"`；打完分停掉 vLLM 释放 192GB |
| **Stage 3 (`dpo`)** 万级 DPO（2,000 iters × batch 16） | ~10 GB | ~15–20 min | `policy.eval()` 关 dropout + `[TONE]`/`[CIPAI]` 完整前缀 + bf16，输出 `v11_sm_dpo.safetensors` |
| **Stage 4 (`grpo`)** 多步 GRPO（300 steps × 8 题 × G=8，mu=2） | ~16 GB | ~35–55 min | 关 dropout + 真多步 PPO Clip + 组内防重复折叠惩罚 + 15% 宋词，输出 `v11_sm_grpo.safetensors` |
| **Stage 5 (`eval`)** 三模型同台严口径评测 | ~4 GB | ~5 min | `v10_sm_hq` vs `v11_sm_dpo` vs `v11_sm_grpo` 全链路 SafeTensors 对比 |

**总耗时**：
- 带 `Qwen3-32B` 裁判完整分时流程：**~2–2.5 小时**（`Qwen2.5-72B` 约 3–3.5 小时）；
- 纯规则复合 Reward 端到端全自动：**~1.5 小时**。

---

## 3. 复合 Reward 设计

近体诗（`5jj` / `7jj` / `5lv` / `7lv`）：

```text
R_rule = 0.25 * format_ok
       + 0.25 * strict_pingshui_ok        (含首句入韵校验与多音字上限)
       + 0.20 * inner_prosody_score       (2/4/6 位平仄 - 孤平/三平调惩罚)
       + 0.15 * coherence_non_parallel    (无逻辑矛盾 + 无合掌 + 起承转合)
       + 0.15 * diction_elegance          (1 - 4 * OOD_bigram_rate)
```

宋词（`ci` + `[CIPAI]`）：

```text
R_rule_ci = 0.55 * cipai_structure_score  (16 词牌分句字数谱精确度)
          + 0.25 * diction_elegance
          + 0.20 * char_diversity
```

接入 32B/70B 裁判时融合为 `R_total = 0.55 * R_rule + 0.45 * R_judge`；GRPO 组内对完全重复的候选追加 `-0.15` 折叠惩罚，防止策略塌缩成高频套话。

---

## 4. 验收标准（v11 vs v10_sm_hq）

| 指标（v11 严口径） | `v10_sm_hq` 基线 | `v11` 目标 |
| --- | ---: | ---: |
| Baseline 格式合规率 | 100.0% | **保持 100%** |
| Baseline 严口径完全合律率 | 75.0% | **≥ 85%** |
| Baseline 句中 2/4/6 平仄达标率 | 待基线测 | **相对 v10 净提升 ≥ +10pp** |
| Baseline 犯孤平 / 三平调率 | 待基线测 | **< 3%** |
| Constrained v3 (`enforce_inner_tone=True`) 句中平仄 + 零三平调 | — | **≥ 98%** |
| 盲测胜率（vs `v10_sm_hq`） | 50% | **≥ 65%** |
| 模型体积与格式 | 29.4M / SafeTensors | **保持 29.4M / SafeTensors，CPU 秒出诗** |

---

## 5. MI300X 分时执行手册

```bash
# 0) 一次性配置 ROCm 环境
bash scripts/bootstrap_mi300x_rocm.sh

# 方式 A：推荐分时运行（接入 Qwen3-32B / Qwen2.5-72B 裁判，零 OOM）
STAGE=sample bash scripts/run_v11_mi300x.sh

# 另开终端拉起 vLLM（独占显存高速打分）：
# vllm serve Qwen/Qwen3-32B --dtype bfloat16 --gpu-memory-utilization 0.85 --port 8000
STAGE=judge JUDGE_URL=http://127.0.0.1:8000/v1 JUDGE_MODEL=Qwen/Qwen3-32B bash scripts/run_v11_mi300x.sh

# 停掉 vLLM 释放 192GB 后，跑万级 DPO + 多步 GRPO + 同台评测：
STAGE=train bash scripts/run_v11_mi300x.sh

# 方式 B：无需外部裁判，一条命令全自动跑通（纯规则复合 Reward）
bash scripts/run_v11_mi300x.sh
```
