# v11 升级计划：MI300X 192GB 驱动的「句内全律 + 70B 裁判万级对齐 + GRPO」

> `v10_sm_hq`（29.4M）已通过语料扩容（32 万首 / 2,233 万字）与课程微调，将严口径合律与遣词雅俗推上新台阶（Holdout PPL 37.20，Baseline 严合律 75%，Constrained 100%）。
> 但在真实诗作复盘中仍存在三类可攻克的短板：
> 1. **偶发“似通非通”语义组合**（如「圆缺不圆缺」「相留向楚囚」），受限于仅 37 对 DPO 数据与纯 MLE 预训练；
> 2. **句中平仄与忌讳未硬锁**（仅锁了句末韵脚与白脚，未约束句内 2/4/6 字平仄、孤平与三平调）；
> 3. **宋词长调句式约束缺失**（《水调歌头》《念奴娇》等长调偶发字数走样）。
>
> **v11 的核心原则**：**不盲目扩大从零训练参数量**（2,233 万字下 29M–50M 已是容量甜蜜点），而是充分利用 **AMD Instinct MI300X（192GB HBM3）** 的超大显存优势，**单卡运行 70B 级诗学裁判模型 + 万级偏好合成 + GRPO 强化学习**，配合升级后的**句中平仄/词牌约束解码 v3**，在不牺牲「~30M 体积、普通电脑 CPU 秒出诗」定位的前提下，把诗词平均成色抬升一个大维度。

---

## 1. 四条主线总览

| 主线 | 交付物 | 解决的问题 | 硬件需求 |
| --- | --- | --- | --- |
| **I. 符号层 v3（句中平仄 + 词牌谱）** | `src/prosody_inner.py`、`src/constrained_decode.py` (`enforce_inner_tone=True`) | 句中 2/4/6 字平仄失律、孤平、三平调、16 个主流词牌句读校验 | 零训练，CPU 即可验证 |
| **J. 70B 老师万级偏好对合成** | `src/build_v11_pref_pairs.py` | 将 DPO 数据从 37 对扩至 **30,000+ 对**，用 70B 裁判筛除似通非通病句 | MI300X 192GB（单卡 bf16 跑 70B vLLM） |
| **K. GRPO 强化学习 + 万级 DPO** | `src/grpo_v11.py`、`src/dpo_v10.py` | 把「全句合律 + 反孤平 + 无合掌 + 高意境」直接蒸馏进 29.4M 权重 | MI300X（bf16，显存 <15GB） |
| **L. ROCm 一键编排与 SafeTensors 交付** | `scripts/bootstrap_mi300x_rocm.sh`、`scripts/run_v11_mi300x.sh` | MI300X 开箱一键跑通，直接导出 SafeTensors 权重与严口径报告 | MI300X 192GB |

---

## 2. MI300X 192GB 显存与耗时预算

AMD Instinct MI300X 单卡提供 **192GB HBM3（5.3 TB/s 带宽）**，ROCm PyTorch 下 `torch.cuda` 接口与 SDPA 原生可用：

| 阶段 | 显存占用 | 预计墙钟时间 | 说明 |
| --- | ---: | ---: | --- |
| 1. 候选诗批量采样（10,000 题 × 8 候选 = 80,000 首） | ~6 GB | ~10–15 min | `v10_sm_hq` 并发 batch=256，eager bf16（若 ROCm compile 慢则 `--no_compile`） |
| 2. 70B 诗学裁判批量打分（Qwen2.5-72B-Instruct bf16） | ~148 GB | ~1.5–2.5 h | 单卡 vLLM 满并发打分（意境/贴题/通顺/起承转合 4 维 1–10 分），筛出 30,000+ 优劣对 |
| 3. 万级 DPO 微调（30,000 诗对，3 epoch） | ~12 GB | ~15–25 min | 以 `v10_sm_hq` 为参考模型，KL 正则 `beta=0.1` |
| 4. GRPO 在线强化学习（400–800 步，G=8，batch=32） | ~16 GB | ~40–70 min | 复合可验证 Reward（严平水韵 + 句中平仄 + 反孤平/三平调 + 反合掌 + 低 OOD） |
| 5. 严口径 v11 全量评测 + 盲测对比 | ~4 GB | ~5 min | 对比 `v10_sm_hq` vs `v11_sm_dpo` vs `v11_sm_grpo`，自动导出 `.safetensors` |

**总耗时**：单卡 MI300X 约 **3–4 小时**即可完整跑通全部主线（如果跳过 70B 裁判、仅用硬规则复合打分器跑万级 DPO + GRPO，全流程不到 **1.5 小时**）。

---

## 3. 主线技术细节

### 3.1 句中平仄与忌讳检测（`src/prosody_inner.py`）
- **标准四谱句内检验**：严格检查近体诗「一三五不论，二四六分明」（五言第 2、4 位，七言第 2、4、6 位）与四谱（1 平起入韵 / 2 平起不入韵 / 3 仄起入韵 / 4 仄起不入韵）逐句匹配度，多音字按平水韵「可平可仄」放行，不误杀真诗。
- **孤平检测**：针对平收韵句（如五言「平平仄仄平」、七言「仄仄平平仄仄平」），若除韵脚外整句再无平声字，判定为**犯孤平**。
- **三平调 / 三仄尾检测**：检测句末连续三个纯平字（三平调，近体大忌）或连续三个纯仄字（三仄尾）。
- **16 个主流宋词词牌谱（`CIPAI_SPECS`）**：内置《浣溪沙》《菩萨蛮》《清平乐》《西江月》《临江仙》《蝶恋花》《渔家傲》《苏幕遮》《鹧鸪天》《踏莎行》《江城子》《满江红》《水调歌头》《念奴娇》《永遇乐》《沁园春》的分句字数谱，提供 `validate_cipai(text, cipai)` 评估词牌结构合规度。

### 3.2 约束解码 v3（`src/constrained_decode.py`）
- 新增 `enforce_inner_tone: bool = False`（默认关闭，100% 向后兼容 v9/v10）：
  - 开启且指定 `tone_pattern ∈ {1, 2, 3, 4}` 时，在每句第 2/4（七言加第 6）字位置按标准平仄谱实时屏蔽不合平仄的候选字 logits；
  - 在平收句的倒数第 2/3 位防范三平调；
  - 保留原有阶梯放松兜底，确保 0 卡死。

### 3.3 70B 裁判 + 复合 Reward 设计（`src/build_v11_pref_pairs.py` & `src/grpo_v11.py`）

单首诗的复合 Reward 区间 `[0.0, 1.0]`：

```text
R(poem) = 0.25 * format_ok
        + 0.25 * strict_pingshui_ok        (含首句入韵校验与多音字上限)
        + 0.20 * inner_prosody_score       (2/4/6 位平仄 - 孤平/三平调惩罚)
        + 0.15 * coherence_non_parallel    (无逻辑矛盾 + 无合掌 + 起承转合)
        + 0.15 * diction_elegance          (1 - OOD bigram rate)
```

开启 70B 裁判（`--judge-base-url`）时，融合为 `0.55 * R_rule + 0.45 * R_judge_norm`，专门打击「格律满分但语义似通非通」的 reward hacking。

---

## 4. 验收标准（v11 vs v10_sm_hq）

| 指标（v11 严口径） | `v10_sm_hq` 基线 | `v11` 目标 |
| --- | ---: | ---: |
| Baseline 格式合规率 | 100.0% | **保持 100%** |
| Baseline 严口径完全合律率 | 75.0% | **≥ 85%** |
| Baseline 句中 2/4/6 平仄达标率 | 待基线测 | **相对 v10 净提升 ≥ +10pp** |
| Baseline 犯孤平 / 三平调率 | 待基线测 | **< 3%** |
| Constrained v3 (`enforce_inner_tone=True`) 严合律 + 无三平调 | — | **≥ 98%** |
| 70B / 人工盲测胜率（vs `v10_sm_hq`） | 50% | **≥ 65%** |
| 模型体积与推理速度 | 29.4M / SafeTensors | **保持 29.4M / SafeTensors，CPU 秒出诗** |

---

## 5. MI300X 开箱执行命令

```bash
# 0) 一次性配置 ROCm 环境
bash scripts/bootstrap_mi300x_rocm.sh

# 1) （可选）后台拉起单卡 70B 诗学裁判 vLLM 服务（端口 8000）
# python -m vllm.entrypoints.openai.api_server \
#   --model Qwen/Qwen2.5-72B-Instruct --dtype bfloat16 --port 8000 &

# 2) 一键跑通 v11（默认自动探测本机 8000 端口裁判；无裁判时自动退化为纯规则复合 Reward）
bash scripts/run_v11_mi300x.sh
```
