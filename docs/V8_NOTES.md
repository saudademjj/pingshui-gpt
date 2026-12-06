# v8 自由探索：韵律条件生成（rhyme-conditioned）

> v8 是在 v7 定稿之后的"自由探索"实验。**架构（`src/model.py`）完全不变**：
> 仍是从零实现的字符级 MiniGPT（手写 self-attention / RoPE / RMSNorm / weight tying）。
> v1–v7 的所有模型、tokenizer、数据与报告均保持原样，未做任何改动。

## 1. 核心想法：引入韵律表

v6 引入了"格式条件 token"（5jj/7jj/5lv/7lv），让模型学会生成指定诗体。
v8 在此之上再加一维条件——**韵部**：

```
v7 包裹：  BOS [FMT] 正文 EOS
v8 包裹：  BOS [FMT] [RHYME] 正文 EOS
```

- 韵律表依据《中华新韵》十四韵，把每个汉字映射到 `(拼音, 声调, 平/仄, 韵部)`。
- 韵部由整首诗"偶数句末字投票"决定（见 `src/prosody.py::ProsodyTable.poem_rhyme_group`）。
- 韵律表用 `pypinyin` 在**本机**离线构建一次，固化为 `data/v8/prosody_table.json`；
  训练 / 评测阶段只读静态表，远端无需安装 pypinyin，保证可复现。

特殊 token 设计（`src/tokenizer.py`）：14 个韵部 token 使用 PUA 区 `U+E010..U+E01D`，
**追加在原有 specials（PAD/UNK/BOS/EOS/FMT）之后**，因此 v5/v6/v7 已保存的 tokenizer
与模型 id 完全不变，向后兼容。

## 2. 数据（本机准备）

复用 v7 的诗集与诗级别分层划分（同一套 `poems.jsonl` / `splits.json`），
唯一差异是插入韵部前缀 token，保证与 v7 **公平对比**。

```bash
python src/prepare_data_v8.py        # 读 data/v7，写 data/v8
```

- 词表：6,077（= v7 的 6,063 + 14 个韵部 token）。
- 韵部覆盖率：69,071 / 69,072 ≈ 100% 的诗能判定主韵部。
- 韵部分布（前几名）：庚 17.1%、寒 14.5%、文 13.4%、齐 9.3%。

## 3. 训练（RTX 5090，多个候选）

```bash
bash scripts/run_v8_all.sh           # 4 候选 × 折 + 两名 finalist 5 折 + final
```

| 候选 | 结构 (L/H/d, block) | 参数量 | 说明 |
| --- | --- | ---: | --- |
| v8_base | 6/6/240, 128 | 5.61M | 对标 v7_base |
| v8_mid | 8/8/256, 160 | ~9M | 对标 v7_mid |
| v8_longctx | 8/8/256, 256 | ~9M | 对标 v7_longctx |
| v8_deep | 10/8/320, 192 | ~16M | 利用 5090 32G 显存的更深更宽探索 |

- 共 18 个 checkpoint：每个候选先跑 fold 0–2；前两名（longctx、base）补全 5 折并在 `cv_train` 上重训 final。
- 训练设置与 v7 一致：AdamW + warmup + 余弦衰减 + 梯度裁剪 + label smoothing + 早停；
  bf16 AMP + `torch.compile`，稳定 ~40–55 it/s。
- 全部训练日志保留：`outputs/v8/logs/*.console.log`（控制台）、`outputs/v8/logs/*.jsonl`（步级）、
  `outputs/v8/*_metrics.json`（指标）、`outputs/v8/configs/*.json`（配置快照）、
  `outputs/v8/samples/*.txt`（采样）。

## 4. 评测（新增韵律维度）

```bash
python src/eval_v8_models.py --per_format 100 --candidates 4
python scripts/update_v8_artifacts.py
```

在 v7 评测（格式合规 / 押韵 / 重复 / EOS）基础上新增：
- **韵律条件命中率 `rhyme_cond_hit`**：请求韵部 R 时，生成诗主韵部是否确实为 R。
- **押韵一致性 `rhyme_consistency`**：偶数句末字落在同一主韵部的比例。
- **平仄分布**：句末字平/仄统计（来自韵律表）。

### 结果（交叉验证均值；final 为 cv_train 重训后在 holdout 上）

| 模型 | CV folds | CV val loss | CV holdout loss | 格式合规率 | 押韵率 | 韵律命中率 | 押韵一致性 | 重复字率 | final holdout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v8_base | 5 | 3.9525 | 3.9384 | 100.0% | 44.5% | 99.3% | 96.5% | 3.1% | **3.8525** |
| v8_mid | 3 | 3.9788 | 3.9580 | 100.0% | 44.5% | 98.8% | 96.1% | 2.9% |  |
| v8_longctx | 5 | 3.9502 | 3.9472 | 100.0% | 44.9% | 99.3% | 96.0% | 3.0% | 3.9546 |
| v8_deep | 3 | 3.9866 | 3.9722 | 100.0% | 45.6% | 99.2% | 95.7% | 3.0% |  |

最优 final：`v8_base_final`，holdout loss **3.8525**，韵律条件命中率 99.0%，押韵一致性 96.4%，格式合规 100%。
已导出为 `checkpoints/mini_gpt_v8.pt`（tokenizer：`checkpoints/tokenizer_v8.json`）。

### 与 v7 对比要点

- **韵律可控性是 v8 的核心新增能力**：可显式指定韵部，命中率约 **99%**、押韵一致性约 **96%**，
  这是 v7 无法直接控制的维度。
- holdout loss 不能与 v7 数字直接对比：v8 文本多了韵部 token，序列分布不同；
  但 v8 在"格式 100% + 韵律可控"前提下仍维持了与 v7 同档的低 loss，说明加约束没有牺牲流畅度。
- "押韵率 44–45%" 用的是旧的、有 bug 的粗检测器（沿用 v7 口径，便于对照）；该检测器对绝句恒判 0、且稀疏韵表会高估律诗。**已由 `src/rhyme_eval.py`（中华新韵十四韵）修复**——对 v7 重算的真实押韵率为 70.2%（见 `outputs/v7_rhyme_recompute.json`）。
  v8 真正的韵律质量应看新指标"韵律命中率 / 押韵一致性"，旧"押韵率"仅作历史对照。

## 5. 复现实验

```bash
# 本机
python src/prepare_data_v8.py
# 远端 5090
bash scripts/run_v8_all.sh
python src/eval_v8_models.py --per_format 100 --candidates 4
python scripts/update_v8_artifacts.py
# 生成
python src/generate.py --prompt 春风 --format 5jj \
  --ckpt checkpoints/mini_gpt_v8.pt --tokenizer checkpoints/tokenizer_v8.json
```

## 6. 新增 / 改动文件清单

- `src/prosody.py`（新）：韵律表构建与查询（《中华新韵》十四韵）。
- `src/data_v8.py`（新）：韵律标注的诗记录与文本流。
- `src/prepare_data_v8.py`（新）：本机 v8 数据准备（复用 v7 划分）。
- `src/train_5090_v8.py`（新）：v8 训练入口（架构不变）。
- `src/eval_v8_models.py`（新）：v8 韵律感知统一评测。
- `scripts/run_v8_all.sh`（新）：v8 训练编排。
- `scripts/update_v8_artifacts.py`（新）：v8 报告聚合 + 对比图。
- `src/tokenizer.py`（改）：追加 14 个韵部 token，**完全向后兼容**。
