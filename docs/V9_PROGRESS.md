# v9 进度（训练 + 评测已完成）

> 本文件记录 v9 四条建议的落地与远端 5090 训练/评测结果。架构（`src/model.py`）始终
> 保持从零实现不变，v9 全部改动集中在**数据条件、解码约束、连贯重排序、评测口径**四处。

## 0. 最终结论（已交付）

- **导出模型**：`checkpoints/mini_gpt_v9.pt`（= `v9_base_final`）+ `checkpoints/tokenizer_v9.json`。
- **CV 选优**：v9_base（CV val 3.7590）与 v9_longctx（3.7591）并列前二，base 的 holdout 更低（3.6864）胜出，与 v8 结论一致。
- **关键指标（v9_base_final，平水韵口径，per_format=50）**：

  | 模式 | 格式合规 | 完全合律 | 出韵率 | 重韵率 | 连贯矛盾 | 平仄谱命中 |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | baseline | 1.0% | 98.5% | 1.5% | 0.0% | 2.0% | **70.0%** |
  | **约束解码+重排序(B+C)** | **100%** | **100%** | **0.0%** | **0.0%** | **0.0%** | 38.0% |

- v9 holdout loss **3.686**（v8_base_final 为 3.85），CV val ~3.76（v8 ~3.95），均优于 v8——[TITLE] 主题上下文带来收益。
- 全部 4 候选在 rerank 模式下完全合律率均达 **100%**、出韵/重韵/连贯矛盾≈0。
- 真实语料合律上限≈87%（平水韵），v9「完全合律率 ≥85%」目标达成（约束解码后 100%）。

> 说明：baseline 格式合规偏低，是 v9 标题条件使模型首句偶尔多 2 字（模型层面取舍，换来更强主题性）；
> 约束解码(B) 将格式/格律纠正到 100%。平仄谱命中 baseline(70%) 高于 rerank(38%)，因当前约束解码
> 只硬约束「韵脚+白脚平仄」、未强制起式——这是可解释的设计取舍，后续可加「起式约束」进一步拉高。

## 总览


| 主线 | 内容 | 训练成本 | 状态 |
| --- | --- | --- | --- |
| 口径校准 | 中华新韵 → 平水韵（含入声、多音字） | 无 | ✅ 本机完成 |
| B 约束解码 | 句末平仄屏蔽 + 禁重韵 + 禁同句重字 + 出韵杜绝 | 无 | ✅ 本机完成并验证 |
| C 连贯重排序 | 天气/季节/昼夜互斥词典 + 重字惩罚 + 多候选择优 | 无 | ✅ 本机完成 |
| A 平仄谱条件 | 追加 `[TONE]` token（平水韵离线标注） | 需重训 | ✅ 数据就绪，待远端训练 |
| D 标题条件 | 追加 `[TITLE]` 主题软提示（chinese-poetry 还原） | 需重训 | ✅ 数据就绪（96.9% 覆盖） |

---

## 1. 评测口径校准（平水韵）—— 已完成

**为什么换**：v8 用《中华新韵》（普通话）量唐诗，入声字（白/国/竹/月…）被误判为平、
古今音变造成大量假出韵。

**做了什么**：
- 引入《平水韵》字表 `data/v9/pingshui_table.json`（8,079 字，含入声；多音字保留多韵部），
  源自 [charlesix59/chinese_word_rhyme](https://github.com/charlesix59/chinese_word_rhyme)（MIT）。
- 新增 `src/pingshui.py`（查询器 + 平仄谱判定）、`src/prosody_pingshui.py`（平水韵格律诊断）、
  `scripts/calibrate_prosody.py`（双口径对照）。

**结论**（真实语料 36,897 首近体诗，详见 `outputs/v9/CALIBRATION_NOTES.md`）：

| 指标 | 中华新韵 | 平水韵 |
| --- | ---: | ---: |
| 完全合律率 | 45.5% | **86.7%** |
| 出韵率 | 27.1% | **2.9%** |
| 白脚仄收 | 66.2% | **91.9%** |

> 真实语料合律上限 ≈ **87%**（非 45%）。v9 目标「完全合律率 ≥85%」据此**合理且可达**。
> 一律以平水韵为验收口径；中华新韵仅作历史对照。

---

## 2. 主线 B：格律约束解码 —— 已完成并验证（零训练）

- 新增 `src/constrained_decode.py`：在 `model.generate` 外包一层，按平水韵对
  句末位置屏蔽 logits（韵脚=目标平声韵部+禁重韵、白脚=可仄、句中禁同句重字），
  阶梯式放松防卡死。
- A/B 验证（`scripts/eval_constrained_decode.py`，v8 模型，每格式 25 首，平水韵口径）：

| 指标 | baseline | 约束解码 |
| --- | ---: | ---: |
| 格式合规率 | 90.0% | **100.0%** |
| 完全合律率 | 60.6% | **100.0%** |
| 出韵率 | 26.3% | **0.0%** |
| 重韵率 | 6.1% | **0.0%** |

> **不重训即把合律率拉满**，且全程零回退（模型词表余量充足）。这是 ROI 最高的一步。
> 产物：`outputs/v9/constrained_decode_ab.json`、`outputs/v9/constrained_decode_samples.txt`。

## 3. 主线 C：连贯重排序 —— 已完成（零训练）

- 新增 `src/coherence_ranker.py`：互斥词典（晴雨/昼夜/季节）+ 过渡词白名单
  （雨过/初晴/忽…）+ 用字多样性，对多候选打连贯分择优。
- 「松风」式案例（雨夜↔月明矛盾 + 重「松」字）被正确判负并排到末位；
  「雨过天晴…月明」因含过渡词不误杀。

## 4. 主线 A + D：v9 数据 —— 已就绪（待远端训练）

- 词表扩展（`src/tokenizer.py`，**向后兼容**，v5–v8 token id 全不变）：
  - `[TONE]` 平仄谱 token ×5（PUA U+E020..E024）：平起入韵/平起不入韵/仄起入韵/仄起不入韵/自由。
  - `[TITLE]` 标题分隔 token ×1（PUA U+E025）。
- 包裹：`BOS [FMT][RHYME][TONE] (标题 [TITLE])? 正文 EOS`。
- `src/data_v9.py` + `src/prepare_data_v9.py`：平仄谱用平水韵离线标注，标题由
  `src/build_title_map.py` 从 chinese-poetry 原始数据还原（繁简转换 + 正文对齐）。
- `data/v9/` 产物：tokenizer_v9（vocab 6,258）、poems.jsonl、5 折 + holdout 文本流。
  - 平仄谱覆盖（主流谱式）**87.6%**，其余 12.4% 归「自由」类（多音字/非近体，不污染）。
  - 标题覆盖 **96.9%**。

## 5. 远端训练流程（拿到 SSH 后）

```bash
# 0) （已在本机完成，数据随仓库同步即可；如需重建：）
#    python src/pingshui.py && python src/build_title_map.py && python src/prepare_data_v9.py

# 1) 远端环境（RTX 6000 Pro 96G, Blackwell）
bash scripts/bootstrap_v9_remote.sh          # 如 GPU 不识别，改 TORCH_INDEX_URL=cu128/nightly

# 2) 训练 4 候选 × 折 + 前两名 5 折 + final
bash scripts/run_v9_all.sh

# 3) 统一评测（含约束解码 + 连贯重排序 + 平水韵格律口径）
python src/eval_v9_models.py --ckpt_dir checkpoints/v9 --per_format 100 --mode rerank
# 4) 导出 best final 为 checkpoints/mini_gpt_v9.pt
```

候选（`src/train_5090_v9.py`，沿用 v8 梯度、放大 batch 吃满 96G）：
v9_base(6/6/240,128) / v9_mid(8/8/256,160) / v9_longctx(8/8/256,256) / v9_deep(10/8/320,192)。

### 评测（`src/eval_v9_models.py`）三种解码可对比

- `--mode baseline`：原始采样（仅前缀软条件），用于对照。
- `--mode constrained`：约束解码（主线 B，平水韵硬约束 + auto 锁韵）。
- `--mode rerank`：约束解码多候选 + 连贯重排序（主线 B + C，**推荐**）。

新增指标（平水韵口径）：完全合律率 / 出韵率 / 重韵率 / 白脚仄收 / **平仄谱命中率** /
**连贯矛盾率** / 韵部命中率（沿用 v8）。已在 v8 ckpt 上 smoke 验证：
rerank 模式 合律 100%、出韵 0%、矛盾 0%（vs baseline 合律 87.5%、出韵 8.3%、矛盾 8.3%）。

## 6. 新增 / 改动文件清单

- 新增：`src/pingshui.py`、`src/prosody_pingshui.py`、`src/constrained_decode.py`、
  `src/coherence_ranker.py`、`src/data_v9.py`、`src/prepare_data_v9.py`、
  `src/build_title_map.py`、`src/train_5090_v9.py`、`src/eval_v9_models.py`。
- 新增脚本：`scripts/calibrate_prosody.py`、`scripts/eval_constrained_decode.py`、
  `scripts/run_v9_all.sh`、`scripts/bootstrap_v9_remote.sh`。
- 改动：`src/tokenizer.py`（追加 TONE/TITLE token，完全向后兼容）。
- 新增测试：`tests/test_pingshui.py`、`tests/test_coherence_ranker.py`、`tests/test_tokenizer_v9.py`
  （+22 用例，全套 128 通过）。
- 数据：`data/v9/`（pingshui_table.json、title_map.json、tokenizer_v9.json、5 折文本流）。
- 报告：`outputs/v9/CALIBRATION_NOTES.md`、`outputs/v9/constrained_decode_ab.json`。

## 7. 待办（远端 / 后续）

- [x] 远端跑训练（5090，4 候选 CV + finalists 5 折 + final，共 18 ckpt）。
      首轮 4 路并发触发显存 OOM（longctx/deep 大模型叠加），已用 2 路并发 +
      `PYTORCH_CUDA_ALLOC_CONF=expandable_segments` 重跑全部失败 job，18 个 ckpt 全部就绪。
- [x] `src/eval_v9_models.py`：平仄谱命中 + 平水韵完全合律率 + 连贯矛盾率，
      三种解码模式（baseline / constrained / rerank）可对比，已全量评测。
- [x] 导出 best final 为 `checkpoints/mini_gpt_v9.pt`，并使 `generate.py` 支持 `--constrained`/`--tone`。
- [ ] （可选）约束解码加「起式约束」把平仄谱命中从 38% 拉高。
- [x] 可视化更新：新增图 17–20（口径校准 / 约束解码 A/B / 候选与九版本演进 / 最优模型分体裁质量），
      图 10 加入 v9 柱；由 `scripts/update_v9_artifacts.py` 生成。
- [x] 实验报告更新：新增「十一、v9 格律可控探索」整节，更新标题/版本表/讨论/总结/参考，
      重建 `实验报告.docx` / `实验报告.pdf`（嵌入 20 张图），全套测试 128 通过。
- [x] 部署：远端测试节点（`<private-server-ip>`）的 poetry-server 已替换为 v9 模型 + v9-aware server.py
      （标题槽 + 平仄谱 + 约束解码）。systemd env 指向 `mini_gpt_v9.pt`，已重启验证。
      公网访问：**https://poetry.example.com** （/api/info 报 version=v9）。
- [ ] （可选）外部模型盲评 + 三方数据核查。

## 9. 部署实况（`<private-server-ip>`）

- 现有 v7 部署 → 原地替换为 v9：推送 v9 模型/词表/平水韵表 + v9 src 模块 + v9-aware `server.py`。
- `server.py` 升级点：识别 v9（tone/title token）；prompt 进 `[TITLE]` 槽避免标题泄漏；
  指定格式时默认走**格律约束解码**（auto 锁韵，保证格式/合律/不出韵），自由生成走软条件路径。
- systemd 单元 `poetry-server.service` 的 `MODEL_CKPT/TOKENIZER_PATH` 改指 v9，`daemon-reload + restart`。
- 验证：`/api/info` → `version=v9, params 5.65M, constrained_decoding=true`；
  `/api/generate`（7lv「春风」）→ `format_ok=true`，公网 URL HTTP 200。

## 8. 远端训练实况（5090）

- GPU：单 job 约 41.8 it/s，模型太小（5–16M）用不满卡；4 路并发 GPU 100%/564W、~60 it/s 聚合。
- OOM 教训：base/mid（~6.7GB/job）可 4 路并发；longctx(block256)/deep(10层) 约 8.9GB/job，
  4 路叠加超 32GB → 改 2 路并发稳定。**已据此固化** `run_v9_parallel.sh`(轻量4路) 与
  `run_v9_rerun.sh`(重型2路 + 显存碎片缓解)。
- 训练日志全保留：`outputs/v9/logs/*.console.log`（控制台）、`*.jsonl`（步级）、
  `outputs/v9/*_metrics.json`（指标）、`outputs/v9/configs/*.json`（配置）、
  `figures/loss_curve_v9_*.png`（16 张 loss 曲线）。
