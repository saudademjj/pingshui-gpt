# v10 准备工作进度

> 本文件记录 V10_PLAN 六条主线（G/H/A/B′/C/D）的「准备工作」落地。
> 由于本机无 GPU、千万字级原始语料未下载，准备工作分两类：
> **(甲) 零训练主线**（P0 口径修正 / B′ 解码根治 / C 重排序升级）——可在现成 v9 模型上完整实现并验证；
> **(乙) 需训练/需语料主线**（G 语料扩容 / H 容量 / A 辅助损失 / D DPO+连贯头）——构建可一键运行的脚手架（代码 + 配置 + 脚本），拿到 GPU / 语料后即可跑。

## 状态总览

| 编号 | 主线 | 交付物 | 类型 | 状态 |
| --- | --- | --- | --- | --- |
| 词表 | v10 体裁/词牌 token 扩展（向后兼容） | `tokenizer.py` | 甲 | ✅ 完成（id 不变，128 测试通过） |
| P0 | 出韵严口径（含首句 + 公共韵部 + 救场上限） | `prosody_pingshui.py` v2 | 甲 | ✅ 完成（strict 参数；P1 示例被判出韵） |
| B′ | 解码协议根治隐性出韵（韵部预定 + 首句约束 + 多音字保候选集） | `constrained_decode.py` v2 | 甲 | ✅ 完成（严出韵 33.3%→0%，合律 56%→100%） |
| C | 多维重排序升级（合掌 + 雅俗 OOD + 起承转合 + 标题相关度） | `coherence_ranker.py` v2 + 词典/统计表 | 甲 | ✅ 完成（MultiDimRanker；合掌/跳脱/OOD 验证通过） |
| G | 语料扩容管道（多体裁清洗/去重/标注/分层） | `prepare_data_v10.py` + `data_v10.py` | 乙 | ✅ **语料已落地本机**（32.1 万首 / 2233 万字，见下） |
| A | 格律辅助损失（句末平仄/韵部辅助头） | `model.py`（可选头）+ `train_5090_v10.py` | 乙 | ✅ 完成（可选头向后兼容；CPU 4 步训练冒烟通过） |
| H | 容量梯度（v10_s/m/l × CV） | `train_5090_v10.py` + `run_v10_cv.sh` | 乙 | ✅ 脚手架完成（三档候选 + CV 编排脚本） |
| D | DPO 偏好对齐 + 连贯判别头 | `dpo_v10.py` + `finetune_v10_hq.py` + 连贯头 | 乙 | ✅ 脚手架完成（HQ 子集筛选本机跑通；DPO/连贯头可导入） |
| 评测 | v10 统一评测（严口径 + 合掌 + 雅俗 + 起承转合） | `eval_v10_models.py` | 甲/乙 | ✅ 完成（v9 模型 rerank 冒烟：严合律100%/严出韵0%/合掌0%） |
| 资产 | 雅词 n-gram 表 / 同义场词典 / 标定 | `data/v10/*` | 甲 | ✅ 完成（28万 bigram + 31 语义场） |
| 测试 | 新模块单测 | `tests/test_*_v10.py` | 甲 | ✅ 完成（+26 用例，全套 154 通过） |

## 验证记录

（随实现更新）

## 验证记录（甲：零训练主线，本机可复现）

### P0 严口径出韵（`src/prosody_pingshui.py`）
```
python src/prosody_pingshui.py
[宽口径] out_of_rhyme_rate=0.0   perfect_ge_rate=1.0   （3 首示例，旧口径漏判 P1）
[严口径] out_of_rhyme_rate=0.333 perfect_ge_rate=0.667 （P1「开…师」隐性出韵被判出韵）
```
默认 strict=False 与 v9 历史行为一致；新增 strict=True 严口径。

### B′ 解码协议根治（`src/constrained_decode.py`）
`scripts/verify_v10_decode.py --per_format 12`（v9 模型，MPS，谱 1/3 首句入韵，严口径）：
```
[baseline   ] n=48 fmt=  0.0%  严出韵=33.3%  严合律= 56.2%
[constrained] n=48 fmt=100.0%  严出韵= 0.0%  严合律=100.0%  relax=0/0/0
```
韵部预定 + 首句纳入约束 + 多音字保候选集，把隐性出韵 33.3%→0%（目标 <3% 达成），零回退。

### C 多维重排序（`src/coherence_ranker.py` MultiDimRanker）
```
python src/coherence_ranker.py
[5lv 合掌例] 合掌=True hits=[愁/恨, 看/望, 孤/独]   （颔联同位同义场，正确判合掌）
[5lv 山居秋暝] 合掌=False                          （正常对仗不误判）
[7jj 君房例] 跳脱=True                              （末句凭空新指称，正确判跳脱）
```
资产：`data/v10/synonym_fields.json`（31 语义场）、`data/v10/diction_ngram.json`（28 万 bigram，由 69072 首语料导出）。

### 测试
新增 `tests/test_prosody_strict_v10.py`、`tests/test_multidim_ranker_v10.py`、
`tests/test_constrained_decode_v10.py`（+13 用例）。全套 **141 passed**。

## 乙：需训练/需语料主线（脚手架就绪，拿到 GPU/语料即可跑）

### G 语料扩容（`src/prepare_data_v10.py` + `src/data_v10.py`）
- 多体裁：近体(5jj/7jj/5lv/7lv) + 古体(gushi) + 词(ci) + 曲(qu)；词/曲带 `[CIPAI]` 词牌软提示。
- 管道：拉取(带缓存) → 规整(去注释+繁简) → 体裁判定 → 质量过滤(缺字/无标点/超长) →
  SHA256 去重 → 平水韵平仄谱 + 中华新韵韵部标注 → 标题/词牌还原 → 按体裁分层 k 折+holdout。
- 离线兜底验证：`python src/prepare_data_v10.py --from_v9` → 69072 首(36897 近体+32175 古体)，
  分层/tokenizer/summary 全部产出，管道端到端跑通。
- 联网全量：`python src/prepare_data_v10.py`（默认 全唐诗 58 + 全宋诗 255 + 全宋词 22 文件）。

### A 格律辅助损失（`src/model.py` 可选头 + `src/train_5090_v10.py`）
- `ModelConfig.use_prosody_head`（默认 False，向后兼容 v5–v9 ckpt）：句末「平仄(2类)+韵部(31类)」
  辅助投影头，仅句末位置计损失（`L = L_lm + 0.1·L_tone + 0.1·L_rhyme`），非句末 ignore。
- 标签由 `data_v10.build_label_streams` 与 token 流对齐生成。
- CPU 冒烟：`train_5090_v10.py --variant v10_s --aux_loss --max_iters 4` 跑通（16.58M，含辅助头）。

### H 容量梯度（`src/train_5090_v10.py` + `scripts/run_v10_cv.sh`）
- 三档：v10_s(8/8/384,b192,~18M) / v10_m(12/12/504,b256,~40M) / v10_l(16/16/640,b320,~80M)。
- `run_v10_cv.sh`：候选×CV 折 + finalists 补满 + final 重训；以 holdout 为准选优，劣化回退。

### D DPO 偏好对齐 + 连贯头（`src/dpo_v10.py` + `src/finetune_v10_hq.py`）
- P5 课程微调：`finetune_v10_hq.py` 用严口径合律+无合掌+低OOD 筛高质量子集（本机跑通：
  近体 36897→16076=43.6%），低 lr 早停微调。
- P6 DPO：`dpo_v10.py build-pairs` 用多维打分器构「优>劣」诗对；`train` 做 DPO（含 KL/参考模型）。
- 连贯头：`ModelConfig.use_coherence_head` + `model.coherence_logits`；`dpo_v10.py train-coh`
  自监督对比（正=真实句序，负=打乱）训练，作为重排序的可学习分。

### 远端一键
- `scripts/bootstrap_v10_remote.sh`：建 CUDA venv（cu124，可切 cu128/nightly）。
- 流程：bootstrap → prepare_data_v10 → build_diction_ngram(扩容语料) → run_v10_cv →
  finetune_v10_hq → dpo_v10 → eval_v10_models。

## 全套测试：154 passed（新增 +26：strict 出韵 / 多维重排序 / 约束解码 / data_v10 / 模型头）

## 仍需 GPU/联网才能完成（已备好脚手架，非本次本机可跑）
- 实际下载千万字级语料并重建 data/v10（联网，约数百 MB）。
- v10_s/m/l 容量梯度 CV 实训 + holdout 选优（GPU）。
- 高质量子集课程微调、DPO 实训、连贯头实训（GPU）。
- 全量严口径评测 + 外部盲评 + 可视化出图 + 报告/部署（依赖上述训练产物）。

---

## ★ 语料扩容已落地本机（主线 G 完成，2026-05-31）

实际下载 chinese-poetry 全唐诗 + 全宋诗 + 全宋词原始 JSON（335 文件 / 104MB 缓存），
经清洗/去重/繁简归一/体裁判定/平水韵标注/按体裁分层后产出 `data/v10/`：

| 指标 | 数值 |
| --- | --- |
| 去重后诗词 | **320,756 首**（原始 332,905 条） |
| 总字数 | **22,334,990 字（2233 万，千万字级达成，约 v9 的 5 倍）** |
| 词表 | 6,258 → **11,137**（宋词用字更广） |
| 体裁 | 近体 223,232 / 古体 77,664 / 词 19,860（词用 `[CIPAI]` 词牌槽） |
| 近体格式 | 5jj 16,987 / 7jj 81,636 / 5lv 58,880 / 7lv 65,729 |
| 划分 | holdout 32,076；5 折 CV（每折 train≈23.1万 / val≈5.77万），按体裁分层、无泄漏 |
| 近体真实合律率（严口径抽样 5000） | 完全合律 78.6% / 出韵 8.3% / 白脚仄收 88.4% |

派生资产已用扩容语料重建：
- `data/v10/diction_ngram.json`：雅词 bigram **28万 → 94万**（320,756 首导出）。
- `data/v10/hq_subset.jsonl`：高质量子集 **148,476 首（66.5%）**（落入 V10_PLAN 预期 60–70%）。

校验：id 连续、cv∩holdout=∅、cv∪holdout=全集、每折 train∩val=∅。
真实扩容数据上 v10_s + 辅助损失训练 3 步冒烟通过（train 1608 万 token，18.45M 参数，vocab 11,137）。

> 数据来源：chinese-poetry/chinese-poetry（MIT，古籍公有领域），详见 `data/v10/SOURCE.md`。
> 原始缓存在 `data/v10/raw/chinese_poetry/`（104MB），远端可不传（已有 poems.jsonl 即可重切分）。

---

## ★ SSH 接入后操作手册（开箱即跑）

**前提**：`data/v10/`（含 `poems.jsonl`、`splits.json`、`tokenizer_v10.json`、`diction_ngram.json`、
`synonym_fields.json`、`hq_subset.jsonl`）随仓库同步到远端；平水韵表 `data/v9/pingshui_table.json` 同步。

```bash
# 0) 远端 CUDA 环境（一次性）。如新卡(Blackwell sm_120)不识别，改 TORCH_INDEX_URL=cu128/nightly
bash scripts/bootstrap_v10_remote.sh
export PYTHON_BIN=.venv_v10/bin/python

# 1) 容量梯度 CV + 格律辅助损失（主线 H + A）。已含 v10_s/m/l × 折 + finalists + final
bash scripts/run_v10_cv.sh
#    选优：以 holdout loss 为准，劣化回退 v10_m/v10_s

# 2) 高质量子集课程微调（P5；子集已在 data/v10/hq_subset.jsonl）
$PYTHON_BIN src/finetune_v10_hq.py --ckpt checkpoints/v10/v10_m_final.pt \
    --subset data/v10/hq_subset.jsonl --out checkpoints/v10/v10_m_hq.pt

# 3) DPO 偏好对齐（P6，主线 D）
$PYTHON_BIN src/dpo_v10.py build-pairs --ckpt checkpoints/v10/v10_m_hq.pt \
    --out data/v10/pref_pairs.jsonl
$PYTHON_BIN src/dpo_v10.py train --ckpt checkpoints/v10/v10_m_hq.pt \
    --pairs data/v10/pref_pairs.jsonl --out checkpoints/v10/v10_m_dpo.pt
#    （可选）连贯判别头：$PYTHON_BIN src/dpo_v10.py train-coh --ckpt checkpoints/v10/v10_m_final.pt

# 4) 统一评测（P7，严口径 + 合掌 + 雅俗OOD + 起承转合；B′ + C 全开）
$PYTHON_BIN src/eval_v10_models.py --ckpt checkpoints/v10/v10_m_dpo.pt \
    --tokenizer data/v10/tokenizer_v10.json --mode rerank --per_format 100 \
    --out outputs/v10_full_report.json
```

如需在远端重新下载/重建语料（不复用本机 data/v10）：
```bash
$PYTHON_BIN src/prepare_data_v10.py            # 全唐诗58 + 宋诗255 + 宋词22 文件
$PYTHON_BIN src/build_diction_ngram.py --poems data/v10/poems.jsonl
$PYTHON_BIN src/finetune_v10_hq.py --build_subset_only
```

---

## ★ RTX Pro 6000 96GB 显存利用方案（2026-05-31 改造）

> 核心认识：单模型靠堆参数填不满也不该填满 96GB——2233 万字数据按 Chinchilla(~20 tok/param)
> 喂得饱的模型仅约 110 万参数。正确的「完整利用」= 大 batch 吃显存 + 多折并行吃 SM +
> 长上下文覆盖长调词 + 加一档过拟合上限对照。靠参数硬撑只会加速过拟合（v9 已实测）。

### 容量梯度四档（`train_5090_v10.py` 已改）

| 候选 | 参数 | block | batch | 估算峰值 | tok/param | 定位 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| v10_s | 18.5M | 192 | 1024 | ~22GB | 1.21 | 下限对照，可 4 路并行吃满卡 |
| **v10_m** | 46.1M | 384 | 768 | ~68GB | 0.48 | 主力（block384 覆盖长调词） |
| v10_l | 85.8M | 384 | 512 | ~74GB | 0.26 | 上限探索（开梯度检查点） |
| v10_xl | 162.6M | 384 | 384 | ~87GB | 0.14 | 过拟合上限对照（开梯度检查点） |

- **大 batch 吃显存**：batch 从原 96–192 提到 384–1024，bf16 + torch.compile，吞吐拉满。
- **梯度检查点**：`ModelConfig.grad_checkpoint`（`model._run_blocks` 用 `torch.utils.checkpoint`，
  仅训练期重计算、推理不变）；v10_l/xl 默认开启，用算力换显存稳吃 96GB 不 OOM。
- **block 384**：覆盖律诗/排律/长调词的长依赖（数据真实需要的「利用」，非浪费）。
- **v10_xl 过拟合上限档**：预期 holdout 劣化，用于报告里**证明继续放大是负收益**——
  本身是有价值的实验结论，且把显存用到 ~87GB。

### 并行吃满卡（`scripts/run_v10_parallel.sh`）
- 轻量组 v10_s（~22GB/job）：受控并发 `LIGHT_PARALLEL=4` 路，跑满 SM；
- 重型组 v10_m/l/xl（~68/74/87GB/job）：单路串行（单 job 已吃 2/3~9/10 卡）；
- finalists 补满 5 折 + final。每 job 独立 ckpt/日志，`--resume` 可断点续。

### 显存自检（`scripts/probe_v10_vram.py`，SSH 接入后第一步）
真实跑 3 步前后向 + AdamW 测**实际峰值**（比经验公式准），按安全线（默认 90% 显存）
给每档推荐 batch：
```bash
python scripts/probe_v10_vram.py                       # 各档默认 batch 实测峰值
python scripts/probe_v10_vram.py --variant v10_m --batches 512,768,1024  # 扫 batch 找上限
```
显存富余就调大 batch 吃满；OOM 就开 `--grad_checkpoint` 或调小。

### SSH 接入后顺序（96GB 版）
```bash
bash scripts/bootstrap_v10_remote.sh && export PYTHON_BIN=.venv_v10/bin/python
$PYTHON_BIN scripts/probe_v10_vram.py            # 1) 先自检显存，按报告微调 batch
bash scripts/run_v10_parallel.sh                 # 2) 并行训练吃满卡（或 run_v10_cv.sh 串行）
# 3) 微调 → DPO → 评测（同前节手册）
```

全套测试 **154 passed**（含梯度检查点训练/推理用例）。

---

## ★ 训练时间估算（RTX Pro 6000 96GB，2026-05-31）

校准依据：CV 折 train **1609 万 token**（实测），按目标约 15 epoch + 早停（patience=12）反推步数；
FLOPs = 6·N·token，梯度检查点 +33%；bf16 ~125 TFLOPS，MFU 20–35%（中位 27%）。

> 重要修正：原 max_iters(2–4 万步) 等于跑 30–50 个 epoch，必过拟合且白白多花几十小时。
> 已改为 1300–2000 步（约 15 epoch 量）+ 早停，下面是修正后的现实估算。

| 候选 | 参数 | batch | max_iters | 单折时间(MFU35%~20%) |
| --- | ---: | ---: | ---: | --- |
| v10_s | 18.5M | 1024 | 1500 | ~12m ~ 22m |
| v10_m | 46M | 768 | 1300 | ~25m ~ 45m |
| v10_l | 86M | 512 | 1500 | ~50m ~ 1.4h（+ckpt） |
| v10_xl | 163M | 384 | 2000 | ~1.7h ~ 3h（+ckpt） |

**整体场景（含早停，实际多半更快）：**

| 场景 | 内容 | 串行墙钟 | 并行墙钟 |
| --- | --- | --- | --- |
| A 精简选优 | s/m/l/xl 各 1 折选容量 + 主力 m 补 2 折 + final | **~4–5h** | ~3–4h |
| B 完整 CV | 每档 3 折 + 主力 m 补满 5 折 + final | ~10–12h | **~7–9h**（v10_s 4 路并行 + 重型串行） |
| 后续 P5–P7 | HQ 课程微调 ~2–4h + DPO ~2–5h + 连贯头 ~1–2h + 评测 ~1–2h | +6–13h | — |

**一句话**：
- 只想要主力模型 + 选好容量：**精简选优场景 A ≈ 半天（4–5 小时）训练**。
- 完整跑通六主线（含 CV 选优 + 微调 + DPO + 评测）：**约 1–1.5 个工作日**（并行可压到 ~1 天）。
- 若跳过 v10_xl（仅为过拟合上限对照、最耗时）：训练段再省 ~3–5h。

> 这些是计算上界；早停通常在 8–12 epoch 触发，实际墙钟往往比上表短 20–40%。
> SSH 接入后先跑 `scripts/probe_v10_vram.py` 实测吞吐，会给出更准的单步耗时。
