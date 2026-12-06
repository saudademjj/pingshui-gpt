# data/v10 数据来源与状态说明

## 当前状态：全量扩容语料已落地（千万字级，主线 G 完成）

本目录由 `python src/prepare_data_v10.py`（联网全量）生成，已实际下载并处理
chinese-poetry 原始数据，达到 V10_PLAN 主线 G 目标：

| 指标 | 数值 |
| --- | --- |
| 去重后诗词 | 320,756 首（原始 332,905 条） |
| 总字数 | 22,334,990 字（2233 万，约 v9 的 5 倍） |
| 词表 | 11,137 |
| 体裁 | 近体 223,232 / 古体 77,664 / 词 19,860 |
| 划分 | holdout 32,076 + 5 折 CV，按体裁分层、无泄漏 |

## 全量数据来源

| 来源 | 文件 | 数量 | 体裁 | 仓库（MIT，古籍公有领域） |
| --- | --- | --- | --- | --- |
| 全唐诗 | poet.tang.*.json | 58 (×1000) | 近体 + 古体 | chinese-poetry/chinese-poetry «全唐诗» |
| 全宋诗 | poet.song.*.json | 255 (×1000) | 近体 + 古体 | 同上 |
| 全宋词 | ci.song.*.json | 22 (×1000) | 词（按词牌） | chinese-poetry/chinese-poetry «宋词» |
| 元曲 | （本期未纳入） | 0 | 曲 | — |

- 平水韵表沿用 `data/v9/pingshui_table.json`（charlesix59/chinese_word_rhyme，MIT）。
- 中华新韵表沿用 `data/v8/prosody_table.json`。
- 原始 JSON 缓存在 `raw/chinese_poetry/`（约 104MB）；远端如已同步 `poems.jsonl` 则**无需**此缓存。

## 数据派生资产（由扩容语料离线导出，可复现）

- `diction_ngram.json`：雅词字 bigram 频次表（941,436 个 bigram，雅俗 OOD 检测，主线 C）。
  重建：`python src/build_diction_ngram.py --poems data/v10/poems.jsonl`。
- `synonym_fields.json`：合掌检测同义场词典（31 语义场，人工维护，主线 C）。
- `hq_subset.jsonl`：高质量子集 148,476 首（严口径合律 + 无合掌 + 低 OOD，66.5%），课程微调用（P5）。
  重建：`python src/finetune_v10_hq.py --build_subset_only`。

## 重建全量语料（如需）

```bash
python src/prepare_data_v10.py --n_tang 58 --n_song_shi 255 --n_song_ci 22
```
离线兜底（无网时，仅复用 v9 近体语料验证管道）：`python src/prepare_data_v10.py --from_v9`。
