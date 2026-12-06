# tests/ —— 轻量测试套件

零额外依赖，使用 Python 标准库 `unittest`。覆盖**纯逻辑**与**关键契约**，
不需要 GPU / pypinyin / 大模型 checkpoint（涉及产物的测试在缺失时自动跳过）。

## 运行

```bash
# 在项目根目录
.venv/bin/python -m unittest discover -s tests -v
```

或单个文件：

```bash
.venv/bin/python -m unittest tests.test_format_poem -v
```

## 覆盖内容

| 文件 | 覆盖 | 是否需要外部产物 |
| --- | --- | --- |
| `test_format_poem.py` | 格式验证 / 短句切分 / 截断 | 否 |
| `test_eval_quality.py` | 押韵检测 / 重复字率（旧粗韵口径，对照用） | 否 |
| `test_rhyme_eval.py` | **修复后**押韵检测（绝句不再恒 0 / 中华新韵查韵组 / 可判定语义 / 押韵率分母） | 否（用手工小表，不调 pypinyin） |
| `test_prosody.py` | 韵部映射 / 平仄 / 主韵投票 / 一致性 | 否（用手工小表，不调 pypinyin） |
| `test_tokenizer.py` | 编解码往返 + **特殊 token id 向后兼容契约** | 部分（v7/v8 tokenizer 存在时额外校验） |
| `test_model_smoke.py` | tiny MiniGPT 前向/采样契约（CPU） | 需要 torch |
| `test_report_consistency.py` | 报告数字 ↔ 源 JSON / checkpoint 一致；**押韵率修正 + 训练预算披露** | 产物缺失时跳过 |

## 设计原则

- **可复现**：纯函数测试在任何环境都能跑；依赖产物/torch 的用例缺失时 `skip` 而非 fail。
- **守护契约**：tokenizer 的 id 顺序、generate 的 EOS/min_new_tokens、报告与数据一致性都被固化。
