# Third-Party Notices

This project includes, adapts, or interacts with the following third-party open-source software, datasets, fonts, and models.

## 1. charlesix59/chinese_word_rhyme

- Files: `data/v9/raw/Pingshui_Rhyme.json` and derived `data/v9/pingshui_table.json`
- Source: https://github.com/charlesix59/chinese_word_rhyme
- License: MIT License

```text
MIT License

Copyright (c) 2023 Charles 闵

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 2. KellerJordan/Muon

- Files: `zeropower_via_newtonschulz5` in `src/train_v12_modern.py` and `src/train_v13_frontier.py` (adapted 5-step quintic Newton-Schulz orthogonalization)
- Source: https://github.com/KellerJordan/Muon
- License: MIT License

```text
MIT License

Copyright (c) 2024 Keller Jordan

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 3. chinese-poetry/chinese-poetry

- Usage: Public-domain classical Chinese poetry and Song Ci corpora downloaded on demand via `src/prepare_data_v10.py` and `src/build_title_map.py` (not redistributed in this repository).
- Source: https://github.com/chinese-poetry/chinese-poetry
- License: MIT License (`Copyright (c) 2016 JackeyGao`)

## 4. Evaluation & Judge Models

- **Preference-pair judge & evaluation baseline (`docs/qwen32b_showdown.json`)**: `Qwen/Qwen2.5-32B-Instruct` — Apache License 2.0 (used for scoring v11/v12 preference pairs and unconstrained benchmark comparison; no model weights or code redistributed). All `v13`–`v20-Apex-Ultra` models were trained from scratch using pure rule-based prosody/Cilin/antithesis verifiers and self-distillation from our own checkpoints, without external LLM weights or external distillation.
- **Default configurable vLLM judge in scripts (`src/build_v11_pref_pairs.py`, `src/grpo_v11.py`, `scripts/run_v11_mi300x.sh`)**: `Qwen/Qwen3-32B` — Apache License 2.0.
- **License note for alternative judge models**: If you configure an alternative non-Apache judge model (for example `Qwen/Qwen2.5-72B-Instruct`, licensed under the Qwen License Agreement), you must comply with its license terms (such as prominently displaying `"Improved using Qwen"` / `"Built with Qwen"` in downstream documentation per Section 5.b of the Qwen License Agreement).

## 5. Data Processing & Frontend Assets

- **OpenCC** (`src/prepare_data_v10.py`, `src/build_title_map.py`): Apache License 2.0 (https://github.com/BYVoid/OpenCC).
- **Noto Serif SC** (`web/index.html`, loaded externally via Google Fonts): SIL Open Font License 1.1.

## 6. Classical Reference & Clean-Room Algorithmic Implementations (`v13`–`v20-Apex-Ultra`)

All `v13`–`v20-Apex-Ultra` model architectures and post-training algorithms in `src/` are clean-room PyTorch implementations written from scratch for this repository (no third-party model weights or proprietary code copied):

- **Cilin Zhengyun (`src/prosody_cilin_antithesis.py`)**: Song Ci rhyme-group mappings derived from Ge Zai's public-domain *Cilin Zhengyun* (戈载《词林正韵》, 1821) over `data/v9/pingshui_table.json` (MIT).
- **Published Techniques Implemented from Scratch**: Differential Attention (Ye et al., ICLR 2025), Gated Attention (NeurIPS 2025), ResFormer Value Residual, DeepSeek-V3 Fine-Grained MoE / Aux-Loss-Free Load Balancing / Multi-Token Prediction, Manifold-Constrained Hyper-Connections (Birkhoff / Sinkhorn-Knopp mHC) & Bigram Engram Memory, Cautious Weight Decay + Muon, On-Policy Generalized Knowledge Distillation (Agarwal et al., ICLR 2024), DAPO / Dr.GRPO, Qwen3 Sequence-Level GSPO (Zheng et al., 2025), and Model Soups (Wortsman et al., ICML 2022).
