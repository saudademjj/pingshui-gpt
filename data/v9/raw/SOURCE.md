# v9 韵书数据来源

## 平水韵（Pingshui_Rhyme.json）

- 来源：[charlesix59/chinese_word_rhyme](https://github.com/charlesix59/chinese_word_rhyme)
  `data/Pingshui_Rhyme.json`
- 许可：MIT License（Copyright (c) 2023 Charles 闵）。韵书本身为公有领域古籍内容。
- 用途：v9 以《平水韵》为主口径做平仄/押韵/格律判定（含入声字，纠正《中华新韵》
  用普通话读音导致的入声误判、古今音变假出韵问题）。
- 结构：五个声部（上平声部 / 下平声部 / 上声部 / 去声部 / 入声部），
  每个声部下若干韵部，每个韵部一个字表。
  平水韵约 106 韵部（本数据 105），平声 30 部用于近体诗押韵。

> 内容经离线处理后固化为 `data/v9/pingshui_table.json`（char -> 平仄/韵部），
> 训练 / 评测阶段只读静态表，无需联网，保证可复现。
