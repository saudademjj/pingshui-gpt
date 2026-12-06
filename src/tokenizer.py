"""字符级分词器 —— 简单而高效，适合中文短文本。

为什么用字符级？
1. 中文 BPE/WordPiece 实现复杂，且词表巨大
2. 唐诗以字为基本单位，字符级最自然
3. 词表小（通常 < 5000），嵌入参数量小，适合 M4

v3 改动：加入 <BOS>/<EOS> 特殊 token，让模型学会诗的边界。
v6 改动：加入格式条件前缀 token（5JJ/7JJ/5LV/7LV）。
使用 Unicode 私有使用区 (PUA) 字符做 sentinel，保证不与正文冲突。
所有特殊 token 在此唯一定义，其他模块统一 import，
避免在多个文件手写不可见字符导致码点错位。
"""
from __future__ import annotations
import json
import os
from typing import Iterable, List


# Unicode 私有使用区字符，绝不会出现在正常诗文中
BOS_TOKEN = "\uE000"   # begin of poem
EOS_TOKEN = "\uE001"   # end of poem

# v6: 格式条件前缀 token（统一在此定义，所有模块 import，避免码点错位）
FMT_5JJ = "\uE002"   # 五言绝句
FMT_7JJ = "\uE003"   # 七言绝句
FMT_5LV = "\uE004"   # 五言律诗
FMT_7LV = "\uE005"   # 七言律诗

# 格式代码 -> 前缀 token 的映射
FMT_TOKEN_MAP = {
    "5jj": FMT_5JJ,
    "7jj": FMT_7JJ,
    "5lv": FMT_5LV,
    "7lv": FMT_7LV,
}
ALL_FMT_TOKENS = (FMT_5JJ, FMT_7JJ, FMT_5LV, FMT_7LV)

# v8: 韵部条件前缀 token（《中华新韵》十四韵，编号 1-14）。
# 使用 PUA 区 U+E010..U+E01D，绝不与正文/旧特殊 token 冲突。
# 关键：这些 token 追加在原有 specials 之后，PAD/UNK/BOS/EOS/FMT 的 id 保持不变，
# 因此 v5/v6/v7 已保存的 tokenizer 与模型完全向后兼容。
RHYME_TOKEN_MAP = {gid: chr(0xE010 + gid - 1) for gid in range(1, 15)}
ALL_RHYME_TOKENS = tuple(RHYME_TOKEN_MAP[gid] for gid in range(1, 15))

# v9: 平仄谱条件前缀 token（主线 A）。近体诗平仄格律主流谱式由
# 「平起/仄起 × 首句入韵与否」决定，故只建 5 类（4 主流谱式 + 1 自由/未定），
# 避免谱式过细导致样本稀疏（V9_PLAN 3.1 风险缓解）。使用 PUA 区 U+E020..U+E024，
# 追加在 RHYME token 之后；PAD/UNK/BOS/EOS/FMT/RHYME 的 id 全部保持不变，
# 因此 v5–v8 已保存的 tokenizer 与模型完全向后兼容。
# 平仄判定用《平水韵》（含入声），见 prepare_data_v9.py。
TONE_PATTERN_NAMES = {
    1: "平起入韵",    # 首句第二字平、首句末字入韵(平收)
    2: "平起不入韵",
    3: "仄起入韵",    # 首句第二字仄、首句末字入韵(平收)
    4: "仄起不入韵",
    5: "自由",         # 无法判定 / 非近体
}
TONE_TOKEN_MAP = {tid: chr(0xE020 + tid - 1) for tid in range(1, 6)}
ALL_TONE_TOKENS = tuple(TONE_TOKEN_MAP[tid] for tid in range(1, 6))

# v9: 标题/主题条件分隔 token（主线 D）。包裹形如
#   BOS [FMT][RHYME][TONE] 标题文字 [TITLE] 正文 EOS
# [TITLE] 作为「标题结束、正文开始」的分隔符；无标题时整段省略（退化为 v8+tone）。
# 标题文字本身用普通字符 token（已在词表中），无需新增。
# 使用 PUA 区 U+E025，追加在 TONE token 之后，向后兼容。
TITLE_SEP_TOKEN = "\uE025"

# v10: 新增体裁格式 token（主线 G）。近体诗（绝句/律诗）继续走 FMT_TOKEN_MAP 的
# 5jj/7jj/5lv/7lv（id 不变）；语料扩容引入的「古体/词/曲」句数不定、格律宽松，
# 单独建格式标签，**不并入** FMT_TOKEN_MAP（避免 server.py 等处的
# `all(tok in stoi for tok in FMT_TOKEN_MAP.values())` 兼容性探测被新 token 破坏）。
# 使用 PUA 区 U+E026..U+E028，追加在 TITLE_SEP 之后，向后兼容。
FMT_GUSHI = "\uE026"   # 古体诗 / 乐府（句数不定，可换韵）
FMT_CI = "\uE027"      # 词（长短句，按词牌）
FMT_QU = "\uE028"      # 曲（散曲，按曲牌）
FMT_GENRE_TOKEN_MAP = {
    "gushi": FMT_GUSHI,
    "ci": FMT_CI,
    "qu": FMT_QU,
}
ALL_GENRE_TOKENS = (FMT_GUSHI, FMT_CI, FMT_QU)

# v10: 词牌/曲牌软提示分隔 token（主线 G）。词/曲按词牌/曲牌建子条件，
# 包裹形如 BOS [FMT_ci][RHYME] 词牌文字 [CIPAI] (标题 [TITLE])? 正文 EOS。
# 词牌决定句式与平仄谱，是词「格式+平仄谱」合一的天然标签。复用 [TITLE] 的软提示机制。
# 使用 PUA 区 U+E029，追加在体裁 token 之后，向后兼容。
CIPAI_SEP_TOKEN = "\uE029"

# v10 全部「格式类」token（近体 4 + 体裁 3），供需要遍历所有格式的工具使用。
# 注意：FMT_TOKEN_MAP 仍只含近体 4 类，保持旧代码语义不变。
ALL_FORMAT_TOKENS_V10 = ALL_FMT_TOKENS + ALL_GENRE_TOKENS
FMT_ALL_TOKEN_MAP = {**FMT_TOKEN_MAP, **FMT_GENRE_TOKEN_MAP}


class CharTokenizer:
    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"

    def __init__(self, vocab: List[str] | None = None) -> None:
        self.itos: List[str] = []
        self.stoi: dict = {}
        if vocab is not None:
            self._build(vocab)

    def _build(self, vocab: Iterable[str]) -> None:
        # 保留特殊 token 在最前（含 v6 格式 token / v8 韵部 token / v9 平仄谱 token）
        # 顺序固定：PAD/UNK/BOS/EOS/FMT(4) 不变，韵部 token、平仄谱 token 依次追加其后，
        # 因此旧版本（v5/v6/v7/v8）特殊 token 的 id 完全不受影响。
        specials = [self.PAD_TOKEN, self.UNK_TOKEN, BOS_TOKEN, EOS_TOKEN,
                    FMT_5JJ, FMT_7JJ, FMT_5LV, FMT_7LV]
        specials += list(ALL_RHYME_TOKENS)
        specials += list(ALL_TONE_TOKENS)
        specials += [TITLE_SEP_TOKEN]
        # v10：体裁(古体/词/曲) + 词牌分隔 token，追加在 TITLE_SEP 之后。
        # 因为只在末尾追加，v5–v9 全部特殊 token 与正文字符的 id 完全不变。
        specials += list(ALL_GENRE_TOKENS)
        specials += [CIPAI_SEP_TOKEN]
        seen = set(specials)
        ordered = list(specials)
        for ch in vocab:
            if ch not in seen:
                seen.add(ch)
                ordered.append(ch)
        self.itos = ordered
        self.stoi = {ch: i for i, ch in enumerate(ordered)}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        """根据训练文本构建词表（字符按出现顺序排序的稳定结果）"""
        tk = cls()
        tk._build(sorted(set(text)))
        return tk

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @property
    def bos_id(self) -> int:
        return self.stoi[BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.stoi[EOS_TOKEN]

    def fmt_id(self, fmt: str) -> int | None:
        """格式代码（5jj/7jj/5lv/7lv）-> token id，不存在则 None"""
        tok = FMT_TOKEN_MAP.get(fmt)
        if tok is None:
            return None
        return self.stoi.get(tok)

    def rhyme_id(self, group: int) -> int | None:
        """韵部编号（1-14）-> token id，不存在则 None（v8 模型才有）"""
        tok = RHYME_TOKEN_MAP.get(group)
        if tok is None:
            return None
        return self.stoi.get(tok)

    def tone_id(self, pattern: int) -> int | None:
        """平仄谱编号（1-5）-> token id，不存在则 None（v9 模型才有）"""
        tok = TONE_TOKEN_MAP.get(pattern)
        if tok is None:
            return None
        return self.stoi.get(tok)

    def genre_id(self, genre: str) -> int | None:
        """v10 体裁代码（gushi/ci/qu）-> token id，不存在则 None。

        近体诗仍用 fmt_id(5jj/7jj/5lv/7lv)；本方法仅服务 v10 扩容体裁。
        """
        tok = FMT_GENRE_TOKEN_MAP.get(genre)
        if tok is None:
            return None
        return self.stoi.get(tok)

    def format_token_id(self, fmt: str) -> int | None:
        """统一查询任意格式/体裁（近体 4 类 + 古体/词/曲）的 token id。"""
        tok = FMT_ALL_TOKEN_MAP.get(fmt)
        if tok is None:
            return None
        return self.stoi.get(tok)

    def encode(self, text: str) -> List[int]:
        unk = self.stoi[self.UNK_TOKEN]
        return [self.stoi.get(ch, unk) for ch in text]

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        specials = (self.PAD_TOKEN, self.UNK_TOKEN, BOS_TOKEN, EOS_TOKEN,
                    FMT_5JJ, FMT_7JJ, FMT_5LV, FMT_7LV) + ALL_RHYME_TOKENS + ALL_TONE_TOKENS \
                   + (TITLE_SEP_TOKEN,) + ALL_GENRE_TOKENS + (CIPAI_SEP_TOKEN,)
        out = []
        for i in ids:
            if 0 <= i < len(self.itos):
                ch = self.itos[i]
                if skip_special and ch in specials:
                    continue
                out.append(ch)
        return "".join(out)

    # ---------- 持久化 ----------
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"itos": self.itos}, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "CharTokenizer":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        tk = cls()
        tk.itos = list(data["itos"])
        tk.stoi = {ch: i for i, ch in enumerate(tk.itos)}
        return tk


if __name__ == "__main__":
    sample = f"{BOS_TOKEN}{FMT_5JJ}床前明月光，疑是地上霜。{EOS_TOKEN}"
    tok = CharTokenizer.from_text(sample)
    print("vocab_size:", tok.vocab_size)
    print("bos_id:", tok.bos_id, "eos_id:", tok.eos_id)
    print("5jj id:", tok.fmt_id("5jj"))
    ids = tok.encode(sample)
    print("encode:", ids)
    print("decode (skip_special):", repr(tok.decode(ids)))
    print("decode (keep_special):", repr(tok.decode(ids, skip_special=False)))
