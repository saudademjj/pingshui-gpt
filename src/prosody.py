"""韵律表 (prosody table) —— v8 新增

为 v8 引入"韵律条件生成"提供基础设施：
1. 依据《中华新韵》十四韵，把每个汉字映射到 (韵部, 声调, 平/仄)。
2. 韵部由拼音韵母归并而成（基于普通话读音，与新韵一致）。
3. 平仄：阴平/阳平(声调 1、2) = 平；上声/去声(声调 3、4) = 仄。

设计取舍：
- 构建韵律表时使用 pypinyin（仅在本机数据准备阶段需要）。
- 构建结果固化为静态 JSON（data/v8/prosody_table.json），
  训练 / 评测阶段只读静态表，远端无需安装 pypinyin，保证可复现。
- 架构（model.py）完全不变；v8 仅在数据层引入韵部前缀 token。

《中华新韵》十四韵（韵部编号 1-14）：
    1 麻  a  ia  ua
    2 波  o  e  uo
    3 皆  ie  üe(ue)
    4 开  ai  uai
    5 微  ei  ui(uei)
    6 豪  ao  iao
    7 尤  ou  iu(iou)
    8 寒  an  ian  uan  üan(uan)
    9 文  en  in(ien)  un(uen)  ün(vn)
   10 唐  ang  iang  uang
   11 庚  eng  ing  ong  iong  ueng
   12 齐  i  er  ü(v)
   13 支  -i（zhi chi shi ri zi ci si 的韵母）
   14 姑  u
"""
from __future__ import annotations

import json
import os
from collections import Counter
from typing import Iterable


# ---------- 韵部定义 ----------

# 0 号为"未知/无韵"，1-14 为新韵十四韵
RHYME_GROUP_NAMES = {
    0: "未知",
    1: "麻", 2: "波", 3: "皆", 4: "开", 5: "微", 6: "豪", 7: "尤",
    8: "寒", 9: "文", 10: "唐", 11: "庚", 12: "齐", 13: "支", 14: "姑",
}
N_RHYME_GROUPS = 14  # 不含 0 号未知

# 拼音韵母（不含声调）-> 新韵韵部编号
# 说明：pypinyin 的 FINALS 风格里，ü 写作 "v"（如 lv, nv, jue->jue 实际是 üe）。
# 这里把可能出现的写法都覆盖到。
_FINAL_TO_GROUP: dict[str, int] = {}


def _reg(group: int, *finals: str) -> None:
    for f in finals:
        _FINAL_TO_GROUP[f] = group


# 1 麻
_reg(1, "a", "ia", "ua")
# 2 波
_reg(2, "o", "e", "uo", "io")
# 3 皆
_reg(3, "ie", "ue", "ve", "üe")
# 4 开
_reg(4, "ai", "uai")
# 5 微
_reg(5, "ei", "ui", "uei")
# 6 豪
_reg(6, "ao", "iao")
# 7 尤
_reg(7, "ou", "iu", "iou")
# 8 寒
_reg(8, "an", "ian", "uan", "van", "üan")
# 9 文
_reg(9, "en", "in", "ien", "un", "uen", "vn", "ün")
# 10 唐
_reg(10, "ang", "iang", "uang")
# 11 庚
_reg(11, "eng", "ing", "ong", "iong", "ueng")
# 12 齐
_reg(12, "i", "er", "v", "ü")
# 14 姑
_reg(14, "u")
# 13 支 (zhi/chi/shi/ri/zi/ci/si)：pypinyin 的韵母会给成 "i"，
#    需要结合声母判断，见 _final_and_group_from_pinyin。

_ZHI_INITIALS = ("zh", "ch", "sh", "r", "z", "c", "s")


def _strip_tone(syllable: str) -> tuple[str, int]:
    """从带数字声调的拼音中分离出 (无调拼音, 声调 1-5)。

    pypinyin Style.TONE3 形如 'guang1'；轻声没有数字，记为 5。
    """
    if not syllable:
        return "", 5
    tone = 5
    if syllable[-1].isdigit():
        tone = int(syllable[-1])
        syllable = syllable[:-1]
    return syllable, tone


def _final_of(no_tone: str) -> str:
    """从无调拼音里粗略切出韵母（去掉声母）。"""
    initials_2 = ("zh", "ch", "sh")
    initials_1 = ("b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h",
                  "j", "q", "x", "r", "z", "c", "s", "y", "w")
    s = no_tone
    if s[:2] in initials_2:
        s = s[2:]
    elif s[:1] in initials_1:
        s = s[1:]
    # y/w 开头的零声母规整：yu->ü, yi->i, wu->u, ye->ie ...
    return s


def pinyin_to_rhyme(no_tone: str, full_with_initial: str) -> int:
    """无调拼音 -> 韵部编号 (0 表示未知)。"""
    if not no_tone:
        return 0
    # 支部：整体认读 zhi/chi/shi/ri/zi/ci/si
    if full_with_initial in ("zhi", "chi", "shi", "ri", "zi", "ci", "si"):
        return 13
    final = _final_of(no_tone)
    # y/w 零声母归一
    yw_map = {
        "yi": "i", "yin": "in", "ying": "ing", "yu": "v", "yun": "vn",
        "yuan": "van", "yue": "ve", "ya": "ia", "ye": "ie", "yao": "iao",
        "you": "iou", "yan": "ian", "yang": "iang", "yong": "iong",
        "wu": "u", "wa": "ua", "wo": "uo", "wai": "uai", "wei": "uei",
        "wan": "uan", "wen": "uen", "wang": "uang", "weng": "ueng",
    }
    if full_with_initial in yw_map:
        final = yw_map[full_with_initial]
    # ju/qu/xu 中的 u 实为 ü
    if full_with_initial[:1] in ("j", "q", "x"):
        final = final.replace("u", "v", 1) if final.startswith("u") else final
    return _FINAL_TO_GROUP.get(final, 0)


def tone_to_level(tone: int) -> str:
    """声调 -> 平/仄。1、2 平；3、4 仄；轻声(5) 记为 仄(粗略)。"""
    return "平" if tone in (1, 2) else "仄"


# ---------- 基于 pypinyin 构建（仅本机数据准备阶段） ----------

def build_char_prosody(chars: Iterable[str]) -> dict[str, dict]:
    """对一组汉字构建韵律表：char -> {pinyin, tone, level, rhyme, rhyme_name}。

    需要 pypinyin。多音字取首选读音。
    """
    from pypinyin import pinyin, Style

    table: dict[str, dict] = {}
    for ch in chars:
        if not ("一" <= ch <= "鿿"):
            continue
        if ch in table:
            continue
        try:
            tone3 = pinyin(ch, style=Style.TONE3, neutral_tone_with_five=True,
                           errors="ignore")
        except Exception:
            tone3 = []
        if not tone3 or not tone3[0]:
            continue
        syl = tone3[0][0]
        no_tone, tone = _strip_tone(syl)
        rhyme = pinyin_to_rhyme(no_tone, no_tone)
        table[ch] = {
            "pinyin": no_tone,
            "tone": tone,
            "level": tone_to_level(tone),
            "rhyme": rhyme,
            "rhyme_name": RHYME_GROUP_NAMES.get(rhyme, "未知"),
        }
    return table


def save_prosody_table(path: str, table: dict[str, dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "scheme": "中华新韵十四韵",
        "n_groups": N_RHYME_GROUPS,
        "group_names": RHYME_GROUP_NAMES,
        "table": table,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


# ---------- 静态表加载与查询（训练 / 评测阶段，无需 pypinyin） ----------

class ProsodyTable:
    """韵律表查询器（从静态 JSON 加载）。"""

    def __init__(self, table: dict[str, dict]):
        self.table = table

    @classmethod
    def load(cls, path: str) -> "ProsodyTable":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(data["table"])

    def rhyme_of(self, ch: str) -> int:
        info = self.table.get(ch)
        return int(info["rhyme"]) if info else 0

    def level_of(self, ch: str) -> str | None:
        info = self.table.get(ch)
        return info["level"] if info else None

    def tone_of(self, ch: str) -> int | None:
        info = self.table.get(ch)
        return int(info["tone"]) if info else None

    @staticmethod
    def _last_hanzi(s: str) -> str:
        for ch in reversed(s):
            if "一" <= ch <= "鿿":
                return ch
        return ""

    def poem_rhyme_group(self, phrases: list[str]) -> int:
        """由偶数句末字投票决定整首诗的主韵部 (0 表示无法判定)。"""
        ends = []
        for i, p in enumerate(phrases):
            if (i + 1) % 2 == 0:  # 第 2、4、6、8 ... 句
                ch = self._last_hanzi(p)
                if ch:
                    ends.append(ch)
        groups = [self.rhyme_of(ch) for ch in ends]
        groups = [g for g in groups if g > 0]
        if not groups:
            return 0
        return Counter(groups).most_common(1)[0][0]

    def rhyme_consistency(self, phrases: list[str]) -> float:
        """偶数句末字落在同一主韵部的比例 (0-1)。"""
        ends = []
        for i, p in enumerate(phrases):
            if (i + 1) % 2 == 0:
                ch = self._last_hanzi(p)
                if ch:
                    ends.append(ch)
        groups = [self.rhyme_of(ch) for ch in ends if self.rhyme_of(ch) > 0]
        if len(groups) < 2:
            return 0.0
        main = Counter(groups).most_common(1)[0][0]
        return sum(1 for g in groups if g == main) / len(groups)


if __name__ == "__main__":
    demo = "床前明月光疑是地上霜举头望低思故乡春风又绿江南岸何时照我还"
    tbl = build_char_prosody(set(demo))
    for ch in "光霜乡还月":
        info = tbl.get(ch, {})
        print(ch, info)
