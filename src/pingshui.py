"""平水韵韵律表 (Pingshui rhyme table) —— v9 新增

为什么 v9 要从《中华新韵》换成《平水韵》？
- 本项目语料（唐诗宋词）本就按《平水韵》创作。用普通话读音的《中华新韵》
  去判平仄/押韵，会把大量「入声字」（白/国/竹/石/月/出/一/不…）误判为平声，
  并因古今音变（东/冬分部、支/微/齐分合等）产生大量「假出韵」。
- 实测：用新韵口径，真实语料近体诗「完全合律率」仅 45.5%、出韵率高达 17–33%，
  这并非诗本身的问题，而是「尺子」不对。
- 《平水韵》含入声、且天然以「一字多韵部」记录多音字，是评近体诗格律的正确口径。

设计（沿用 v8 prosody.py 的「本机建表→冻结 JSON→只读」范式）：
- 离线读取 data/v9/raw/Pingshui_Rhyme.json（MIT，公有领域韵书内容），
  归并为 char -> {平仄集合, 声调类型集合, 平声韵部列表, 全部韵部列表}。
- 固化为 data/v9/pingshui_table.json；训练/评测只读静态表，无需联网。
- 关键：一个字可同时属「平」与「仄」（多音字，如 看/听/望/重/过），
  本表如实保留这一信息——格律检测时多音字在对应位置视为「可平可仄」，
  从而大幅降低《中华新韵》单一读音造成的误判。

平水韵声部与韵部：
- 上平声部 15 韵（一东…十五删）、下平声部 15 韵（一先…十五咸）：合计 30 平声韵部，
  近体诗押韵即押其一（编号 1–30）。
- 上声/去声/入声：仄声，用于平仄判定（不参与平声韵脚匹配）。
"""
from __future__ import annotations

import json
import os
from collections import Counter
from typing import Iterable, Optional


# ---------- 平声韵部编号（1-30）：上平 1-15，下平 16-30 ----------

PING_SECTIONS = ("上平声部", "下平声部")
ZE_SECTIONS = ("上声部", "去声部", "入声部")

SECTION_TO_LEVEL = {
    "上平声部": "平",
    "下平声部": "平",
    "上声部": "仄",
    "去声部": "仄",
    "入声部": "仄",
}
SECTION_TO_TONE = {
    "上平声部": "平",
    "下平声部": "平",
    "上声部": "上",
    "去声部": "去",
    "入声部": "入",
}


def _is_hanzi(ch: str) -> bool:
    return "一" <= ch <= "鿿"


# ---------- 离线构建（仅本机数据准备阶段需要原始 JSON） ----------

def build_pingshui_table(raw: dict) -> dict:
    """把原始平水韵 JSON 归并为 char -> 韵律信息。

    raw 结构：{声部: {韵部名: [字, ...]}}。
    输出每字：
        levels:        ["平"] / ["仄"] / ["平","仄"]（多音字）
        tones:         声调类型集合，取自 平/上/去/入
        ping_groups:   该字所属「平声韵部」编号列表（1-30，可空）
        ping_group_names: 对应韵部名
        groups:        全部韵部条目 [{"section","name","level","ping_id"}]
    """
    # 先给 30 个平声韵部编号
    ping_group_id: dict[str, int] = {}
    pid = 0
    for sec in PING_SECTIONS:
        for gname in raw.get(sec, {}):
            pid += 1
            ping_group_id[f"{sec}/{gname}"] = pid

    table: dict[str, dict] = {}
    for sec, groups in raw.items():
        level = SECTION_TO_LEVEL.get(sec)
        tone = SECTION_TO_TONE.get(sec)
        if level is None:
            continue
        for gname, chars in groups.items():
            ping_id = ping_group_id.get(f"{sec}/{gname}", 0) if level == "平" else 0
            for ch in chars:
                if not ch or not _is_hanzi(ch):
                    continue
                entry = table.setdefault(ch, {
                    "levels": [], "tones": [], "ping_groups": [],
                    "ping_group_names": [], "groups": [],
                })
                if level not in entry["levels"]:
                    entry["levels"].append(level)
                if tone not in entry["tones"]:
                    entry["tones"].append(tone)
                if ping_id and ping_id not in entry["ping_groups"]:
                    entry["ping_groups"].append(ping_id)
                    entry["ping_group_names"].append(gname)
                entry["groups"].append({
                    "section": sec, "name": gname,
                    "level": level, "ping_id": ping_id,
                })
    return table


def build_ping_group_names(raw: dict) -> dict[int, str]:
    names: dict[int, str] = {}
    pid = 0
    for sec in PING_SECTIONS:
        for gname in raw.get(sec, {}):
            pid += 1
            names[pid] = gname
    return names


def save_pingshui_table(path: str, table: dict, ping_group_names: dict[int, str],
                        source: str = "") -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "scheme": "平水韵（含入声，多音字保留多韵部）",
        "source": source,
        "n_ping_groups": 30,
        "ping_group_names": {str(k): v for k, v in ping_group_names.items()},
        "n_chars": len(table),
        "table": table,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


# ---------- 静态表加载与查询（训练 / 评测阶段，无需原始 JSON） ----------

class PingshuiTable:
    """平水韵查询器。与 prosody.ProsodyTable 接口尽量兼容，但如实暴露「多音字」。

    关键差异（相对中华新韵 ProsodyTable）：
    - level_of 返回单一「主平仄」（多音字优先返回 None 之外的确定值需谨慎，
      因此另提供 levels_of 返回集合、can_be_ping/can_be_ze 做格律判定）。
    - rhyme_of 返回「主平声韵部」（多音字取第一个平声韵部；无平声读音返回 0），
      并提供 ping_groups_of 返回全部平声韵部用于「邻韵/可判」判定。
    """

    def __init__(self, table: dict, ping_group_names: Optional[dict] = None):
        self.table = table
        self.ping_group_names = ping_group_names or {}

    @classmethod
    def load(cls, path: str) -> "PingshuiTable":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        names = {int(k): v for k, v in data.get("ping_group_names", {}).items()}
        return cls(data["table"], names)

    # ---- 平仄 ----
    def levels_of(self, ch: str) -> list[str]:
        info = self.table.get(ch)
        return list(info["levels"]) if info else []

    def can_be_ping(self, ch: str) -> bool:
        return "平" in self.levels_of(ch)

    def can_be_ze(self, ch: str) -> bool:
        return "仄" in self.levels_of(ch)

    def is_ambiguous(self, ch: str) -> bool:
        """多音字：既可平又可仄。"""
        lv = self.levels_of(ch)
        return "平" in lv and "仄" in lv

    def level_of(self, ch: str) -> Optional[str]:
        """主平仄：唯一读音直接返回；多音字返回 '兼'；未知返回 None。

        注意：格律检测请优先用 can_be_ping / can_be_ze 做「可满足」判定，
        而不是用本方法做等值比较，以正确处理多音字。
        """
        lv = self.levels_of(ch)
        if not lv:
            return None
        if len(lv) == 1:
            return lv[0]
        return "兼"

    def tones_of(self, ch: str) -> list[str]:
        info = self.table.get(ch)
        return list(info["tones"]) if info else []

    def has_rush(self, ch: str) -> bool:
        """是否为入声字（古仄，今多读平）。"""
        return "入" in self.tones_of(ch)

    # ---- 平声韵部 ----
    def ping_groups_of(self, ch: str) -> list[int]:
        info = self.table.get(ch)
        return list(info["ping_groups"]) if info else []

    def rhyme_of(self, ch: str) -> int:
        """主平声韵部编号（1-30）；无平声读音返回 0。"""
        pg = self.ping_groups_of(ch)
        return pg[0] if pg else 0

    def group_name(self, gid: int) -> str:
        return self.ping_group_names.get(gid, self.ping_group_names.get(str(gid), "未知"))

    # ---- 整首诗韵部判定（兼容 ProsodyTable 接口） ----
    @staticmethod
    def _last_hanzi(s: str) -> str:
        for ch in reversed(s):
            if _is_hanzi(ch):
                return ch
        return ""

    def poem_rhyme_group(self, phrases: list[str]) -> int:
        """由偶数句末字「平声韵部」投票决定主韵部（0=无法判定）。

        多音字：把它的每个平声韵部都计入候选，最后取众数；这样「过」(歌/箇)
        这类字不会因主读音偶然落在错误韵部而误伤。
        """
        votes: list[int] = []
        for i, p in enumerate(phrases):
            if (i + 1) % 2 == 0:
                ch = self._last_hanzi(p)
                if ch:
                    votes.extend(self.ping_groups_of(ch))
        votes = [g for g in votes if g > 0]
        if not votes:
            return 0
        return Counter(votes).most_common(1)[0][0]

    def tone_pattern(self, phrases: list[str]) -> int:
        """判定近体诗平仄谱（主线 A）。返回 1-5：
            1 平起入韵  2 平起不入韵  3 仄起入韵  4 仄起不入韵  5 自由/未定

        判据（《平水韵》平仄，多音字按确定平仄；不确定时回退到「自由」）：
        - 起式：看首句第二字平仄（二字定起式，最稳健的判据）。
        - 入韵：看首句末字是否为平声（平收=首句入韵）。
        多音字在关键位置无法确定平仄时，归为「自由」类，避免错误标注污染训练。
        """
        if not phrases:
            return 5
        first = [c for c in phrases[0] if _is_hanzi(c)]
        if len(first) < 2:
            return 5
        second = first[1]
        last = first[-1]
        lv2 = self.levels_of(second)
        lv_last = self.levels_of(last)
        if not lv2 or not lv_last:
            return 5
        # 起式：第二字确定平仄；多音字取「是否可平」需唯一，否则判自由
        if len(lv2) == 1:
            qi_ping = (lv2[0] == "平")
        else:
            return 5
        # 入韵：首句末字平收即入韵；多音字「可平」即按入韵（古人择平读入韵）
        ru_yun = ("平" in lv_last)
        if qi_ping:
            return 1 if ru_yun else 2
        else:
            return 3 if ru_yun else 4


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    raw_path = os.path.join(here, "..", "data", "v9", "raw", "Pingshui_Rhyme.json")
    out_path = os.path.join(here, "..", "data", "v9", "pingshui_table.json")
    with open(raw_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    table = build_pingshui_table(raw)
    names = build_ping_group_names(raw)
    save_pingshui_table(out_path, table, names,
                        source="charlesix59/chinese_word_rhyme (MIT) data/Pingshui_Rhyme.json")
    print(f"[ok] pingshui table: {len(table):,} chars -> {out_path}")
    # 抽查几个入声/多音字
    tbl = PingshuiTable(table, names)
    for ch in "白国竹月看望过东风寒":
        print(ch, "levels=", tbl.levels_of(ch), "入=", tbl.has_rush(ch),
              "平韵部=", [tbl.group_name(g) for g in tbl.ping_groups_of(ch)])
