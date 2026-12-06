"""可复用的押韵检测模块（修复 eval_quality.check_rhyme 的两处缺陷）。

背景：旧的 `eval_quality.check_rhyme` 有两个已复现的 bug——
1. 它先按句号"。"把诗切成"整句"再取偶数句末字。绝句被渲染成
   `句1，句2。句3，句4。`，只有 2 个整句、偶数位仅剩 1 个韵脚，
   触发 `len(even_ends) < 2` 直接返回 False，导致 5jj/7jj 押韵率恒为 0。
2. 内置 `_RHYME_GROUPS` 是一张稀疏的手写《平水韵》近似表，常见韵脚
   （门/频 等）未收录，落入"未知韵"被丢弃，工整押韵的律诗被误判。

本模块改为：
- 以"短句"（逗号/句号切分，复用 format_poem.split_phrases）为单位取韵脚；
- 用 `data/v8/prosody_table.json`（中华新韵十四韵，覆盖率 99.99%）查韵组；
- 绝句取第 2、4 短句末字，律诗取第 2、4、6、8 短句末字；
- 同韵组判定 + 明确的"不可判定"语义（韵脚不足 / 全未知字 / 空文本）；
- 押韵率 = 押韵样本数 / **可判定**样本数（不再把不可判定混入分母）。

设计为独立模块（Requirement 6）：可被任何脚本导入复用，并复用
`format_poem` 的短句切分与 FORMAT_SPEC，不重复定义格式规格；同时通过
`ProsodyLoader` 暴露 tone/level/rhyme，为后续平仄/格律检测预留同一数据源。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
import sys

if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from format_poem import FORMAT_SPEC, split_phrases
from prosody import RHYME_GROUP_NAMES, ProsodyTable

# 有效韵组编号范围（中华新韵十四韵；0 表示未知）
VALID_RHYME_MIN = 1
VALID_RHYME_MAX = 14

# 不可判定原因类别（Requirement 4.4）
REASON_OK = "ok"
REASON_INSUFFICIENT = "insufficient_feet"   # 可用韵脚位置不足 / 有效韵脚 < 2
REASON_ALL_UNKNOWN = "all_unknown"          # 韵脚均为未收录字
REASON_EMPTY = "empty"                      # 短句切分后为空


def _is_hanzi(ch: str) -> bool:
    return "一" <= ch <= "鿿"


def _last_hanzi(s: str) -> str:
    """取一个短句中最后一个汉字（末尾若是标点/字母则向前找）。"""
    for ch in reversed(s):
        if _is_hanzi(ch):
            return ch
    return ""


class ProsodyLoader:
    """加载并解析韵律表，对外提供单字韵律查询（Requirement 1 / 6.3）。

    韵组 ID 0 表示未知；仅 1..14 视为有效韵组。
    同时暴露 tone / level，便于后续平仄/格律检测复用同一数据源。
    """

    def __init__(self, table: ProsodyTable):
        self._table = table

    @classmethod
    def load(cls, path: str) -> "ProsodyLoader":
        if not path or not os.path.isfile(path):
            raise FileNotFoundError(f"韵律表文件不存在: {path}")
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            table = ProsodyTable(data["table"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
            raise ValueError(f"韵律表无法解析为有效 JSON: {path} ({e})") from e
        return cls(table)

    @property
    def table(self) -> ProsodyTable:
        return self._table

    def rhyme_group(self, ch: str) -> int:
        """返回单字韵组 ID；不在表中或字段非 1..14 时返回 0（未知）。"""
        g = self._table.rhyme_of(ch)
        return g if VALID_RHYME_MIN <= g <= VALID_RHYME_MAX else 0

    @staticmethod
    def is_valid_group(group: int) -> bool:
        return VALID_RHYME_MIN <= group <= VALID_RHYME_MAX

    @staticmethod
    def group_name(group: int) -> str:
        return RHYME_GROUP_NAMES.get(group, "未知")

    def level_of(self, ch: str) -> Optional[str]:
        return self._table.level_of(ch)

    def tone_of(self, ch: str) -> Optional[int]:
        return self._table.tone_of(ch)


@dataclass
class RhymeFoot:
    """一个韵脚（参与押韵判定的短句末字）。"""
    phrase_pos: int        # 1-based 短句序号（2/4/6/8...）
    char: str
    group: int             # 韵组 ID（0=未知）
    group_name: str


@dataclass
class RhymeResult:
    """单首诗的押韵判定结果（含诊断信息，Requirement 3.5 / 4.4）。"""
    rhymed: bool           # 仅当 decidable=True 时有意义
    decidable: bool
    reason: str            # REASON_OK / INSUFFICIENT / ALL_UNKNOWN / EMPTY
    main_group: int        # 多数有效韵脚所属韵组（0=无）
    feet: list[RhymeFoot] = field(default_factory=list)

    def to_diag(self) -> dict:
        """精简诊断字典，便于写入 Quality_Report 的每首样本。"""
        return {
            "decidable": self.decidable,
            "reason": self.reason,
            "main_group": self.main_group,
            "main_group_name": ProsodyLoader.group_name(self.main_group),
            "feet": [
                {"pos": f.phrase_pos, "char": f.char,
                 "group": f.group, "group_name": f.group_name}
                for f in self.feet
            ],
        }


class RhymeDetector:
    """按"短句"提取韵脚并基于同韵组判定押韵（Requirement 2/3/4）。"""

    def __init__(self, loader: ProsodyLoader):
        self.loader = loader

    @staticmethod
    def foot_positions(fmt: Optional[str]) -> Optional[list[int]]:
        """目标韵脚位置（1-based）。

        5jj/7jj -> [2, 4]；5lv/7lv -> [2, 4, 6, 8]。
        fmt 为 None 或未知时返回 None，表示"用所有偶数位短句"的通用模式
        （兼容 v5 无格式 token 的旧模型）。
        """
        if fmt in FORMAT_SPEC:
            n_phrases = FORMAT_SPEC[fmt][1]
            return list(range(2, n_phrases + 1, 2))
        return None

    def extract_feet(self, text: str, fmt: Optional[str] = None) -> tuple[list[RhymeFoot], bool]:
        """提取韵脚，返回 (韵脚列表, 韵脚位置是否不足)。

        Requirement 2.4：短句末尾若非汉字，取该短句最后一个汉字。
        Requirement 2.5：可用短句数少于目标位置数时，仅提取实际存在的韵脚
        并标记"位置不足"。
        """
        phrases = split_phrases(text)
        target = self.foot_positions(fmt)
        if target is None:
            # 通用模式：所有偶数位短句（1-based 偶数 = 0-based 奇数）
            target = list(range(2, len(phrases) + 1, 2))
        feet: list[RhymeFoot] = []
        insufficient = False
        for pos in target:
            idx = pos - 1
            if idx >= len(phrases):
                insufficient = True
                continue
            ch = _last_hanzi(phrases[idx])
            if not ch:
                continue
            g = self.loader.rhyme_group(ch)
            feet.append(RhymeFoot(pos, ch, g, ProsodyLoader.group_name(g)))
        return feet, insufficient

    def detect(self, text: str, fmt: Optional[str] = None) -> RhymeResult:
        """判定单首诗是否押韵。"""
        if not split_phrases(text):
            return RhymeResult(False, decidable=False, reason=REASON_EMPTY,
                               main_group=0, feet=[])

        feet, insufficient = self.extract_feet(text, fmt)
        valid = [f for f in feet if self.loader.is_valid_group(f.group)]

        if len(valid) < 2:
            # 区分"全是未知字"与"韵脚位置本身不足"
            if feet and all(not self.loader.is_valid_group(f.group) for f in feet):
                reason = REASON_ALL_UNKNOWN
            else:
                reason = REASON_INSUFFICIENT if insufficient or len(feet) < 2 else REASON_ALL_UNKNOWN
            return RhymeResult(False, decidable=False, reason=reason,
                               main_group=0, feet=feet)

        groups = [f.group for f in valid]
        # 多数韵组
        main_group = max(set(groups), key=groups.count)
        rhymed = len(set(groups)) == 1
        return RhymeResult(rhymed, decidable=True, reason=REASON_OK,
                           main_group=main_group, feet=feet)


def aggregate_rhyme(results: list[RhymeResult]) -> dict:
    """把多首诗的判定结果汇总为押韵率指标。

    Rhyme_Rate = 押韵样本数 / **可判定**样本数（Requirement 5.2）。
    """
    decidable = [r for r in results if r.decidable]
    rhymed = [r for r in decidable if r.rhymed]
    return {
        "rhyme_rate": (len(rhymed) / len(decidable)) if decidable else None,
        "n_total": len(results),
        "n_decidable": len(decidable),
        "n_undecidable": len(results) - len(decidable),
        "n_rhymed": len(rhymed),
    }


__all__ = [
    "ProsodyLoader",
    "RhymeDetector",
    "RhymeFoot",
    "RhymeResult",
    "aggregate_rhyme",
    "REASON_OK",
    "REASON_INSUFFICIENT",
    "REASON_ALL_UNKNOWN",
    "REASON_EMPTY",
]


if __name__ == "__main__":
    loader = ProsodyLoader.load(os.path.join(_HERE, "..", "data", "v8", "prosody_table.json"))
    det = RhymeDetector(loader)
    demos = [
        ("5jj", "春风吹柳絮，秋色动庭槐。愁绝人家路，青春草一条。"),
        ("5jj", "白日依山尽，黄河入海流。欲穷千里目，更上一层楼。"),
        ("5lv", "国破山河在，城春草木深。感时花溅泪，恨别鸟惊心。"
                "烽火连三月，家书抵万金。白头搔更短，浑欲不胜簪。"),
    ]
    for fmt, t in demos:
        r = det.detect(t, fmt)
        print(fmt, "rhymed=", r.rhymed, "decidable=", r.decidable, "reason=", r.reason,
              "feet=", [(f.char, f.group_name) for f in r.feet])
