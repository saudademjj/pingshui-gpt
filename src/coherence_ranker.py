"""篇章连贯重排序 (主线 C) —— v9 新增，零训练成本

针对 V9_PLAN 诊断出的「立意拼贴 / 天气-季节-昼夜矛盾 / 用字犯复 / 转折突兀」问题，
对同一 prompt 的多个候选诗打「连贯性分」，择优输出。规则可解释、可复现。

打分维度（分数越高越连贯，区间约 [0,1]）：
  1. 逻辑一致性（互斥词典）：天气/季节/昼夜互斥意象同篇共现且无「过渡词」则扣分。
     例：「雨夜」↔「月明」、「春」↔「秋/雪」、「昼/日」↔「夜/月」。
  2. 用字多样性：全篇重复用字（去标点）越少越好（惩罚「松…松」「秋…秋…秋」）。
  3. 意象集中度：意象词适度聚焦同一主题场景，避免「金玉拼贴」。

设计：
- 纯规则 + 词典，无需模型/训练；词典含「过渡词白名单」（初晴/雨歇/忽/已/渐…），
  命中白名单时不判矛盾，避免误杀「雨过天晴」这类合理转折（V9_PLAN 风险表）。
- 作为生成后处理：generate N 候选 -> rank -> 取 top1；也可独立用于评测「连贯矛盾率」。
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from typing import Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from format_poem import FORMAT_SPEC, split_phrases


# ---------- 互斥词典（同篇共现 = 潜在逻辑矛盾） ----------

# 每组内部互斥；不同组之间不互斥。
MUTEX_GROUPS: list[dict[str, list[str]]] = [
    {   # 昼 / 夜
        "name": "昼夜",
        "昼": ["日照", "白日", "朝阳", "正午", "晌午", "午时", "晴昼"],
        "夜": ["夜", "月明", "明月", "月色", "星", "宵", "更深", "夜半", "月光", "残月", "新月"],
    },
    {   # 晴 / 雨雪（明月/星 视为「晴」的证据：有月有星即天晴）
        "name": "晴雨",
        "晴": ["晴", "日照", "丽日", "朗日", "杲杲", "月明", "明月", "月光", "繁星", "星河"],
        "雨雪": ["雨", "霖", "雪", "霰", "雹"],
    },
    {   # 季节：春 / 秋（同篇并存常见于「伤春悲秋」拼贴）
        "name": "季节",
        "春": ["春风", "春色", "春光", "芳菲", "柳绿", "花开", "莺啼"],
        "秋冬": ["秋风", "秋色", "霜", "雪", "寒蝉", "落叶", "枯", "凋"],
    },
]

# 过渡词白名单：命中则视为「合理转折」，不判矛盾。
TRANSITION_WHITELIST = [
    "初晴", "雨歇", "雨过", "雨晴", "乍晴", "新晴", "忽", "已", "渐", "却",
    "晚晴", "霁", "残", "向晚", "欲", "将", "转", "又",
]

# v10 主线 C：起承转合「转」句的转折信号词（第三句应出现，缺则扣分）。
TURN_SIGNALS = [
    "却", "莫", "谁", "何", "未", "不", "应", "犹", "仍", "空", "唯", "惟",
    "忽", "已", "又", "更", "况", "纵", "若", "如", "似", "疑", "恐", "知",
    "无", "休", "争", "岂", "宁", "曾", "暗", "翻", "顿", "始", "总", "只",
    "可怜", "无端", "为谁", "几度", "万里", "一朝", "此时", "当年", "他年",
]

# v10 主线 C：末句「凭空引入新指称」黑名单（无铺垫且非赠别/闺怨题材时判立意跳脱）。
ABRUPT_REFERENTS = ["君", "卿", "郎", "房", "妾", "侬", "伊", "尔", "汝"]
# 赠别 / 闺怨 / 酬答 / 怀人题材白名单：标题或前文含此类语境时，末句称「君/卿/郎」属正常收束。
ADDRESSED_THEME_SIGNALS = [
    "送", "别", "赠", "寄", "怀", "思", "酬", "答", "呈", "留别", "饯",
    "闺", "怨", "情", "恋", "忆", "梦", "相思", "故人", "友人", "美人",
    "佳人", "良人", "离", "夫", "妻", "客", "同行",
]


def _hanzi_only(text: str) -> str:
    return "".join(c for c in text if "一" <= c <= "鿿")


@dataclass
class CoherenceResult:
    score: float
    conflicts: list[str] = field(default_factory=list)
    dup_char_rate: float = 0.0
    diversity: float = 1.0
    has_transition: bool = False
    # v10 主线 C 新增维度（默认值保证旧调用/旧断言不受影响）
    semantic_parallel: bool = False          # 是否检出合掌（同义场对仗位重复）
    parallel_hits: list[str] = field(default_factory=list)
    ood_bigram_rate: float = 0.0             # 雅俗 OOD：未见相邻字组比例
    qcjh_score: float = 1.0                  # 起承转合得分 [0,1]
    title_relevance: float = 1.0            # 标题相关度 [0,1]（无标题/无模型时为 1）
    abrupt_referent: bool = False           # 末句凭空引入新指称

    @property
    def has_conflict(self) -> bool:
        return len(self.conflicts) > 0


class CoherenceRanker:
    def __init__(self,
                 w_conflict: float = 0.5,
                 w_diversity: float = 0.3,
                 w_dup: float = 0.2):
        self.w_conflict = w_conflict
        self.w_diversity = w_diversity
        self.w_dup = w_dup

    # ---- 逻辑一致性 ----
    def detect_conflicts(self, text: str) -> tuple[list[str], bool]:
        has_transition = any(w in text for w in TRANSITION_WHITELIST)
        conflicts: list[str] = []
        for group in MUTEX_GROUPS:
            present = []
            for label, words in group.items():
                if label == "name":
                    continue
                if any(w in text for w in words):
                    present.append(label)
            if len(present) >= 2 and not has_transition:
                conflicts.append(f"{group['name']}:{'/'.join(present)}")
        return conflicts, has_transition

    # ---- 用字多样性 ----
    def char_stats(self, text: str) -> tuple[float, float]:
        chars = _hanzi_only(text)
        if not chars:
            return 0.0, 1.0
        uniq = len(set(chars))
        dup_rate = 1.0 - uniq / len(chars)
        diversity = uniq / len(chars)
        return dup_rate, diversity

    def score(self, text: str) -> CoherenceResult:
        conflicts, has_trans = self.detect_conflicts(text)
        dup_rate, diversity = self.char_stats(text)
        # 矛盾分：每个矛盾扣一档
        conflict_pen = min(1.0, 0.5 * len(conflicts))
        s = (self.w_conflict * (1.0 - conflict_pen)
             + self.w_diversity * diversity
             + self.w_dup * (1.0 - dup_rate))
        return CoherenceResult(
            score=round(s, 4), conflicts=conflicts,
            dup_char_rate=round(dup_rate, 4), diversity=round(diversity, 4),
            has_transition=has_trans,
        )

    def rank(self, candidates: list[str]) -> list[tuple[int, str, CoherenceResult]]:
        """返回按连贯分降序排序的 (原始索引, 文本, 结果) 列表。"""
        scored = [(i, c, self.score(c)) for i, c in enumerate(candidates)]
        scored.sort(key=lambda t: t[2].score, reverse=True)
        return scored

    def best(self, candidates: list[str]) -> tuple[str, CoherenceResult]:
        ranked = self.rank(candidates)
        return (ranked[0][1], ranked[0][2]) if ranked else ("", CoherenceResult(0.0))


# ============================================================================
# v10 主线 C：多维重排序升级
#   在 CoherenceRanker（矛盾 + 多样性）基础上叠加：
#   1) 合掌检测（同义场对仗位重复 + 可选自嵌入句相似度）
#   2) 雅俗 OOD-bigram（候选相邻字组在真实语料的覆盖率）
#   3) 起承转合启发式（转句转折信号 + 末句凭空新指称）
#   4) 标题相关度（可选，需句向量/嵌入函数）
#   全部可解释、零训练；资产（同义场词典 / 雅词 n-gram）由数据导出。
# ============================================================================

def _load_json(path: Optional[str]) -> Optional[dict]:
    if path and os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


# 对仗位（0-based 句序号对）：绝句 三/四句对（idx 2,3）；律诗 颔联(2,3)、颈联(4,5)。
PARALLEL_PAIRS = {
    "5jj": [(2, 3)],
    "7jj": [(2, 3)],
    "5lv": [(2, 3), (4, 5)],
    "7lv": [(2, 3), (4, 5)],
}


class MultiDimRanker(CoherenceRanker):
    """v10 多维连贯重排序器。向后兼容 CoherenceRanker（不传资产时退化为其行为 + 默认权重）。

    权重（默认）：矛盾 / 多样性 / 重字 / 合掌 / 雅俗OOD / 起承转合 / 标题相关。
    embed_fn：可选 callable(text)->句向量列表（每句一个向量），用于自嵌入合掌与标题相关度；
    不提供则这两项退化为规则版（合掌仅用同义场；标题相关度恒为 1）。
    """

    def __init__(self,
                 w_conflict: float = 0.28,
                 w_diversity: float = 0.12,
                 w_dup: float = 0.10,
                 w_parallel: float = 0.18,
                 w_ood: float = 0.12,
                 w_qcjh: float = 0.12,
                 w_title: float = 0.08,
                 synonym_path: str = "data/v10/synonym_fields.json",
                 ngram_path: str = "data/v10/diction_ngram.json",
                 embed_fn=None,
                 self_sim_tau: float = 0.92):
        super().__init__(w_conflict=w_conflict, w_diversity=w_diversity, w_dup=w_dup)
        self.w_parallel = w_parallel
        self.w_ood = w_ood
        self.w_qcjh = w_qcjh
        self.w_title = w_title
        self.embed_fn = embed_fn
        self.self_sim_tau = self_sim_tau

        base = os.path.dirname(_HERE)
        syn = _load_json(synonym_path if os.path.isabs(synonym_path)
                         else os.path.join(base, synonym_path))
        self.fields: list[set[str]] = []
        self.field_names: list[str] = []
        if syn:
            for fobj in syn.get("fields", []):
                self.fields.append(set(fobj["words"]))
                self.field_names.append(fobj["name"])
        ng = _load_json(ngram_path if os.path.isabs(ngram_path)
                        else os.path.join(base, ngram_path))
        self.bigrams: set[str] = set(ng["bigrams"].keys()) if ng else set()

    # ---- 合掌检测 ----
    def _char_field(self, ch: str) -> int:
        for i, fs in enumerate(self.fields):
            if ch in fs:
                return i
        return -1

    def detect_parallelism(self, phrases: list[str], fmt: str) -> list[str]:
        """对仗联同位字若落入同一语义场（或整字相同），记一处合掌信号。

        只罚「语义重复」，不罚「结构对称」：要求**同位**命中同场才算，
        且某联同位命中 >= 2 处才判该联合掌（避免误杀正常对仗）。
        """
        hits: list[str] = []
        pairs = PARALLEL_PAIRS.get(fmt, [])
        for a, b in pairs:
            if a >= len(phrases) or b >= len(phrases):
                continue
            ca = _hanzi_only(phrases[a])
            cb = _hanzi_only(phrases[b])
            L = min(len(ca), len(cb))
            pair_hits: list[str] = []
            for k in range(L):
                fa = self._char_field(ca[k])
                if fa >= 0 and fa == self._char_field(cb[k]):
                    pair_hits.append(f"{self.field_names[fa]}@{a+1}-{b+1}:{ca[k]}/{cb[k]}")
            # 同义场同位命中 >=2 处即判该联合掌
            if len(pair_hits) >= 2:
                hits.extend(pair_hits)
        return hits

    def _self_sim_parallel(self, phrases: list[str]) -> bool:
        """自嵌入句相似度合掌：同首任意两句句向量余弦 > tau 即判合掌。"""
        if self.embed_fn is None:
            return False
        vecs = self.embed_fn(phrases)
        if not vecs or len(vecs) < 2:
            return False
        import math
        def cos(u, v):
            du = math.sqrt(sum(x * x for x in u)) or 1e-9
            dv = math.sqrt(sum(x * x for x in v)) or 1e-9
            return sum(a * b for a, b in zip(u, v)) / (du * dv)
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                if cos(vecs[i], vecs[j]) > self.self_sim_tau:
                    return True
        return False

    # ---- 雅俗 OOD-bigram ----
    def ood_bigram_rate(self, text: str) -> float:
        """未在真实语料出现的相邻汉字组比例（跨标点不连）。无 n-gram 表时返回 0。"""
        if not self.bigrams:
            return 0.0
        total = ood = 0
        runs, cur = [], []
        for ch in text:
            if "一" <= ch <= "鿿":
                cur.append(ch)
            else:
                if cur:
                    runs.append("".join(cur)); cur = []
        if cur:
            runs.append("".join(cur))
        for run in runs:
            for a, b in zip(run, run[1:]):
                total += 1
                if (a + b) not in self.bigrams:
                    ood += 1
        return ood / total if total else 0.0

    # ---- 起承转合 ----
    def qcjh(self, phrases: list[str], title: str = "") -> tuple[float, bool]:
        """起承转合启发式得分 [0,1] 与「末句凭空新指称」标记。

        - 转：第三句（idx 2，绝句）或转折联首句应含转折信号词；缺则扣分。
        - 合：末句凭空引入 ABRUPT_REFERENTS（君/卿/郎/房…）且标题/前文均无铺垫与赠别闺怨语境 → 扣分。
        """
        if len(phrases) < 4:
            return 1.0, False
        score = 1.0
        # 转句索引：绝句第 3 句(idx2)；律诗取颈联首句(idx4) 与第 3 句任一含转折即可
        turn_idx = [2] if len(phrases) == 4 else [2, 4]
        has_turn = any(any(sig in phrases[i] for sig in TURN_SIGNALS)
                       for i in turn_idx if i < len(phrases))
        if not has_turn:
            score -= 0.4
        # 合：末句新指称无铺垫（若标题或前文已现赠别/闺怨/怀人语境，则不误杀）
        last = phrases[-1]
        body_before = "".join(phrases[:-1])
        context_before = f"{title}{body_before}"
        has_addressed_theme = any(sig in context_before for sig in ADDRESSED_THEME_SIGNALS)
        abrupt = False
        if not has_addressed_theme:
            for ref in ABRUPT_REFERENTS:
                if ref in last and ref not in context_before:
                    abrupt = True
                    break
        if abrupt:
            score -= 0.4
        return max(0.0, score), abrupt

    # ---- 标题相关度 ----
    def title_relevance(self, phrases: list[str], title: str) -> float:
        """末句与标题主题的句向量相关度（需 embed_fn）。无则恒为 1。"""
        if self.embed_fn is None or not title:
            return 1.0
        import math
        tv = self.embed_fn([title])
        bv = self.embed_fn(phrases)
        if not tv or not bv:
            return 1.0
        def cos(u, v):
            du = math.sqrt(sum(x * x for x in u)) or 1e-9
            dv = math.sqrt(sum(x * x for x in v)) or 1e-9
            return sum(a * b for a, b in zip(u, v)) / (du * dv)
        centroid = [sum(col) / len(bv) for col in zip(*bv)]
        # 末句与质心都应贴近标题；取末句相关度（直击末句跳脱）
        rel_last = (cos(tv[0], bv[-1]) + 1) / 2  # 映射到 [0,1]
        rel_cent = (cos(tv[0], centroid) + 1) / 2
        return 0.5 * rel_last + 0.5 * rel_cent

    def score_full(self, text: str, fmt: str = "", title: str = "") -> CoherenceResult:
        base = super().score(text)
        phrases = split_phrases(text)

        par_hits = self.detect_parallelism(phrases, fmt) if fmt else []
        sem_parallel = bool(par_hits) or self._self_sim_parallel(phrases)
        ood = self.ood_bigram_rate(text)
        qcjh_s, abrupt = self.qcjh(phrases, title=title)
        title_rel = self.title_relevance(phrases, title)

        conflict_pen = min(1.0, 0.5 * len(base.conflicts))
        s = (self.w_conflict * (1.0 - conflict_pen)
             + self.w_diversity * base.diversity
             + self.w_dup * (1.0 - base.dup_char_rate)
             + self.w_parallel * (0.0 if sem_parallel else 1.0)
             + self.w_ood * (1.0 - min(1.0, ood * 2.0))
             + self.w_qcjh * qcjh_s
             + self.w_title * title_rel)
        return CoherenceResult(
            score=round(s, 4), conflicts=base.conflicts,
            dup_char_rate=base.dup_char_rate, diversity=base.diversity,
            has_transition=base.has_transition,
            semantic_parallel=sem_parallel, parallel_hits=par_hits,
            ood_bigram_rate=round(ood, 4), qcjh_score=round(qcjh_s, 4),
            title_relevance=round(title_rel, 4), abrupt_referent=abrupt,
        )

    def rank_full(self, candidates: list[str], fmt: str = "", title: str = ""):
        scored = [(i, c, self.score_full(c, fmt, title)) for i, c in enumerate(candidates)]
        scored.sort(key=lambda t: t[2].score, reverse=True)
        return scored

    def best_full(self, candidates: list[str], fmt: str = "", title: str = ""):
        ranked = self.rank_full(candidates, fmt, title)
        return (ranked[0][1], ranked[0][2]) if ranked else ("", CoherenceResult(0.0))


if __name__ == "__main__":
    ranker = CoherenceRanker()
    demos = [
        "松风雨夜入松关，月明千里照孤山。",          # 雨夜↔月明 矛盾 + 重「松」
        "雨过天晴云破处，月明初上海门山。",          # 有过渡词「雨过/初」不判矛盾
        "春风吹柳绿，江上一帆轻。远客思归路，孤云入晚晴。",  # 连贯、用字多样
        "秋风吹落叶，春色满园林。",                  # 季节矛盾(无过渡)
    ]
    for d in demos:
        r = ranker.score(d)
        print(f"score={r.score:.3f} conflict={r.conflicts} dup={r.dup_char_rate:.2f} | {d}")
    print("\n--- rank ---")
    for idx, text, r in ranker.rank(demos):
        print(f"[{idx}] {r.score:.3f} {text}")

    print("\n=== v10 MultiDimRanker ===")
    mr = MultiDimRanker()
    print(f"加载同义场 {len(mr.fields)} 个 | 雅词 bigram {len(mr.bigrams):,}")
    v10_demos = [
        # P2 合掌：颔联同位「愁/恨」「看/望」「孤/独」「远/遥」反复说同一意思
        ("5lv", "江楼独倚晚，望断水云间。愁看孤雁远，恨望独云还。"
                "客心随逝水，归梦绕家山。何处堪惆怅，斜阳满旧关。"),
        # P3 末句跳脱：凭空引入「君房」
        ("7jj", "空山新雨后，天气晚来秋。明月松间照，何意入君房。"),
        # 正常工稳对仗（不应误判合掌）
        ("5lv", "空山新雨后，天气晚来秋。明月松间照，清泉石上流。"
                "竹喧归浣女，莲动下渔舟。随意春芳歇，王孙自可留。"),
    ]
    for fmt, d in v10_demos:
        r = mr.score_full(d, fmt=fmt)
        print(f"[{fmt}] score={r.score:.3f} 合掌={r.semantic_parallel} hits={r.parallel_hits[:3]} "
              f"OOD={r.ood_bigram_rate:.2f} 起承转合={r.qcjh_score:.2f} 跳脱={r.abrupt_referent}")
