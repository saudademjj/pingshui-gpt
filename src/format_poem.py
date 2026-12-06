"""诗歌排版与格式验证工具

模型直接生成的是单行文本：
    "山中无一径，石上有闲人。静听泉声响，寒闻鸟语频。"

按"。"或"！？"切分为多句，并按"五言/七言"对齐排版：
    山中无一径，石上有闲人。
    静听泉声响，寒闻鸟语频。

格式代码（方案B格式条件生成）—— 以"短句"（逗号/句号之间的片段）为单位：
    5jj = 五言绝句（4 个短句，每句 5 字）
    7jj = 七言绝句（4 个短句，每句 7 字）
    5lv = 五言律诗（8 个短句，每句 5 字）
    7lv = 七言律诗（8 个短句，每句 7 字）
"""
from __future__ import annotations
import re

# 格式规格：(每个短句字数, 短句数)
FORMAT_SPEC = {
    "5jj": (5, 4),
    "7jj": (7, 4),
    "5lv": (5, 8),
    "7lv": (7, 8),
}

# 短句分隔标点（逗号、句号、问号、感叹号、分号、顿号）
_PHRASE_PUNCT = "，,。！？!?；;、"
# 句末标点（用于 pretty 排版断行）
_END_PUNCT = "。！？!?"


def split_phrases(text: str) -> list[str]:
    """按所有标点切分为短句（每个短句不含标点），用于格式验证/分类。

    例："白日依山尽，黄河入海流。" → ["白日依山尽", "黄河入海流"]
    """
    text = text.strip()
    parts = re.split(f"[{_PHRASE_PUNCT}]", text)
    return [p.strip() for p in parts if p.strip()]


def _split_sentences(text: str) -> list[str]:
    """按句末标点切分为整句（含末尾标点），用于 pretty 排版"""
    parts = re.split(r"(?<=[。！？!?])", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _count_chars(sentence: str) -> int:
    """统计汉字数（不含标点）"""
    return sum(1 for ch in sentence if "一" <= ch <= "鿿")


def pretty(text: str, max_line: int = 80) -> str:
    """把单行诗按句号/感叹号/问号切分排版"""
    text = text.strip()
    if not text:
        return ""
    parts = _split_sentences(text)

    out_lines = []
    cur = ""
    for p in parts:
        if len(cur) + len(p) <= max_line:
            cur += p
        else:
            if cur:
                out_lines.append(cur)
            cur = p
    if cur:
        out_lines.append(cur)
    return "\n".join(out_lines)


def validate_format(text: str, fmt: str) -> bool:
    """检查生成文本是否符合指定格式（以短句为单位）。

    Args:
        text: 解码后的诗文（不含 BOS/EOS 和格式前缀）
        fmt:  格式代码，如 "5jj" / "7jj" / "5lv" / "7lv"

    Returns:
        True 表示格式合规
    """
    if fmt not in FORMAT_SPEC:
        return True
    char_per_phrase, n_phrases = FORMAT_SPEC[fmt]
    phrases = split_phrases(text)
    if len(phrases) < n_phrases:
        return False
    # 检查前 n_phrases 个短句的字数
    for p in phrases[:n_phrases]:
        if _count_chars(p) != char_per_phrase:
            return False
    return True


def trim_to_format(text: str, fmt: str) -> str:
    """把生成文本截断到目标短句数（尽力而为）"""
    if fmt not in FORMAT_SPEC:
        return text
    _, n_phrases = FORMAT_SPEC[fmt]
    # 用整句切分以保留标点
    sentences = _split_sentences(text)
    out, cnt = [], 0
    for s in sentences:
        out.append(s)
        cnt += len(split_phrases(s))
        if cnt >= n_phrases:
            break
    return "".join(out)


if __name__ == "__main__":
    sample = "山中无一径，石上有闲人。静听泉声响，寒闻鸟语频。月光随鹤过，云影入僧邻。自是相招住，禅房不闭门。"
    print(pretty(sample))
    print("---")
    print("phrases:", split_phrases(sample))
    print("5lv valid:", validate_format(sample, "5lv"))
    print("7jj valid:", validate_format(sample, "7jj"))
    five = "白日依山尽，黄河入海流。欲穷千里目，更上一层楼。"
    print("5jj valid:", validate_format(five, "5jj"))
