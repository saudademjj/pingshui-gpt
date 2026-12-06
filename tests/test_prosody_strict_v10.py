"""v10 P0：平水韵「严口径」出韵判定测试。

严口径相对宽口径的关键差异：
- 韵脚集合纳入首句（若平收/可平）；
- 出韵 = 不存在被所有韵脚共享的平声韵部（公共韵部为空即出韵）；
- 多音字救场设上限（至多一次跨部桥接）。
默认 strict=False 必须保持 v9 历史行为不变。
"""
import unittest

import _support  # noqa: F401
from pingshui import PingshuiTable
import prosody_pingshui as psd
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TBL = PingshuiTable.load(os.path.join(BASE, "data", "v9", "pingshui_table.json"))


class TestStrictOutOfRhyme(unittest.TestCase):
    def test_genuine_poems_not_flagged(self):
        # 真正合律的诗，严口径不应误判出韵
        for g in [
            {"format": "5jj", "text": "白日依山尽，黄河入海流。欲穷千里目，更上一层楼。"},
            {"format": "5lv", "text": "国破山河在，城春草木深。感时花溅泪，恨别鸟惊心。"
                                      "烽火连三月，家书抵万金。白头搔更短，浑欲不胜簪。"},
        ]:
            a = psd.analyze_poem(g, TBL, strict=True)
            self.assertFalse(a["out_of_rhyme"], msg=g["text"][:10])

    def test_hidden_out_of_rhyme_caught(self):
        # 首句「开」(灰韵) 与尾句「师」(支韵) 不同部，宽口径漏判、严口径应判出韵
        g = {"format": "7jj",
             "text": "桃花欲尽日初开，燕子归来旧垒台。一夜东风吹细雨，门前依旧忆君师。"}
        lenient = psd.analyze_poem(g, TBL, strict=False)
        strict = psd.analyze_poem(g, TBL, strict=True)
        self.assertFalse(lenient["out_of_rhyme"])   # 宽口径漏判
        self.assertTrue(strict["out_of_rhyme"])      # 严口径判出韵

    def test_default_is_lenient(self):
        # 不传 strict 时应与 strict=False 完全一致（向后兼容）
        g = {"format": "7jj",
             "text": "桃花欲尽日初开，燕子归来旧垒台。一夜东风吹细雨，门前依旧忆君师。"}
        self.assertEqual(psd.analyze_poem(g, TBL)["out_of_rhyme"],
                         psd.analyze_poem(g, TBL, strict=False)["out_of_rhyme"])

    def test_summarize_strict_flag(self):
        rows = [{"format": "5jj", "text": "白日依山尽，黄河入海流。欲穷千里目，更上一层楼。"}]
        s = psd.summarize("m", rows, TBL, strict=True)
        self.assertTrue(s["strict"])
        self.assertIn("严口径", s["scheme"])


if __name__ == "__main__":
    unittest.main()
