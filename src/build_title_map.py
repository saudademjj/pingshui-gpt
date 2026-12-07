"""主线 D：从 chinese-poetry 原始数据还原诗题，构建 text -> title 映射。

背景：v6 起语料只保留了正文（{id,fmt,text}），丢失了诗题。v9 主线 D 需要
标题作为「主题软提示」约束全篇语义中心。本脚本：
  1. 下载/缓存 chinese-poetry 原始 JSON（全唐诗 + 宋词，MIT，公有领域）；
  2. 复现 prepare_data.py 的正文规整（去注释 + 繁简转换），得到与语料一致的 text；
  3. 以规整后的 text 为 key，映射到清洗后的诗题；
  4. 写出 data/v9/title_map.json，并报告对现有语料的覆盖率。

注意：原语料对低频字做过 □ 占位替换，含 □ 的诗无法精确匹配标题（占少数），
这些诗标题留空、退化为无标题——标题是软提示，不要求 100% 覆盖。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

_HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(_HERE)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

RAW_DIR = os.path.join(BASE, "data", "v9", "raw", "chinese_poetry")
GH_BASE = "https://raw.githubusercontent.com/chinese-poetry/chinese-poetry/master/"

# 诗题里常见的冗长前缀/修饰，清洗为简洁主题词
TITLE_NOISE = ["奉和", "奉答", "奉酬", "奉送", "奉赠", "奉陪", "赋得", "和", "酬",
               "次韵", "代", "拟", "其一", "其二", "其三", "其四", "其五"]


def _strip_annotations(s: str) -> str:
    for _ in range(5):
        new = re.sub(r"[（(][^（）()]{0,200}[）)]", "", s)
        new = re.sub(r"《[^《》]{0,80}》", "", new)
        new = re.sub(r"【[^【】]{0,80}】", "", new)
        new = re.sub(r"\[[^\[\]]{0,80}\]", "", new)
        if new == s:
            break
        s = new
    for ch in "（）()《》【】[]":
        s = s.replace(ch, "")
    return s.strip()


_OPENCC = None


def _to_simplified(s: str) -> str:
    global _OPENCC
    try:
        if _OPENCC is None:
            from opencc import OpenCC
            _OPENCC = OpenCC("t2s")
        return _OPENCC.convert(s)
    except ImportError:
        return s


def normalize_text(paragraphs: list[str]) -> str:
    text = "".join(paragraphs).replace("\n", "").replace("\r", "").strip()
    text = _strip_annotations(text)
    text = _to_simplified(text)
    return text.strip()


def clean_title(raw: str) -> str:
    t = _to_simplified(_strip_annotations(raw or ""))
    # 去掉常见冗长前缀（仅前缀），保留核心主题
    changed = True
    while changed:
        changed = False
        for noise in TITLE_NOISE:
            if t.startswith(noise) and len(t) > len(noise):
                t = t[len(noise):]
                changed = True
    # 只保留汉字
    return "".join(c for c in t if "一" <= c <= "鿿")


def fetch_json(folder: str, fname: str, retries: int = 2) -> list:
    os.makedirs(RAW_DIR, exist_ok=True)
    cache = os.path.join(RAW_DIR, fname)
    if os.path.exists(cache):
        try:
            with open(cache, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    url = GH_BASE + urllib.parse.quote(f"{folder}/{fname}")
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "mini-gpt-poetry/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read()
            data = json.loads(raw.decode("utf-8"))
            with open(cache, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
            return data
        except Exception as e:
            if attempt < retries:
                time.sleep(1.5)
                continue
            print(f"  [skip] {fname}: {e}")
            return []
    return []


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tang", type=int, default=58, help="全唐诗文件数 (×1000)")
    ap.add_argument("--song_ci", type=int, default=22, help="宋词文件数 (×1000)")
    ap.add_argument("--song_shi", type=int, default=0, help="全宋诗文件数 (×1000，v10 扩容用)")
    ap.add_argument("--all", action="store_true",
                    help="v10 全量覆盖：唐诗 58 + 宋诗 255 + 宋词 22（等价 --tang 58 --song_shi 255 --song_ci 22）")
    ap.add_argument("--out", default="data/v9/title_map.json")
    ap.add_argument("--poems", default="data/v7/poems.jsonl")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.all:
        args.tang, args.song_shi, args.song_ci = 58, 255, 22
    title_map: dict[str, str] = {}
    n_src = 0

    jobs = []
    for i in range(args.tang):
        jobs.append(("全唐诗", f"poet.tang.{i*1000}.json"))
    for i in range(getattr(args, "song_shi", 0)):
        jobs.append(("全唐诗", f"poet.song.{i*1000}.json"))
    for i in range(args.song_ci):
        jobs.append(("宋词", f"ci.song.{i*1000}.json"))

    print(f"[step] 下载/读取 {len(jobs)} 个原始文件并构建标题映射 ...")
    for folder, fname in jobs:
        data = fetch_json(folder, fname)
        for p in data:
            paras = p.get("paragraphs", [])
            title = p.get("title") or p.get("rhythmic") or ""
            text = normalize_text(paras)
            if not (12 <= len(text) <= 120):
                continue
            ct = clean_title(title)
            if not ct:
                continue
            n_src += 1
            # 同正文多标题时保留较短的（更可能是主题词）
            if text not in title_map or len(ct) < len(title_map[text]):
                title_map[text] = ct

    print(f"[ok] 原始诗条目: {n_src:,}，去重后唯一正文->标题: {len(title_map):,}")

    # 覆盖率评估
    poems_path = os.path.join(BASE, args.poems)
    covered = total = 0
    if os.path.exists(poems_path):
        with open(poems_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                o = json.loads(line)
                total += 1
                if o["text"] in title_map:
                    covered += 1
        print(f"[cov] 现有语料标题覆盖: {covered:,}/{total:,} "
              f"({covered/total*100:.1f}%) —— 含 □ 低频字的诗无法精确匹配，留空")

    out_path = os.path.join(BASE, args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"n_entries": len(title_map),
                   "coverage": {"covered": covered, "total": total},
                   "map": title_map}, f, ensure_ascii=False)
    print(f"[ok] -> {out_path}")


if __name__ == "__main__":
    main()
