"""主线 G：v10 语料扩容管道（全唐诗 + 全宋诗 + 全宋词 + 元曲 → 清洗/去重/标注/分层）。

沿用 v7/v9 的「本机准备 → 冻结 → 只读」范式，但把语料从近体子集（6.9 万首 / 407 万字）
扩到几十万首 / 千万字级，并新增体裁分层（古体/词/曲）。

数据来源（均 MIT / 公有领域，注明出处）：
- 全唐诗 + 全宋诗：chinese-poetry/chinese-poetry «全唐诗» 目录 poet.tang.*.json / poet.song.*.json
- 全宋词：同仓库 «宋词» 目录 ci.song.*.json
- 五代/元曲（可选）：同仓库 «五代诗词» / 外部元曲源（缺失自动跳过）

管道步骤（V10_PLAN 2.3）：
  1) 拉取/读取原始 JSON（带本机缓存，离线可复现）
  2) 正文规整：去注释 + 繁简归一（复用 prepare_data 范式）
  3) 体裁/格式判定：近体严格判字数/句数；古体/词/曲按句式归类
  4) 质量过滤：缺字(□)、句读错误、超长、非诗噪声
  5) 去重：正文 SHA256 精确去重（近重复可选）
  6) 平水韵标注：平仄谱 [TONE]（近体）；中华新韵韵部 [RHYME]
  7) 标题/词牌还原：[TITLE] / [CIPAI]
  8) 分层 k 折 + holdout（按体裁分层），写 tokenizer / 文本流 / summary

产出：data/v10/{poems.jsonl, splits.json, tokenizer_v10.json, cv_train.txt,
       holdout.txt, fold{n}_train.txt, fold{n}_val.txt, summary.json}

离线/无网时：传 --from_v9 复用 data/v9 既有近体语料，仅做体裁标注 + 重新分层，
保证管道端到端可跑通（用于本机准备阶段的连通性验证）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict

_HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(_HERE)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from data_v10 import (
    V10PoemRecord, make_record, dump_jsonl, write_stream,
    count_genres, count_formats_v10, JINTI_FORMATS, ALL_V10_FORMATS,
)
from format_poem import FORMAT_SPEC, split_phrases
from pingshui import PingshuiTable
from prosody import ProsodyTable
from tokenizer import CharTokenizer

GH_BASE = "https://raw.githubusercontent.com/chinese-poetry/chinese-poetry/master/"
RAW_DIR = os.path.join(BASE, "data", "v10", "raw", "chinese_poetry")

PLACEHOLDER = "□"


# ---------- 文本规整（复用 prepare_data 范式） ----------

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
    return _to_simplified(text).strip()


# ---------- 体裁 / 格式判定 ----------

def classify_jinti(text: str) -> str | None:
    """近体格式判定：返回 5jj/7jj/5lv/7lv 或 None（非近体）。"""
    phrases = split_phrases(text)
    if not phrases:
        return None
    lens = [sum(1 for c in p if "一" <= c <= "鿿") for p in phrases]
    n = len(phrases)
    # 全句等长
    if len(set(lens)) != 1:
        return None
    cpp = lens[0]
    if cpp == 5 and n == 4:
        return "5jj"
    if cpp == 7 and n == 4:
        return "7jj"
    if cpp == 5 and n == 8:
        return "5lv"
    if cpp == 7 and n == 8:
        return "7lv"
    return None


def classify_genre(text: str, source: str) -> tuple[str, str]:
    """返回 (fmt, genre_class)。

    - 近体（绝句/律诗）→ fmt ∈ JINTI_FORMATS, genre=jinti
    - 词（source=ci）→ fmt=ci, genre=ci
    - 曲（source=qu）→ fmt=qu, genre=qu
    - 其余诗（句数不定/长短不一）→ fmt=gushi, genre=gushi
    """
    if source == "ci":
        return "ci", "ci"
    if source == "qu":
        return "qu", "qu"
    jt = classify_jinti(text)
    if jt is not None:
        return jt, "jinti"
    return "gushi", "gushi"


# ---------- 质量过滤 ----------

def quality_ok(text: str, max_chars: int = 240) -> bool:
    if not text:
        return False
    if PLACEHOLDER in text:
        return False
    n_hz = sum(1 for c in text if "一" <= c <= "鿿")
    if n_hz < 8 or len(text) > max_chars:
        return False
    # 必须含句读标点（否则多半是残篇）
    if not any(p in text for p in "，,。！？!?；;"):
        return False
    return True


# ---------- 下载 ----------

def fetch_json(folder: str, fname: str, retries: int = 2) -> list:
    os.makedirs(RAW_DIR, exist_ok=True)
    cache = os.path.join(RAW_DIR, f"{folder}__{fname}".replace("/", "_"))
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
                data = json.loads(r.read().decode("utf-8"))
            with open(cache, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
            return data
        except Exception as e:
            if attempt < retries:
                time.sleep(1.5)
                continue
            print(f"  [skip] {folder}/{fname}: {e}")
            return []
    return []


def build_download_jobs(n_tang: int, n_song_shi: int, n_song_ci: int) -> list[tuple]:
    jobs = []
    for i in range(n_tang):
        jobs.append(("全唐诗", f"poet.tang.{i*1000}.json", "shi"))
    for i in range(n_song_shi):
        jobs.append(("全唐诗", f"poet.song.{i*1000}.json", "shi"))
    for i in range(n_song_ci):
        jobs.append(("宋词", f"ci.song.{i*1000}.json", "ci"))
    return jobs


def harvest(jobs: list[tuple]) -> list[tuple[str, str, str]]:
    """返回 [(text, title_or_rhythmic, source)]，source ∈ {shi, ci, qu}。"""
    out = []
    for folder, fname, source in jobs:
        data = fetch_json(folder, fname)
        for p in data:
            paras = p.get("paragraphs", [])
            text = normalize_text(paras)
            title = p.get("rhythmic") or p.get("title") or ""
            out.append((text, _to_simplified(_strip_annotations(title)), source))
    return out


# ---------- 标注 ----------

def annotate(records_raw: list[tuple], xinyun: ProsodyTable, pingshui: PingshuiTable
             ) -> list[V10PoemRecord]:
    out: list[V10PoemRecord] = []
    seen_hash: set[str] = set()
    idx = 0
    for text, title, source in records_raw:
        if not quality_ok(text):
            continue
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if h in seen_hash:
            continue
        seen_hash.add(h)
        fmt, genre = classify_genre(text, source)
        phrases = split_phrases(text)
        rhyme = xinyun.poem_rhyme_group(phrases)
        tone = pingshui.tone_pattern(phrases) if genre == "jinti" else 5
        title_arg, cipai_arg = "", ""
        if source == "ci":
            cipai_arg = title  # 词以词牌为软提示
        else:
            title_arg = title
        out.append(make_record(idx, fmt, text, rhyme=rhyme, tone=tone,
                               title=title_arg, cipai=cipai_arg, genre_class=genre))
        idx += 1
    return out


# ---------- 分层（按体裁） ----------

def stratified_split(poems: list[V10PoemRecord], k: int, holdout_ratio: float, seed: int) -> dict:
    grouped: dict[str, list[int]] = defaultdict(list)
    for p in poems:
        # 分层键：近体按 fmt，其余按 genre_class
        key = p.fmt if p.is_jinti else p.genre_class
        grouped[key].append(p.id)
    rng = random.Random(seed)
    holdout_ids: list[int] = []
    fold_val = [[] for _ in range(k)]
    for key, ids in grouped.items():
        rng.shuffle(ids)
        n_hold = max(1, round(len(ids) * holdout_ratio))
        if len(ids) - n_hold < k and len(ids) > k:
            n_hold = max(1, len(ids) - k)
        holdout_ids.extend(ids[:n_hold])
        cv = ids[n_hold:]
        for j, pid in enumerate(cv):
            fold_val[j % k].append(pid)
    all_ids = {p.id for p in poems}
    hold = set(holdout_ids)
    cv_ids = sorted(all_ids - hold)
    folds = []
    for i in range(k):
        val = set(fold_val[i])
        folds.append({"fold": i, "train_ids": sorted(set(cv_ids) - val),
                      "val_ids": sorted(val)})
    return {"seed": seed, "k": k, "holdout_ratio": holdout_ratio,
            "holdout_ids": sorted(hold), "cv_ids": cv_ids, "folds": folds}


def subset(poems: list[V10PoemRecord], ids) -> list[V10PoemRecord]:
    by_id = {p.id: p for p in poems}
    return [by_id[i] for i in ids if i in by_id]


# ---------- 主流程 ----------

def load_from_v9(v9_dir: str, xinyun: ProsodyTable, pingshui: PingshuiTable) -> list[V10PoemRecord]:
    """离线兜底：复用 v9 既有近体语料，转 v10 记录（仅近体，体裁=jinti）。"""
    import data_v9  # noqa
    path = os.path.join(v9_dir, "poems.jsonl")
    out = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            o = json.loads(line)
            fmt = o["fmt"]
            genre = "jinti" if fmt in JINTI_FORMATS else "gushi"
            out.append(make_record(i, fmt, o["text"], rhyme=int(o.get("rhyme", 0)),
                                   tone=int(o.get("tone", 5)), title=o.get("title", ""),
                                   genre_class=genre))
    return out


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_tang", type=int, default=58, help="全唐诗文件数(×1000)")
    ap.add_argument("--n_song_shi", type=int, default=255, help="全宋诗文件数(×1000)")
    ap.add_argument("--n_song_ci", type=int, default=22, help="全宋词文件数(×1000)")
    ap.add_argument("--xinyun", default="data/v8/prosody_table.json")
    ap.add_argument("--pingshui", default="data/v9/pingshui_table.json")
    ap.add_argument("--out_dir", default="data/v10")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--holdout_ratio", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--from_v9", action="store_true",
                    help="离线兜底：复用 data/v9 近体语料，仅做体裁标注 + 重分层")
    ap.add_argument("--v9_dir", default="data/v9")
    return ap.parse_args()


def main():
    args = parse_args()
    out_dir = os.path.join(BASE, args.out_dir) if not os.path.isabs(args.out_dir) else args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    xinyun = ProsodyTable.load(os.path.join(BASE, args.xinyun))
    pingshui = PingshuiTable.load(os.path.join(BASE, args.pingshui))
    print(f"[load] 中华新韵 {len(xinyun.table):,} 字 | 平水韵 {len(pingshui.table):,} 字")

    if args.from_v9:
        print("[mode] 离线兜底：复用 data/v9 近体语料")
        poems = load_from_v9(os.path.join(BASE, args.v9_dir), xinyun, pingshui)
    else:
        jobs = build_download_jobs(args.n_tang, args.n_song_shi, args.n_song_ci)
        print(f"[step] 拉取/读取 {len(jobs)} 个原始文件 ...")
        raw = harvest(jobs)
        print(f"[step] 原始条目 {len(raw):,}，开始清洗/去重/标注 ...")
        poems = annotate(raw, xinyun, pingshui)

    if not poems:
        raise SystemExit("无可用语料（下载失败？可加 --from_v9 离线兜底验证管道）")

    # 重新编号（去重后 id 连续）
    poems = [make_record(i, p.fmt, p.text, rhyme=p.rhyme, tone=p.tone,
                         title=p.title, cipai=p.cipai, genre_class=p.genre_class)
             for i, p in enumerate(poems)]

    dump_jsonl(os.path.join(out_dir, "poems.jsonl"), poems)
    splits = stratified_split(poems, args.k, args.holdout_ratio, args.seed)
    with open(os.path.join(out_dir, "splits.json"), "w", encoding="utf-8") as f:
        json.dump(splits, f, ensure_ascii=False)

    cv_train = subset(poems, splits["cv_ids"])
    holdout = subset(poems, splits["holdout_ids"])
    write_stream(os.path.join(out_dir, "cv_train.txt"), cv_train)
    write_stream(os.path.join(out_dir, "holdout.txt"), holdout)
    fold_summaries = []
    for fold in splits["folds"]:
        tr = subset(poems, fold["train_ids"])
        va = subset(poems, fold["val_ids"])
        write_stream(os.path.join(out_dir, f"fold{fold['fold']}_train.txt"), tr)
        write_stream(os.path.join(out_dir, f"fold{fold['fold']}_val.txt"), va)
        fold_summaries.append({"fold": fold["fold"], "n_train": len(tr), "n_val": len(va),
                               "val_genres": count_genres(va)})

    cv_text = "".join(p.wrapped for p in cv_train)
    full_text = "".join(p.wrapped for p in poems)
    tokenizer = CharTokenizer.from_text(cv_text)
    tok_path = os.path.join(out_dir, "tokenizer_v10.json")
    tokenizer.save(tok_path)

    summary = {
        "scheme": "v10: 多体裁(近体/古体/词/曲) + 韵部 + 平仄谱 + 标题/词牌",
        "from_v9": args.from_v9,
        "n_poems": len(poems),
        "n_chars": len(full_text),
        "n_cv_chars": len(cv_text),
        "vocab_size": tokenizer.vocab_size,
        "genres": count_genres(poems),
        "formats": count_formats_v10(poems),
        "n_jinti": sum(1 for p in poems if p.is_jinti),
        "holdout": {"n_poems": len(holdout), "genres": count_genres(holdout)},
        "folds": fold_summaries,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[ok] poems={len(poems):,} chars={len(full_text):,} vocab={tokenizer.vocab_size:,}")
    print(f"[ok] genres={summary['genres']}")
    print(f"[ok] -> {out_dir}/")


if __name__ == "__main__":
    main()
