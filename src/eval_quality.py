"""生成质量自动评估脚本

自动计算以下指标（无需人工标注，全部基于规则）：
1. 格式合规率：生成 100 首，有多少首字数符合五言/七言格式
2. 押韵率：句末字是否押韵（同韵母）
3. 重复字率：repetition penalty 效果的量化

用法：
    python src/eval_quality.py
    python src/eval_quality.py --ckpt checkpoints/mini_gpt_v6.pt --tokenizer checkpoints/tokenizer_v6.json
    python src/eval_quality.py --n 100 --out outputs/quality_report.json
"""
from __future__ import annotations
import argparse
import json
import os
import re
import sys
from collections import Counter

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from config import ModelConfig, TrainConfig, device_info
from tokenizer import CharTokenizer
from model import MiniGPT
from format_poem import FORMAT_SPEC, split_phrases, _split_sentences, _count_chars
from tokenizer import BOS_TOKEN, EOS_TOKEN, FMT_TOKEN_MAP
from rhyme_eval import ProsodyLoader, RhymeDetector, aggregate_rhyme

# 默认韵律表路径（中华新韵十四韵，覆盖率 99.99%）。
DEFAULT_PROSODY_PATH = os.path.join(os.path.dirname(_HERE), "data", "v8", "prosody_table.json")


# ---------- 简化韵母表（旧的粗粒度押韵检测，已弃用） ----------
# 说明：以下 _RHYME_GROUPS / check_rhyme 是 v5/v6/v7 时期的旧实现，存在两处缺陷：
#   1) 按句号"。"切整句再取偶句末字，绝句只剩 1 个韵脚而恒判 False；
#   2) 韵表稀疏，门/频 等常见韵脚未收录被当未知字丢弃。
# 现已由 rhyme_eval.RhymeDetector（基于 data/v8/prosody_table.json 中华新韵十四韵）
# 取代。保留此函数仅为向后兼容与单元测试对照，**不要再用于出报告**。
_RHYME_GROUPS = [
    "安班般干寒看兰难盘山单天年先前千边连田然言元园完官宽端",
    "东风中空红松冬龙宫通同从容",
    "阳光长江香芳王方堂唐望乡",
    "鱼居书如初余虚",
    "支时知诗期离思",
    "微飞归威",
    "豪高毫劳刀",
    "尤秋流留愁",
    "侵深心金林",
    "覃南含谈",
    "盐添兼",
    "咸衔",
    "真人身新春",
    "文云君",
    "元原源",
    "寒干",
    "删间关",
    "先天年",
    "萧条遥",
    "肴交",
    "歌河波",
    "麻花家",
    "阳唐",
    "庚清",
    "蒸登",
    "尤侯",
    "侵",
    "覃",
    "盐",
    "咸",
]

_CHAR_TO_RHYME: dict[str, int] = {}
for _gid, _group in enumerate(_RHYME_GROUPS):
    for _ch in _group:
        _CHAR_TO_RHYME[_ch] = _gid


def _last_hanzi(sentence: str) -> str:
    """取句子最后一个汉字"""
    for ch in reversed(sentence):
        if "一" <= ch <= "鿿":
            return ch
    return ""


def check_rhyme(sentences: list[str]) -> bool:
    """检查偶数句（第2、4、6、8句）末字是否押韵（同韵组）"""
    even_ends = []
    for i, s in enumerate(sentences):
        if (i + 1) % 2 == 0:  # 第2、4、6、8句
            ch = _last_hanzi(s)
            if ch:
                even_ends.append(ch)
    if len(even_ends) < 2:
        return False
    rhyme_ids = [_CHAR_TO_RHYME.get(ch, -1) for ch in even_ends]
    # 至少有一个已知韵组，且所有已知韵组相同
    known = [r for r in rhyme_ids if r >= 0]
    if not known:
        return False
    return len(set(known)) == 1


def repetition_rate(text: str) -> float:
    """重复字率：重复出现的字符数 / 总字符数（只统计汉字）"""
    chars = [ch for ch in text if "一" <= ch <= "鿿"]
    if not chars:
        return 0.0
    cnt = Counter(chars)
    repeated = sum(v - 1 for v in cnt.values() if v > 1)
    return repeated / len(chars)


def format_compliance(text: str) -> dict[str, bool]:
    """检查文本是否符合各种格式"""
    from format_poem import validate_format
    return {fmt: validate_format(text, fmt) for fmt in FORMAT_SPEC}


def evaluate(model, tokenizer, device: str, n_samples: int = 100,
             prompts: list[str] | None = None, use_fmt_tokens: bool = False,
             detector: "RhymeDetector | None" = None) -> dict:
    """批量生成并统计质量指标。

    detector 为 None 时（缺少韵律表）押韵率降级为不可用（None），
    其余指标照常输出（Requirement 7）。
    """
    if prompts is None:
        prompts = ["春风", "明月", "山中", "白日", "孤舟", "秋夜", "江南", "千里",
                   "落花", "寒山", "青云", "故乡", "长河", "烟雨", "松风", "碧水"]

    use_bos_eos = BOS_TOKEN in tokenizer.stoi and EOS_TOKEN in tokenizer.stoi

    # 格式 token（v6 模型才有）
    fmt_tokens = {}
    for name, tok in FMT_TOKEN_MAP.items():
        if tok in tokenizer.stoi:
            fmt_tokens[name] = tok

    results = []
    model.eval()
    with torch.no_grad():
        for i in range(n_samples):
            prompt = prompts[i % len(prompts)]
            # 如果有格式 token，轮流使用
            fmt_name, fmt_tok = None, None
            if use_fmt_tokens and fmt_tokens:
                fmt_list = list(fmt_tokens.items())
                fmt_name, fmt_tok = fmt_list[i % len(fmt_list)]

            if use_bos_eos:
                input_ids = [tokenizer.bos_id]
                if fmt_tok:
                    input_ids.append(tokenizer.stoi[fmt_tok])
                input_ids += tokenizer.encode(prompt)
                kw = dict(eos_id=tokenizer.eos_id, min_new_tokens=12)
            else:
                input_ids = tokenizer.encode(prompt)
                kw = {}

            ids = torch.tensor([input_ids], dtype=torch.long, device=device)
            out = model.generate(ids, max_new_tokens=120, temperature=0.9,
                                 top_k=20, repetition_penalty=1.15, **kw)
            text = tokenizer.decode(out[0].tolist())

            sentences = _split_sentences(text)
            compliance = format_compliance(text)
            requested_compliant = compliance[fmt_name] if fmt_name else None
            rep_rate = repetition_rate(text)

            row = {
                "prompt": prompt,
                "fmt_requested": fmt_name,
                "text": text,
                "n_sentences": len(sentences),
                "compliance": compliance,
                "requested_compliant": requested_compliant,
                "rep_rate": round(rep_rate, 4),
            }
            # 押韵判定（新检测器；缺韵律表则降级）
            if detector is not None:
                res = detector.detect(text, fmt_name)
                row["rhymed"] = res.rhymed
                row["rhyme_decidable"] = res.decidable
                row["rhyme_diag"] = res.to_diag()
            else:
                row["rhymed"] = None
                row["rhyme_decidable"] = False
                row["rhyme_diag"] = None
            results.append(row)

    # 汇总统计
    n = len(results)
    # 格式合规率：若有请求格式，只统计该格式的合规率；否则统计所有格式
    fmt_compliance = {}
    for fmt in FORMAT_SPEC:
        fmt_samples = [r for r in results if r["fmt_requested"] == fmt]
        if fmt_samples:
            # v6 模式：只统计请求该格式的样本
            fmt_compliance[fmt] = sum(r["compliance"][fmt] for r in fmt_samples) / len(fmt_samples)
        else:
            # v5 模式：统计所有样本
            fmt_compliance[fmt] = sum(r["compliance"][fmt] for r in results) / n

    # 押韵率：以"可判定"样本为分母（Requirement 5.2）；缺韵律表则为 None。
    if detector is not None:
        agg = aggregate_rhyme([
            _row_to_rhyme_result(r) for r in results
        ])
        rhyme_rate = agg["rhyme_rate"]
        rhyme_breakdown = {}
        for fmt in FORMAT_SPEC:
            fmt_rows = [r for r in results if r["fmt_requested"] == fmt]
            if not fmt_rows:
                continue
            sub = aggregate_rhyme([_row_to_rhyme_result(r) for r in fmt_rows])
            rhyme_breakdown[fmt] = sub
        rhyme_available = True
        rhyme_decidable = agg["n_decidable"]
        rhyme_undecidable = agg["n_undecidable"]
    else:
        rhyme_rate = None
        rhyme_breakdown = {}
        rhyme_available = False
        rhyme_decidable = 0
        rhyme_undecidable = n

    summary = {
        "n_samples": n,
        "format_compliance_rate": fmt_compliance,
        "requested_format_compliance_rate": (
            sum(r["requested_compliant"] for r in results if r["requested_compliant"] is not None)
            / sum(r["requested_compliant"] is not None for r in results)
            if any(r["requested_compliant"] is not None for r in results)
            else None
        ),
        "rhyme_rate": rhyme_rate,
        "rhyme_available": rhyme_available,
        "rhyme_n_decidable": rhyme_decidable,
        "rhyme_n_undecidable": rhyme_undecidable,
        "rhyme_rate_by_format": rhyme_breakdown,
        "avg_rep_rate": sum(r["rep_rate"] for r in results) / n,
        "avg_sentences": sum(r["n_sentences"] for r in results) / n,
    }
    return {"summary": summary, "samples": results}


def _row_to_rhyme_result(row: dict):
    """从已存的样本行重建 RhymeResult（用于汇总）。"""
    from rhyme_eval import RhymeResult
    diag = row.get("rhyme_diag")
    if diag is None:
        return RhymeResult(False, decidable=False, reason="empty", main_group=0)
    return RhymeResult(
        rhymed=bool(row.get("rhymed")),
        decidable=bool(diag.get("decidable")),
        reason=str(diag.get("reason")),
        main_group=int(diag.get("main_group", 0)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--n", type=int, default=100, help="生成样本数")
    ap.add_argument("--out", default="outputs/quality_report.json")
    ap.add_argument("--fmt", action="store_true", help="使用格式 token（v6 模型）")
    ap.add_argument("--prosody", default=DEFAULT_PROSODY_PATH,
                    help="韵律表 JSON 路径（中华新韵十四韵）；缺失则跳过押韵率")
    args = ap.parse_args()

    tcfg = TrainConfig()
    ckpt_path = args.ckpt or tcfg.ckpt_path
    tok_path = args.tokenizer or os.path.join(os.path.dirname(ckpt_path), "tokenizer.json")

    print(f"Device: {device_info(tcfg.device)}")
    tokenizer = CharTokenizer.load(tok_path)
    ckpt = torch.load(ckpt_path, map_location=tcfg.device, weights_only=False)
    mcfg = ModelConfig(**ckpt["model_config"])
    model = MiniGPT(mcfg).to(tcfg.device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    val_loss = ckpt.get("val_loss")
    print(f"Loaded: step={ckpt.get('step')}, "
          f"val_loss={val_loss:.4f}" if isinstance(val_loss, (int, float)) else
          f"Loaded: step={ckpt.get('step')}, val_loss=n/a")

    # 加载韵律表（Requirement 1 / 7）：缺失则降级，押韵率标记为不可用。
    detector = None
    if args.prosody and os.path.isfile(args.prosody):
        try:
            loader = ProsodyLoader.load(args.prosody)
            detector = RhymeDetector(loader)
            print(f"Prosody: {args.prosody} ({len(loader.table.table):,} chars)")
        except (FileNotFoundError, ValueError) as e:
            print(f"[warn] 韵律表加载失败，押韵率将跳过: {e}")
    else:
        print(f"[warn] 未找到韵律表 {args.prosody}，押韵率因缺少 Prosody_Table 而被跳过")

    print(f"\n[eval] 生成 {args.n} 首诗并统计质量指标...")
    report = evaluate(model, tokenizer, tcfg.device, n_samples=args.n,
                      use_fmt_tokens=args.fmt, detector=detector)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    s = report["summary"]
    print(f"\n{'='*50}")
    print(f"质量评估报告（{s['n_samples']} 首）")
    print(f"{'='*50}")
    print(f"格式合规率:")
    for fmt, rate in s["format_compliance_rate"].items():
        spec = FORMAT_SPEC[fmt]
        print(f"  {fmt} ({spec[0]}言{spec[1]}句): {rate*100:.1f}%")
    if s["requested_format_compliance_rate"] is not None:
        print(f"请求格式命中率: {s['requested_format_compliance_rate']*100:.1f}%")
    if s.get("rhyme_available"):
        print(f"押韵率:     {s['rhyme_rate']*100:.1f}%  "
              f"(可判定 {s['rhyme_n_decidable']}/{s['n_samples']}，"
              f"不可判定 {s['rhyme_n_undecidable']})")
        if s.get("rhyme_rate_by_format"):
            print("分格式押韵率（分母为可判定样本）:")
            for fmt, sub in s["rhyme_rate_by_format"].items():
                spec = FORMAT_SPEC[fmt]
                rr = sub["rhyme_rate"]
                rr_txt = f"{rr*100:.1f}%" if rr is not None else "n/a"
                print(f"  {fmt} ({spec[0]}言{spec[1]}句): {rr_txt} "
                      f"(可判定 {sub['n_decidable']}/{sub['n_total']})")
    else:
        print("押韵率:     跳过（缺少 Prosody_Table 韵律表）")
    print(f"平均重复字率: {s['avg_rep_rate']*100:.1f}%")
    print(f"平均句数:   {s['avg_sentences']:.1f}")
    print(f"\n报告已保存到: {args.out}")


if __name__ == "__main__":
    main()
