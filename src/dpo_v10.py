"""主线 D：DPO 偏好对齐 + 对比式连贯判别头（P6）。

把「重排序时才用的择优逻辑」蒸馏进模型本身，让 baseline 输出就更好，
降低对解码期搜索的依赖（V10_PLAN 7 节）。

两部分：
A) DPO / ranking 微调：对同 (标题, 格式, 韵, 谱) 的多候选用多维打分器打总分，
   构造「优 > 劣」诗对；在预训练 v10 上最大化优诗相对劣诗的对数似然差（含 KL 正则）。
   数据全程程序化合成（打分器 + 真实语料正样本），无需人工标注。
B) 连贯判别头（可选）：自监督对比样本（正=真实句序；负=打乱/替换/跑题），
   训练 model.coherence_logits 二分类头，把「起承转合」从规则升级为可学习信号。

子命令：
    python src/dpo_v10.py build-pairs --ckpt <v10> --out data/v10/pref_pairs.jsonl
    python src/dpo_v10.py train       --ckpt <v10> --pairs data/v10/pref_pairs.jsonl
    python src/dpo_v10.py train-coh   --ckpt <v10>   # 训练连贯头（需 use_coherence_head）
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(_HERE)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from checkpoint import load_checkpoint, save_safetensors
from coherence_ranker import MultiDimRanker
from config import ModelConfig
from constrained_decode import VocabMasks, constrained_generate, ConstraintStats
from data_v10 import load_jsonl
from model import MiniGPT
from pingshui import PingshuiTable
import prosody_pingshui as psd
from tokenizer import (
    CharTokenizer, BOS_TOKEN, EOS_TOKEN, TITLE_SEP_TOKEN,
    CIPAI_SEP_TOKEN, FMT_ALL_TOKEN_MAP,
)


# ---------- 多维总分（与重排序口径一致，含严口径合律） ----------

def total_score(text: str, fmt: str, title: str, pingshui: PingshuiTable,
                ranker: MultiDimRanker) -> float:
    ge = psd.analyze_poem({"format": fmt, "text": text}, pingshui, strict=True)
    perfect = bool(ge and ge["perfect_ge"])
    oor = bool(ge and ge["out_of_rhyme"])
    r = ranker.score_full(text, fmt=fmt, title=title)
    return (40.0 * perfect - 30.0 * oor
            + 20.0 * (0.0 if r.semantic_parallel else 1.0)
            + 15.0 * r.qcjh_score - 15.0 * r.ood_bigram_rate
            + 10.0 * r.title_relevance - (10.0 if r.abrupt_referent else 0.0)
            + 10.0 * r.diversity)


# ---------- A) 构造偏好诗对 ----------

def _gen_candidates(model, tok, masks, pingshui, fmt, title, n, device, max_new=160):
    cands = []
    cs = ConstraintStats()
    use_title = TITLE_SEP_TOKEN in tok.stoi
    for j in range(n):
        torch.manual_seed(1000 + j)
        text, _ = constrained_generate(
            model, tok, masks, fmt, rhyme_mode="auto", pingshui=pingshui, tone_pattern=1,
            title=(title if use_title else ""), prompt=("" if use_title else title),
            temperature=1.0, top_k=24, repetition_penalty=1.15,
            max_new_tokens=max_new, device=device, stats=cs)
        cands.append(text)
    return cands


def build_pairs(args):
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    tok = CharTokenizer.load(os.path.join(BASE, args.tokenizer))
    pingshui = PingshuiTable.load(os.path.join(BASE, args.pingshui))
    ranker = MultiDimRanker()
    masks = VocabMasks.build(tok, pingshui, device=device)
    ck = load_checkpoint(os.path.join(BASE, args.ckpt), device=device)
    mcfg = ModelConfig(**ck["model_config"]); mcfg.vocab_size = tok.vocab_size
    model = MiniGPT(mcfg).to(device); model.load_state_dict(ck["model_state"]); model.eval()

    titles = args.titles.split(",") if args.titles else ["春风", "明月", "山中", "孤舟", "秋夜"]
    formats = ["5jj", "7jj", "5lv", "7lv"]
    pairs = []
    for fmt in formats:
        for title in titles:
            cands = _gen_candidates(model, tok, masks, pingshui, fmt, title, args.n_cand, device)
            scored = sorted(((total_score(c, fmt, title, pingshui, ranker), c) for c in cands),
                            reverse=True)
            if len(scored) >= 2 and scored[0][0] - scored[-1][0] >= args.margin:
                pairs.append({"fmt": fmt, "title": title,
                              "chosen": scored[0][1], "rejected": scored[-1][1],
                              "score_gap": round(scored[0][0] - scored[-1][0], 2)})
    out = os.path.join(BASE, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"[pairs] {len(pairs)} 对 (margin>={args.margin}) -> {out}")


# ---------- DPO 损失 ----------

def _seq_logp(model, tok, text, fmt, title, device, tone=None, cipai=""):
    """计算 log p(正文 | 前缀) 的序列对数似然（teacher forcing，兼容近体 [TONE] 与宋词 [CIPAI]）。"""
    ids = [tok.bos_id]
    fchar = FMT_ALL_TOKEN_MAP.get(fmt)
    if fchar and fchar in tok.stoi:
        ids.append(tok.stoi[fchar])
    if tone is not None and hasattr(tok, "tone_id") and fmt != "ci":
        tid = tok.tone_id(int(tone))
        if tid is not None:
            ids.append(tid)
    if cipai and CIPAI_SEP_TOKEN in tok.stoi:
        ids += tok.encode(cipai) + [tok.stoi[CIPAI_SEP_TOKEN]]
    prefix_len = len(ids)
    if TITLE_SEP_TOKEN in tok.stoi and title:
        ids += tok.encode(title) + [tok.stoi[TITLE_SEP_TOKEN]]
        prefix_len = len(ids)
    body = tok.encode(text) + ([tok.eos_id] if EOS_TOKEN in tok.stoi else [])
    ids = (ids + body)[: model.cfg.block_size]
    if len(ids) <= prefix_len:
        return torch.tensor(0.0, device=device)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    logits, _ = model(x[:, :-1])
    logp = F.log_softmax(logits[0], dim=-1)
    tgt = x[0, 1:]
    # 仅对正文位置（前缀之后）计 logp
    start = max(0, prefix_len - 1)
    tok_lp = logp[range(len(tgt)), tgt][start:]
    return tok_lp.sum()


def dpo_train(args):
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    tok_path = args.tokenizer if os.path.isabs(args.tokenizer) else os.path.join(BASE, args.tokenizer)
    ckpt_path = args.ckpt if os.path.isabs(args.ckpt) else os.path.join(BASE, args.ckpt)
    pairs_path = args.pairs if os.path.isabs(args.pairs) else os.path.join(BASE, args.pairs)
    tok = CharTokenizer.load(tok_path)
    ck = load_checkpoint(ckpt_path, device=device)
    mcfg = ModelConfig(**ck["model_config"]); mcfg.vocab_size = tok.vocab_size
    # DPO 期间关闭 dropout（policy.eval() 但开启梯度），消除 policy - ref 之间的随机 dropout 噪声
    policy = MiniGPT(mcfg).to(device); policy.load_state_dict(ck["model_state"]); policy.eval()
    ref = MiniGPT(mcfg).to(device); ref.load_state_dict(ck["model_state"]); ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    pairs = [json.loads(l) for l in open(pairs_path, encoding="utf-8") if l.strip()]
    if not pairs:
        print("[warn] 无偏好对，先跑 build-pairs"); return
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.0)
    beta = args.beta
    use_bf16 = bool(getattr(args, "bf16", False)) and device == "cuda"
    t0 = time.time()
    for step in range(args.max_iters):
        batch = random.sample(pairs, min(args.batch_size, len(pairs)))
        loss = torch.tensor(0.0, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            for ex in batch:
                fmt = ex["fmt"]
                title = ex.get("title", "")
                tone = ex.get("tone")
                cipai = ex.get("cipai", "")
                pc = _seq_logp(policy, tok, ex["chosen"], fmt, title, device, tone=tone, cipai=cipai)
                pr = _seq_logp(policy, tok, ex["rejected"], fmt, title, device, tone=tone, cipai=cipai)
                with torch.no_grad():
                    rc = _seq_logp(ref, tok, ex["chosen"], fmt, title, device, tone=tone, cipai=cipai)
                    rr = _seq_logp(ref, tok, ex["rejected"], fmt, title, device, tone=tone, cipai=cipai)
                margin = beta * ((pc - rc) - (pr - rr))
                loss = loss - F.logsigmoid(margin)
            loss = loss / len(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        if step % 50 == 0 or step == args.max_iters - 1:
            print(f"step {step} | dpo_loss {float(loss):.4f} | elapsed {time.time()-t0:.1f}s", flush=True)
    out = args.out if os.path.isabs(args.out) else os.path.join(BASE, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if out.endswith(".safetensors"):
        save_safetensors(
            policy.state_dict(),
            out,
            metadata={
                "model_config": json.dumps(ck["model_config"], ensure_ascii=False, separators=(",", ":")),
                "variant": os.path.splitext(os.path.basename(out))[0] or "v11_sm_dpo",
                "step": str(args.max_iters),
                "val_loss": str(ck.get("val_loss", "")),
            },
        )
    else:
        torch.save({"model_state": policy.state_dict(), "model_config": ck["model_config"],
                    "vocab_size": tok.vocab_size, "note": "DPO-aligned"}, out)
    print(f"[done] -> {out}")


# ---------- B) 连贯判别头对比训练 ----------

def _shuffle_lines(text):
    from format_poem import _split_sentences
    sents = _split_sentences(text)
    if len(sents) < 2:
        return text
    random.shuffle(sents)
    return "".join(sents)


def coh_train(args):
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    tok = CharTokenizer.load(os.path.join(BASE, args.tokenizer))
    ck = torch.load(os.path.join(BASE, args.ckpt), map_location=device, weights_only=False)
    mcfg = ModelConfig(**ck["model_config"]); mcfg.vocab_size = tok.vocab_size
    mcfg.use_coherence_head = True
    model = MiniGPT(mcfg).to(device)
    # 主干权重载入；连贯头随机初始化
    model.load_state_dict(ck["model_state"], strict=False)
    model.train()
    poems = [p for p in load_jsonl(os.path.join(BASE, args.data_dir, "poems.jsonl")) if p.is_jinti]
    # 只训练连贯头 + 末层，主干冻结，省算力
    for n, p in model.named_parameters():
        p.requires_grad_("coh_head" in n)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    t0 = time.time()
    for step in range(args.max_iters):
        batch = random.sample(poems, min(args.batch_size, len(poems)))
        seqs, labels = [], []
        for p in batch:
            pos = p.text
            neg = _shuffle_lines(p.text)
            for txt, lab in ((pos, 1), (neg, 0)):
                ids = [tok.bos_id] + tok.encode(txt)[:mcfg.block_size - 1]
                seqs.append(torch.tensor(ids)); labels.append(lab)
        maxlen = max(len(s) for s in seqs)
        X = torch.full((len(seqs), maxlen), tok.stoi[tok.PAD_TOKEN], dtype=torch.long)
        mask = torch.zeros(len(seqs), maxlen, dtype=torch.bool)
        for i, s in enumerate(seqs):
            X[i, :len(s)] = s; mask[i, :len(s)] = True
        X = X.to(device); mask = mask.to(device)
        y = torch.tensor(labels, device=device)
        logits = model.coherence_logits(X, pad_mask=mask)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % 50 == 0 or step == args.max_iters - 1:
            acc = (logits.argmax(-1) == y).float().mean()
            print(f"step {step} | coh_loss {float(loss):.4f} | acc {float(acc):.3f} | {time.time()-t0:.1f}s")
    out = os.path.join(BASE, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save({"model_state": model.state_dict(), "model_config": {**ck["model_config"],
                "use_coherence_head": True}, "vocab_size": tok.vocab_size,
                "note": "v10 coherence-head"}, out)
    print(f"[done] -> {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    bp = sub.add_parser("build-pairs")
    bp.add_argument("--ckpt", default="checkpoints/v10/v10_m_hq.pt")
    bp.add_argument("--tokenizer", default="data/v10/tokenizer_v10.json")
    bp.add_argument("--pingshui", default="data/v9/pingshui_table.json")
    bp.add_argument("--out", default="data/v10/pref_pairs.jsonl")
    bp.add_argument("--titles", default="")
    bp.add_argument("--n_cand", type=int, default=6)
    bp.add_argument("--margin", type=float, default=20.0)

    tr = sub.add_parser("train")
    tr.add_argument("--ckpt", default="checkpoints/v10/v10_m_hq.pt")
    tr.add_argument("--tokenizer", default="data/v10/tokenizer_v10.json")
    tr.add_argument("--pairs", default="data/v10/pref_pairs.jsonl")
    tr.add_argument("--out", default="checkpoints/v10/v10_m_dpo.pt")
    tr.add_argument("--lr", type=float, default=1e-6)
    tr.add_argument("--beta", type=float, default=0.1)
    tr.add_argument("--max_iters", type=int, default=600)
    tr.add_argument("--batch_size", type=int, default=8)
    tr.add_argument("--bf16", action="store_true")

    co = sub.add_parser("train-coh")
    co.add_argument("--ckpt", default="checkpoints/v10/v10_m_final.pt")
    co.add_argument("--tokenizer", default="data/v10/tokenizer_v10.json")
    co.add_argument("--data_dir", default="data/v10")
    co.add_argument("--out", default="checkpoints/v10/v10_m_coh.pt")
    co.add_argument("--lr", type=float, default=3e-4)
    co.add_argument("--max_iters", type=int, default=800)
    co.add_argument("--batch_size", type=int, default=16)

    args = ap.parse_args()
    if args.cmd == "build-pairs":
        build_pairs(args)
    elif args.cmd == "train":
        dpo_train(args)
    elif args.cmd == "train-coh":
        coh_train(args)


if __name__ == "__main__":
    main()
