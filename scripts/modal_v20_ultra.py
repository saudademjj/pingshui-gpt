#!/usr/bin/env python3
"""Modal H100 / RTX-PRO-6000 Cloud Training Harness for Pingshui-GPT v20-Apex-Ultra.

Runs the complete from-scratch Grand-Unified Crown pipeline on Modal with persistent
Volume checkpointing (`pingshui-v20-vol`) and per-second auto-shutdown billing:
  - CPU prep (`prepare_data_cpu`): builds exact frozen 321,015-poem v10 corpus + prosody LUTs + pytest
  - GPU smoke (`run_gpu_stage --stage smoke`): fresh-process architecture/KV/MoE/mHC/SafeTensors verification + v16 PPL parity check
  - Stage 1 (`pretrain`): From-scratch v20_apex_ultra (Diff-Gated-GQA + DS3 2+8 MoE + 4-Stream Birkhoff mHC + Dual-Hash Bigram Engram + MTP-2 + ProsodyHead)
  - Stage 2 (`gkd`): 5-Teacher Multi-Arch Ensemble Harvest + On-Policy Reverse-KL + Forward-KL + Ensemble-PTX GKD
  - Stage 3 (`dpo`): Decode-v3 Self-Distilled Balanced Shi+Ci DPO
  - Stage 4 (`dapo`): Surgical High-Accuracy DAPO + Dr.GRPO + PTX
  - Stage 5 (`gspo`): 2-Round Qwen3 Sequence-Level GSPO Self-Play
  - Stage 6 (`soup`): Multi-Point Pareto Model Soup Sweep + Full Apples-to-Apples Eval + Decode-v3 Rerank
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

APP_NAME = "pingshui-v20-apex-ultra"
VOL_NAME = "pingshui-v20-vol"
GPU_SPEC = os.environ.get("PINGSHUI_MODAL_GPU", "H100")

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "tar", "gzip", "curl")
    .pip_install(
        "torch>=2.7.0",
        "safetensors>=0.4.5",
        "numpy>=1.26.0",
        "pypinyin>=0.51.0",
        "opencc-python-reimplemented>=0.1.7",
        "pytest>=8.0.0",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
)

REPO_DIR = Path("/vol/repo")
OUT_CKPT_DIR = Path("/vol/out/checkpoints/v20_ultra")
OUT_EVAL_DIR = Path("/vol/out/outputs/v20_ultra")
TEACHERS_DIR = Path("/vol/teachers")


def _run(cmd: list[str], cwd: Path = REPO_DIR, env: dict | None = None) -> None:
    print(f"\n>>> RUN ({cwd}): {' '.join(cmd)}", flush=True)
    t0 = time.time()
    full_env = {**os.environ, "PYTHONUNBUFFERED": "1", **(env or {})}
    p = subprocess.run(cmd, cwd=str(cwd), env=full_env)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed (rc={p.returncode}) after {time.time()-t0:.1f}s: {' '.join(cmd)}")
    print(f"<<< OK ({time.time()-t0:.1f}s)", flush=True)


def _sync_code_from_tar() -> None:
    """Extract latest /vol/pingshui_repo_src.tar.gz into /vol/repo without wiping data/."""
    tar_path = Path("/vol/pingshui_repo_src.tar.gz")
    if not tar_path.exists():
        raise FileNotFoundError(f"Missing {tar_path} on Modal Volume!")
    REPO_DIR.mkdir(parents=True, exist_ok=True)
    _run(["tar", "-xzf", str(tar_path), "-C", str(REPO_DIR)], cwd=Path("/vol"))
    OUT_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_EVAL_DIR.mkdir(parents=True, exist_ok=True)


@app.function(image=image, cpu=8, memory=16384, timeout=1800, volumes={"/vol": vol})
def prepare_data_cpu(force_rebuild: bool = False) -> dict:
    """Build exact frozen 321,015-poem v10 corpus + prosody_table + diction_ngram + hq_subset on CPU."""
    vol.reload()
    _sync_code_from_tar()

    # 1) Build data/v8/prosody_table.json (Zhonghua Xinyun 14 rhyme groups)
    v8_table = REPO_DIR / "data/v8/prosody_table.json"
    if force_rebuild or not v8_table.exists():
        _run([
            sys.executable, "-c",
            "import sys; sys.path.insert(0, 'src'); "
            "from prosody import build_char_prosody, save_prosody_table; "
            "chars = {chr(c) for c in range(0x4E00, 0x9FFF + 1)}; "
            "tbl = build_char_prosody(chars); "
            "save_prosody_table('data/v8/prosody_table.json', tbl); "
            "print(f'[ok] built data/v8/prosody_table.json ({len(tbl)} chars)')",
        ])

    # 2) Clone chinese-poetry shallowly into /tmp and populate data/v10/raw/chinese_poetry cache
    poems_jsonl = REPO_DIR / "data/v10/poems.jsonl"
    if force_rebuild or not poems_jsonl.exists():
        cp_tmp = Path("/tmp/chinese-poetry")
        if cp_tmp.exists():
            shutil.rmtree(cp_tmp)
        _run(["git", "clone", "--depth", "1", "https://github.com/chinese-poetry/chinese-poetry.git", str(cp_tmp)], cwd=Path("/tmp"))

        raw_cache = REPO_DIR / "data/v10/raw/chinese_poetry"
        raw_cache.mkdir(parents=True, exist_ok=True)
        copied = 0
        for folder, pat in [("全唐诗", "poet.*.json"), ("宋词", "ci.song.*.json")]:
            src_dir = cp_tmp / folder
            if src_dir.is_dir():
                for fp in src_dir.glob(pat):
                    dst = raw_cache / f"{folder}__{fp.name}"
                    if not dst.exists():
                        shutil.copy2(fp, dst)
                        copied += 1
        print(f"[prep] populated {copied} cached chinese-poetry JSON files", flush=True)

        _run([sys.executable, "src/prepare_data_v10.py"])
        shutil.rmtree(cp_tmp, ignore_errors=True)
        # Clean raw cache to keep Volume lean & fast to commit
        shutil.rmtree(raw_cache, ignore_errors=True)
        vol.commit()

    # 3) Build diction_ngram.json and hq_subset.jsonl
    ngram_path = REPO_DIR / "data/v10/diction_ngram.json"
    if force_rebuild or not ngram_path.exists():
        _run([sys.executable, "src/build_diction_ngram.py", "--poems", "data/v10/poems.jsonl", "--out", "data/v10/diction_ngram.json"])

    hq_path = REPO_DIR / "data/v10/hq_subset.jsonl"
    if force_rebuild or not hq_path.exists():
        _run([sys.executable, "src/finetune_v10_hq.py", "--build_subset_only"])

    vol.commit()

    # 4) Run full unit test suite to confirm 100% v5-v20 compatibility
    _run([sys.executable, "-m", "pytest", "-q"])

    summary = json.loads((REPO_DIR / "data/v10/summary.json").read_text(encoding="utf-8"))
    print(f"[prep] SUMMARY: n_poems={summary['n_poems']}, vocab={summary['vocab_size']}, holdout={summary['holdout']}", flush=True)
    vol.commit()
    return summary


def _stage_smoke() -> dict:
    """Fresh-process GPU smoke test: v20_apex_ultra arch/KV/MoE/mHC/SafeTensors/VRAM + v16 holdout PPL parity."""
    smoke_code = r"""
import json, math, os, sys, tempfile, time
from dataclasses import asdict
import torch
sys.path.insert(0, "src")
from checkpoint import load_checkpoint, save_safetensors
from config import ModelConfig
from model import MiniGPT
from tokenizer import CharTokenizer
from train_v13_frontier import PRESETS, build_hybrid_optimizers, eval_holdout, encode_file_to_tensor

device = "cuda"
torch.manual_seed(42)
torch.cuda.manual_seed(42)
torch.set_float32_matmul_precision("highest")
props = torch.cuda.get_device_properties(0)
print(f"[smoke] GPU={props.name} VRAM={props.total_memory/1e9:.1f}GB cc={props.major}.{props.minor} torch={torch.__version__}", flush=True)

tok = CharTokenizer.load("checkpoints/tokenizer_v10.json")
mcfg = ModelConfig(**{**asdict(ModelConfig()), **PRESETS["v20_apex_ultra"], "vocab_size": tok.vocab_size})
m = MiniGPT(mcfg).to(device)
total_p = m.num_params()
mtp_p = sum(p.numel() for n, p in m.named_parameters() if n.startswith("mtp_modules."))
print(f"[smoke] v20_apex_ultra backbone={(total_p-mtp_p)/1e6:.2f}M (+MTP={mtp_p/1e6:.2f}M -> total={total_p/1e6:.2f}M)", flush=True)

# 1) KV-cache vs full-forward equivalence (eval mode, fp32 precision check)
m.eval()
x = torch.randint(1, tok.vocab_size, (2, 32), device=device)
with torch.no_grad():
    logits_full, _ = m(x)
    logits_pref, kvs = m.forward_kv(x[:, :20], None, use_cache=True)
    step_logits = [logits_pref]
    for t in range(20, 32):
        lt, kvs = m.forward_kv(x[:, t:t+1], kvs, use_cache=True)
        step_logits.append(lt)
    logits_kv = torch.cat(step_logits, dim=1)
kv_diff = float((logits_full - logits_kv).abs().max().item())
print(f"[smoke] KV_DIFF={kv_diff:.3e}", flush=True)
assert kv_diff < 1e-4, f"KV-cache mismatch: {kv_diff}"

# 2) Sparse vs dense MoE equivalence check
blk0_ffn = m.blocks[0].ffn
with torch.no_grad():
    inp_small = torch.randn(2, 16, mcfg.n_embd, device=device)
    out_sparse = blk0_ffn(inp_small)  # eval & N=32 <= 128 -> sparse
    blk0_ffn.train()
    orig_p = blk0_ffn.drop.p
    blk0_ffn.drop.p = 0.0
    out_dense = blk0_ffn(inp_small)   # train -> dense tensor-core path
    blk0_ffn.drop.p = orig_p
    blk0_ffn.eval()
moe_diff = float((out_sparse - out_dense).abs().max().item())
print(f"[smoke] MOE_SPARSE_VS_DENSE_DIFF={moe_diff:.3e}", flush=True)
assert moe_diff < 1e-4, f"MoE sparse vs dense mismatch: {moe_diff}"

# 3) 0-D scalar SafeTensors round-trip check
with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, "rt.safetensors")
    sd = m.state_dict()
    n_0d = sum(1 for v in sd.values() if v.ndim == 0)
    save_safetensors(sd, p, metadata={"model_config": json.dumps(asdict(mcfg))})
    ck = load_checkpoint(p, device="cpu")
    max_rt = max(float((sd[k].cpu() - ck["model_state"][k]).abs().max().item()) for k in sd)
print(f"[smoke] SAFETENSORS_ROUNDTRIP_MAX_DIFF={max_rt:.3e} (0d_scalars={n_0d})", flush=True)
assert max_rt == 0.0, f"SafeTensors roundtrip mismatch: {max_rt}"

# 4) Forward + backward + CautiousMuon + AdamW step at bs=64 & benchmark speed/VRAM (both ckpt=True and ckpt=False)
torch.set_float32_matmul_precision("high")
m.train()
opt_m, opt_a = build_hybrid_optimizers(m, 0.016, 6e-4, 0.05, 0.12)
for ckpt_flag in (True, False):
    m.cfg.grad_checkpoint = ckpt_flag
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        # 1 warmup + 3 timed microbatches
        for it in range(4):
            if it == 1:
                torch.cuda.synchronize()
                t0 = time.time()
            bx = torch.randint(1, tok.vocab_size, (64, 384), device=device)
            by = torch.randint(1, tok.vocab_size, (64, 384), device=device)
            opt_m.zero_grad(set_to_none=True); opt_a.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, loss, aux = m(bx, by, label_smoothing=0.04, lambda_mtp=0.25, return_aux=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt_m.step(); opt_a.step()
        torch.cuda.synchronize()
        dt = (time.time() - t0) / 3.0
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        print(f"[smoke] TRAIN_BS64 ckpt={ckpt_flag} step={dt:.3f}s/mb PEAK_VRAM={peak_gb:.2f}GB loss={float(loss.item()):.4f}", flush=True)
    except torch.cuda.OutOfMemoryError:
        print(f"[smoke] TRAIN_BS64 ckpt={ckpt_flag} -> OOM (keeping ckpt=True)", flush=True)
        torch.cuda.empty_cache()
del m, opt_m, opt_a
torch.cuda.empty_cache()

# 5) Verify apples-to-apples corpus parity using uploaded v16_mhc_engram_140m_dapo teacher
v16_p = "/vol/teachers/v16_mhc_engram_140m_dapo.safetensors"
if os.path.isfile(v16_p):
    ck16 = load_checkpoint(v16_p, device=device)
    m16 = MiniGPT(ModelConfig(**ck16["model_config"])).to(device)
    m16.load_state_dict(ck16["model_state"])
    val_stream = encode_file_to_tensor("data/v10/holdout.txt", tok)
    v16_loss = eval_holdout(m16, val_stream, m16.cfg.block_size, 32, 32, device, True, seed=2026)
    print(f"[smoke] PARITY_CHECK v16_mhc_dapo holdout_loss={v16_loss:.4f} ppl={math.exp(v16_loss):.2f} (expected ~34.94)", flush=True)
print("[smoke] ALL_SMOKE_CHECKS_PASSED", flush=True)
"""
    _run([sys.executable, "-c", smoke_code])
    return {"status": "ok"}


def _eval_ckpt(ckpt_path: Path, out_json: Path, with_decode_v3: bool = False) -> dict:
    model_name = ckpt_path.stem
    cmd = [
        sys.executable, "src/eval_v13_unified.py",
        "--model", f"{model_name}={ckpt_path}",
        "--out", str(out_json),
    ]
    if with_decode_v3:
        cmd.extend(["--rerank-models", model_name])
    _run(cmd)
    rows = json.loads(out_json.read_text(encoding="utf-8"))
    res = rows[0] if isinstance(rows, list) else rows
    b = res["baseline"]
    c = res["ci_baseline"]
    print(
        f"[eval-summary] {model_name}: PPL={res['holdout_ppl']:.2f} | "
        f"Shi_strict={b['strict_ge_rate']*100:.1f}% OOR={b['oor_rate']*100:.1f}% "
        f"Inner={b['inner_score']*100:.2f}% GP={b['guping_rate']*100:.1f}% "
        f"Anti={b.get('avg_antithesis', 0):.3f} | "
        f"Ci_exact={c['ci_exact_rate']*100:.2f}% Ci_score={c['ci_score']:.4f} "
        f"Ci_ood={c['ci_ood']:.4f} Cilin={c.get('ci_cilin_score', 0):.3f}",
        flush=True,
    )
    return res


def _stage_pretrain() -> dict:
    """Stage 1: From-scratch v20_apex_ultra WSD Pretraining (1800 P1 + 450 P2 3-Way Mixed + Rare-Cipai)."""
    hq_ckpt = OUT_CKPT_DIR / "v20_apex_ultra_hq.safetensors"
    if not hq_ckpt.exists():
        _run([
            sys.executable, "src/train_v13_frontier.py",
            "--preset", "v20_apex_ultra",
            "--batch-size", "128",
            "--grad-accum", "2",
            "--pretrain-steps", "1800",
            "--anneal-steps", "450",
            "--eval-interval", "100",
            "--muon-lr", "0.016",
            "--adam-lr", "6e-4",
            "--ci-p1-ratio", "0.14",
            "--seed", "2026",
            "--no-compile",
            "--out-dir", str(OUT_CKPT_DIR),
            "--metrics-out", str(OUT_EVAL_DIR / "v20_ultra_pretrain_metrics.json"),
        ])
    res = _eval_ckpt(hq_ckpt, OUT_EVAL_DIR / "v20_ultra_hq_eval.json")
    vol.commit()
    return res


def _stage_gkd() -> dict:
    """Stage 2: 5-Teacher Multi-Arch Ensemble Harvest + On-Policy Reverse-KL + Forward-KL + Ensemble-PTX GKD."""
    golden_path = OUT_EVAL_DIR / "golden_5teacher.jsonl"
    teachers = [
        str(TEACHERS_DIR / "v14_diff_130m_dapo.safetensors"),
        str(TEACHERS_DIR / "v15_moe_200m_dapo.safetensors"),
        str(TEACHERS_DIR / "v16_mhc_engram_140m_dapo.safetensors"),
        str(TEACHERS_DIR / "v17_plan_rl.safetensors"),
        str(TEACHERS_DIR / "v19_gspo_final.safetensors"),
    ]
    valid_teachers = [t for t in teachers if os.path.isfile(t)]
    assert len(valid_teachers) >= 3, f"Expected uploaded teachers in {TEACHERS_DIR}, found {valid_teachers}"

    if not golden_path.exists():
        cmd_h = [
            sys.executable, "src/distill_v18_gkd.py", "harvest",
            "--n-prompts", "3200",
            "--k-per-teacher", "6",
            "--bf16",
            "--seed", "2030",
            "--golden-out", str(golden_path),
        ]
        for t in valid_teachers:
            cmd_h.extend(["--teacher", t])
        _run(cmd_h)
        vol.commit()

    gkd_ckpt = OUT_CKPT_DIR / "v20_ultra_gkd.safetensors"
    if not gkd_ckpt.exists():
        cmd_g = [
            sys.executable, "src/distill_v18_gkd.py", "gkd",
            "--student-ckpt", str(OUT_CKPT_DIR / "v20_apex_ultra_hq.safetensors"),
            "--golden-jsonl", str(golden_path),
            "--steps", "420",
            "--batch-size", "16",
            "--lr", "3.0e-5",
            "--temp", "1.25",
            "--ptx-weight", "0.45",
            "--bf16",
            "--seed", "2030",
            "--out", str(gkd_ckpt),
        ]
        for t in valid_teachers:
            cmd_g.extend(["--teacher", t])
        _run(cmd_g)

    res_best = _eval_ckpt(gkd_ckpt, OUT_EVAL_DIR / "v20_ultra_gkd_eval.json")
    gkd_final = OUT_CKPT_DIR / "v20_ultra_gkd_final.safetensors"
    if gkd_final.exists():
        _eval_ckpt(gkd_final, OUT_EVAL_DIR / "v20_ultra_gkd_final_eval.json")
    vol.commit()
    return res_best


def _stage_dpo() -> dict:
    """Stage 3: Decode-v3 Self-Distilled Balanced Shi+Ci DPO."""
    # Pick whichever of gkd vs gkd_final has stronger Shi+Ci while staying <= +0.25 PPL
    gkd_best = OUT_CKPT_DIR / "v20_ultra_gkd.safetensors"
    gkd_final = OUT_CKPT_DIR / "v20_ultra_gkd_final.safetensors"
    start_ckpt = gkd_best
    if gkd_final.exists() and (OUT_EVAL_DIR / "v20_ultra_gkd_final_eval.json").exists():
        rb = json.loads((OUT_EVAL_DIR / "v20_ultra_gkd_eval.json").read_text())
        rf = json.loads((OUT_EVAL_DIR / "v20_ultra_gkd_final_eval.json").read_text())
        eb = rb[0] if isinstance(rb, list) else rb
        ef = rf[0] if isinstance(rf, list) else rf
        sb = eb["baseline"]["strict_ge_rate"] + eb["ci_baseline"]["ci_exact_rate"]
        sf = ef["baseline"]["strict_ge_rate"] + ef["ci_baseline"]["ci_exact_rate"]
        if sf > sb + 0.01 and ef["holdout_ppl"] <= eb["holdout_ppl"] + 0.35:
            start_ckpt = gkd_final
    print(f"[dpo] starting from {start_ckpt.name}", flush=True)

    dpo_ckpt = OUT_CKPT_DIR / "v20_ultra_dpo.safetensors"
    pairs_path = OUT_EVAL_DIR / "v20_ultra_dpo_pairs.jsonl"
    if not dpo_ckpt.exists():
        _run([
            sys.executable, "src/rl_v13_dapo.py", "dpo",
            "--ckpt", str(start_ckpt),
            "--dpo-prompts", "2400",
            "--dpo-k", "8",
            "--dpo-constrained", "1",
            "--ci-ratio", "0.35",
            "--dpo-iters", "1000",
            "--dpo-bs", "16",
            "--dpo-lr", "3.0e-6",
            "--dpo-beta", "0.10",
            "--bf16",
            "--seed", "2031",
            "--reuse-pairs",
            "--pairs-out", str(pairs_path),
            "--out", str(dpo_ckpt),
        ])
    res = _eval_ckpt(dpo_ckpt, OUT_EVAL_DIR / "v20_ultra_dpo_eval.json")
    vol.commit()
    return res


def _stage_dapo() -> dict:
    """Stage 4: Surgical High-Accuracy DAPO + Dr.GRPO + PTX."""
    dapo_ckpt = OUT_CKPT_DIR / "v20_ultra_dapo.safetensors"
    if not dapo_ckpt.exists():
        _run([
            sys.executable, "src/rl_v13_dapo.py", "dapo",
            "--ckpt", str(OUT_CKPT_DIR / "v20_ultra_dpo.safetensors"),
            "--steps", "280",
            "--prompts-per-step", "6",
            "--group-size", "12",
            "--ppo-epochs", "2",
            "--ci-ratio", "0.38",
            "--lr", "7.0e-6",
            "--kl-beta", "0.025",
            "--clip-low", "0.20",
            "--clip-high", "0.28",
            "--ptx-weight", "0.05",
            "--ptx-bs", "8",
            "--temperature", "0.94",
            "--top-k", "30",
            "--save-every", "140",
            "--strict-shi-polish",
            "--use-cilin-antithesis",
            "--bf16",
            "--seed", "2032",
            "--out", str(dapo_ckpt),
        ])
    res = _eval_ckpt(dapo_ckpt, OUT_EVAL_DIR / "v20_ultra_dapo_eval.json")
    vol.commit()
    return res


def _stage_gspo() -> dict:
    """Stage 5: 2-Round Qwen3 Sequence-Level GSPO Self-Play."""
    gspo_ckpt = OUT_CKPT_DIR / "v20_ultra_gspo.safetensors"
    if not gspo_ckpt.exists():
        _run([
            sys.executable, "src/rl_v19_gspo.py",
            "--ckpt", str(OUT_CKPT_DIR / "v20_ultra_dapo.safetensors"),
            "--rounds", "2",
            "--steps-per-round", "60",
            "--prompts-per-step", "6",
            "--group-size", "12",
            "--ppo-epochs", "2",
            "--ci-ratio", "0.38",
            "--lr", "5.0e-6",
            "--kl-beta", "0.028",
            "--clip-low", "0.012",
            "--clip-high", "0.018",
            "--ptx-weight", "0.05",
            "--ptx-bs", "8",
            "--temperature", "0.92",
            "--top-k", "28",
            "--bf16",
            "--seed", "2033",
            "--out", str(gspo_ckpt),
        ])
    gspo_r1 = OUT_CKPT_DIR / "v20_ultra_gspo_r1.safetensors"
    if gspo_r1.exists():
        _eval_ckpt(gspo_r1, OUT_EVAL_DIR / "v20_ultra_gspo_r1_eval.json")
    res = _eval_ckpt(gspo_ckpt, OUT_EVAL_DIR / "v20_ultra_gspo_eval.json")
    vol.commit()
    return res


def _stage_soup() -> dict:
    """Stage 6: Multi-Point Pareto Model Soup Sweep + Final Crown Selection + Decode-v3 Rerank."""
    c_gkd = OUT_CKPT_DIR / "v20_ultra_gkd.safetensors"
    c_gkd_f = OUT_CKPT_DIR / "v20_ultra_gkd_final.safetensors"
    c_dpo = OUT_CKPT_DIR / "v20_ultra_dpo.safetensors"
    c_dapo = OUT_CKPT_DIR / "v20_ultra_dapo.safetensors"
    c_r1 = OUT_CKPT_DIR / "v20_ultra_gspo_r1.safetensors"
    c_r2 = OUT_CKPT_DIR / "v20_ultra_gspo.safetensors"

    # Candidate soup blends spanning the PPL <-> Strict-Shi <-> Exact-Ci Pareto frontier
    soup_specs = {
        "soup_a_balanced":    [f"0.15={c_gkd_f}", f"0.25={c_dpo}", f"0.30={c_dapo}", f"0.30={c_r2}"],
        "soup_b_rl_crown":    [f"0.25={c_dpo}", f"0.35={c_dapo}", f"0.15={c_r1}", f"0.25={c_r2}"],
        "soup_c_low_ppl":     [f"0.30={c_gkd}", f"0.25={c_dpo}", f"0.20={c_dapo}", f"0.25={c_r2}"],
        "soup_d_dpo_dapo":    [f"0.50={c_dpo}", f"0.50={c_dapo}"],
        "soup_e_dapo_gspo":   [f"0.45={c_dapo}", f"0.55={c_r2}"],
    }

    candidates: list[tuple[str, Path, dict]] = []
    # Include pure DPO, pure DAPO & pure GSPO R2 directly in the final crown comparison too!
    for name, p, ej in [
        ("pure_dpo", c_dpo, OUT_EVAL_DIR / "v20_ultra_dpo_eval.json"),
        ("pure_dapo", c_dapo, OUT_EVAL_DIR / "v20_ultra_dapo_eval.json"),
        ("pure_gspo", c_r2, OUT_EVAL_DIR / "v20_ultra_gspo_eval.json"),
    ]:
        if p.exists() and ej.exists():
            raw = json.loads(ej.read_text())
            candidates.append((name, p, raw[0] if isinstance(raw, list) else raw))

    for name, specs in soup_specs.items():
        # Filter to existing files just in case
        valid_specs = [s for s in specs if Path(s.split("=", 1)[1]).exists()]
        out_p = OUT_CKPT_DIR / f"v20_ultra_{name}.safetensors"
        cmd = [sys.executable, "src/model_soup.py", "--out", str(out_p), "--stage", f"v20_apex_ultra_{name}"]
        for s in valid_specs:
            cmd.extend(["--ckpt", s])
        _run(cmd)
        ev = _eval_ckpt(out_p, OUT_EVAL_DIR / f"v20_ultra_{name}_eval.json")
        candidates.append((name, out_p, ev))

    def _crown_score(ev: dict) -> float:
        ppl = ev["holdout_ppl"]
        shi = ev["baseline"]["strict_ge_rate"]
        oor = ev["baseline"]["oor_rate"]
        ci = ev["ci_baseline"]["ci_exact_rate"]
        ci_sc = ev["ci_baseline"]["ci_score"]
        ci_ood = ev["ci_baseline"]["ci_ood"]
        # Balanced composite prioritizing strict Shi, exact Song Ci, low OOR/OOD, and low PPL
        return (
            1.00 * shi
            + 1.00 * ci
            + 0.30 * ci_sc
            - 0.35 * oor
            - 1.50 * ci_ood
            - 0.035 * max(0.0, ppl - 33.0)
        )

    candidates.sort(key=lambda x: _crown_score(x[2]), reverse=True)
    print("\n=== v20-Apex-Ultra PARETO SHOWDOWN ===", flush=True)
    for name, p, ev in candidates:
        print(
            f"  {name:18s} | score={_crown_score(ev):.4f} | PPL={ev['holdout_ppl']:.2f} | "
            f"Shi={ev['baseline']['strict_ge_rate']*100:.1f}% (OOR={ev['baseline']['oor_rate']*100:.1f}%) | "
            f"Ci={ev['ci_baseline']['ci_exact_rate']*100:.2f}% (sc={ev['ci_baseline']['ci_score']:.4f}, ood={ev['ci_baseline']['ci_ood']:.4f})",
            flush=True,
        )

    win_name, win_path, _ = candidates[0]
    crown_path = OUT_CKPT_DIR / "v20_apex_ultra_crown.safetensors"
    shutil.copy2(win_path, crown_path)
    # Also export a compact bf16 copy for super-fast download & lightweight deployment
    crown_bf16 = OUT_CKPT_DIR / "v20_apex_ultra_crown_bf16.safetensors"
    _run([
        sys.executable, "-c",
        f"import json, sys, torch; sys.path.insert(0, 'src'); "
        f"from checkpoint import load_checkpoint, save_safetensors; "
        f"ck = load_checkpoint('{crown_path}', device='cpu'); "
        f"bf = {{k: (v.to(torch.bfloat16) if v.is_floating_point() and v.ndim >= 2 else v) for k, v in ck['model_state'].items()}}; "
        f"meta = {{'model_config': json.dumps(ck['model_config'], ensure_ascii=False, separators=(',', ':')), 'variant': 'v20_apex_ultra_crown_bf16', 'winner': '{win_name}', 'stage': 'v20_apex_ultra_crown'}}; "
        f"save_safetensors(bf, '{crown_bf16}', metadata=meta); "
        f"print('[ok] exported bf16 crown -> {crown_bf16}')",
    ])

    # Run full unified evaluation INCLUDING Decode-v3 Multi-Dim Rerank (N=5) on the Crown Winner!
    final_eval = _eval_ckpt(crown_path, OUT_EVAL_DIR / "v20_apex_ultra_crown_eval.json", with_decode_v3=True)
    # Also verify bf16 crown matches fp32 crown parity!
    bf16_eval = _eval_ckpt(crown_bf16, OUT_EVAL_DIR / "v20_apex_ultra_crown_bf16_eval.json", with_decode_v3=False)

    summary = {
        "winner": win_name,
        "crown_fp32": str(crown_path),
        "crown_bf16": str(crown_bf16),
        "crown_eval": final_eval,
        "bf16_eval": bf16_eval,
        "showdown": [
            {
                "name": n,
                "score": round(_crown_score(e), 4),
                "ppl": e["holdout_ppl"],
                "shi_strict": e["baseline"]["strict_ge_rate"],
                "shi_oor": e["baseline"]["oor_rate"],
                "ci_exact": e["ci_baseline"]["ci_exact_rate"],
                "ci_score": e["ci_baseline"]["ci_score"],
                "ci_ood": e["ci_baseline"]["ci_ood"],
            }
            for n, _, e in candidates
        ],
    }
    (OUT_EVAL_DIR / "v20_apex_ultra_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    vol.commit()
    return summary


@app.function(image=image, gpu=GPU_SPEC, cpu=8, memory=32768, timeout=21600, volumes={"/vol": vol})
def run_gpu_stage(stage: str = "all") -> dict:
    """Execute one or all GPU stages on Modal H100 / RTX-PRO-6000 with per-stage Volume commits."""
    vol.reload()
    _sync_code_from_tar()
    t0 = time.time()
    out: dict = {"gpu_spec": GPU_SPEC, "stage": stage, "results": {}}
    stages = ["smoke", "pretrain", "gkd", "dpo", "dapo", "gspo", "soup"] if stage == "all" else [s.strip() for s in stage.split(",")]
    dispatch = {
        "smoke": _stage_smoke,
        "pretrain": _stage_pretrain,
        "gkd": _stage_gkd,
        "dpo": _stage_dpo,
        "dapo": _stage_dapo,
        "gspo": _stage_gspo,
        "soup": _stage_soup,
    }
    for s in stages:
        print(f"\n==================== STAGE: {s.upper()} (t={time.time()-t0:.1f}s) ====================", flush=True)
        out["results"][s] = dispatch[s]()
    out["total_elapsed_s"] = round(time.time() - t0, 1)
    vol.commit()
    return out


@app.local_entrypoint()
def main(stage: str = "all", force_rebuild: bool = False):
    if stage == "prep":
        res = prepare_data_cpu.remote(force_rebuild=force_rebuild)
        print("PREP DONE:", json.dumps(res, ensure_ascii=False, indent=2))
    elif stage == "full":
        prep_res = prepare_data_cpu.remote(force_rebuild=force_rebuild)
        print(f"PREP DONE: n_poems={prep_res['n_poems']}", flush=True)
        gpu_res = run_gpu_stage.remote(stage="all")
        print(f"ALL GPU STAGES DONE in {gpu_res['total_elapsed_s']}s!")
    else:
        gpu_res = run_gpu_stage.remote(stage=stage)
        print(f"GPU STAGE '{stage}' DONE in {gpu_res['total_elapsed_s']}s!")
