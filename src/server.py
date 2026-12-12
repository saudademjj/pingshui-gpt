"""mini-GPT 唐诗生成 Web 服务

提供 HTTP API：
- GET    /                  静态前端页面
- POST   /api/generate      生成诗歌（自动持久化到数据库）
- GET    /api/info          模型信息
- GET    /api/health        健康检查
- GET    /api/history       历史记录列表（分页 / 过滤 / 收藏）
- GET    /api/history/stats 统计信息
- POST   /api/history/{id}/favorite  收藏 / 取消收藏
- DELETE /api/history/{id}  删除一条记录

启动：
  python src/server.py --host 0.0.0.0 --port 8088
"""
from __future__ import annotations
import argparse
import json
import os
import re
import sys
import threading
import time
from collections import defaultdict, deque
from typing import Optional

import torch
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from config import ModelConfig, TrainConfig, device_info
from checkpoint import load_checkpoint
from tokenizer import (
    BOS_TOKEN, EOS_TOKEN, FMT_TOKEN_MAP, TONE_TOKEN_MAP, TITLE_SEP_TOKEN, CharTokenizer,
)
from model import MiniGPT
from format_poem import FORMAT_SPEC, pretty, validate_format
from db import get_db, now_iso


# 全局加载一次模型
_LOCK = threading.Lock()
_state = {
    "model": None,
    "tokenizer": None,
    "ckpt": None,
    "device": None,
    "use_bos_eos": False,
    "use_format_tokens": False,
    "use_title_slot": False,
    "use_tone_tokens": False,
    "pingshui": None,
    "masks": None,
    "version": "v7",
}


def _detect_version(ckpt: dict, mcfg: ModelConfig, use_format_tokens: bool) -> str:
    """根据 checkpoint 元信息推断模型版本号。

    优先使用结构特征（如 v12 GQA）与 checkpoint 内的 ``variant`` 字段，
    否则根据结构特征回退判断。
    """
    variant = str(ckpt.get("variant") or "")
    stage = str(ckpt.get("stage") or "")
    n_kv = getattr(mcfg, "n_kv_head", 0) or 0
    for tag in ("v20", "v19", "v18", "v17", "v16", "v15", "v14", "v13"):
        if variant.startswith(tag) or stage.startswith(tag):
            return tag
    if getattr(mcfg, "use_mhc", False) and getattr(mcfg, "use_moe", False):
        return "v20"
    if getattr(mcfg, "use_mhc", False) or getattr(mcfg, "use_engram", False):
        return "v16"
    if getattr(mcfg, "use_moe", False):
        return "v15"
    if getattr(mcfg, "use_diff_attn", False):
        return "v14"
    if getattr(mcfg, "use_gated_attn", False):
        return "v13"
    if variant.startswith("v12") or (n_kv > 0 and n_kv != mcfg.n_head):
        return "v12"
    if variant.startswith("v11"):
        return "v11"
    if variant.startswith("v10"):
        return "v10"
    if variant.startswith("v9"):
        return "v9"
    if variant.startswith("v8"):
        return "v8"
    if variant.startswith("v7"):
        return "v7"
    if getattr(mcfg, "use_swiglu", False) or getattr(mcfg, "use_prosody_head", False):
        return "v10"
    if getattr(mcfg, "block_size", 0) >= 256 or getattr(mcfg, "n_layer", 0) >= 8:
        return "v7"
    if use_format_tokens:
        return "v6"
    return "v5"


def load_model_once(ckpt_path: str, tok_path: str):
    if _state["model"] is not None:
        return
    with _LOCK:
        if _state["model"] is not None:
            return
        device = "mps" if torch.backends.mps.is_available() else (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        tokenizer = CharTokenizer.load(tok_path)
        ckpt = load_checkpoint(ckpt_path, device=device)
        mcfg = ModelConfig(**ckpt["model_config"])
        model = MiniGPT(mcfg).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        _state["model"] = model
        _state["tokenizer"] = tokenizer
        _state["ckpt"] = ckpt
        _state["device"] = device
        _state["mcfg"] = mcfg
        _state["use_bos_eos"] = BOS_TOKEN in tokenizer.stoi and EOS_TOKEN in tokenizer.stoi
        _state["use_format_tokens"] = all(tok in tokenizer.stoi for tok in FMT_TOKEN_MAP.values())
        _state["use_tone_tokens"] = all(tok in tokenizer.stoi for tok in TONE_TOKEN_MAP.values())
        _state["use_title_slot"] = TITLE_SEP_TOKEN in tokenizer.stoi
        _state["version"] = _detect_version(ckpt, mcfg, _state["use_format_tokens"])
        # v9–v20：加载平水韵表并预计算约束解码所需的词表掩码（用于格律约束生成）
        if _state["version"] in ("v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20"):
            try:
                from pingshui import PingshuiTable
                from constrained_decode import VocabMasks
                ps_path = os.environ.get("PINGSHUI_PATH", "data/v9/pingshui_table.json")
                ps = PingshuiTable.load(ps_path)
                _state["pingshui"] = ps
                _state["masks"] = VocabMasks.build(tokenizer, ps, device=device)
                print(f"[server] {_state['version']} constrained decoding ready (pingshui={ps_path})")
            except Exception as e:
                print(f"[server] WARN: 约束解码初始化失败，将退化为普通采样: {e}")
        print(
            f"[server] model loaded on {device}, version={_state['version']}, "
            f"use_bos_eos={_state['use_bos_eos']}, "
            f"use_format_tokens={_state['use_format_tokens']}, "
            f"use_tone_tokens={_state['use_tone_tokens']}, "
            f"use_title_slot={_state['use_title_slot']}"
        )


# ---------- 限流 & 输入校验 ----------

class SlidingWindowLimiter:
    """简单的每 IP 滑动窗口限流器（线程安全，内存型）。

    适合单进程部署；多 worker 时各自独立计数（已足够防脚本刷库）。
    """

    def __init__(self, max_requests: int, window_seconds: float) -> None:
        self.max_requests = max_requests
        self.window = window_seconds
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()
        self._last_gc = time.time()

    def check(self, key: str) -> tuple[bool, float]:
        """返回 (是否放行, 距离可重试的秒数)。"""
        now = time.time()
        with self._lock:
            dq = self._hits[key]
            cutoff = now - self.window
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                retry = self.window - (now - dq[0])
                return False, max(0.0, retry)
            dq.append(now)
            # 周期性清理空闲 IP，避免内存增长
            if now - self._last_gc > 300:
                for k in [k for k, v in self._hits.items() if not v]:
                    del self._hits[k]
                self._last_gc = now
            return True, 0.0


# 每 IP 限流：生成端点较严（写库 + 吃 CPU），可用环境变量覆盖
_GEN_RATE = int(os.environ.get("GEN_RATE_PER_MIN", "10"))
_generate_limiter = SlidingWindowLimiter(max_requests=_GEN_RATE, window_seconds=60.0)

# prompt 白名单：仅允许中文（含扩展区基本面）、常见中文标点与空白
_PROMPT_OK = re.compile(r"^[\u3400-\u9fff\u3000-\u303f\uff00-\uffef，。！？；、：·\s]+$")


def _client_ip(request: Request) -> str:
    """获取客户端 IP；仅在显式配置 TRUST_PROXY=1 时信任反向代理透传的 X-Forwarded-For。"""
    trust_proxy = os.environ.get("TRUST_PROXY", "").strip().lower() in ("1", "true", "yes")
    if trust_proxy:
        xff = request.headers.get("x-forwarded-for")
        if xff:
            return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _validate_prompt(prompt: str) -> str:
    prompt = prompt.strip()
    if not prompt:
        raise HTTPException(400, "起句不能为空")
    if len(prompt) > 32:
        raise HTTPException(400, "起句过长")
    if not _PROMPT_OK.match(prompt):
        raise HTTPException(400, "起句仅支持中文与常见标点")
    return prompt


# ---------- API ----------

class GenerateRequest(BaseModel):
    prompt: str = Field(..., max_length=64, description="续写起始文本")
    format: Optional[str] = Field(None, pattern="^(5jj|7jj|5lv|7lv)$", description="v6 格式条件")
    strategy: str = Field("topk", pattern="^(greedy|temperature|topk|topp)$")
    temperature: float = Field(0.9, ge=0.0, le=2.0)
    top_k: int = Field(20, ge=0, le=200)
    top_p: float = Field(0.9, ge=0.0, le=1.0)
    max_new_tokens: int = Field(80, ge=10, le=200)
    repetition_penalty: float = Field(1.15, ge=1.0, le=2.0)
    seed: Optional[int] = Field(None)
    constrained: bool = Field(True, description="格律约束解码 v3（保证格式/平仄/不出韵/不重韵），需指定 format")
    tone: Optional[int] = Field(None, ge=1, le=4, description="可选平仄谱 1-4（不填时自动按五/七言选正格）")
    inner_tone: bool = Field(True, description="启用 v11 句内 2/4/6 平仄与防三平调硬约束")
    client_id: Optional[str] = Field(None, max_length=64, description="匿名客户端标识")


class GenerateResponse(BaseModel):
    id: Optional[int] = None
    text: str
    pretty: str
    elapsed_ms: float
    tokens: int
    format: Optional[str] = None
    format_ok: Optional[bool] = None
    created_at: Optional[str] = None


class FavoriteRequest(BaseModel):
    favorite: bool = True
    client_id: Optional[str] = Field(None, max_length=64)


def _cors_origins() -> list[str]:
    raw = os.environ.get("CORS_ALLOW_ORIGINS", "").strip()
    if not raw:
        return []
    return [o.strip() for o in raw.split(",") if o.strip()]


app = FastAPI(title="Mini-GPT Poetry", version="v20")
_ALLOWED_ORIGINS = _cors_origins()
if _ALLOWED_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_ALLOWED_ORIGINS,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type"],
    )


def _default_ckpt_and_tok() -> tuple[str, str]:
    candidates = [
        ("checkpoints/v20_ultra_gspo_r1.safetensors", "checkpoints/tokenizer_v10.json"),
        ("checkpoints/v20_ultra/v20_ultra_gspo_r1.safetensors", "checkpoints/tokenizer_v10.json"),
        ("checkpoints/v20_apex_ultra_crown.safetensors", "checkpoints/tokenizer_v10.json"),
        ("checkpoints/v20_ultra/v20_apex_ultra_crown.safetensors", "checkpoints/tokenizer_v10.json"),
        ("checkpoints/v20_apex_frontier.safetensors", "checkpoints/tokenizer_v10.json"),
        ("checkpoints/v20/v20_apex_frontier.safetensors", "checkpoints/tokenizer_v10.json"),
        ("checkpoints/v16_mhc_engram_140m_dapo.safetensors", "checkpoints/tokenizer_v10.json"),
        ("checkpoints/v16/v16_mhc_engram_140m_dapo.safetensors", "checkpoints/tokenizer_v10.json"),
        ("checkpoints/v12_modern_100m_grpo.safetensors", "checkpoints/tokenizer_v10.json"),
        ("checkpoints/v12/v12_modern_100m_grpo.safetensors", "checkpoints/tokenizer_v10.json"),
        ("checkpoints/v11_sm_grpo.safetensors", "checkpoints/tokenizer_v10.json"),
        ("checkpoints/v11/v11_sm_grpo.safetensors", "checkpoints/tokenizer_v10.json"),
        ("checkpoints/v10_sm_hq.safetensors", "checkpoints/tokenizer_v10.json"),
        ("checkpoints/v10_sm_hq.pt", "checkpoints/tokenizer_v10.json"),
        ("checkpoints/v10/v10_sm_hq.pt", "checkpoints/tokenizer_v10.json"),
        ("checkpoints/mini_gpt_v9.safetensors", "checkpoints/tokenizer_v9.json"),
        ("checkpoints/mini_gpt_v9.pt", "checkpoints/tokenizer_v9.json"),
    ]
    for c, t in candidates:
        if os.path.exists(c) and os.path.exists(t):
            return c, t
    return ("checkpoints/v11_sm_grpo.safetensors", "checkpoints/tokenizer_v10.json")


@app.on_event("startup")
def _startup():
    default_ckpt, default_tok = _default_ckpt_and_tok()
    ckpt = os.environ.get("MODEL_CKPT", default_ckpt)
    tok = os.environ.get("TOKENIZER_PATH", default_tok)
    load_model_once(ckpt, tok)
    # 初始化数据库（持久化用户生成的古诗）
    try:
        get_db()
        print("[server] poem database ready")
    except Exception as e:
        print(f"[server] WARN: database init failed: {e}")


@app.get("/api/health")
def health():
    return {"ok": True, "model_loaded": _state["model"] is not None}


@app.get("/api/info")
def info():
    if _state["model"] is None:
        raise HTTPException(503, "model not loaded")
    mcfg = _state["mcfg"]
    ckpt = _state["ckpt"]
    val_loss = ckpt.get("val_loss")
    return {
        "version": _state["version"],
        "device": device_info(_state["device"]),
        "params_M": round(_state["model"].num_params() / 1e6, 2),
        "n_layer": mcfg.n_layer,
        "n_head": mcfg.n_head,
        "n_kv_head": getattr(mcfg, "n_kv_head", 0) or mcfg.n_head,
        "n_embd": mcfg.n_embd,
        "block_size": mcfg.block_size,
        "vocab_size": mcfg.vocab_size,
        "formats": list(FORMAT_SPEC.keys()) if _state["use_format_tokens"] else [],
        "constrained_decoding": _state.get("masks") is not None,
        "tone_tokens": _state.get("use_tone_tokens", False),
        "title_slot": _state.get("use_title_slot", False),
        "step": ckpt.get("step"),
        "variant": ckpt.get("variant"),
        "val_loss": round(val_loss, 4) if isinstance(val_loss, (int, float)) else None,
    }


@app.post("/api/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest, request: Request):
    if _state["model"] is None:
        raise HTTPException(503, "model not loaded")

    # 每 IP 限流
    ip = _client_ip(request)
    ok, retry = _generate_limiter.check(ip)
    if not ok:
        raise HTTPException(
            status_code=429,
            detail="请求过于频繁，请稍候再试",
            headers={"Retry-After": str(int(retry) + 1)},
        )

    model = _state["model"]
    tokenizer = _state["tokenizer"]
    device = _state["device"]
    use_bos_eos = _state["use_bos_eos"]

    # 安全检查：prompt 仅允许中文 / 常见标点
    prompt = _validate_prompt(req.prompt)

    if req.seed is not None:
        torch.manual_seed(req.seed)

    version = _state["version"]
    use_constrained = (
        version in ("v9", "v10", "v11", "v12") and req.constrained and req.format
        and _state.get("masks") is not None and _state.get("pingshui") is not None
    )

    t0 = time.time()
    if use_constrained:
        # Decode v3：prompt 作为标题主题，句末锁韵 + 句内 2/4/6 平仄 + 防三平调 + 禁重韵
        from constrained_decode import constrained_generate
        eff_tone = req.tone if req.tone in (1, 2, 3, 4) else (
            (3 if req.format.startswith("7") else 1) if req.inner_tone else None
        )
        with torch.no_grad():
            text, _stats = constrained_generate(
                model, tokenizer, _state["masks"], req.format,
                rhyme_mode="auto", pingshui=_state["pingshui"],
                tone_pattern=eff_tone,
                title=prompt, prompt="",
                temperature=(req.temperature if req.strategy != "greedy" else 0.0),
                top_k=(req.top_k if req.strategy in ("topk", "temperature") else 20),
                repetition_penalty=req.repetition_penalty,
                max_new_tokens=req.max_new_tokens if req.max_new_tokens >= 100 else 160,
                enforce_inner_tone=req.inner_tone,
                device=device,
            )
        # 约束解码内部已数到目标句数；token 数按解码文本汉字估算
        n_tokens = sum(1 for c in text if "一" <= c <= "鿿")
    else:
        # 策略 → kwargs（普通采样路径，兼容 v5–v9）
        if req.strategy == "greedy":
            kwargs = dict(temperature=0.0, top_k=None, top_p=None)
        elif req.strategy == "temperature":
            kwargs = dict(temperature=req.temperature, top_k=None, top_p=None)
        elif req.strategy == "topk":
            kwargs = dict(temperature=req.temperature, top_k=req.top_k, top_p=None)
        else:
            kwargs = dict(temperature=req.temperature, top_k=None, top_p=req.top_p)
        kwargs["repetition_penalty"] = req.repetition_penalty

        if use_bos_eos:
            kwargs["eos_id"] = tokenizer.eos_id
            kwargs["min_new_tokens"] = 12
            input_ids = [tokenizer.bos_id]
            if req.format:
                fmt_tok = FMT_TOKEN_MAP[req.format]
                if fmt_tok not in tokenizer.stoi:
                    raise HTTPException(400, "当前模型不支持格式条件生成，请加载 v6+ tokenizer/model")
                input_ids.append(tokenizer.stoi[fmt_tok])
            # v9：prompt 放入 [TITLE] 槽，正文从空开始，避免把 prompt 当标题续写导致首句错位
            if _state["use_title_slot"]:
                input_ids += tokenizer.encode(prompt)
                input_ids.append(tokenizer.stoi[TITLE_SEP_TOKEN])
            else:
                input_ids += tokenizer.encode(prompt)
        else:
            if req.format:
                raise HTTPException(400, "当前模型不支持格式条件生成，请加载 v6+ tokenizer/model")
            input_ids = tokenizer.encode(prompt)

        with torch.no_grad():
            ids = torch.tensor([input_ids], dtype=torch.long, device=device)
            out = model.generate(ids, max_new_tokens=req.max_new_tokens, **kwargs)
        text = tokenizer.decode(out[0].tolist())
        n_tokens = int(out.size(1) - len(input_ids))
    dt = (time.time() - t0) * 1000.0

    pretty_text = pretty(text, max_line=20)
    format_ok = validate_format(text, req.format) if req.format else None
    created_at = now_iso()

    # 持久化到数据库（失败不影响生成结果返回）
    poem_id: Optional[int] = None
    try:
        poem_id = get_db().insert_poem({
            "created_at": created_at,
            "client_id": ((req.client_id or "").strip() or None),
            "prompt": prompt,
            "format": req.format,
            "format_ok": (1 if format_ok else 0) if format_ok is not None else None,
            "strategy": req.strategy,
            "temperature": req.temperature,
            "top_k": req.top_k,
            "top_p": req.top_p,
            "repetition_penalty": req.repetition_penalty,
            "max_new_tokens": req.max_new_tokens,
            "seed": req.seed,
            "text": text,
            "pretty": pretty_text,
            "tokens": n_tokens,
            "elapsed_ms": round(dt, 1),
            "device": _state["device"],
            "version": _state["version"],
            "favorite": 0,
        })
    except Exception as e:
        print(f"[server] WARN: failed to persist poem: {e}")

    return GenerateResponse(
        id=poem_id,
        text=text,
        pretty=pretty_text,
        elapsed_ms=round(dt, 1),
        tokens=n_tokens,
        format=req.format,
        format_ok=format_ok,
        created_at=created_at,
    )


# ---------- 历史记录 API ----------

def _poem_row_to_public(row: dict) -> dict:
    """把数据库行转换为前端友好的字段（含中文格式名）。"""
    fmt_names = {"5jj": "五言绝句", "7jj": "七言绝句", "5lv": "五言律诗", "7lv": "七言律诗"}
    return {
        "id": row["id"],
        "created_at": row["created_at"],
        "prompt": row["prompt"],
        "format": row["format"],
        "format_name": fmt_names.get(row.get("format") or "", "自由生成"),
        "format_ok": bool(row["format_ok"]) if row.get("format_ok") is not None else None,
        "strategy": row.get("strategy"),
        "text": row["text"],
        "pretty": row["pretty"],
        "tokens": row.get("tokens"),
        "elapsed_ms": row.get("elapsed_ms"),
        "version": row.get("version"),
        "favorite": bool(row.get("favorite")),
    }


@app.get("/api/history")
def history(
    scope: str = Query("all", pattern="^(all|mine)$"),
    fmt: Optional[str] = Query(None, pattern="^(5jj|7jj|5lv|7lv)$"),
    favorite: bool = Query(False),
    client_id: Optional[str] = Query(None, max_length=64),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    db = get_db()
    rows, total = db.list_poems(
        client_id=client_id,
        fmt=fmt,
        favorite_only=favorite,
        scope=scope,
        limit=limit,
        offset=offset,
    )
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "items": [_poem_row_to_public(r) for r in rows],
    }


@app.get("/api/history/stats")
def history_stats():
    return get_db().stats()


@app.get("/api/history/{poem_id}")
def history_item(poem_id: int):
    row = get_db().get_poem(poem_id)
    if not row:
        raise HTTPException(404, "记录不存在")
    return _poem_row_to_public(row)


@app.post("/api/history/{poem_id}/favorite")
def favorite_poem(poem_id: int, req: FavoriteRequest):
    cid = (req.client_id or "").strip()
    if not cid:
        raise HTTPException(400, "缺少 client_id")
    ok = get_db().set_favorite(poem_id, req.favorite, client_id=cid)
    if not ok:
        raise HTTPException(404, "记录不存在或无权限")
    return {"ok": True, "id": poem_id, "favorite": req.favorite}


@app.delete("/api/history/{poem_id}")
def delete_poem(poem_id: int, client_id: Optional[str] = Query(None, max_length=64)):
    cid = (client_id or "").strip()
    if not cid:
        raise HTTPException(400, "缺少 client_id")
    ok = get_db().delete_poem(poem_id, client_id=cid)
    if not ok:
        raise HTTPException(404, "记录不存在或无权限")
    return {"ok": True, "id": poem_id}


# 静态文件
_WEB_DIR = os.path.join(os.path.dirname(_HERE), "web")
if os.path.exists(_WEB_DIR):
    app.mount("/static", StaticFiles(directory=_WEB_DIR), name="static")

    @app.get("/")
    def index():
        idx = os.path.join(_WEB_DIR, "index.html")
        if os.path.exists(idx):
            return FileResponse(idx)
        return JSONResponse({"msg": "frontend not built"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8088)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    import uvicorn
    uvicorn.run("server:app", host=args.host, port=args.port, workers=args.workers, reload=False)


if __name__ == "__main__":
    main()
