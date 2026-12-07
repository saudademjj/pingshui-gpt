"""SQLite 持久化层 —— 保存用户生成的古诗，提供历史记录查询。

设计目标：
- 零额外依赖，使用 Python 标准库 sqlite3，文件型数据库可随服务重启而持久化。
- 线程安全：FastAPI 同步端点跑在线程池中，这里用单连接 + 全局锁保护写入，
  开启 WAL 模式提升并发读性能。
- 匿名用户：浏览器端生成 client_id（localStorage），用于区分“我的”与“全部”。

表结构见 ``_SCHEMA``。
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any, Optional


_SCHEMA = """
CREATE TABLE IF NOT EXISTS poems (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at          TEXT    NOT NULL,
    client_id           TEXT,
    prompt              TEXT    NOT NULL,
    format              TEXT,
    format_ok           INTEGER,
    strategy            TEXT,
    temperature         REAL,
    top_k               INTEGER,
    top_p               REAL,
    repetition_penalty  REAL,
    max_new_tokens      INTEGER,
    seed                INTEGER,
    text                TEXT    NOT NULL,
    pretty              TEXT    NOT NULL,
    tokens              INTEGER,
    elapsed_ms          REAL,
    device              TEXT,
    version             TEXT,
    favorite            INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_poems_created  ON poems(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_poems_client   ON poems(client_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_poems_favorite ON poems(favorite, created_at DESC);
"""

_COLUMNS = [
    "id", "created_at", "client_id", "prompt", "format", "format_ok",
    "strategy", "temperature", "top_k", "top_p", "repetition_penalty",
    "max_new_tokens", "seed", "text", "pretty", "tokens", "elapsed_ms",
    "device", "version", "favorite",
]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class PoemDB:
    """轻量 SQLite 封装。"""

    def __init__(self, path: str) -> None:
        self.path = path
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    # ---------- 写入 ----------
    def insert_poem(self, record: dict[str, Any]) -> int:
        cols = [c for c in _COLUMNS if c != "id"]
        values = [record.get(c) for c in cols]
        placeholders = ", ".join(["?"] * len(cols))
        sql = f"INSERT INTO poems ({', '.join(cols)}) VALUES ({placeholders})"
        with self._lock:
            cur = self._conn.execute(sql, values)
            self._conn.commit()
            return int(cur.lastrowid)

    def set_favorite(self, poem_id: int, favorite: bool,
                     client_id: Optional[str] = None) -> bool:
        cid = (client_id or "").strip()
        if not cid:
            return False
        sql = "UPDATE poems SET favorite=? WHERE id=? AND client_id=?"
        params: list[Any] = [1 if favorite else 0, poem_id, cid]
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur.rowcount > 0

    def delete_poem(self, poem_id: int, client_id: Optional[str] = None) -> bool:
        cid = (client_id or "").strip()
        if not cid:
            return False
        sql = "DELETE FROM poems WHERE id=? AND client_id=?"
        params: list[Any] = [poem_id, cid]
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur.rowcount > 0

    # ---------- 查询 ----------
    def get_poem(self, poem_id: int) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM poems WHERE id=?", (poem_id,)
            ).fetchone()
        return dict(row) if row else None

    def list_poems(
        self,
        client_id: Optional[str] = None,
        fmt: Optional[str] = None,
        favorite_only: bool = False,
        scope: str = "all",
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[dict], int]:
        where = []
        params: list[Any] = []
        if scope == "mine":
            if not client_id:
                return [], 0
            where.append("client_id=?")
            params.append(client_id)
        if fmt:
            where.append("format=?")
            params.append(fmt)
        if favorite_only:
            where.append("favorite=1")
        where_sql = ("WHERE " + " AND ".join(where)) if where else ""

        limit = max(1, min(int(limit), 100))
        offset = max(0, int(offset))

        with self._lock:
            total = self._conn.execute(
                f"SELECT COUNT(*) AS c FROM poems {where_sql}", params
            ).fetchone()["c"]
            rows = self._conn.execute(
                f"SELECT * FROM poems {where_sql} ORDER BY id DESC LIMIT ? OFFSET ?",
                params + [limit, offset],
            ).fetchall()
        return [dict(r) for r in rows], int(total)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._conn.execute("SELECT COUNT(*) AS c FROM poems").fetchone()["c"]
            favorites = self._conn.execute(
                "SELECT COUNT(*) AS c FROM poems WHERE favorite=1"
            ).fetchone()["c"]
            today = self._conn.execute(
                "SELECT COUNT(*) AS c FROM poems WHERE substr(created_at,1,10)=?",
                (datetime.now(timezone.utc).date().isoformat(),),
            ).fetchone()["c"]
            by_format_rows = self._conn.execute(
                "SELECT COALESCE(format,'free') AS fmt, COUNT(*) AS c "
                "FROM poems GROUP BY COALESCE(format,'free')"
            ).fetchall()
        return {
            "total": int(total),
            "favorites": int(favorites),
            "today": int(today),
            "by_format": {r["fmt"]: int(r["c"]) for r in by_format_rows},
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()


_db_instance: Optional[PoemDB] = None
_db_lock = threading.Lock()


def get_db(path: Optional[str] = None) -> PoemDB:
    """获取全局单例数据库连接。"""
    global _db_instance
    if _db_instance is not None:
        return _db_instance
    with _db_lock:
        if _db_instance is None:
            db_path = path or os.environ.get("POEM_DB_PATH", "data/poems.db")
            _db_instance = PoemDB(db_path)
    return _db_instance


def now_iso() -> str:
    return _now_iso()
