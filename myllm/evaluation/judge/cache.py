"""Judge 呼び出しの sqlite キャッシュ。

同じ (バックエンド, 操作, 入力) の問い合わせは二度払わない(CLAUDE.md §8)。
キーは入力を JSON 化して SHA-256。値は生の応答文字列。Judge 側ではなく
ChatBackend をラップするので、どの Judge にも透過的に効く。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from myllm.evaluation.judge.base import ChatBackend


class CachedBackend:
    def __init__(self, backend: ChatBackend, db_path: Path) -> None:
        self.backend = backend
        self.name = backend.name
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS completions (key TEXT PRIMARY KEY, backend TEXT, response TEXT, created REAL)"
        )
        self.conn.commit()
        self.hits = 0
        self.misses = 0

    def _key(self, system: str, user: str, temperature: float) -> str:
        payload = json.dumps(
            {
                "backend": self.backend.name,
                "system": system,
                "user": user,
                "temperature": temperature,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def complete(self, system: str, user: str, temperature: float = 0.0) -> str:
        key = self._key(system, user, temperature)
        row = self.conn.execute("SELECT response FROM completions WHERE key = ?", (key,)).fetchone()
        if row is not None:
            self.hits += 1
            return row[0]
        self.misses += 1
        response = self.backend.complete(system, user, temperature)
        self.conn.execute(
            "INSERT OR REPLACE INTO completions VALUES (?, ?, ?, strftime('%s','now'))",
            (key, self.backend.name, response),
        )
        self.conn.commit()
        return response

    def __len__(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM completions").fetchone()[0])
