from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_DB_PATH_DEFAULT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "..", "data", "episodes.db")
_DB_PATH_DEFAULT = os.path.abspath(_DB_PATH_DEFAULT)


@dataclass
class Episode:
    id: int
    timestamp: str
    input_text: str
    output_text: Optional[str]
    success: Optional[bool]
    tags: Optional[List[str]]
    metadata: Optional[Dict[str, Any]]


class EpisodeStore:
    def __init__(self, db_path: Optional[str] = None) -> None:
        self.db_path = db_path or _DB_PATH_DEFAULT
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    input_text TEXT NOT NULL,
                    output_text TEXT,
                    success INTEGER,
                    tags TEXT,
                    metadata TEXT
                );

                CREATE TABLE IF NOT EXISTS episode_embeddings (
                    episode_id INTEGER PRIMARY KEY,
                    embedding TEXT NOT NULL, -- JSON array of floats
                    FOREIGN KEY(episode_id) REFERENCES episodes(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS lessons (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    content TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def add_episode(
        self,
        input_text: str,
        output_text: Optional[str] = None,
        success: Optional[bool] = None,
        tags: Optional[Sequence[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        embedding: Optional[Sequence[float]] = None,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO episodes(timestamp, input_text, output_text, success, tags, metadata) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    self._now_iso(),
                    input_text,
                    output_text,
                    None if success is None else int(bool(success)),
                    None if not tags else json.dumps(list(tags), ensure_ascii=False),
                    None if metadata is None else json.dumps(metadata, ensure_ascii=False),
                ),
            )
            episode_id = int(cur.lastrowid)
            if embedding is not None:
                conn.execute(
                    "INSERT OR REPLACE INTO episode_embeddings(episode_id, embedding) VALUES (?, ?)",
                    (episode_id, json.dumps(list(embedding))),
                )
            return episode_id

    def update_episode_outcome(self, episode_id: int, success: Optional[bool]) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE episodes SET success = ? WHERE id = ?",
                (None if success is None else int(bool(success)), episode_id),
            )

    def update_embedding(self, episode_id: int, embedding: Sequence[float]) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO episode_embeddings(episode_id, embedding) VALUES (?, ?)",
                (episode_id, json.dumps(list(embedding))),
            )

    def get_episode(self, episode_id: int) -> Optional[Episode]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM episodes WHERE id = ?", (episode_id,)).fetchone()
            if not row:
                return None
            return self._row_to_episode(row)

    def get_recent(self, limit: int = 20) -> List[Episode]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM episodes ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [self._row_to_episode(r) for r in rows]

    def all_with_embeddings(self, limit: Optional[int] = None) -> List[Tuple[Episode, Optional[List[float]]]]:
        q = (
            "SELECT e.*, ee.embedding as embedding FROM episodes e "
            "LEFT JOIN episode_embeddings ee ON ee.episode_id = e.id "
            "ORDER BY e.id DESC"
        )
        if limit is not None:
            q += " LIMIT ?"
        with self._connect() as conn:
            rows = conn.execute(q, (limit,) if limit is not None else ()).fetchall()
            result = []
            for r in rows:
                ep = self._row_to_episode(r)
                emb = json.loads(r["embedding"]) if r["embedding"] else None
                result.append((ep, emb))
            return result

    def get_embeddings(self) -> List[Tuple[int, List[float]]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT episode_id, embedding FROM episode_embeddings").fetchall()
            out: List[Tuple[int, List[float]]] = []
            for r in rows:
                out.append((int(r["episode_id"]), json.loads(r["embedding"])) )
            return out

    def add_lessons(self, content: str) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO lessons(timestamp, content) VALUES (?, ?)",
                (self._now_iso(), content),
            )
            return int(cur.lastrowid)

    def latest_lessons(self) -> Optional[str]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT content FROM lessons ORDER BY id DESC LIMIT 1"
            ).fetchone()
            return row["content"] if row else None

    @staticmethod
    def _row_to_episode(row: sqlite3.Row) -> Episode:
        tags = json.loads(row["tags"]) if row["tags"] else None
        metadata = json.loads(row["metadata"]) if row["metadata"] else None
        success_val = row["success"]
        success_bool = None if success_val is None else bool(success_val)
        return Episode(
            id=int(row["id"]),
            timestamp=row["timestamp"],
            input_text=row["input_text"],
            output_text=row["output_text"],
            success=success_bool,
            tags=tags,
            metadata=metadata,
        )
