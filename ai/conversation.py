"""SQLite-backed per-guild, per-user conversation memory manager."""

from __future__ import annotations

import asyncio
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable, List, Optional, Tuple

from utils.logger import get_logger

logger = get_logger("araya.ai.conversation")


@dataclass(frozen=True)
class ConversationTurn:
    role: str  # "user" or "model"
    text: str
    created_at: float


class ConversationManager:
    """Persists isolated conversation history per (guild_id, user_id).

    Only stores text turns and compact summaries — never stores raw audio or PII.
    """

    def __init__(
        self,
        db_path: str = "data/conversations.db",
        max_history_turns: int = 16,
        summarize_overflow: bool = True,
    ) -> None:
        self.db_path = db_path
        self.max_history_turns = max(4, max_history_turns)
        self.summarize_overflow = summarize_overflow
        self._lock = asyncio.Lock()

        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    guild_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_turns_guild_user
                ON conversation_turns (guild_id, user_id, id)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_summaries (
                    guild_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    summary TEXT NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (guild_id, user_id)
                )
                """
            )

    def _fetch_context_sync(
        self, guild_id: int, user_id: int
    ) -> Tuple[str, List[ConversationTurn]]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT summary FROM conversation_summaries
                WHERE guild_id = ? AND user_id = ?
                """,
                (guild_id, user_id),
            ).fetchone()
            summary = row[0] if row else ""

            rows = conn.execute(
                """
                SELECT role, content, created_at
                FROM conversation_turns
                WHERE guild_id = ? AND user_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (guild_id, user_id, self.max_history_turns),
            ).fetchall()

        turns = [
            ConversationTurn(role=r[0], text=r[1], created_at=r[2])
            for r in reversed(rows)
        ]
        return summary, turns

    async def get_context(
        self, guild_id: int, user_id: int
    ) -> Tuple[str, List[ConversationTurn]]:
        async with self._lock:
            return await asyncio.to_thread(self._fetch_context_sync, guild_id, user_id)

    def _append_exchange_sync(
        self,
        guild_id: int,
        user_id: int,
        user_text: str,
        model_text: str,
    ) -> List[Tuple[int, str, str]]:
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversation_turns (guild_id, user_id, role, content, created_at)
                VALUES (?, ?, 'user', ?, ?), (?, ?, 'model', ?, ?)
                """,
                (guild_id, user_id, user_text, now, guild_id, user_id, model_text, now + 0.001),
            )
            rows = conn.execute(
                """
                SELECT id, role, content
                FROM conversation_turns
                WHERE guild_id = ? AND user_id = ?
                ORDER BY id ASC
                """,
                (guild_id, user_id),
            ).fetchall()

            overflow_count = len(rows) - self.max_history_turns
            if overflow_count <= 0:
                return []

            overflow_rows = rows[:overflow_count]
            max_overflow_id = overflow_rows[-1][0]
            conn.execute(
                """
                DELETE FROM conversation_turns
                WHERE guild_id = ? AND user_id = ? AND id <= ?
                """,
                (guild_id, user_id, max_overflow_id),
            )
            return overflow_rows

    def _save_summary_sync(self, guild_id: int, user_id: int, summary: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversation_summaries (guild_id, user_id, summary, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(guild_id, user_id) DO UPDATE SET
                    summary = excluded.summary,
                    updated_at = excluded.updated_at
                """,
                (guild_id, user_id, summary.strip()[:600], time.time()),
            )

    async def append_exchange(
        self,
        guild_id: int,
        user_id: int,
        user_text: str,
        model_text: str,
        summarizer: Optional[Callable[[str, List[Tuple[str, str]]], Awaitable[Optional[str]]]] = None,
    ) -> None:
        async with self._lock:
            existing_summary, _ = await asyncio.to_thread(
                self._fetch_context_sync, guild_id, user_id
            )
            overflow_rows = await asyncio.to_thread(
                self._append_exchange_sync, guild_id, user_id, user_text, model_text
            )

        if overflow_rows and self.summarize_overflow and summarizer is not None:
            overflow_pairs = [(role, content) for _, role, content in overflow_rows]
            try:
                new_summary = await summarizer(existing_summary, overflow_pairs)
                if new_summary:
                    async with self._lock:
                        await asyncio.to_thread(
                            self._save_summary_sync, guild_id, user_id, new_summary
                        )
            except Exception as exc:
                logger.warning("오래된 대화 요약 실패(자동 삭제 유지): %s", exc)

    def _clear_user_sync(self, guild_id: int, user_id: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM conversation_turns WHERE guild_id = ? AND user_id = ?",
                (guild_id, user_id),
            )
            conn.execute(
                "DELETE FROM conversation_summaries WHERE guild_id = ? AND user_id = ?",
                (guild_id, user_id),
            )

    async def clear_user(self, guild_id: int, user_id: int) -> None:
        async with self._lock:
            await asyncio.to_thread(self._clear_user_sync, guild_id, user_id)
