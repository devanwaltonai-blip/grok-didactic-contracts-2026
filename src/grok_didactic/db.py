"""SQLite persistence layer for reproducible, resumable study runs."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    run_type TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    codebook_name TEXT,
    codebook_hash TEXT,
    model TEXT,
    mode TEXT,
    params_json TEXT
);

CREATE TABLE IF NOT EXISTS threads (
    conversation_id TEXT PRIMARY KEY,
    stratum TEXT NOT NULL,
    seed_tweet_id TEXT,
    root_tweet_id TEXT,
    harvested_at TEXT NOT NULL,
    turn_count INTEGER NOT NULL DEFAULT 0,
    grok_turn_count INTEGER NOT NULL DEFAULT 0,
    has_media INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT
);

CREATE TABLE IF NOT EXISTS tweets (
    tweet_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    parent_tweet_id TEXT,
    author_id TEXT,
    author_username TEXT NOT NULL,
    author_name TEXT,
    is_grok INTEGER NOT NULL DEFAULT 0,
    created_at TEXT,
    text TEXT NOT NULL,
    like_count INTEGER DEFAULT 0,
    reply_count INTEGER DEFAULT 0,
    retweet_count INTEGER DEFAULT 0,
    view_count INTEGER DEFAULT 0,
    quoted_tweet_json TEXT,
    media_json TEXT,
    raw_json TEXT,
    FOREIGN KEY (conversation_id) REFERENCES threads(conversation_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_tweets_conversation ON tweets(conversation_id);
CREATE INDEX IF NOT EXISTS idx_tweets_parent ON tweets(parent_tweet_id);

CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    unit_type TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    tweet_id TEXT NOT NULL DEFAULT '',
    codebook_name TEXT NOT NULL,
    codebook_hash TEXT NOT NULL,
    model TEXT NOT NULL,
    status TEXT NOT NULL,
    error_code TEXT,
    error_message TEXT,
    answers_json TEXT,
    usage_json TEXT,
    min_confidence REAL,
    max_choice_entropy REAL,
    flagged_for_audit INTEGER NOT NULL DEFAULT 0,
    audit_reasons_json TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(unit_type, conversation_id, tweet_id, codebook_hash, model)
);

CREATE INDEX IF NOT EXISTS idx_decisions_conv ON decisions(conversation_id, unit_type);
CREATE INDEX IF NOT EXISTS idx_decisions_audit ON decisions(flagged_for_audit, unit_type);

CREATE TABLE IF NOT EXISTS human_annotations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    unit_type TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    tweet_id TEXT NOT NULL DEFAULT '',
    coder_id TEXT NOT NULL,
    question_key TEXT NOT NULL,
    label TEXT NOT NULL,
    notes TEXT,
    imported_at TEXT NOT NULL,
    UNIQUE(unit_type, conversation_id, tweet_id, coder_id, question_key)
);
"""


class StudyDatabase:
    """Thin, explicit SQLite wrapper for X threads, Gemini Decisions, and human IRR."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "StudyDatabase":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # -- Runs --

    def start_run(
        self,
        run_id: str,
        run_type: str,
        *,
        codebook_name: str | None = None,
        codebook_hash: str | None = None,
        model: str | None = None,
        mode: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO runs (
                run_id, run_type, started_at, codebook_name, codebook_hash,
                model, mode, params_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                run_type,
                utc_now_iso(),
                codebook_name,
                codebook_hash,
                model,
                mode,
                json.dumps(params or {}, ensure_ascii=False),
            ),
        )
        self.conn.commit()

    def finish_run(self, run_id: str) -> None:
        self.conn.execute(
            "UPDATE runs SET finished_at = ? WHERE run_id = ?",
            (utc_now_iso(), run_id),
        )
        self.conn.commit()

    # -- Threads & Tweets --

    def upsert_thread(
        self,
        *,
        conversation_id: str,
        stratum: str,
        seed_tweet_id: str | None,
        root_tweet_id: str | None,
        tweets: list[dict[str, Any]],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        grok_turns = sum(1 for t in tweets if t.get("is_grok"))
        has_media = int(any(bool(t.get("media")) for t in tweets))
        self.conn.execute(
            """
            INSERT INTO threads (
                conversation_id, stratum, seed_tweet_id, root_tweet_id,
                harvested_at, turn_count, grok_turn_count, has_media, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(conversation_id) DO UPDATE SET
                root_tweet_id = COALESCE(excluded.root_tweet_id, threads.root_tweet_id),
                harvested_at = excluded.harvested_at,
                turn_count = excluded.turn_count,
                grok_turn_count = excluded.grok_turn_count,
                has_media = excluded.has_media,
                metadata_json = excluded.metadata_json
            """,
            (
                conversation_id,
                stratum,
                seed_tweet_id,
                root_tweet_id,
                utc_now_iso(),
                len(tweets),
                grok_turns,
                has_media,
                json.dumps(metadata or {}, ensure_ascii=False),
            ),
        )

        for tw in tweets:
            self.conn.execute(
                """
                INSERT INTO tweets (
                    tweet_id, conversation_id, parent_tweet_id, author_id,
                    author_username, author_name, is_grok, created_at, text,
                    like_count, reply_count, retweet_count, view_count,
                    quoted_tweet_json, media_json, raw_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tweet_id) DO UPDATE SET
                    parent_tweet_id = COALESCE(excluded.parent_tweet_id, tweets.parent_tweet_id),
                    text = excluded.text,
                    like_count = excluded.like_count,
                    reply_count = excluded.reply_count,
                    retweet_count = excluded.retweet_count,
                    view_count = excluded.view_count,
                    quoted_tweet_json = excluded.quoted_tweet_json,
                    media_json = excluded.media_json,
                    raw_json = excluded.raw_json
                """,
                (
                    str(tw["tweet_id"]),
                    conversation_id,
                    str(tw["parent_tweet_id"]) if tw.get("parent_tweet_id") else None,
                    str(tw.get("author_id") or ""),
                    str(tw.get("author_username") or "unknown"),
                    str(tw.get("author_name") or ""),
                    int(bool(tw.get("is_grok"))),
                    tw.get("created_at"),
                    str(tw.get("text") or ""),
                    int(tw.get("like_count") or 0),
                    int(tw.get("reply_count") or 0),
                    int(tw.get("retweet_count") or 0),
                    int(tw.get("view_count") or 0),
                    json.dumps(tw["quoted_tweet"], ensure_ascii=False)
                    if tw.get("quoted_tweet")
                    else None,
                    json.dumps(tw.get("media") or [], ensure_ascii=False),
                    json.dumps(tw.get("raw") or tw, ensure_ascii=False),
                ),
            )
        self.conn.commit()

    def list_threads(self, stratum: str | None = None) -> list[dict[str, Any]]:
        if stratum:
            rows = self.conn.execute(
                "SELECT * FROM threads WHERE stratum = ? ORDER BY harvested_at ASC",
                (stratum,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM threads ORDER BY harvested_at ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_thread_tweets(self, conversation_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT * FROM tweets
            WHERE conversation_id = ?
            ORDER BY COALESCE(created_at, ''), tweet_id ASC
            """,
            (conversation_id,),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["is_grok"] = bool(d["is_grok"])
            d["quoted_tweet"] = (
                json.loads(d["quoted_tweet_json"]) if d.get("quoted_tweet_json") else None
            )
            d["media"] = json.loads(d["media_json"]) if d.get("media_json") else []
            out.append(d)
        return out

    # -- Decisions --

    def has_decision(
        self,
        *,
        unit_type: str,
        conversation_id: str,
        tweet_id: str,
        codebook_hash: str,
        model: str,
    ) -> bool:
        row = self.conn.execute(
            """
            SELECT 1 FROM decisions
            WHERE unit_type = ? AND conversation_id = ? AND tweet_id = ?
              AND codebook_hash = ? AND model = ?
            """,
            (unit_type, conversation_id, tweet_id, codebook_hash, model),
        ).fetchone()
        return row is not None

    def save_decision(
        self,
        *,
        run_id: str,
        unit_type: str,
        conversation_id: str,
        tweet_id: str,
        codebook_name: str,
        codebook_hash: str,
        model: str,
        status: str,
        answers: dict[str, Any] | None = None,
        usage: dict[str, Any] | None = None,
        min_confidence: float | None = None,
        max_choice_entropy: float | None = None,
        flagged_for_audit: bool = False,
        audit_reasons: list[str] | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO decisions (
                run_id, unit_type, conversation_id, tweet_id, codebook_name,
                codebook_hash, model, status, error_code, error_message,
                answers_json, usage_json, min_confidence, max_choice_entropy,
                flagged_for_audit, audit_reasons_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(unit_type, conversation_id, tweet_id, codebook_hash, model)
            DO UPDATE SET
                run_id = excluded.run_id,
                status = excluded.status,
                error_code = excluded.error_code,
                error_message = excluded.error_message,
                answers_json = excluded.answers_json,
                usage_json = excluded.usage_json,
                min_confidence = excluded.min_confidence,
                max_choice_entropy = excluded.max_choice_entropy,
                flagged_for_audit = excluded.flagged_for_audit,
                audit_reasons_json = excluded.audit_reasons_json,
                created_at = excluded.created_at
            """,
            (
                run_id,
                unit_type,
                conversation_id,
                tweet_id,
                codebook_name,
                codebook_hash,
                model,
                status,
                error_code,
                error_message,
                json.dumps(answers, ensure_ascii=False) if answers is not None else None,
                json.dumps(usage, ensure_ascii=False) if usage is not None else None,
                min_confidence,
                max_choice_entropy,
                int(flagged_for_audit),
                json.dumps(audit_reasons or [], ensure_ascii=False),
                utc_now_iso(),
            ),
        )
        self.conn.commit()

    def get_decisions(
        self,
        *,
        unit_type: str,
        codebook_hash: str | None = None,
        status: str | None = "ok",
    ) -> list[dict[str, Any]]:
        clauses = ["d.unit_type = ?"]
        params: list[Any] = [unit_type]
        if codebook_hash:
            clauses.append("d.codebook_hash = ?")
            params.append(codebook_hash)
        if status:
            clauses.append("d.status = ?")
            params.append(status)
        sql = f"""
            SELECT d.*, t.stratum, t.turn_count, t.grok_turn_count, t.has_media, t.metadata_json
            FROM decisions d
            JOIN threads t ON t.conversation_id = d.conversation_id
            WHERE {' AND '.join(clauses)}
            ORDER BY d.conversation_id, d.tweet_id
        """
        rows = self.conn.execute(sql, params).fetchall()
        results: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["answers"] = (
                json.loads(item["answers_json"]) if item.get("answers_json") else {}
            )
            item["usage"] = (
                json.loads(item["usage_json"]) if item.get("usage_json") else {}
            )
            item["audit_reasons"] = (
                json.loads(item["audit_reasons_json"])
                if item.get("audit_reasons_json")
                else []
            )
            item["thread_metadata"] = (
                json.loads(item["metadata_json"]) if item.get("metadata_json") else {}
            )
            item["flagged_for_audit"] = bool(item["flagged_for_audit"])
            results.append(item)
        return results

    # -- Human Annotations --

    def upsert_human_annotations(self, rows: list[dict[str, Any]]) -> int:
        count = 0
        now = utc_now_iso()
        for r in rows:
            self.conn.execute(
                """
                INSERT INTO human_annotations (
                    unit_type, conversation_id, tweet_id, coder_id,
                    question_key, label, notes, imported_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(unit_type, conversation_id, tweet_id, coder_id, question_key)
                DO UPDATE SET
                    label = excluded.label,
                    notes = excluded.notes,
                    imported_at = excluded.imported_at
                """,
                (
                    str(r["unit_type"]),
                    str(r["conversation_id"]),
                    str(r.get("tweet_id") or ""),
                    str(r["coder_id"]),
                    str(r["question_key"]),
                    str(r["label"]).strip(),
                    str(r.get("notes") or ""),
                    now,
                ),
            )
            count += 1
        self.conn.commit()
        return count

    def get_human_annotations(self, unit_type: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT * FROM human_annotations
            WHERE unit_type = ?
            ORDER BY conversation_id, tweet_id, question_key, coder_id
            """,
            (unit_type,),
        ).fetchall()
        return [dict(r) for r in rows]
