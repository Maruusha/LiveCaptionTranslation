"""SQLite storage for caption sessions and approved speaker profiles."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
from math import isfinite
import os
from pathlib import Path
import re
import sqlite3
from tempfile import NamedTemporaryFile
from threading import RLock

from app.core.performance import PerformanceSummary

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATABASE_PATH = PROJECT_ROOT / "data" / "history.sqlite3"
SCHEMA_VERSION = 5
logger = logging.getLogger(__name__)

_MESSAGE_TIME = "COALESCE(capture_started_at, created_at)"
_SESSION_SUMMARY_SELECT = f"""
    SELECT sessions.*,
           COALESCE((SELECT original_text FROM messages WHERE session_id = sessions.id
                     ORDER BY {_MESSAGE_TIME} DESC, id DESC LIMIT 1), 'No captions yet') AS preview,
           (SELECT COUNT(*) FROM messages WHERE session_id = sessions.id) AS message_count
    FROM sessions
"""

_EVENT_PRIORITY = "CASE WHEN event_type = 'resume' THEN 0 ELSE 2 END"
_TIMELINE_EVENTS = "event_type IN ('pause', 'resume', 'audio_gap')"
_MESSAGE_COMPLETION_TABLE = """
CREATE TABLE IF NOT EXISTS message_completion_times (
    message_id INTEGER PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
    caption_completed_at TEXT,
    translation_completed_at TEXT
)
"""
_CAPTURE_PERFORMANCE_TABLE = """
CREATE TABLE IF NOT EXISTS session_performance (
    session_id INTEGER PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
    summary TEXT NOT NULL
)
"""
_MESSAGES_WITH_COMPLETION_TIMES = """
messages LEFT JOIN message_completion_times ON message_completion_times.message_id = messages.id
"""
_MESSAGE_SELECT = f"SELECT * FROM {_MESSAGES_WITH_COMPLETION_TIMES}"
TimelineKey = tuple[str, int, int]


def local_timestamp(*, timespec: str = "seconds") -> str:
    """Return a portable UTC timestamp; the UI converts it to local time."""

    return datetime.now(timezone.utc).isoformat(timespec=timespec)


def configured_history_path() -> str:
    return os.environ.get("LIVE_CAPTION_HISTORY_PATH", str(DEFAULT_DATABASE_PATH))


@dataclass(frozen=True, slots=True)
class HistorySession:
    id: int
    title: str
    started_at: str
    ended_at: str | None
    status: str
    audio_source: str
    language_mode: str
    preferred_source_language: str | None
    target_language: str | None
    preview: str
    message_count: int


@dataclass(frozen=True, slots=True)
class HistoryMessage:
    id: int
    session_id: int
    session_person_id: int | None
    created_at: str
    speaker_label: str
    start_offset_seconds: float
    end_offset_seconds: float
    source_language: str | None
    language_confidence: float | None
    original_text: str
    target_language: str | None
    translated_text: str | None
    warning: bool
    error_text: str | None
    translation_state: str = "none"
    capture_started_at: str | None = None
    capture_ended_at: str | None = None
    live_chunk_key: str | None = None
    caption_completed_at: str | None = None
    translation_completed_at: str | None = None


@dataclass(frozen=True, slots=True)
class HistoryEvent:
    id: int
    session_id: int
    event_type: str
    occurred_at: str
    ended_at: str | None = None
    start_offset_seconds: float | None = None
    end_offset_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class TimelinePage:
    entries: tuple[tuple[TimelineKey, HistoryMessage | HistoryEvent], ...]
    older: TimelineKey | None
    newer: TimelineKey | None = None


@dataclass(frozen=True, slots=True)
class MessageMatch:
    session_id: int
    title: str
    message_id: int
    timestamp: str
    snippet: str

    @property
    def key(self) -> TimelineKey:
        return self.timestamp, 1, self.message_id


@dataclass(frozen=True, slots=True)
class PersonVoiceSignature:
    embedding: bytes
    model_name: str
    model_version: str
    dimensions: int
    quality_score: float | None


@dataclass(frozen=True, slots=True)
class CaptionSpeaker:
    label: str
    session_label: str
    person_id: int | None
    confidence: float | None
    signature: PersonVoiceSignature | None


@dataclass(frozen=True, slots=True)
class PersonProfile:
    id: int
    name: str
    signatures: tuple[PersonVoiceSignature, ...]


@dataclass(frozen=True, slots=True)
class RememberedPersonSummary:
    id: int
    name: str
    recognition_enabled: bool
    signature_count: int
    session_count: int


@dataclass(frozen=True, slots=True)
class SessionPerson:
    id: int
    session_id: int
    person_id: int | None
    session_label: str
    display_name: str | None
    confidence: float | None


@dataclass(frozen=True, slots=True)
class SessionSpeakerProfile:
    session_label: str
    person_id: int | None
    display_name: str | None
    signatures: tuple[PersonVoiceSignature, ...]


@dataclass(frozen=True, slots=True)
class DatabaseMaintenanceResult:
    integrity_ok: bool
    integrity_details: tuple[str, ...]
    size_before_bytes: int
    size_after_bytes: int

    @property
    def reclaimed_bytes(self) -> int:
        return max(0, self.size_before_bytes - self.size_after_bytes)


class HistoryDatabase:
    """Serialize writes and provide separate read connections for on-disk history."""

    def __init__(self, path: str | Path | None = None) -> None:
        configured_path = path or configured_history_path()
        self.path = str(configured_path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._connection = sqlite3.connect(self.path, check_same_thread=False)
        try:
            self._connection.row_factory = sqlite3.Row
            self._connection.execute("PRAGMA foreign_keys = ON")
            self._initialize_schema()
            self._connection.executescript(f"""
                {_MESSAGE_COMPLETION_TABLE};
                {_CAPTURE_PERFORMANCE_TABLE};
                CREATE INDEX IF NOT EXISTS messages_timeline_index
                ON messages(session_id, {_MESSAGE_TIME}, id);
                CREATE INDEX IF NOT EXISTS session_events_timeline_index
                ON session_events(session_id, occurred_at, {_EVENT_PRIORITY}, id)
                WHERE {_TIMELINE_EVENTS};
            """)
            if self.path != ":memory:":
                self._connection.execute("PRAGMA journal_mode = WAL")
                self._connection.execute("PRAGMA synchronous = NORMAL")
            self.startup_integrity = self._quick_check()
        except Exception:
            self._connection.close()
            raise

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    @contextmanager
    def reader(self) -> Iterator[HistoryDatabase]:
        """A separate SQLite reader lets on-disk searches overlap live writes."""
        if self.path in {"", ":memory:"}:
            yield self
            return
        read_only = object.__new__(HistoryDatabase)
        read_only.path = self.path
        read_only._lock = RLock()
        read_only._connection = sqlite3.connect(
            Path(self.path).resolve().as_uri() + "?mode=ro", uri=True
        )
        read_only._connection.row_factory = sqlite3.Row
        try:
            yield read_only
        finally:
            read_only.close()

    def _initialize_schema(self) -> None:
        objects = self._connection.execute(
            "SELECT 1 FROM sqlite_schema WHERE name NOT GLOB 'sqlite_*' LIMIT 1"
        ).fetchone()
        if objects is None:
            self._create_schema()
            return

        metadata = self._connection.execute(
            "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'schema_meta'"
        ).fetchone()
        if metadata is None:
            raise sqlite3.DatabaseError("This file has no history schema metadata.")
        row = self._connection.execute(
            "SELECT value FROM schema_meta WHERE key = 'schema_version'"
        ).fetchone()
        version = row["value"] if row is not None else "unknown"
        if version != str(SCHEMA_VERSION):
            raise sqlite3.DatabaseError(
                f"History schema version {version} is incompatible. "
                f"This app requires version {SCHEMA_VERSION}."
            )

    def _create_schema(self) -> None:
        with self._lock, self._connection:
            self._connection.executescript(
                """
                BEGIN IMMEDIATE;

                CREATE TABLE IF NOT EXISTS schema_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS persons (
                    id INTEGER PRIMARY KEY,
                    name TEXT,
                    preferred_colour TEXT,
                    recognition_enabled INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY,
                    title TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    status TEXT NOT NULL CHECK (
                        status IN ('live', 'paused', 'incomplete', 'completed')
                    ),
                    audio_source TEXT NOT NULL,
                    language_mode TEXT NOT NULL,
                    preferred_source_language TEXT,
                    target_language TEXT,
                    model_settings_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS session_events (
                    id INTEGER PRIMARY KEY,
                    session_id INTEGER NOT NULL REFERENCES sessions(id)
                        ON DELETE CASCADE,
                    event_type TEXT NOT NULL,
                    occurred_at TEXT NOT NULL,
                    ended_at TEXT,
                    start_offset_seconds REAL,
                    end_offset_seconds REAL
                );

                CREATE TABLE IF NOT EXISTS session_persons (
                    id INTEGER PRIMARY KEY,
                    session_id INTEGER NOT NULL REFERENCES sessions(id)
                        ON DELETE CASCADE,
                    person_id INTEGER REFERENCES persons(id) ON DELETE SET NULL,
                    session_label TEXT NOT NULL,
                    session_display_name TEXT,
                    session_colour TEXT,
                    confidence REAL,
                    is_local_user INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS person_voice_signatures (
                    id INTEGER PRIMARY KEY,
                    person_id INTEGER NOT NULL REFERENCES persons(id)
                        ON DELETE CASCADE,
                    embedding BLOB NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    dimensions INTEGER NOT NULL,
                    quality_score REAL,
                    created_at TEXT NOT NULL,
                    source_session_person_id INTEGER REFERENCES session_persons(id)
                        ON DELETE SET NULL
                );

                CREATE TABLE IF NOT EXISTS session_voice_signatures (
                    id INTEGER PRIMARY KEY,
                    session_person_id INTEGER NOT NULL REFERENCES session_persons(id)
                        ON DELETE CASCADE,
                    embedding BLOB NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    dimensions INTEGER NOT NULL,
                    quality_score REAL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY,
                    session_id INTEGER NOT NULL REFERENCES sessions(id)
                        ON DELETE CASCADE,
                    session_person_id INTEGER REFERENCES session_persons(id)
                        ON DELETE SET NULL,
                    speaker_label TEXT NOT NULL,
                    start_offset_seconds REAL NOT NULL,
                    end_offset_seconds REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    source_language TEXT,
                    language_confidence REAL,
                    original_text TEXT NOT NULL,
                    target_language TEXT,
                    translated_text TEXT,
                    recognition_confidence REAL,
                    overlap_status TEXT NOT NULL DEFAULT 'none',
                    warning INTEGER NOT NULL DEFAULT 0,
                    error_text TEXT,
                    live_chunk_key TEXT,
                    translation_state TEXT NOT NULL DEFAULT 'none' CHECK (
                        translation_state IN ('none', 'pending', 'complete', 'failed', 'skipped')
                    ),
                    capture_started_at TEXT,
                    capture_ended_at TEXT
                );

                CREATE INDEX IF NOT EXISTS sessions_started_at_index
                    ON sessions(started_at DESC);
                CREATE INDEX IF NOT EXISTS messages_session_index
                    ON messages(session_id, id);
                CREATE INDEX IF NOT EXISTS session_events_session_index
                    ON session_events(session_id, id);
                CREATE INDEX IF NOT EXISTS session_signatures_person_index
                    ON session_voice_signatures(session_person_id, id);

                CREATE INDEX IF NOT EXISTS messages_created_at_index
                    ON messages(created_at);
                CREATE INDEX IF NOT EXISTS session_persons_session_index
                    ON session_persons(session_id, id);
                CREATE INDEX IF NOT EXISTS session_persons_person_index
                    ON session_persons(person_id);
                CREATE INDEX IF NOT EXISTS person_signatures_person_index
                    ON person_voice_signatures(person_id, id);

                CREATE UNIQUE INDEX IF NOT EXISTS session_persons_label_index
                    ON session_persons(session_id, session_label);
                CREATE UNIQUE INDEX IF NOT EXISTS messages_live_chunk_index
                    ON messages(session_id, live_chunk_key) WHERE live_chunk_key IS NOT NULL;
                CREATE INDEX IF NOT EXISTS messages_pending_translation_index
                    ON messages(session_id, id) WHERE translation_state IN ('pending', 'failed');

                CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
                    original_text,
                    translated_text,
                    content='messages',
                    content_rowid='id',
                    tokenize='unicode61 remove_diacritics 2'
                );

                CREATE TRIGGER IF NOT EXISTS messages_fts_after_insert
                AFTER INSERT ON messages BEGIN
                    INSERT INTO messages_fts(
                        rowid, original_text, translated_text
                    ) VALUES (
                        new.id,
                        new.original_text,
                        COALESCE(new.translated_text, '')
                    );
                END;

                CREATE TRIGGER IF NOT EXISTS messages_fts_after_delete
                AFTER DELETE ON messages BEGIN
                    INSERT INTO messages_fts(
                        messages_fts, rowid, original_text, translated_text
                    ) VALUES (
                        'delete',
                        old.id,
                        old.original_text,
                        COALESCE(old.translated_text, '')
                    );
                END;

                CREATE TRIGGER IF NOT EXISTS messages_fts_after_update
                AFTER UPDATE OF original_text, translated_text ON messages BEGIN
                    INSERT INTO messages_fts(
                        messages_fts, rowid, original_text, translated_text
                    ) VALUES (
                        'delete',
                        old.id,
                        old.original_text,
                        COALESCE(old.translated_text, '')
                    );
                    INSERT INTO messages_fts(
                        rowid, original_text, translated_text
                    ) VALUES (
                        new.id,
                        new.original_text,
                        COALESCE(new.translated_text, '')
                    );
                END;
                """
            )
            self._connection.execute(_MESSAGE_COMPLETION_TABLE)
            self._connection.execute(
                "INSERT OR IGNORE INTO schema_meta(key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )

    def recover_interrupted_sessions(self) -> int:
        """Mark sessions left live or paused by an earlier exit as incomplete."""
        with self._lock, self._connection:
            cursor = self._connection.execute(
                """
                UPDATE sessions
                SET status = 'incomplete', ended_at = COALESCE(ended_at, ?)
                WHERE status IN ('live', 'paused')
                """,
                (local_timestamp(),),
            )
            return cursor.rowcount

    def create_session(
        self,
        *,
        title: str,
        audio_source: str,
        language_mode: str,
        preferred_source_language: str | None,
        target_language: str | None,
    ) -> int:
        started_at = local_timestamp()
        with self._lock, self._connection:
            cursor = self._connection.execute(
                """
                INSERT INTO sessions(
                    title, started_at, status, audio_source, language_mode,
                    preferred_source_language, target_language
                ) VALUES (?, ?, 'live', ?, ?, ?, ?)
                """,
                (
                    title,
                    started_at,
                    audio_source,
                    language_mode,
                    preferred_source_language,
                    target_language,
                ),
            )
            session_id = int(cursor.lastrowid)
            self._connection.execute(
                """
                INSERT INTO session_events(session_id, event_type, occurred_at)
                VALUES (?, 'start', ?)
                """,
                (session_id, started_at),
            )
            return session_id

    def finish_session(
        self, session_id: int, status: str = "completed", *, ended_at: str | None = None,
        performance: PerformanceSummary | None = None,
    ) -> None:
        if status not in {"completed", "incomplete"}:
            raise ValueError(f"A finished session cannot have status: {status}")
        ended_at = ended_at or local_timestamp()
        with self._lock, self._connection:
            cursor = self._connection.execute(
                """UPDATE sessions SET status = ?, ended_at = ?
                   WHERE id = ? AND status IN ('live', 'paused')""",
                (status, ended_at, session_id),
            )
            if not cursor.rowcount:
                return
            self._connection.execute(
                """
                INSERT INTO session_events(session_id, event_type, occurred_at)
                VALUES (?, 'stop', ?)
                """,
                (session_id, ended_at),
            )
            if performance is not None:
                self._connection.execute(
                    "INSERT INTO session_performance(session_id, summary) VALUES (?, ?)",
                    (session_id, json.dumps(asdict(performance))),
                )

    def get_session_performance(self, session_id: int) -> PerformanceSummary | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT summary FROM session_performance WHERE session_id = ?", (session_id,),
            ).fetchone()
        return PerformanceSummary(**json.loads(row["summary"])) if row is not None else None

    def pause_session(self, session_id: int, *, occurred_at: str | None = None) -> None:
        """Mark one open session paused and record its pause boundary."""

        self._set_open_session_status(
            session_id,
            expected_status="live",
            new_status="paused",
            event_type="pause",
            occurred_at=occurred_at,
        )

    def resume_session(self, session_id: int, *, occurred_at: str | None = None) -> None:
        """Mark one paused session live and record its resume boundary."""

        self._set_open_session_status(
            session_id,
            expected_status="paused",
            new_status="live",
            event_type="resume",
            occurred_at=occurred_at,
        )

    def _set_open_session_status(
        self,
        session_id: int,
        expected_status: str,
        new_status: str,
        event_type: str,
        occurred_at: str | None,
    ) -> None:
        occurred_at = occurred_at or datetime.now(timezone.utc).isoformat(timespec="microseconds")
        with self._lock, self._connection:
            cursor = self._connection.execute(
                """
                UPDATE sessions SET status = ?, ended_at = NULL
                WHERE id = ? AND status = ?
                """,
                (new_status, session_id, expected_status),
            )
            if cursor.rowcount != 1:
                raise ValueError(
                    f"Session {session_id} is not {expected_status}."
                )
            self._connection.execute(
                """
                INSERT INTO session_events(session_id, event_type, occurred_at)
                VALUES (?, ?, ?)
                """,
                (session_id, event_type, occurred_at),
            )

    def add_audio_gap(
        self,
        session_id: int,
        start_offset_seconds: float,
        end_offset_seconds: float,
        occurred_at: str,
        ended_at: str | None,
    ) -> HistoryEvent:
        if not (
            isfinite(start_offset_seconds)
            and isfinite(end_offset_seconds)
            and 0 <= start_offset_seconds < end_offset_seconds
        ):
            raise sqlite3.IntegrityError("Invalid audio gap time range.")
        with self._lock, self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            existing = self._connection.execute(
                """SELECT * FROM session_events WHERE session_id = ? AND event_type = 'audio_gap'
                   AND start_offset_seconds = ? AND end_offset_seconds = ?""",
                (session_id, start_offset_seconds, end_offset_seconds),
            ).fetchone()
            if existing is not None:
                return self._event_from_row(existing)
            cursor = self._connection.execute(
                """
                INSERT INTO session_events(
                    session_id, event_type, occurred_at, ended_at,
                    start_offset_seconds, end_offset_seconds
                ) VALUES (?, 'audio_gap', ?, ?, ?, ?)
                """,
                (session_id, occurred_at, ended_at, start_offset_seconds, end_offset_seconds),
            )
            return HistoryEvent(
                int(cursor.lastrowid), session_id, "audio_gap", occurred_at, ended_at,
                start_offset_seconds, end_offset_seconds,
            )

    def add_message(
        self,
        *,
        session_id: int,
        session_person_id: int | None = None,
        speaker_label: str,
        start_offset_seconds: float,
        end_offset_seconds: float,
        source_language: str | None,
        language_confidence: float | None,
        original_text: str,
        target_language: str | None,
        translated_text: str | None,
        warning: bool = False,
        error_text: str | None = None,
        created_at: str | None = None,
        live_chunk_key: str | None = None,
        translation_state: str | None = None,
        capture_started_at: str | None = None,
        capture_ended_at: str | None = None,
        speaker: CaptionSpeaker | None = None,
        caption_completed_at: str | None = None,
        translation_completed_at: str | None = None,
    ) -> int:
        with self._lock, self._connection:
            if live_chunk_key is not None:
                # Take the write lock before checking for a replay, including across connections.
                self._connection.execute("BEGIN IMMEDIATE")
                existing_id = self.live_caption_id(session_id, live_chunk_key)
                if existing_id is not None:
                    return existing_id
            if not (
                isfinite(start_offset_seconds)
                and isfinite(end_offset_seconds)
                and 0 <= start_offset_seconds <= end_offset_seconds
            ):
                raise sqlite3.IntegrityError("Invalid caption time range.")
            if language_confidence is not None and not 0 <= language_confidence <= 1:
                raise sqlite3.IntegrityError("Invalid caption language confidence.")
            if speaker is not None:
                speaker_label, session_person_id = self._store_caption_speaker(session_id, speaker)
            elif session_person_id is not None and self._connection.execute(
                "SELECT 1 FROM session_persons WHERE id = ? AND session_id = ?",
                (session_person_id, session_id),
            ).fetchone() is None:
                raise sqlite3.IntegrityError("The speaker does not belong to this conversation.")
            cursor = self._connection.execute(
                """
                INSERT INTO messages(
                    session_id, session_person_id, speaker_label, start_offset_seconds,
                    end_offset_seconds, created_at, source_language,
                    language_confidence, original_text, target_language,
                    translated_text, warning, error_text, live_chunk_key, translation_state,
                    capture_started_at, capture_ended_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    session_person_id,
                    speaker_label,
                    start_offset_seconds,
                    end_offset_seconds,
                    created_at or local_timestamp(),
                    source_language,
                    language_confidence,
                    original_text,
                    target_language,
                    translated_text,
                    int(warning),
                    error_text,
                    live_chunk_key,
                    translation_state or ("complete" if translated_text else "none"),
                    capture_started_at,
                    capture_ended_at,
                ),
            )
            message_id = int(cursor.lastrowid)
            if caption_completed_at is not None or translation_completed_at is not None:
                self._connection.execute(
                    """INSERT INTO message_completion_times(
                           message_id, caption_completed_at, translation_completed_at
                       ) VALUES (?, ?, ?)""",
                    (message_id, caption_completed_at, translation_completed_at),
                )
            return message_id

    def live_caption_id(self, session_id: int, chunk_key: str) -> int | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT id FROM messages WHERE session_id = ? AND live_chunk_key = ?",
                (session_id, chunk_key),
            ).fetchone()
        return int(row["id"]) if row else None

    def pending_translations(
        self, session_id: int, *, after_id: int = 0, limit: int = 32
    ) -> list[HistoryMessage]:
        with self._lock:
            rows = self._connection.execute(
                f"""{_MESSAGE_SELECT} WHERE session_id = ? AND id > ?
                   AND translation_state IN ('pending', 'failed') ORDER BY id LIMIT ?""",
                (session_id, after_id, limit),
            ).fetchall()
        return [self._message_from_row(row) for row in rows]

    def has_pending_translations(self, session_id: int) -> bool:
        with self._lock:
            return self._connection.execute(
                """SELECT 1 FROM messages WHERE session_id = ?
                   AND translation_state IN ('pending', 'failed') LIMIT 1""",
                (session_id,),
            ).fetchone() is not None

    def update_caption_translation(
        self,
        session_id: int,
        message_id: int,
        *,
        state: str,
        translated_text: str | None = None,
        error: str | None = None,
        translation_completed_at: str | None = None,
    ) -> bool:
        with self._lock, self._connection:
            cursor = self._connection.execute(
                """UPDATE messages SET translated_text = ?, translation_state = ?,
                          warning = ?, error_text = ?
                   WHERE session_id = ? AND id = ?
                         AND translation_state IN ('pending', 'failed')""",
                (translated_text, state, int(error is not None), error, session_id, message_id),
            )
            updated = cursor.rowcount == 1
            if updated and state == "complete" and translation_completed_at is not None:
                self._connection.execute(
                    """INSERT INTO message_completion_times(message_id, translation_completed_at)
                       VALUES (?, ?) ON CONFLICT(message_id) DO UPDATE SET
                       translation_completed_at = excluded.translation_completed_at""",
                    (message_id, translation_completed_at),
                )
            return updated

    def update_caption_speaker(
        self, session_id: int, message_id: int, label: str, speaker: CaptionSpeaker | None
    ) -> HistoryMessage | None:
        with self._lock, self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            message = self.get_message(session_id, message_id)
            # The live pipeline supplies one speaker result per chunk. Keep the saved assignment
            # on replay, even if its signature has since been replaced by newer samples.
            if message is None or message.session_person_id is not None:
                return message
            person_id = None
            if speaker is not None:
                label, person_id = self._store_caption_speaker(session_id, speaker)
            self._connection.execute(
                """UPDATE messages SET speaker_label = ?, session_person_id = ?
                   WHERE session_id = ? AND id = ?""",
                (label, person_id, session_id, message_id),
            )
            return self.get_message(session_id, message_id)

    def get_message(self, session_id: int, message_id: int) -> HistoryMessage | None:
        with self._lock:
            row = self._connection.execute(
                f"{_MESSAGE_SELECT} WHERE session_id = ? AND id = ?", (session_id, message_id)
            ).fetchone()
        return self._message_from_row(row) if row is not None else None

    def list_sessions(
        self, search_text: str = "", *, before: tuple[str, int] | None = None,
        limit: int = -1, only_id: int | None = None, excluding: int | None = None,
        titles_only: bool = False,
    ) -> list[HistorySession]:
        search_text = search_text.strip()
        where_clause = ""
        parameters: tuple[str | int, ...] = ()
        if search_text:
            like_value = self._contains_pattern(search_text)
            fts_query = self._fts_prefix_query(search_text)
            if titles_only:
                where_clause = "WHERE LOWER(sessions.title) LIKE LOWER(?) ESCAPE '\\'"
                parameters = (like_value,)
            elif fts_query:
                where_clause = """
                    WHERE LOWER(sessions.title) LIKE LOWER(?) ESCAPE '\\'
                       OR EXISTS (
                           SELECT 1
                           FROM messages
                           WHERE messages.session_id = sessions.id
                             AND messages.id IN (
                                 SELECT rowid
                                 FROM messages_fts
                                 WHERE messages_fts MATCH ?
                             )
                       )
                """
                parameters = (like_value, fts_query)
            else:
                where_clause = """
                    WHERE LOWER(sessions.title) LIKE LOWER(?) ESCAPE '\\'
                       OR EXISTS (
                           SELECT 1
                           FROM messages
                           WHERE messages.session_id = sessions.id
                             AND (
                                 LOWER(messages.original_text)
                                     LIKE LOWER(?) ESCAPE '\\'
                                 OR LOWER(COALESCE(messages.translated_text, ''))
                                     LIKE LOWER(?) ESCAPE '\\'
                             )
                       )
                """
                parameters = (like_value, like_value, like_value)
        filters = [f"({where_clause.strip().removeprefix('WHERE').strip()})"] if where_clause else []
        if before is not None:
            filters.append("(started_at, id) < (?, ?)")
            parameters += before
        if only_id is not None:
            filters.append("id = ?")
            parameters += (only_id,)
        if excluding is not None:
            filters.append("id <> ?")
            parameters += (excluding,)
        where_clause = "WHERE " + " AND ".join(filters) if filters else ""
        with self._lock:
            rows = self._connection.execute(
                f"{_SESSION_SUMMARY_SELECT} {where_clause} ORDER BY started_at DESC, id DESC LIMIT ?",
                (*parameters, limit),
            ).fetchall()
        return [self._session_from_row(row) for row in rows]

    def search_messages(
        self, text: str, *, session_id: int | None = None,
        before: TimelineKey | None = None, limit: int = 64,
    ) -> list[MessageMatch]:
        text = text.strip()
        if not text:
            return []
        fts_query = self._fts_prefix_query(text)
        filters = []
        parameters: tuple[str | int, ...]
        if fts_query:
            source = "messages_fts JOIN messages ON messages.id = messages_fts.rowid"
            excerpt = "snippet(messages_fts, -1, '', '', '…', 18)"
            filters.append("messages_fts MATCH ?")
            parameters = (fts_query,)
        else:
            source = "messages"
            excerpt = "CASE WHEN original_text LIKE ? ESCAPE '\\' THEN original_text ELSE translated_text END"
            filters.append("(original_text LIKE ? ESCAPE '\\' OR translated_text LIKE ? ESCAPE '\\')")
            parameters = (self._contains_pattern(text),) * 3
        if session_id is not None:
            filters.append("messages.session_id = ?")
            parameters += (session_id,)
        if before is not None:
            filters.append(f"({_MESSAGE_TIME}, messages.id) < (?, ?)")
            parameters += (before[0], before[2])
        where = " AND ".join(filters)
        with self._lock:
            rows = self._connection.execute(
                f"""SELECT messages.session_id, sessions.title, messages.id,
                           {_MESSAGE_TIME} AS captured_at, {excerpt} AS excerpt
                    FROM {source} JOIN sessions ON sessions.id = messages.session_id
                    WHERE {where}
                    ORDER BY captured_at DESC, messages.id DESC LIMIT ?""",
                (*parameters, limit),
            ).fetchall()
        return [MessageMatch(*row) for row in rows]

    def get_session(self, session_id: int) -> HistorySession | None:
        with self._lock:
            row = self._connection.execute(
                f"{_SESSION_SUMMARY_SELECT} WHERE sessions.id = ?",
                (session_id,),
            ).fetchone()
        return self._session_from_row(row) if row is not None else None

    def has_closed_sessions(self, *, excluding: int | None = None) -> bool:
        with self._lock:
            return self._connection.execute(
                """SELECT 1 FROM sessions WHERE status IN ('completed', 'incomplete')
                   AND id IS NOT ? LIMIT 1""", (excluding,),
            ).fetchone() is not None

    def rename_session(self, session_id: int, title: str) -> None:
        normalized_title = " ".join(title.split())
        if not normalized_title:
            raise ValueError("Conversation title cannot be empty.")
        if len(normalized_title) > 120:
            raise ValueError("Conversation title cannot exceed 120 characters.")
        with self._lock, self._connection:
            cursor = self._connection.execute(
                "UPDATE sessions SET title = ? WHERE id = ?",
                (normalized_title, session_id),
            )
            if cursor.rowcount != 1:
                raise ValueError(f"Conversation {session_id} does not exist.")

    def delete_session(self, session_id: int) -> None:
        """Delete one closed conversation and its session-scoped children."""

        with self._lock, self._connection:
            cursor = self._connection.execute(
                """
                DELETE FROM sessions
                WHERE id = ? AND status IN ('completed', 'incomplete')
                """,
                (session_id,),
            )
            if cursor.rowcount != 1:
                raise ValueError(
                    "Only a completed or incomplete conversation can be deleted."
                )

    def delete_all_closed_sessions(self) -> int:
        """Delete saved history without touching a live or paused session."""

        with self._lock, self._connection:
            cursor = self._connection.execute(
                """
                DELETE FROM sessions
                WHERE status IN ('completed', 'incomplete')
                """
            )
            return cursor.rowcount

    def get_messages(self, session_id: int) -> list[HistoryMessage]:
        with self._lock:
            rows = self._connection.execute(
                f"""
                {_MESSAGE_SELECT}
                WHERE session_id = ?
                ORDER BY id
                """,
                (session_id,),
            ).fetchall()
        return [self._message_from_row(row) for row in rows]

    def get_timeline_page(
        self, session_id: int, *, before: TimelineKey | None = None,
        after: TimelineKey | None = None, limit: int = 64,
    ) -> TimelinePage:
        if limit < 1:
            raise ValueError("Timeline page size must be positive.")
        entries = []
        with self._lock:
            for table, timestamp, priority, event_filter, decode in (
                (_MESSAGES_WITH_COMPLETION_TIMES, _MESSAGE_TIME, "1", "", self._message_from_row),
                ("session_events", "occurred_at", _EVENT_PRIORITY,
                 f"AND {_TIMELINE_EVENTS}", self._event_from_row),
            ):
                direction = "ASC" if after is not None else "DESC"
                order = f"{timestamp} {direction}, id {direction}"
                if event_filter:
                    order = f"{timestamp} {direction}, {priority} {direction}, id {direction}"
                bound = ""
                parameters: tuple = (session_id,)
                if before is not None:
                    bound = f"AND {timestamp} <= ? AND ({timestamp}, {priority}, id) < (?, ?, ?)"
                    parameters += (before[0], *before)
                elif after is not None:
                    bound = f"AND {timestamp} >= ? AND ({timestamp}, {priority}, id) > (?, ?, ?)"
                    parameters += (after[0], *after)
                rows = self._connection.execute(
                    f"""SELECT *, {timestamp} AS timeline_time, {priority} AS timeline_priority
                        FROM {table} WHERE session_id = ? {event_filter} {bound}
                        ORDER BY {order} LIMIT ?""",
                    (*parameters, limit + 1),
                ).fetchall()
                entries.extend(
                    ((row["timeline_time"], row["timeline_priority"], row["id"]), decode(row))
                    for row in rows
                )
        entries.sort(key=lambda entry: entry[0], reverse=after is None)
        next_key = entries[limit - 1][0] if len(entries) > limit else None
        if after is not None:
            return TimelinePage(tuple(entries[:limit]), None, next_key)
        return TimelinePage(tuple(reversed(entries[:limit])), next_key)

    def get_timeline_context(self, match: MessageMatch, *, limit: int) -> TimelinePage:
        older = self.get_timeline_page(
            match.session_id, before=(match.timestamp, 1, match.message_id + 1), limit=limit // 2,
        )
        newer = self.get_timeline_page(match.session_id, after=match.key, limit=limit // 2)
        return TimelinePage(older.entries + newer.entries, older.older, newer.newer)

    def get_messages_by_spans(
        self, session_id: int, spans: tuple[tuple[int, int], ...]
    ) -> list[HistoryMessage]:
        if not spans:
            return []
        ranges = ", ".join("(?, ?)" for _ in spans)
        parameters = tuple(endpoint for span in spans for endpoint in span)
        with self._lock:
            rows = self._connection.execute(
                f"""WITH changed(first_id, last_id) AS (VALUES {ranges})
                    SELECT messages.*, message_completion_times.*
                    FROM changed CROSS JOIN {_MESSAGES_WITH_COMPLETION_TIMES}
                    WHERE messages.session_id = ?
                      AND messages.id BETWEEN changed.first_id AND changed.last_id
                    ORDER BY messages.id""",
                (*parameters, session_id),
            ).fetchall()
        return [self._message_from_row(row) for row in rows]

    def get_latest_message(self, session_id: int) -> HistoryMessage | None:
        with self._lock:
            row = self._connection.execute(
                f"""{_MESSAGE_SELECT} WHERE session_id = ?
                   ORDER BY {_MESSAGE_TIME} DESC, id DESC LIMIT 1""",
                (session_id,),
            ).fetchone()
        return self._message_from_row(row) if row is not None else None

    def get_message_range(
        self, session_id: int, first_id: int, last_id: int, *, limit: int
    ) -> list[HistoryMessage]:
        with self._lock:
            rows = self._connection.execute(
                f"""
                {_MESSAGE_SELECT} WHERE session_id = ? AND id BETWEEN ? AND ?
                ORDER BY id LIMIT ?
                """,
                (session_id, first_id, last_id, limit),
            ).fetchall()
        return [self._message_from_row(row) for row in rows]

    @staticmethod
    def _contains_pattern(text: str) -> str:
        escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        return f"%{escaped}%"

    @staticmethod
    def _message_from_row(row: sqlite3.Row) -> HistoryMessage:
        return HistoryMessage(
            id=int(row["id"]),
            session_id=int(row["session_id"]),
            session_person_id=row["session_person_id"],
            created_at=str(row["created_at"]),
            speaker_label=str(row["speaker_label"]),
            start_offset_seconds=float(row["start_offset_seconds"]),
            end_offset_seconds=float(row["end_offset_seconds"]),
            source_language=row["source_language"],
            language_confidence=row["language_confidence"],
            original_text=str(row["original_text"]),
            target_language=row["target_language"],
            translated_text=row["translated_text"],
            warning=bool(row["warning"]),
            error_text=row["error_text"],
            translation_state=str(row["translation_state"]),
            capture_started_at=row["capture_started_at"],
            capture_ended_at=row["capture_ended_at"],
            live_chunk_key=row["live_chunk_key"],
            caption_completed_at=row["caption_completed_at"],
            translation_completed_at=row["translation_completed_at"],
        )

    def upsert_session_person(
        self,
        *,
        session_id: int,
        session_label: str,
        person_id: int | None,
        confidence: float | None,
    ) -> int:
        """Create or update one session-local speaker without duplicating it."""

        with self._lock, self._connection:
            return self._upsert_session_person(session_id, session_label, person_id, confidence)

    def _upsert_session_person(
        self, session_id: int, session_label: str, person_id: int | None, confidence: float | None
    ) -> int:
        display_name = None
        if person_id is not None:
            row = self._connection.execute(
                "SELECT name FROM persons WHERE id = ?",
                (person_id,),
            ).fetchone()
            display_name = row["name"] if row is not None else None
        self._connection.execute(
            """
            INSERT INTO session_persons(
                session_id, person_id, session_label,
                session_display_name, confidence
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(session_id, session_label) DO UPDATE SET
                person_id = COALESCE(
                    excluded.person_id,
                    session_persons.person_id
                ),
                session_display_name = COALESCE(
                    excluded.session_display_name,
                    session_persons.session_display_name
                ),
                confidence = excluded.confidence
            """,
            (
                session_id,
                person_id,
                session_label,
                display_name,
                confidence,
            ),
        )
        row = self._connection.execute(
            """
            SELECT id FROM session_persons
            WHERE session_id = ? AND session_label = ?
            """,
            (session_id, session_label),
        ).fetchone()
        return int(row["id"])

    def add_session_voice_signature(
        self,
        *,
        session_person_id: int,
        embedding: bytes,
        model_name: str,
        model_version: str,
        dimensions: int,
        quality_score: float | None,
        max_signatures: int = 5,
    ) -> int:
        if max_signatures <= 0:
            raise ValueError("max_signatures must be greater than zero.")
        signature = PersonVoiceSignature(
            embedding, model_name, model_version, dimensions, quality_score
        )
        with self._lock, self._connection:
            return self._store_session_signature(session_person_id, signature, max_signatures)

    def _store_caption_speaker(self, session_id: int, speaker: CaptionSpeaker) -> tuple[str, int]:
        session_person_id = self._upsert_session_person(
            session_id, speaker.session_label, speaker.person_id, speaker.confidence
        )
        if speaker.signature is not None:
            self._store_session_signature(session_person_id, speaker.signature, 5)
        person = self.get_session_person(session_person_id)
        display_name = person.display_name if person and person.display_name else speaker.label
        return display_name, session_person_id

    def _store_session_signature(
        self, session_person_id: int, signature: PersonVoiceSignature, max_signatures: int
    ) -> int:
        embedding = signature.embedding
        model_name = signature.model_name
        model_version = signature.model_version
        dimensions = signature.dimensions
        quality_score = signature.quality_score
        rows = self._connection.execute(
            """
            SELECT id FROM session_voice_signatures
            WHERE session_person_id = ? ORDER BY id
            """,
            (session_person_id,),
        ).fetchall()
        excess = len(rows) - max_signatures + 1
        if excess > 0:
            self._connection.executemany(
                "DELETE FROM session_voice_signatures WHERE id = ?",
                ((int(row["id"]),) for row in rows[:excess]),
            )
        cursor = self._connection.execute(
            """
            INSERT INTO session_voice_signatures(
                session_person_id, embedding, model_name, model_version,
                dimensions, quality_score, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_person_id,
                embedding,
                model_name,
                model_version,
                dimensions,
                quality_score,
                local_timestamp(),
            ),
        )
        signature_id = int(cursor.lastrowid)
        person_row = self._connection.execute(
            "SELECT person_id FROM session_persons WHERE id = ?",
            (session_person_id,),
        ).fetchone()
        person_id = person_row["person_id"] if person_row is not None else None
        if person_id is not None:
            saved_rows = self._connection.execute(
                """
                SELECT id FROM person_voice_signatures
                WHERE person_id = ? ORDER BY id
                """,
                (person_id,),
            ).fetchall()
            duplicate = self._connection.execute(
                """
                SELECT 1 FROM person_voice_signatures
                WHERE person_id = ? AND embedding = ?
                  AND model_name = ? AND model_version = ?
                """,
                (person_id, embedding, model_name, model_version),
            ).fetchone()
            if duplicate is None:
                excess = len(saved_rows) - max_signatures + 1
                if excess > 0:
                    self._connection.executemany(
                        "DELETE FROM person_voice_signatures WHERE id = ?",
                        ((int(row["id"]),) for row in saved_rows[:excess]),
                    )
                self._connection.execute(
                    """
                    INSERT INTO person_voice_signatures(
                        person_id, embedding, model_name, model_version,
                        dimensions, quality_score, created_at,
                        source_session_person_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        person_id,
                        embedding,
                        model_name,
                        model_version,
                        dimensions,
                        quality_score,
                        local_timestamp(),
                        session_person_id,
                    ),
                )
        return signature_id

    def get_session_person(self, session_person_id: int) -> SessionPerson | None:
        with self._lock:
            row = self._connection.execute(
                """
                SELECT id, session_id, person_id, session_label,
                       session_display_name, confidence
                FROM session_persons WHERE id = ?
                """,
                (session_person_id,),
            ).fetchone()
        if row is None:
            return None
        return SessionPerson(
            id=int(row["id"]),
            session_id=int(row["session_id"]),
            person_id=row["person_id"],
            session_label=str(row["session_label"]),
            display_name=row["session_display_name"],
            confidence=row["confidence"],
        )

    def remember_session_person(self, session_person_id: int, name: str) -> int:
        """Create or update one user-approved person and copy voice signatures."""

        normalized_name = self._validated_person_name(name)
        now = local_timestamp()
        with self._lock, self._connection:
            row = self._connection.execute(
                "SELECT person_id FROM session_persons WHERE id = ?",
                (session_person_id,),
            ).fetchone()
            if row is None:
                raise ValueError("The selected session speaker does not exist.")
            person_id = row["person_id"]
            if person_id is None:
                cursor = self._connection.execute(
                    """
                    INSERT INTO persons(name, created_at, updated_at)
                    VALUES (?, ?, ?)
                    """,
                    (normalized_name, now, now),
                )
                person_id = int(cursor.lastrowid)
            else:
                self._connection.execute(
                    "UPDATE persons SET name = ?, updated_at = ? WHERE id = ?",
                    (normalized_name, now, person_id),
                )
            self._connection.execute(
                """
                UPDATE session_persons
                SET person_id = ?, session_display_name = ?
                WHERE id = ?
                """,
                (person_id, normalized_name, session_person_id),
            )
            self._connection.execute(
                """
                UPDATE session_persons SET session_display_name = ?
                WHERE person_id = ?
                """,
                (normalized_name, person_id),
            )
            self._connection.execute(
                """
                INSERT INTO person_voice_signatures(
                    person_id, embedding, model_name, model_version,
                    dimensions, quality_score, created_at,
                    source_session_person_id
                )
                SELECT ?, source.embedding, source.model_name,
                       source.model_version, source.dimensions,
                       source.quality_score, ?, source.session_person_id
                FROM session_voice_signatures AS source
                WHERE source.session_person_id = ?
                  AND NOT EXISTS (
                      SELECT 1 FROM person_voice_signatures AS saved
                      WHERE saved.person_id = ?
                        AND saved.embedding = source.embedding
                        AND saved.model_name = source.model_name
                        AND saved.model_version = source.model_version
                  )
                """,
                (person_id, now, session_person_id, person_id),
            )
            self._connection.execute(
                """
                UPDATE messages SET speaker_label = ?
                WHERE session_person_id IN (
                    SELECT id FROM session_persons WHERE person_id = ?
                )
                """,
                (normalized_name, person_id),
            )
            self._connection.execute(
                """
                DELETE FROM person_voice_signatures
                WHERE person_id = ? AND id NOT IN (
                    SELECT id FROM person_voice_signatures WHERE person_id = ?
                    ORDER BY quality_score DESC, id DESC LIMIT 5
                )
                """,
                (person_id, person_id),
            )
            return int(person_id)

    def list_person_profiles(self) -> list[PersonProfile]:
        """Return only enabled, named profiles with approved signatures."""

        with self._lock:
            rows = self._connection.execute(
                """
                SELECT persons.id, persons.name, signatures.embedding,
                       signatures.model_name, signatures.model_version,
                       signatures.dimensions, signatures.quality_score
                FROM persons
                JOIN person_voice_signatures AS signatures
                  ON signatures.person_id = persons.id
                WHERE persons.recognition_enabled = 1
                  AND persons.name IS NOT NULL
                  AND TRIM(persons.name) != ''
                ORDER BY persons.id, signatures.id
                """
            ).fetchall()
        grouped: dict[int, tuple[str, list[PersonVoiceSignature]]] = {}
        for row in rows:
            person_id = int(row["id"])
            signature = self._profile_signature(row)
            if signature is None:
                continue
            name, signatures = grouped.setdefault(
                person_id,
                (str(row["name"]), []),
            )
            signatures.append(signature)
        return [
            PersonProfile(person_id, name, tuple(signatures))
            for person_id, (name, signatures) in grouped.items()
        ]

    def list_people(self) -> list[RememberedPersonSummary]:
        """List remembered people, including disabled or signature-free rows."""

        with self._lock:
            rows = self._connection.execute(
                """
                SELECT persons.id, persons.name, persons.recognition_enabled,
                       COUNT(DISTINCT signatures.id) AS signature_count,
                       COUNT(DISTINCT session_people.session_id) AS session_count
                FROM persons
                LEFT JOIN person_voice_signatures AS signatures
                  ON signatures.person_id = persons.id
                LEFT JOIN session_persons AS session_people
                  ON session_people.person_id = persons.id
                GROUP BY persons.id
                ORDER BY LOWER(COALESCE(persons.name, '')), persons.id
                """
            ).fetchall()
        return [
            RememberedPersonSummary(
                id=int(row["id"]),
                name=str(row["name"] or "Unnamed person"),
                recognition_enabled=bool(row["recognition_enabled"]),
                signature_count=int(row["signature_count"]),
                session_count=int(row["session_count"]),
            )
            for row in rows
        ]

    def rename_person(self, person_id: int, name: str) -> None:
        normalized_name = self._validated_person_name(name)
        now = local_timestamp()
        with self._lock, self._connection:
            cursor = self._connection.execute(
                "UPDATE persons SET name = ?, updated_at = ? WHERE id = ?",
                (normalized_name, now, person_id),
            )
            if cursor.rowcount != 1:
                raise ValueError("The selected remembered person does not exist.")
            self._connection.execute(
                """
                UPDATE session_persons SET session_display_name = ?
                WHERE person_id = ?
                """,
                (normalized_name, person_id),
            )
            self._connection.execute(
                """
                UPDATE messages SET speaker_label = ?
                WHERE session_person_id IN (
                    SELECT id FROM session_persons WHERE person_id = ?
                )
                """,
                (normalized_name, person_id),
            )

    def set_person_recognition_enabled(
        self,
        person_id: int,
        enabled: bool,
    ) -> None:
        with self._lock, self._connection:
            cursor = self._connection.execute(
                """
                UPDATE persons
                SET recognition_enabled = ?, updated_at = ?
                WHERE id = ?
                """,
                (int(enabled), local_timestamp(), person_id),
            )
            if cursor.rowcount != 1:
                raise ValueError("The selected remembered person does not exist.")

    def forget_person_voice(self, person_id: int) -> None:
        """Remove reusable identity data while preserving conversation text."""

        with self._lock, self._connection:
            self._require_person(person_id)
            self._restore_original_session_labels(person_id)
            self._connection.execute(
                "DELETE FROM person_voice_signatures WHERE person_id = ?",
                (person_id,),
            )
            self._connection.execute(
                """
                UPDATE persons
                SET recognition_enabled = 0, updated_at = ? WHERE id = ?
                """,
                (local_timestamp(), person_id),
            )

    def delete_person(self, person_id: int) -> None:
        """Delete one profile while retaining its conversations and labels."""

        with self._lock, self._connection:
            self._require_person(person_id)
            self._restore_original_session_labels(person_id)
            self._connection.execute("DELETE FROM persons WHERE id = ?", (person_id,))

    def merge_people(
        self,
        source_person_id: int,
        target_person_id: int,
        *,
        max_signatures: int = 5,
    ) -> None:
        """Merge one mistaken duplicate into the selected remembered person."""

        if source_person_id == target_person_id:
            raise ValueError("Choose two different remembered people to merge.")
        if max_signatures <= 0:
            raise ValueError("max_signatures must be greater than zero.")
        with self._lock, self._connection:
            self._require_person(source_person_id)
            target_name = self._require_person(target_person_id)
            source_signatures = self._connection.execute(
                """
                SELECT embedding, model_name, model_version, dimensions,
                       quality_score, created_at, source_session_person_id
                FROM person_voice_signatures WHERE person_id = ?
                ORDER BY quality_score DESC, id DESC
                """,
                (source_person_id,),
            ).fetchall()
            for signature in source_signatures:
                duplicate = self._connection.execute(
                    """
                    SELECT 1 FROM person_voice_signatures
                    WHERE person_id = ? AND embedding = ?
                      AND model_name = ? AND model_version = ?
                    """,
                    (
                        target_person_id,
                        signature["embedding"],
                        signature["model_name"],
                        signature["model_version"],
                    ),
                ).fetchone()
                if duplicate is None:
                    self._connection.execute(
                        """
                        INSERT INTO person_voice_signatures(
                            person_id, embedding, model_name, model_version,
                            dimensions, quality_score, created_at,
                            source_session_person_id
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            target_person_id,
                            signature["embedding"],
                            signature["model_name"],
                            signature["model_version"],
                            signature["dimensions"],
                            signature["quality_score"],
                            signature["created_at"],
                            signature["source_session_person_id"],
                        ),
                    )
            self._connection.execute(
                """
                UPDATE session_persons
                SET person_id = ?, session_display_name = ?
                WHERE person_id = ?
                """,
                (target_person_id, target_name, source_person_id),
            )
            self._connection.execute(
                """
                UPDATE messages SET speaker_label = ?
                WHERE session_person_id IN (
                    SELECT id FROM session_persons WHERE person_id = ?
                )
                """,
                (target_name, target_person_id),
            )
            self._connection.execute(
                "DELETE FROM persons WHERE id = ?",
                (source_person_id,),
            )
            kept = self._connection.execute(
                """
                SELECT id FROM person_voice_signatures
                WHERE person_id = ?
                ORDER BY quality_score DESC, id DESC
                LIMIT -1 OFFSET ?
                """,
                (target_person_id, max_signatures),
            ).fetchall()
            self._connection.executemany(
                "DELETE FROM person_voice_signatures WHERE id = ?",
                ((int(row["id"]),) for row in kept),
            )

    @staticmethod
    def _validated_person_name(name: str) -> str:
        normalized_name = " ".join(name.split())
        if not normalized_name:
            raise ValueError("Person name cannot be empty.")
        if len(normalized_name) > 120:
            raise ValueError("Person name cannot exceed 120 characters.")
        return normalized_name

    def _require_person(self, person_id: int) -> str:
        row = self._connection.execute(
            "SELECT name FROM persons WHERE id = ?",
            (person_id,),
        ).fetchone()
        if row is None:
            raise ValueError("The selected remembered person does not exist.")
        return str(row["name"] or "Unnamed person")

    def _restore_original_session_labels(self, person_id: int) -> None:
        self._connection.execute(
            """
            UPDATE messages
            SET speaker_label = (
                SELECT session_label FROM session_persons
                WHERE session_persons.id = messages.session_person_id
            )
            WHERE session_person_id IN (
                SELECT id FROM session_persons WHERE person_id = ?
            )
            """,
            (person_id,),
        )
        self._connection.execute(
            """
            UPDATE session_persons
            SET person_id = NULL, session_display_name = NULL
            WHERE person_id = ?
            """,
            (person_id,),
        )

    def list_session_speaker_profiles(
        self,
        session_id: int,
    ) -> list[SessionSpeakerProfile]:
        """Load temporary signatures needed to resume stable session labels."""

        with self._lock:
            rows = self._connection.execute(
                """
                SELECT session_persons.id, session_persons.person_id,
                       session_persons.session_label,
                       session_persons.session_display_name,
                       signatures.embedding, signatures.model_name,
                       signatures.model_version, signatures.dimensions,
                       signatures.quality_score
                FROM session_persons
                LEFT JOIN session_voice_signatures AS signatures
                  ON signatures.session_person_id = session_persons.id
                WHERE session_persons.session_id = ?
                ORDER BY session_persons.id, signatures.id
                """,
                (session_id,),
            ).fetchall()
        grouped: dict[
            int,
            tuple[str, int | None, str | None, list[PersonVoiceSignature]],
        ] = {}
        for row in rows:
            session_person_id = int(row["id"])
            label, person_id, display_name, signatures = grouped.setdefault(
                session_person_id,
                (
                    str(row["session_label"]),
                    row["person_id"],
                    row["session_display_name"],
                    [],
                ),
            )
            if row["embedding"] is not None:
                signature = self._profile_signature(row)
                if signature is not None:
                    signatures.append(signature)
        return [
            SessionSpeakerProfile(label, person_id, display_name, tuple(signatures))
            for label, person_id, display_name, signatures in grouped.values()
        ]

    @staticmethod
    def _profile_signature(row: sqlite3.Row) -> PersonVoiceSignature | None:
        embedding = row["embedding"]
        dimensions = row["dimensions"]
        if (
            not isinstance(embedding, bytes)
            or not isinstance(dimensions, int)
            or dimensions <= 0
            or len(embedding) != 4 * dimensions
        ):
            logger.warning("Ignoring malformed voice signature for profile row %s", row["id"])
            return None
        return PersonVoiceSignature(
            embedding, str(row["model_name"]), str(row["model_version"]),
            dimensions, row["quality_score"],
        )

    def get_events(self, session_id: int) -> list[HistoryEvent]:
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT id, session_id, event_type, occurred_at, ended_at,
                       start_offset_seconds, end_offset_seconds
                FROM session_events
                WHERE session_id = ?
                ORDER BY id
                """,
                (session_id,),
            ).fetchall()
        return [self._event_from_row(row) for row in rows]

    @staticmethod
    def _event_from_row(row: sqlite3.Row) -> HistoryEvent:
        return HistoryEvent(
                id=int(row["id"]),
                session_id=int(row["session_id"]),
                event_type=str(row["event_type"]),
                occurred_at=str(row["occurred_at"]),
                ended_at=row["ended_at"],
                start_offset_seconds=row["start_offset_seconds"],
                end_offset_seconds=row["end_offset_seconds"],
        )

    def integrity_check(self) -> tuple[str, ...]:
        """Check structure, foreign keys and caption ownership without changing data."""

        with self._lock:
            return self._check_integrity(self._connection)

    @staticmethod
    def _check_integrity(
        connection: sqlite3.Connection, *, check_search: bool = False,
    ) -> tuple[str, ...]:
        details = tuple(str(row[0]) for row in connection.execute("PRAGMA quick_check"))
        if details != ("ok",):
            return details
        violation = connection.execute("PRAGMA foreign_key_check").fetchone()
        if violation is not None:
            return (f"Foreign key violation in {violation[0]} row {violation[1]}.",)
        mismatch = connection.execute(
            """SELECT messages.id FROM messages JOIN session_persons
                   ON messages.session_person_id = session_persons.id
               WHERE messages.session_id != session_persons.session_id LIMIT 1"""
        ).fetchone()
        if mismatch is not None:
            return (f"Caption {mismatch[0]} references a speaker from another conversation.",)
        if check_search:
            try:
                with connection:
                    connection.execute(
                        """INSERT INTO messages_fts(messages_fts, rank)
                           VALUES ('integrity-check', 1)"""
                    )
            except sqlite3.DatabaseError as error:
                if error.sqlite_errorcode != sqlite3.SQLITE_CORRUPT_VTAB:
                    raise
                return ("The caption search index does not match the saved messages.",)
        return ("ok",)

    def _quick_check(self) -> tuple[str, ...]:
        rows = self._connection.execute("PRAGMA quick_check").fetchall()
        return tuple(str(row[0]) for row in rows)

    def database_size_bytes(self) -> int:
        if self.path == ":memory:":
            return 0
        database_path = Path(self.path)
        related_paths = (
            database_path,
            Path(f"{database_path}-wal"),
            Path(f"{database_path}-shm"),
        )
        return sum(path.stat().st_size for path in related_paths if path.exists())

    def maintain(self) -> DatabaseMaintenanceResult:
        """Check integrity and reclaim unused SQLite pages when safe."""

        with self._lock:
            details = self._check_integrity(self._connection, check_search=True)
            size_before = self.database_size_bytes()
            if details != ("ok",):
                return DatabaseMaintenanceResult(
                    integrity_ok=False,
                    integrity_details=details,
                    size_before_bytes=size_before,
                    size_after_bytes=size_before,
                )
            self._connection.execute("PRAGMA optimize")
            self._connection.commit()
            self._connection.execute("VACUUM")
        return DatabaseMaintenanceResult(
            integrity_ok=True,
            integrity_details=details,
            size_before_bytes=size_before,
            size_after_bytes=self.database_size_bytes(),
        )

    def backup_to(self, destination: str | Path) -> Path:
        """Create a consistent SQLite backup without replacing an existing file."""

        with self.reader() as source, source._lock:
            return self._copy_history(source._connection, destination)

    @classmethod
    def restore_backup(cls, backup: str | Path, destination: str | Path) -> Path:
        """Verify and restore a backup into a new file, keeping the source intact."""

        source = sqlite3.connect(Path(backup).resolve().as_uri() + "?mode=ro", uri=True)
        try:
            return cls._copy_history(source, destination)
        finally:
            source.close()

    @classmethod
    def _verify_copy_schema(cls, connection: sqlite3.Connection) -> None:
        def table_columns(db: sqlite3.Connection) -> dict[str, set[str]]:
            tables: dict[str, set[str]] = {}
            for table, column in db.execute(
                """SELECT t.name, c.name FROM pragma_table_list AS t
                   JOIN pragma_table_info(t.name, t.schema) AS c
                   WHERE t.schema = 'main' AND t.type IN ('table', 'virtual')
                     AND t.name NOT GLOB 'sqlite_*'"""
            ):
                tables.setdefault(table, set()).add(column)
            return tables

        # Use the app's own schema so future columns are checked automatically.
        with closing(cls(":memory:")) as reference:
            required = table_columns(reference._connection)
            required_objects = reference._connection.execute(
                """SELECT type, name FROM sqlite_schema
                   WHERE type = 'trigger' OR sql LIKE 'CREATE UNIQUE INDEX %'"""
            ).fetchall()
        actual = table_columns(connection)
        for table, columns in required.items():
            if table not in actual:
                # The normal opener creates these additions for older version-five histories.
                if table in {"message_completion_times", "session_performance"}:
                    continue
                raise sqlite3.DatabaseError(f"History copy is missing table {table}.")
            missing = columns - actual[table]
            if missing:
                raise sqlite3.DatabaseError(f"History copy is missing columns in {table}: {', '.join(sorted(missing))}.")
        for kind, name in required_objects:
            if connection.execute(
                "SELECT 1 FROM sqlite_schema WHERE type = ? AND name = ?", (kind, name),
            ).fetchone() is None:
                raise sqlite3.DatabaseError(f"History copy is missing {kind} {name}.")

    @classmethod
    def _copy_history(cls, source: sqlite3.Connection, destination: str | Path) -> Path:
        if str(destination) == ":memory:":
            raise ValueError("Backup destination must be a file.")
        destination_path = Path(destination)
        if destination_path.exists():
            raise FileExistsError(f"Backup already exists: {destination_path}")
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            dir=destination_path.parent, prefix=f".{destination_path.name}.",
            suffix=".tmp", delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
        try:
            backup_connection = sqlite3.connect(temporary_path)
            try:
                source.backup(backup_connection)
                metadata = backup_connection.execute(
                    "SELECT value FROM schema_meta WHERE key = 'schema_version'"
                ).fetchone()
                if metadata != (str(SCHEMA_VERSION),):
                    raise sqlite3.DatabaseError(
                        f"The history copy must use schema version {SCHEMA_VERSION}."
                    )
                cls._verify_copy_schema(backup_connection)
                details = cls._check_integrity(backup_connection, check_search=True)
                if details != ("ok",):
                    raise sqlite3.DatabaseError(" ".join(details))
                # Publish a standalone file regardless of the source's journal mode.
                backup_connection.execute("PRAGMA journal_mode = DELETE")
            finally:
                backup_connection.close()
            if os.name == "nt":
                # Windows rename fails atomically if another writer claimed the destination.
                temporary_path.rename(destination_path)
            else:
                os.link(temporary_path, destination_path)
        finally:
            temporary_path.unlink(missing_ok=True)
        return destination_path

    @staticmethod
    def _fts_prefix_query(search_text: str) -> str:
        tokens = re.findall(r"\w+", search_text.casefold(), flags=re.UNICODE)
        return " AND ".join(f'"{token}"*' for token in tokens)

    @staticmethod
    def _session_from_row(row: sqlite3.Row) -> HistorySession:
        return HistorySession(
            id=int(row["id"]),
            title=str(row["title"]),
            started_at=str(row["started_at"]),
            ended_at=row["ended_at"],
            status=str(row["status"]),
            audio_source=str(row["audio_source"]),
            language_mode=str(row["language_mode"]),
            preferred_source_language=row["preferred_source_language"],
            target_language=row["target_language"],
            preview=str(row["preview"]),
            message_count=int(row["message_count"]),
        )
