import pytest
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from time import perf_counter

from app.history.database import CaptionSpeaker, HistoryDatabase, PersonVoiceSignature


def create_session(
    database: HistoryDatabase,
    title: str = "Test conversation",
) -> int:
    return database.create_session(
        title=title,
        audio_source="computer_audio",
        language_mode="automatic",
        preferred_source_language=None,
        target_language=None,
    )


def test_session_and_messages_are_saved_and_listed() -> None:
    database = HistoryDatabase(":memory:")
    session_id = database.create_session(
        title="Test conversation",
        audio_source="computer_audio",
        language_mode="automatic",
        preferred_source_language=None,
        target_language=None,
    )
    database.add_message(
        session_id=session_id,
        speaker_label="Computer audio",
        start_offset_seconds=1.0,
        end_offset_seconds=2.5,
        source_language="fr",
        language_confidence=0.95,
        original_text="Bonjour",
        target_language="en",
        translated_text="Hello",
    )
    database.finish_session(session_id)

    sessions = database.list_sessions()
    messages = database.get_messages(session_id)

    assert len(sessions) == 1
    assert sessions[0].status == "completed"
    assert sessions[0].preview == "Bonjour"
    assert sessions[0].message_count == 1
    assert len(messages) == 1
    assert messages[0].original_text == "Bonjour"
    assert messages[0].translated_text == "Hello"
    assert messages[0].speaker_label == "Computer audio"


def test_caption_validation_preserves_existing_history_and_reports_cross_session_links():
    database = HistoryDatabase(":memory:")
    session = create_session(database)
    other_session = create_session(database)
    person = database.upsert_session_person(
        session_id=other_session, session_label="Person A", person_id=None, confidence=0.9,
    )
    caption = dict(
        session_id=session, speaker_label="Microphone", start_offset_seconds=0.0,
        end_offset_seconds=1.0, source_language="en", language_confidence=0.9,
        original_text="Valid caption", target_language=None, translated_text=None,
    )
    message = database.add_message(**caption)
    for fields, reason in (
        ({"session_person_id": person}, "does not belong"),
        ({"end_offset_seconds": -1}, "time range"),
        ({"start_offset_seconds": float("nan")}, "time range"),
        ({"language_confidence": 1.1}, "confidence"),
    ):
        with pytest.raises(sqlite3.IntegrityError, match=reason):
            database.add_message(**(caption | fields))
    assert [row.id for row in database.get_messages(session)] == [message]

    with database._connection:
        database._connection.execute(
            "UPDATE messages SET session_person_id = ? WHERE id = ?", (person, message)
        )
    assert "another conversation" in database.integrity_check()[0]
    assert not database.maintain().integrity_ok
    database.close()


def test_maintenance_detects_out_of_sync_caption_search_index():
    database = HistoryDatabase(":memory:")
    session_id = create_session(database)
    database.add_message(
        session_id=session_id, speaker_label="Microphone", start_offset_seconds=0,
        end_offset_seconds=1, source_language="en", language_confidence=None,
        original_text="Indexed text", target_language=None, translated_text=None,
    )
    with database._connection:
        database._connection.execute("INSERT INTO messages_fts(messages_fts) VALUES ('delete-all')")
    assert database.integrity_check() == ("ok",)
    assert "search index" in database.maintain().integrity_details[0]
    assert database.get_messages(session_id)[0].original_text == "Indexed text"
    database.close()


def test_abrupt_exit_keeps_committed_caption_and_rolls_back_uncommitted_update(tmp_path):
    history_path = tmp_path / "interrupted.sqlite3"
    database = HistoryDatabase(history_path)
    session_id = create_session(database)
    database.close()
    script = """
import os
import sys
from app.history.database import HistoryDatabase

database = HistoryDatabase(sys.argv[1])
session_id = int(sys.argv[2])
message_id = database.add_message(
    session_id=session_id, speaker_label="Microphone", start_offset_seconds=0,
    end_offset_seconds=1, source_language="en", language_confidence=None,
    original_text="Committed", target_language=None, translated_text=None,
)
database._connection.execute(
    "UPDATE messages SET original_text = 'Abandoned' WHERE id = ?", (message_id,)
)
assert database._connection.in_transaction
os._exit(19)
"""
    child = subprocess.run(
        [sys.executable, "-c", script, str(history_path), str(session_id)], timeout=15,
    )
    assert child.returncode == 19
    recovered = HistoryDatabase(history_path)
    assert [row.original_text for row in recovered.get_messages(session_id)] == ["Committed"]
    assert recovered.list_sessions("Committed")[0].id == session_id
    assert not recovered.list_sessions("Abandoned")
    assert recovered.maintain().integrity_ok
    recovered.close()


def test_malformed_voice_signature_is_ignored_without_losing_healthy_rows():
    database = HistoryDatabase(":memory:")
    session_id = create_session(database)
    speaker_id = database.upsert_session_person(
        session_id=session_id, session_label="Person A", person_id=None, confidence=0.9,
    )
    for payload in (b"\x00\x00\x80\x3f", b"bad"):
        database.add_session_voice_signature(
            session_person_id=speaker_id, embedding=payload, model_name="speaker",
            model_version="1", dimensions=1, quality_score=0.9,
        )
    database.remember_session_person(speaker_id, "Alice")

    [remembered] = database.list_person_profiles()
    [local] = database.list_session_speaker_profiles(session_id)
    assert len(remembered.signatures) == len(local.signatures) == 1
    assert remembered.signatures == local.signatures
    assert database.list_people()[0].signature_count == 2
    database.close()


def test_timeline_cursor_preserves_ties_and_capture_order_across_pages(tmp_path):
    database = HistoryDatabase(tmp_path / "timeline.sqlite3")
    try:
        session_id = create_session(database)
        database.pause_session(session_id, occurred_at="2026-12-01T10:00:02+00:00")
        database.resume_session(session_id, occurred_at="2026-12-01T10:00:03+00:00")
        for offset in (3, 0, 3, 1):
            database.add_message(
                session_id=session_id, speaker_label="Microphone", start_offset_seconds=offset,
                end_offset_seconds=offset + 1, source_language="en", language_confidence=0.9,
                original_text=str(offset), target_language=None, translated_text=None,
                capture_started_at=f"2026-12-01T10:00:0{offset}+00:00",
            )
        with database.reader() as reader:
            assert reader is not database
            assert reader.get_latest_message(session_id).original_text == "3"
            assert reader.list_sessions()[0].preview == "3"
            latest = reader.get_timeline_page(session_id, limit=2)
            previous = reader.get_timeline_page(session_id, before=latest.older, limit=2)
            earliest = reader.get_timeline_page(session_id, before=previous.older, limit=2)
            forward = reader.get_timeline_page(session_id, after=earliest.entries[-1][0], limit=2)
            last = reader.get_timeline_page(session_id, after=forward.newer, limit=2)
        ordered = [getattr(row, "event_type", None) or row.original_text
                   for _, row in earliest.entries + previous.entries + latest.entries]
        assert ordered == ["0", "1", "pause", "resume", "3", "3"]
        assert earliest.older is None
        assert forward.entries == previous.entries
        assert last.entries == latest.entries
        assert last.newer is None
    finally:
        database.close()


@pytest.mark.parametrize("speaker_arrives_late", [False, True])
def test_caption_and_speaker_save_roll_back_together_and_replay_once(speaker_arrives_late):
    database = HistoryDatabase(":memory:")
    previous_session = create_session(database)
    previous_speaker = database.upsert_session_person(
        session_id=previous_session, session_label="Person A", person_id=None, confidence=0.9,
    )
    person = database.remember_session_person(previous_speaker, "Alice")
    session = create_session(database)
    signature = PersonVoiceSignature(b"\x00\x00\x80\x3f", "speaker model", "1", 1, 0.9)
    speaker = CaptionSpeaker("Person A", "Person A", person, 0.9, signature)
    metadata = dict(
        session_id=session, speaker_label="Microphone", start_offset_seconds=0.0,
        end_offset_seconds=1.0, source_language="en", language_confidence=0.9,
        original_text="Hello", target_language="fr", translated_text=None,
        live_chunk_key="0:16000", translation_state="pending",
        caption_completed_at="2026-12-09T12:00:04.274937+00:00",
    )
    if speaker_arrives_late:
        message_id = database.add_message(**metadata)
        operation = "UPDATE OF session_person_id"

        def save():
            return database.update_caption_speaker(session, message_id, "Person A", speaker)
    else:
        operation = "INSERT"

        def save():
            return database.add_message(**metadata, speaker=speaker)

    database._connection.execute(
        f"""CREATE TRIGGER reject_caption BEFORE {operation} ON messages
            BEGIN SELECT RAISE(ABORT, 'simulated caption write failure'); END"""
    )
    with pytest.raises(sqlite3.IntegrityError, match="simulated caption write failure"):
        save()
    assert database.list_session_speaker_profiles(session) == []
    assert database.list_person_profiles() == []
    assert database._connection.execute(
        "SELECT id FROM session_persons WHERE session_id = ?", (session,)
    ).fetchone() is None
    messages = database.get_messages(session)
    assert len(messages) == int(speaker_arrives_late)
    assert all(message.session_person_id is None for message in messages)

    database._connection.execute("DROP TRIGGER reject_caption")
    save()
    [message] = database.get_messages(session)
    database.update_caption_translation(
        session, message.id, state="complete", translated_text="Bonjour",
        translation_completed_at="2026-12-09T12:00:05.109415+00:00",
    )
    save()
    [stored] = database.get_messages(session)
    assert stored.id == message.id
    assert stored.speaker_label == "Alice"
    assert stored.session_person_id == message.session_person_id
    assert stored.translated_text == "Bonjour"
    assert stored.translation_state == "complete"
    assert stored.caption_completed_at == metadata["caption_completed_at"]
    assert stored.translation_completed_at == "2026-12-09T12:00:05.109415+00:00"
    [profile] = database.list_session_speaker_profiles(session)
    assert profile.signatures == (signature,)
    assert database.list_person_profiles()[0].signatures == (signature,)
    database.close()


def test_interrupted_session_is_recovered_as_incomplete() -> None:
    database = HistoryDatabase(":memory:")
    session_id = database.create_session(
        title="Interrupted",
        audio_source="microphone",
        language_mode="en",
        preferred_source_language="en",
        target_language="fr",
    )

    assert database.recover_interrupted_sessions() == 1

    session = database.get_session(session_id)
    assert session is not None
    assert session.status == "incomplete"
    assert session.ended_at is not None


def test_pause_and_resume_keep_one_open_session_and_record_events() -> None:
    database = HistoryDatabase(":memory:")
    session_id = database.create_session(
        title="One session",
        audio_source="microphone",
        language_mode="automatic",
        preferred_source_language=None,
        target_language=None,
    )

    database.pause_session(session_id)
    paused = database.get_session(session_id)
    assert paused is not None
    assert paused.status == "paused"
    assert paused.ended_at is None

    database.resume_session(session_id)
    resumed = database.get_session(session_id)
    assert resumed is not None
    assert resumed.status == "live"
    assert resumed.ended_at is None

    events = database._connection.execute(
        "SELECT event_type FROM session_events WHERE session_id = ? ORDER BY id",
        (session_id,),
    ).fetchall()
    assert [str(event["event_type"]) for event in events] == [
        "start",
        "pause",
        "resume",
    ]


def test_pause_and_resume_reject_duplicate_state_changes() -> None:
    database = HistoryDatabase(":memory:")
    session_id = database.create_session(
        title="One session",
        audio_source="microphone",
        language_mode="automatic",
        preferred_source_language=None,
        target_language=None,
    )

    with pytest.raises(ValueError, match="not paused"):
        database.resume_session(session_id)

    database.pause_session(session_id)
    with pytest.raises(ValueError, match="not live"):
        database.pause_session(session_id)
    with pytest.raises(ValueError, match="finished session"):
        database.finish_session(session_id, status="live")


def test_schema_contains_future_person_and_voice_tables() -> None:
    database = HistoryDatabase(":memory:")
    rows = database._connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'"
    ).fetchall()
    table_names = {str(row["name"]) for row in rows}

    assert {
        "persons",
        "person_voice_signatures",
        "sessions",
        "session_events",
        "session_persons",
        "session_voice_signatures",
        "messages",
    } <= table_names


def test_search_finds_titles_original_text_and_translations() -> None:
    database = HistoryDatabase(":memory:")
    lesson_id = create_session(database, "Tuesday lesson")
    game_id = create_session(database, "Game dialogue")
    database.add_message(
        session_id=lesson_id,
        speaker_label="Speaker",
        start_offset_seconds=0.0,
        end_offset_seconds=1.0,
        source_language="fr",
        language_confidence=0.9,
        original_text="Bonjour professeur",
        target_language="en",
        translated_text="Hello teacher",
    )
    database.add_message(
        session_id=game_id,
        speaker_label="Computer audio",
        start_offset_seconds=0.0,
        end_offset_seconds=1.0,
        source_language="en",
        language_confidence=0.9,
        original_text="Open the ancient gate",
        target_language="fr",
        translated_text="Ouvrez la porte ancienne",
    )

    assert [item.id for item in database.list_sessions("Tuesday")] == [lesson_id]
    assert [item.id for item in database.list_sessions("prof")] == [lesson_id]
    assert [item.id for item in database.list_sessions("teacher")] == [lesson_id]
    assert [item.id for item in database.list_sessions("ancienne")] == [game_id]
    assert database.list_sessions("missing phrase") == []
    assert database.list_sessions("teacher", titles_only=True) == []
    assert [match.session_id for match in database.search_messages("teacher")] == [lesson_id]
    assert "Hello teacher" in database.search_messages("teacher")[0].snippet
    assert database.search_messages("teacher", session_id=game_id) == []
    assert [match.title for match in database.search_messages("prof", session_id=lesson_id)] == ["Tuesday lesson"]
    latest = database.search_messages("p", limit=1)[0]
    previous = database.search_messages("p", before=latest.key)
    assert latest.session_id == game_id
    assert [match.session_id for match in previous] == [lesson_id]


def test_performance_summary_finishes_atomically_and_is_deleted_with_session(tmp_path) -> None:
    from app.core.performance import CaptureMetrics, PerformanceReport

    path = tmp_path / "history.sqlite3"
    database = HistoryDatabase(path)
    try:
        session_id = create_session(database)
        metrics = CaptureMetrics()
        metrics.record(PerformanceReport(15, 50, 2, 4, 8), None, None, (0.25, 0.0))
        with sqlite3.connect(path) as connection:
            connection.execute("""CREATE TRIGGER reject_summary BEFORE INSERT ON session_performance
                                  BEGIN SELECT RAISE(ABORT, 'summary write failed'); END""")
            with pytest.raises(sqlite3.IntegrityError, match="summary write failed"):
                database.finish_session(session_id, performance=metrics.summary)
            assert database.get_session(session_id).status == "live"
            assert [event.event_type for event in database.get_events(session_id)] == ["start"]
            connection.execute("DROP TRIGGER reject_summary")

        database.finish_session(session_id, performance=metrics.summary)
        database.finish_session(session_id, performance=metrics.summary)
        with database.reader() as reader:
            assert reader.get_session_performance(session_id) == metrics.summary
        assert [event.event_type for event in database.get_events(session_id)] == ["start", "stop"]
        database.delete_session(session_id)
        assert database.get_session_performance(session_id) is None
    finally:
        database.close()


def test_rename_and_delete_rules_preserve_active_sessions() -> None:
    database = HistoryDatabase(":memory:")
    closed_id = create_session(database, "Old title")
    database.finish_session(closed_id)
    live_id = create_session(database, "Still live")

    database.rename_session(closed_id, "  French   class  ")
    assert database.get_session(closed_id).title == "French class"
    with pytest.raises(ValueError, match="cannot be empty"):
        database.rename_session(closed_id, "   ")
    with pytest.raises(ValueError, match="completed or incomplete"):
        database.delete_session(live_id)

    assert database.delete_all_closed_sessions() == 1
    assert database.get_session(closed_id) is None
    assert database.get_session(live_id) is not None


def test_delete_session_cascades_session_data_but_keeps_saved_person() -> None:
    database = HistoryDatabase(":memory:")
    session_id = create_session(database)
    now = "2026-10-25T08:00:00+00:00"
    with database._connection:
        person_id = database._connection.execute(
            """
            INSERT INTO persons(name, created_at, updated_at)
            VALUES ('Alice', ?, ?)
            """,
            (now, now),
        ).lastrowid
        session_person_id = database._connection.execute(
            """
            INSERT INTO session_persons(session_id, person_id, session_label)
            VALUES (?, ?, 'Person A')
            """,
            (session_id, person_id),
        ).lastrowid
        database._connection.execute(
            """
            INSERT INTO session_voice_signatures(
                session_person_id, embedding, model_name, model_version,
                dimensions, created_at
            ) VALUES (?, X'0102', 'test', '1', 2, ?)
            """,
            (session_person_id, now),
        )
        database._connection.execute(
            """
            INSERT INTO person_voice_signatures(
                person_id, embedding, model_name, model_version, dimensions,
                created_at, source_session_person_id
            ) VALUES (?, X'0304', 'test', '1', 2, ?, ?)
            """,
            (person_id, now, session_person_id),
        )
    database.add_message(
        session_id=session_id,
        speaker_label="Person A",
        start_offset_seconds=0.0,
        end_offset_seconds=1.0,
        source_language="en",
        language_confidence=0.9,
        original_text="Remember this",
        target_language="fr",
        translated_text="Souvenez-vous de ceci",
    )
    database.finish_session(session_id)

    database.delete_session(session_id)

    for table in (
        "sessions",
        "session_events",
        "messages",
        "session_persons",
        "session_voice_signatures",
    ):
        assert database._connection.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0] == 0
    signature = database._connection.execute(
        "SELECT source_session_person_id FROM person_voice_signatures"
    ).fetchone()
    assert signature is not None
    assert signature[0] is None
    assert database._connection.execute(
        "SELECT COUNT(*) FROM persons"
    ).fetchone()[0] == 1


def test_backup_can_be_opened_as_a_complete_recovery_copy(tmp_path) -> None:
    database_path = tmp_path / "history.sqlite3"
    backup_path = tmp_path / "history-backup.sqlite3"
    database = HistoryDatabase(database_path)
    session_id = create_session(database, "Backup conversation")
    database.add_message(
        session_id=session_id,
        speaker_label="Speaker",
        start_offset_seconds=0.0,
        end_offset_seconds=1.0,
        source_language="en",
        language_confidence=0.9,
        original_text="Stored safely",
        target_language="fr",
        translated_text="Stocké en sécurité",
    )
    database.finish_session(session_id)

    database.backup_to(backup_path)
    database.delete_session(session_id)
    database.close()

    recovered = HistoryDatabase(backup_path)
    assert recovered.startup_integrity == ("ok",)
    assert recovered.get_session(session_id).title == "Backup conversation"
    assert recovered.get_messages(session_id)[0].original_text == "Stored safely"
    recovered.close()


def test_backup_keeps_destination_claimed_while_snapshot_is_in_progress(tmp_path, monkeypatch):
    database = HistoryDatabase(":memory:")
    backup_path = tmp_path / "raced.sqlite3"

    if os.name == "nt":
        publish = Path.rename

        def claim_destination(source, target):
            Path(target).write_bytes(b"already claimed")
            return publish(source, target)

        monkeypatch.setattr(Path, "rename", claim_destination)
    else:
        publish = os.link

        def claim_destination(source, target):
            Path(target).write_bytes(b"already claimed")
            return publish(source, target)

        monkeypatch.setattr(os, "link", claim_destination)

    with pytest.raises(FileExistsError):
        database.backup_to(backup_path)
    assert backup_path.read_bytes() == b"already claimed"
    assert list(tmp_path.iterdir()) == [backup_path]
    database.close()


def test_audio_gap_rejects_invalid_ranges_and_returns_committed_timing_on_replay():
    database = HistoryDatabase(":memory:")
    try:
        session_id = create_session(database)
        occurred_at = "2026-12-10T12:00:01+00:00"
        ended_at = "2026-12-10T12:00:02+00:00"
        for start, end in ((-1, 0), (1, 1), (2, 1), (float("nan"), 2), (1, float("inf"))):
            with pytest.raises(sqlite3.IntegrityError, match="audio gap time range"):
                database.add_audio_gap(session_id, start, end, occurred_at, ended_at)

        gap = database.add_audio_gap(session_id, 1, 2, occurred_at, ended_at)
        replay = database.add_audio_gap(session_id, 1, 2, "2026-12-10T12:00:03+00:00", None)
        assert replay == gap
        assert [event for event in database.get_events(session_id) if event.event_type == "audio_gap"] == [gap]
    finally:
        database.close()


def test_restore_rejects_an_inconsistent_search_index_without_publishing(tmp_path):
    source = tmp_path / "inconsistent.sqlite3"
    destination = tmp_path / "restored.sqlite3"
    database = HistoryDatabase(source)
    session_id = create_session(database)
    database.add_message(
        session_id=session_id, speaker_label="Microphone", start_offset_seconds=0,
        end_offset_seconds=1, source_language="en", language_confidence=None,
        original_text="Transcript missing from search", target_language=None, translated_text=None,
    )
    with database._connection:
        database._connection.execute("INSERT INTO messages_fts(messages_fts) VALUES ('delete-all')")
    database.close()
    before = source.read_bytes()

    with pytest.raises(sqlite3.DatabaseError, match="search index"):
        HistoryDatabase.restore_backup(source, destination)

    assert source.read_bytes() == before
    assert not destination.exists()
    assert not list(tmp_path.glob(".*.tmp*"))


@pytest.mark.parametrize(("damage", "missing"), [
    ("DROP TABLE session_events", "table session_events"),
    ("ALTER TABLE sessions DROP COLUMN preferred_source_language", "preferred_source_language"),
    ("ALTER TABLE session_performance DROP COLUMN summary", "summary"),
    ("DROP TRIGGER messages_fts_after_insert", "trigger messages_fts_after_insert"),
    ("DROP INDEX session_persons_label_index", "index session_persons_label_index"),
])
def test_restore_rejects_an_incomplete_schema_before_publishing(tmp_path, damage, missing):
    source, destination = tmp_path / "source.sqlite3", tmp_path / "restored.sqlite3"
    database = HistoryDatabase(source)
    create_session(database)
    database._connection.execute(damage)
    database.close()
    before = source.read_bytes()

    with pytest.raises(sqlite3.DatabaseError, match=missing):
        HistoryDatabase.restore_backup(source, destination)

    assert source.read_bytes() == before
    assert not destination.exists()
    assert not list(tmp_path.glob(".*.tmp*"))


def test_process_exit_during_caption_write_rolls_back_related_data(tmp_path):
    database_path = tmp_path / "interrupted.sqlite3"
    database = HistoryDatabase(database_path)
    session_id = create_session(database)
    saved_id = database.add_message(
        session_id=session_id, speaker_label="Microphone", start_offset_seconds=0,
        end_offset_seconds=1, source_language="en", language_confidence=None,
        original_text="Previously committed", target_language=None, translated_text=None,
    )
    database.close()

    command = """
import os
import sys
from app.history.database import CaptionSpeaker, HistoryDatabase

database = HistoryDatabase(sys.argv[1])
database._connection.create_function("interrupt_write", 0, lambda: os._exit(73))
database._connection.execute('''
    CREATE TEMP TRIGGER terminate_mid_write BEFORE INSERT ON message_completion_times
    BEGIN SELECT interrupt_write(); END
''')
database.add_message(
    session_id=int(sys.argv[2]), speaker_label="Person A", start_offset_seconds=1,
    end_offset_seconds=2, source_language="en", language_confidence=None,
    original_text="Interrupted transcript", target_language=None, translated_text=None,
    live_chunk_key="16000:32000", caption_completed_at="2026-12-10T12:00:00+00:00",
    speaker=CaptionSpeaker("Person A", "Person A", None, None, None),
)
"""
    child = subprocess.run(
        [sys.executable, "-c", command, str(database_path), str(session_id)],
        capture_output=True, timeout=30,
    )
    assert child.returncode == 73, child.stderr.decode(errors="replace")

    reopened = HistoryDatabase(database_path)
    try:
        assert reopened.recover_interrupted_sessions() == 1
        assert reopened.get_session(session_id).status == "incomplete"
        assert [message.id for message in reopened.get_messages(session_id)] == [saved_id]
        assert reopened.list_session_speaker_profiles(session_id) == []
        assert reopened.list_sessions("Interrupted transcript") == []
        assert [session.id for session in reopened.list_sessions("Previously committed")] == [session_id]
        assert reopened.maintain().integrity_ok
    finally:
        reopened.close()


def test_fresh_database_creates_complete_history_schema(tmp_path) -> None:
    database_path = tmp_path / "history.sqlite3"
    database = HistoryDatabase(database_path)
    session_id = create_session(database, "Fresh conversation")
    message_id = database.add_message(
        session_id=session_id,
        speaker_label="Speaker",
        start_offset_seconds=1.0,
        end_offset_seconds=2.0,
        source_language="en",
        language_confidence=0.9,
        original_text="Searchable original",
        target_language="fr",
        translated_text=None,
        live_chunk_key="16000:32000",
        translation_state="pending",
        capture_started_at="2026-12-09T12:00:01+00:00",
        capture_ended_at="2026-12-09T12:00:02+00:00",
        caption_completed_at="2026-12-09T12:00:05.125000+00:00",
    )
    gap = database.add_audio_gap(
        session_id, 0.0, 1.0,
        "2026-12-09T12:00:00+00:00", "2026-12-09T12:00:01+00:00",
    )
    database.close()

    reopened = HistoryDatabase(database_path)
    try:
        version = reopened._connection.execute(
            "SELECT value FROM schema_meta WHERE key = 'schema_version'"
        ).fetchone()[0]
        assert version == "5"
        assert reopened.startup_integrity == ("ok",)
        assert [row.id for row in reopened.pending_translations(session_id)] == [message_id]
        message = reopened.get_messages(session_id)[0]
        assert message.capture_started_at == gap.ended_at
        assert message.capture_ended_at == "2026-12-09T12:00:02+00:00"
        assert message.caption_completed_at == "2026-12-09T12:00:05.125000+00:00"
        assert message.translation_completed_at is None
        assert gap in reopened.get_events(session_id)
        translated_at = "2026-12-09T12:00:05.250000+00:00"
        reopened._connection.execute(
            """CREATE TRIGGER reject_completion_time BEFORE INSERT ON message_completion_times
               BEGIN SELECT RAISE(ABORT, 'completion timestamp write failed'); END"""
        )
        with pytest.raises(sqlite3.IntegrityError, match="completion timestamp write failed"):
            reopened.update_caption_translation(
                session_id, message_id, state="complete", translated_text="Consultez",
                translation_completed_at=translated_at,
            )
        assert reopened.get_message(session_id, message_id).translation_state == "pending"
        reopened._connection.execute("DROP TRIGGER reject_completion_time")
        assert reopened.update_caption_translation(
            session_id, message_id, state="complete", translated_text="Consultez",
            translation_completed_at=translated_at,
        )
        assert not reopened.update_caption_translation(
            session_id, message_id, state="complete", translated_text="Consultez",
            translation_completed_at="2026-12-09T12:00:30.000000+00:00",
        )
        with reopened.reader() as reader:
            _, (_, saved_caption) = reader.get_timeline_page(session_id).entries
            assert saved_caption.translation_completed_at == translated_at
        assert reopened.list_sessions("searchable")[0].id == session_id
        assert reopened.list_sessions("Consultez")[0].id == session_id
        assert reopened.pending_translations(session_id) == []
    finally:
        reopened.close()
    assert not list(tmp_path.glob("*.backup*"))


@pytest.mark.parametrize("restore", [False, True])
def test_version_five_history_without_optional_tables_stays_readable(tmp_path, restore):
    database_path = tmp_path / "existing.sqlite3"
    database = HistoryDatabase(database_path)
    session_id = create_session(database)
    message_id = database.add_message(
        session_id=session_id, speaker_label="Microphone", start_offset_seconds=0,
        end_offset_seconds=1, source_language="en", language_confidence=0.9,
        original_text="Existing caption", target_language="fr", translated_text="Sous-titre existant",
    )
    database._connection.execute("DROP TABLE message_completion_times")
    database._connection.execute("DROP TABLE session_performance")
    database.close()

    if restore:
        database_path = HistoryDatabase.restore_backup(database_path, tmp_path / "restored.sqlite3")
    reopened = HistoryDatabase(database_path)
    try:
        message = reopened.get_message(session_id, message_id)
        assert message.translated_text == "Sous-titre existant"
        assert message.caption_completed_at is None
        assert message.translation_completed_at is None
        assert reopened.get_session_performance(session_id) is None
    finally:
        reopened.close()


@pytest.mark.parametrize("version", ["1", "6"])
def test_incompatible_history_is_rejected_without_changes(tmp_path, version) -> None:
    path = tmp_path / "history.sqlite3"
    connection = sqlite3.connect(path)
    with connection:
        connection.execute("CREATE TABLE schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        connection.execute("INSERT INTO schema_meta VALUES ('schema_version', ?)", (version,))
    connection.close()
    original = path.read_bytes()

    with pytest.raises(sqlite3.DatabaseError, match=f"schema version {version} is incompatible"):
        HistoryDatabase(path)

    assert path.read_bytes() == original
    assert [file.name for file in tmp_path.iterdir()] == [path.name]


def test_large_history_search_and_maintenance_remain_practical(tmp_path) -> None:
    database = HistoryDatabase(tmp_path / "large.sqlite3")
    session_id = create_session(database, "Large conversation")
    now = "2026-10-25T08:00:00+00:00"
    rows = [
        (
            session_id,
            "Speaker",
            float(index),
            float(index + 1),
            now,
            "en",
            0.9,
            f"Ordinary message {index}",
            "fr",
            "Aiguille spéciale" if index == 1_999 else f"Message {index}",
        )
        for index in range(2_000)
    ]
    with database._connection:
        database._connection.executemany(
            """
            INSERT INTO messages(
                session_id, speaker_label, start_offset_seconds,
                end_offset_seconds, created_at, source_language,
                language_confidence, original_text, target_language,
                translated_text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

    started = perf_counter()
    results = database.list_sessions("aiguille")
    elapsed = perf_counter() - started

    assert results[0].id == session_id
    assert results[0].message_count == 2_000
    assert elapsed < 2.0
    report = database.maintain()
    assert report.integrity_ok
    assert report.integrity_details == ("ok",)
    database.close()


def test_damaged_database_is_not_silently_replaced(tmp_path) -> None:
    database_path = tmp_path / "damaged.sqlite3"
    original_contents = b"This is not a SQLite database."
    database_path.write_bytes(original_contents)

    with pytest.raises(sqlite3.DatabaseError):
        HistoryDatabase(database_path)

    assert database_path.read_bytes() == original_contents


def test_remembered_person_copies_approved_signature_and_renames_messages() -> None:
    database = HistoryDatabase(":memory:")
    session_id = create_session(database, "Speaker memory")
    session_person_id = database.upsert_session_person(
        session_id=session_id,
        session_label="Person A",
        person_id=None,
        confidence=0.91,
    )
    embedding = b"\x00\x00\x80?\x00\x00\x00\x00"
    database.add_session_voice_signature(
        session_person_id=session_person_id,
        embedding=embedding,
        model_name="test-model",
        model_version="1",
        dimensions=2,
        quality_score=0.91,
    )
    database.add_message(
        session_id=session_id,
        session_person_id=session_person_id,
        speaker_label="Person A",
        start_offset_seconds=0.0,
        end_offset_seconds=1.0,
        source_language="en",
        language_confidence=0.9,
        original_text="Remember me",
        target_language="fr",
        translated_text="Souviens-toi de moi",
    )

    person_id = database.remember_session_person(session_person_id, "  Alice  ")
    profiles = database.list_person_profiles()

    assert profiles[0].id == person_id
    assert profiles[0].name == "Alice"
    assert profiles[0].signatures[0].embedding == embedding
    assert database.get_messages(session_id)[0].speaker_label == "Alice"
    assert database.get_session_person(session_person_id).person_id == person_id
    session_profiles = database.list_session_speaker_profiles(session_id)
    assert session_profiles[0].session_label == "Person A"
    assert session_profiles[0].display_name == "Alice"
    assert session_profiles[0].signatures[0].embedding == embedding

    # Repeating the action renames the profile without copying duplicates.
    assert database.remember_session_person(session_person_id, "Alicia") == person_id
    assert database.list_person_profiles()[0].name == "Alicia"
    count = database._connection.execute(
        "SELECT COUNT(*) FROM person_voice_signatures WHERE person_id = ?",
        (person_id,),
    ).fetchone()[0]
    assert count == 1

    second_embedding = b"\x00\x00\x00\x00\x00\x00\x80?"
    database.add_session_voice_signature(
        session_person_id=session_person_id,
        embedding=second_embedding,
        model_name="test-model",
        model_version="1",
        dimensions=2,
        quality_score=0.95,
    )
    refreshed = database.list_person_profiles()[0]
    assert {item.embedding for item in refreshed.signatures} == {
        embedding,
        second_embedding,
    }


def test_remembered_people_can_be_managed_without_deleting_conversations() -> None:
    database = HistoryDatabase(":memory:")

    def remember(name: str, marker: int) -> tuple[int, int, int]:
        session_id = create_session(database, f"Session {name}")
        session_person_id = database.upsert_session_person(
            session_id=session_id,
            session_label="Person A",
            person_id=None,
            confidence=0.9,
        )
        database.add_session_voice_signature(
            session_person_id=session_person_id,
            embedding=bytes([marker]) * 8,
            model_name="test-model",
            model_version="1",
            dimensions=2,
            quality_score=0.9,
        )
        database.add_message(
            session_id=session_id,
            session_person_id=session_person_id,
            speaker_label="Person A",
            start_offset_seconds=0.0,
            end_offset_seconds=1.0,
            source_language="en",
            language_confidence=0.9,
            original_text=f"Message from {name}",
            target_language="fr",
            translated_text=None,
        )
        return (
            database.remember_session_person(session_person_id, name),
            session_id,
            session_person_id,
        )

    alice_id, alice_session, _ = remember("Alice", 1)
    bob_id, bob_session, _ = remember("Bob", 2)
    assert [person.name for person in database.list_people()] == ["Alice", "Bob"]

    database.set_person_recognition_enabled(alice_id, False)
    assert [profile.name for profile in database.list_person_profiles()] == ["Bob"]
    database.set_person_recognition_enabled(alice_id, True)
    database.rename_person(alice_id, "Alicia")
    assert database.get_messages(alice_session)[0].speaker_label == "Alicia"

    database.merge_people(bob_id, alice_id)
    assert [person.name for person in database.list_people()] == ["Alicia"]
    assert database.get_messages(bob_session)[0].speaker_label == "Alicia"

    database.forget_person_voice(alice_id)
    summary = database.list_people()[0]
    assert not summary.recognition_enabled
    assert summary.signature_count == 0
    assert database.get_messages(alice_session)[0].speaker_label == "Person A"
    assert database.get_messages(bob_session)[0].speaker_label == "Person A"

    database.delete_person(alice_id)
    assert database.list_people() == []
    assert database.get_session(alice_session) is not None
    assert database.get_session(bob_session) is not None
