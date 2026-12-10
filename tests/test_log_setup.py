import subprocess
import sys
from pathlib import Path

from app.core.log_reader import LOG_PAGE_LINES, _open_log, read_log_page


def test_log_reader_pages_without_overlap_and_follows_rotation(tmp_path) -> None:
    path = tmp_path / "application.log"
    lines = [f"entry {i}\n" for i in range(LOG_PAGE_LINES + 20)]
    path.write_text("".join(lines), encoding="utf-8", newline="\n")
    latest = read_log_page(path)
    older = read_log_page(path, end=latest.start, previous=latest.version)
    assert latest.text.splitlines(keepends=True) == lines[20:]
    assert older.text.splitlines(keepends=True) == lines[:20]
    assert read_log_page(path, previous=latest.version, only_if_changed=True) is None

    backup = path.with_suffix(".log.1")
    with _open_log(path) as reader:
        path.rename(backup)
        path.write_text("new live file\n", encoding="utf-8", newline="\n")
        assert reader.readline() == b"entry 0\n"
    fresh = read_log_page(path, end=latest.start, previous=latest.version)
    assert fresh.rotated
    assert fresh.text == "new live file\n"
    assert read_log_page(backup).text == latest.text


def test_log_reader_byte_limit_and_missing_file(tmp_path) -> None:
    import pytest
    from app.core.log_reader import LOG_PAGE_BYTES

    path = tmp_path / "application.log"
    with pytest.raises(OSError):
        read_log_page(path)
    line = b"warning: " + b"x" * (LOG_PAGE_BYTES // 4) + b"\n"
    path.write_bytes(line * 8)
    page = read_log_page(path)
    assert page.start > 0
    assert len(page.text.encode()) <= LOG_PAGE_BYTES
    assert all(value.startswith("warning: ") for value in page.text.splitlines())


def test_native_trace_logging_survives_rotation(tmp_path) -> None:
    script = """
import faulthandler
import sys
from pathlib import Path
from app.core.log_setup import DiagnosticFileHandler
handler = DiagnosticFileHandler(Path(sys.argv[1]) / 'application.log',
                                maxBytes=1024, backupCount=3, encoding='utf-8')
try:
    handler.enable_crash_tracing()
    assert faulthandler.is_enabled()
    handler.doRollover()
    assert faulthandler.is_enabled()
    faulthandler.dump_traceback(file=handler.stream)
finally:
    handler.close()
assert not faulthandler.is_enabled()
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert "<string>" in (tmp_path / "application.log").read_text(encoding="utf-8")


def test_logging_falls_back_to_one_console_handler_when_file_is_unavailable(tmp_path) -> None:
    blocker = tmp_path / "not_a_directory"
    blocker.write_text("block", encoding="utf-8")
    script = """
import logging
from pathlib import Path
import sys
from app.core import log_setup
log_setup.LOG_FILE = Path(sys.argv[1]) / 'application.log'
log_setup.configure_logging()
log_setup.configure_logging()
logging.getLogger('fallback-test').info('console still works')
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(blocker)],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr.count("Application log could not be opened") == 1
    assert result.stderr.count("[MainThread] console still works") == 1
