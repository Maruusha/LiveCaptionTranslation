"""Read small pages from diagnostic logs while the logger is writing."""

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from functools import cache
import os
from pathlib import Path
import sys
from typing import BinaryIO


LOG_PAGE_BYTES = 256 * 1024
LOG_PAGE_LINES = 2_000


@dataclass(frozen=True, slots=True)
class LogVersion:
    identity: tuple[int, int]
    size: int
    modified_ns: int

    def replaced_by(self, newer: "LogVersion") -> bool:
        return self.identity != newer.identity or newer.size < self.size


@dataclass(frozen=True, slots=True)
class LogPage:
    text: str
    start: int
    version: LogVersion
    rotated: bool = False


@cache
def _windows_reader():
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create_file = kernel32.CreateFileW
    create_file.argtypes = (
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    )
    create_file.restype = wintypes.HANDLE
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = (wintypes.HANDLE,)
    close_handle.restype = wintypes.BOOL
    return create_file, close_handle


def _open_log(path: Path) -> BinaryIO:
    if sys.platform != "win32":
        return path.open("rb")
    import msvcrt

    create_file, close_handle = _windows_reader()
    generic_read = 0x80000000
    share_read_write_delete = 1 | 2 | 4
    open_existing = 3
    handle = create_file(str(path), generic_read, share_read_write_delete, None, open_existing, 0, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except OSError:
        close_handle(handle)
        raise
    return os.fdopen(fd, "rb")


def read_log_page(
    path: Path, *, end: int | None = None, previous: LogVersion | None = None,
    only_if_changed: bool = False,
) -> LogPage | None:
    """Return a page ending at a byte offset, or at the current end of the file."""
    with _open_log(path) as log:
        info = os.fstat(log.fileno())
        version = LogVersion((info.st_dev, info.st_ino), info.st_size, info.st_mtime_ns)
        if only_if_changed and version == previous:
            return None
        rotated = previous is not None and previous.replaced_by(version)
        stop = version.size if end is None or rotated else min(end, version.size)
        first = max(0, stop - LOG_PAGE_BYTES)
        if first:
            log.seek(first - 1)
            partial = log.read(1) != b"\n"
        else:
            partial = False
        lines = log.read(stop - first).splitlines(keepends=True)
    discard = max(int(partial and len(lines) > 1), len(lines) - LOG_PAGE_LINES)
    start = first + sum(map(len, lines[:discard]))
    text = b"".join(lines[discard:]).decode("utf-8", errors="replace")
    return LogPage(text, start, version, rotated)
