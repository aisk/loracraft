"""The one GPU's queue: runs background jobs one at a time, each in a worker process of its own.

A job is a row in its kind's table (with `status`, `created_at`, `started_at` and `finished_at`) and
a directory. Its worker reads the directory and writes `events.jsonl` into it, ends early when a file
named `stop` appears there, and does not depend on the server that started it: a server started
later finds it by the `pid` file and waits for it.
"""

import json
import logging
import os
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import db, local_tagger

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class JobKind:
    table: str
    name: str  # what the API calls it
    worker: str  # the module that does the job: `python -m <worker> <directory>`
    log_name: str  # where in the directory the worker's stderr goes
    directory: Callable[[sqlite3.Row], Path]


def read_events(directory: Path, offset: int = 0) -> tuple[list[dict], int]:
    """The events from byte `offset` of the log, and the offset after the last complete line.

    A last line still being written is left for the next read. Resuming a job cuts off only such a
    line, so an offset returned here stays valid.
    """
    try:
        with open(directory / "events.jsonl", "rb") as f:
            f.seek(offset)
            appended = f.read()
    except OSError:
        return [], offset
    complete = appended.rfind(b"\n") + 1
    events = []
    for line in appended[:complete].splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            continue
    return events, offset + complete


def _parse_etime(text: str) -> int:
    """Seconds in the elapsed time printed by `ps -o etime=`: `[[dd-]hh:]mm:ss`."""
    days, _, clock = text.strip().rpartition("-")
    seconds = 0
    for part in clock.split(":"):
        seconds = seconds * 60 + int(part)
    return int(days or 0) * 86400 + seconds


def _process_started_at(pid: int) -> float | None:
    """Unix time at which the running process `pid` was created, or None if no such process runs."""
    if sys.platform == "linux":
        try:
            os.kill(pid, 0)
            return Path(f"/proc/{pid}").stat().st_ctime
        except OSError:
            return None
    if sys.platform != "win32":
        # macOS and the BSDs have no /proc: ask ps how long the process has been running.
        try:
            out = subprocess.run(
                ["ps", "-o", "etime=", "-p", str(pid)], capture_output=True, text=True, timeout=10
            ).stdout
            return time.time() - _parse_etime(out)
        except (OSError, subprocess.TimeoutExpired, ValueError):
            return None  # ps prints nothing for a pid that is not running

    import ctypes

    kernel32 = ctypes.windll.kernel32
    kernel32.OpenProcess.restype = ctypes.c_void_p
    query_limited_information, synchronize = 0x1000, 0x00100000
    handle = kernel32.OpenProcess(query_limited_information | synchronize, False, pid)
    if not handle:
        return None
    handle = ctypes.c_void_p(handle)
    try:
        if kernel32.WaitForSingleObject(handle, 0) != 0x102:  # anything but WAIT_TIMEOUT: it has exited
            return None
        created, exited, kernel, user = (ctypes.c_ulonglong() for _ in range(4))
        if not kernel32.GetProcessTimes(
            handle, ctypes.byref(created), ctypes.byref(exited), ctypes.byref(kernel), ctypes.byref(user)
        ):
            return None
        return created.value / 1e7 - 11644473600  # FILETIME: 100 ns ticks since 1601
    finally:
        kernel32.CloseHandle(handle)


def worker_alive(directory: Path) -> bool:
    """Whether the worker that recorded its pid in `directory` is still running.

    A process created after the pid file was written is something else that got the same pid.
    """
    pid_file = directory / "pid"
    try:
        pid = int(pid_file.read_text())
        written_at = pid_file.stat().st_mtime
    except (OSError, ValueError):
        return False
    started_at = _process_started_at(pid)
    return started_at is not None and started_at <= written_at + 2


# --- Queue -----------------------------------------------------------------


class RunQueue:
    """Runs queued jobs one at a time, oldest first whatever their kind."""

    def __init__(self) -> None:
        self._kinds: dict[str, JobKind] = {}  # by table
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._closing = False

    def register(self, kind: JobKind) -> None:
        self._kinds[kind.table] = kind

    def start(self) -> None:
        self._closing = False
        self._thread = threading.Thread(target=self._loop, name="run-queue", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._closing = True
        self._wake.set()

    def notify(self) -> None:
        self._wake.set()

    def jobs(self, conn: sqlite3.Connection, status: str) -> list[tuple[str, sqlite3.Row]]:
        """(table, row) of every job with this status, in the order in which the queue takes them."""
        found = [
            (table, row)
            for table in self._kinds
            for row in conn.execute(f"SELECT * FROM {table} WHERE status = ?", (status,))
        ]
        return sorted(found, key=lambda job: (job[1]["created_at"], job[0], job[1]["id"]))

    def ahead_of(self, conn: sqlite3.Connection, table: str, job_id: int) -> list[dict]:
        """What has the GPU before this queued job gets it, in order."""
        queued = self.jobs(conn, "queued")
        position = next((i for i, (t, row) in enumerate(queued) if (t, row["id"]) == (table, job_id)), 0)
        return [
            {
                "kind": self._kinds[t].name,
                "id": row["id"],
                "project_id": row["project_id"],
                "project_name": conn.execute("SELECT name FROM projects WHERE id = ?", (row["project_id"],)).fetchone()[
                    "name"
                ],
                "status": row["status"],
            }
            for t, row in self.jobs(conn, "running") + queued[:position]
        ]

    def _loop(self) -> None:
        try:
            self._adopt_orphans()
        except Exception:
            logger.exception("Could not check for workers left over from a previous server")

        while not self._closing:
            job = None
            try:
                with db.session() as conn:
                    job = next(iter(self.jobs(conn, "queued")), None)
                if job is None:
                    self._wake.wait()
                    self._wake.clear()
                    continue
                table, row = job
                self._execute(row, table)
            except Exception:
                # Whatever went wrong with one job, the queue has to keep serving the next ones.
                logger.exception("Run queue error")
                try:
                    if job is not None:
                        self._finalize(job[1], exit_code=1, table=job[0])
                except Exception:
                    logger.exception("Could not mark %s %s as failed", job[0], job[1]["id"])
                time.sleep(5)

    def _adopt_orphans(self) -> None:
        # A worker started by a previous server process may still be busy: it does not depend
        # on the server. Wait for it rather than starting a second job on the same GPU.
        with db.session() as conn:
            orphans = self.jobs(conn, "running")
        for table, row in orphans:
            while worker_alive(self._kinds[table].directory(row)) and not self._closing:
                time.sleep(2)
            if not self._closing:
                self._finalize(row, exit_code=None, table=table)

    def _execute(self, row: sqlite3.Row, table: str) -> None:
        kind = self._kinds[table]
        directory = kind.directory(row)
        with db.session() as conn:
            claimed = conn.execute(
                f"UPDATE {table} SET status = 'running', started_at = datetime('now') "
                "WHERE id = ? AND status = 'queued'",
                (row["id"],),
            ).rowcount
        if not claimed:
            return  # stopped by the user in the moment between being picked and being started
        local_tagger.unload_if_idle()  # the job wants the memory more than an idle tagger does

        with open(directory / kind.log_name, "ab") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", kind.worker, str(directory)],
                stdout=subprocess.DEVNULL,  # events are read from events.jsonl
                stderr=log,
                # Apart from the server's console: neither Ctrl+C in it nor closing it may end the job.
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
                if sys.platform == "win32"
                else 0,
                start_new_session=sys.platform != "win32",
            )
            # Recorded here, not only by the worker once it is up, so that a server restarted
            # during the worker's slow start still finds it.
            (directory / "pid").write_text(str(process.pid))
            code = process.wait()
        self._finalize(row, code, table)

    def _finalize(self, row: sqlite3.Row, exit_code: int | None, table: str) -> None:
        """Record how a job ended, judged by its own event log."""
        done = None
        for event in reversed(read_events(self._kinds[table].directory(row))[0]):
            if event["type"] == "resume":
                break  # what the worker reported before the job was resumed says nothing about this time
            if event["type"] == "done":
                done = event
                break
        if done is None or exit_code not in (None, 0):
            status = "failed"
        else:
            status = "stopped" if done["stopped"] else "done"
        with db.session() as conn:
            conn.execute(
                f"UPDATE {table} SET status = ?, finished_at = datetime('now') WHERE id = ?", (status, row["id"])
            )


queue = RunQueue()


def request_stop(conn: sqlite3.Connection, table: str, row: sqlite3.Row, directory: Path) -> None:
    """Take a queued job off the queue, or ask the worker of a running one to end."""
    if row["status"] == "queued":
        stopped = conn.execute(
            f"UPDATE {table} SET status = 'stopped', finished_at = datetime('now') WHERE id = ? AND status = 'queued'",
            (row["id"],),
        ).rowcount
        if not stopped:  # the queue claimed it in the meantime: its worker is starting
            (directory / "stop").touch()
    elif row["status"] == "running":
        (directory / "stop").touch()


def requeue(conn: sqlite3.Connection, table: str, job_id: int, directory: Path) -> None:
    """Queue a job that ended again. Commits: the queue reads through a connection of its own."""
    (directory / "stop").unlink(missing_ok=True)
    with open(directory / "events.jsonl", "a+b") as log:
        log.seek(0)
        log.truncate(log.read().rfind(b"\n") + 1)  # a worker that was killed may have left half a line
        log.write(json.dumps({"type": "resume", "time": time.time()}).encode() + b"\n")
    conn.execute(f"UPDATE {table} SET status = 'queued', finished_at = NULL WHERE id = ?", (job_id,))
    conn.commit()
    queue.notify()
