"""Training runs: create from the current dataset, queue (see gpu_queue.py), report progress.

Each run owns a directory `projects/<project>/runs/<run>/`. The trainer process writes
`events.jsonl` there; the API serves those events by line offset, so progress survives
server restarts and clients can simply poll.
"""

import copy
import filecmp
import json
import re
import shutil
import sqlite3
import statistics
import sys
import threading
from collections import deque
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict

from ..trainer.config import RunSettings, TrainConfig, TrainImage
from . import db, system
from .datasets import image_path
from .gpu_queue import JobKind, queue, read_events, request_stop, requeue
from .system import load_settings

router = APIRouter(prefix="/api")


def run_dir(row: sqlite3.Row) -> Path:
    path = db.project_dir(row["project_id"]) / "runs" / str(row["id"])
    path.mkdir(parents=True, exist_ok=True)
    return path


queue.register(JobKind("runs", "training", "loracraft.trainer", "trainer.log", run_dir))


def _run(conn: sqlite3.Connection, run_id: int) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Run not found")
    return row


class _Progress:
    """Progress figures of one run, folded from its event log.

    The UI polls run summaries every few seconds, so each call reads only what the trainer has
    appended since the previous one instead of the whole log.
    """

    def __init__(self) -> None:
        self._offset = 0  # bytes of events.jsonl already folded in
        self._step_seconds: deque[float] = deque(maxlen=50)
        self._figures = {
            "phase": None,
            "step": 0,
            "total_steps": None,
            "steps_per_epoch": None,
            "epoch": 0,
            "loss_avg": None,
            "seconds_per_step": None,
            "cache_done": 0,
            "error": None,
        }

    def read(self, directory: Path) -> dict:
        events, self._offset = read_events(directory, self._offset)
        for event in events:
            try:
                self._fold(event)
            except KeyError:
                continue
        if self._step_seconds:
            # Median of recent steps: robust against the slow first steps while kernels warm up.
            self._figures["seconds_per_step"] = statistics.median(self._step_seconds)
        return dict(self._figures)

    def _fold(self, event: dict) -> None:
        kind = event["type"]
        if kind == "resume":
            self._figures.update(phase=None, error=None)  # they described the session that ended
        elif kind == "status":
            self._figures["phase"] = event["phase"]
        elif kind == "start":
            self._figures.update(total_steps=event["total_steps"], steps_per_epoch=event["steps_per_epoch"])
        elif kind == "cache":
            self._figures["cache_done"] = event["done"]
        elif kind == "step":
            self._figures.update(step=event["step"], epoch=event["epoch"], loss_avg=event["loss_avg"])
            self._step_seconds.append(event["seconds"])
        elif kind == "error":
            self._figures["error"] = event["message"]


_progress: dict[str, _Progress] = {}  # by run directory
_progress_lock = threading.Lock()
# A run's config never changes, and with its image list it can be large: parsed once.
_configs: dict[int, tuple[dict, int]] = {}  # run id -> (config without the images, number of images)


def _config_of(row: sqlite3.Row) -> tuple[dict, int]:
    with _progress_lock:
        if row["id"] not in _configs:
            config = json.loads(row["config"])
            _configs[row["id"]] = (config, len(config.pop("images")))
        return _configs[row["id"]]


def _summary(conn: sqlite3.Connection, row: sqlite3.Row) -> dict:
    """Run row plus the progress figures the UI needs for lists and the status bar."""
    directory = run_dir(row)
    data = dict(row)
    config, data["num_images"] = _config_of(row)
    data["config"] = copy.deepcopy(config)
    with _progress_lock:
        data["progress"] = _progress.setdefault(str(directory), _Progress()).read(directory)
    # Where the files are, so that a program on this machine can open them: checkpoints/<name> and
    # samples/<name> under it. Previews are named e<round>_p<prompt>.png; round 0 is before training.
    data["directory"] = str(directory)
    data["checkpoints"] = sorted(p.name for p in (directory / "checkpoints").glob("*.safetensors"))
    data["samples"] = sorted(p.name for p in (directory / "samples").glob("*.png"))
    data["resumable"] = _resumable(row)
    data["ahead"] = queue.ahead_of(conn, "runs", row["id"]) if row["status"] == "queued" else []
    return data


def _check_model_files(config: TrainConfig) -> None:
    """Refuse a run whose model files are not where the configuration says."""
    files = {"Base model": config.base_model, "Text encoder": config.text_encoder, "VAE": config.vae}
    for label, path in files.items():
        if path and not Path(path).is_file():
            raise HTTPException(400, f"{label} not found: {path}")


def _resumable(row: sqlite3.Row) -> bool:
    """Whether the run ended early and its trainer left the state from which to carry on."""
    return row["status"] in ("stopped", "failed") and (run_dir(row) / "state.pt").is_file()


# --- API -------------------------------------------------------------------


class RunSettingsIn(RunSettings):
    # A misspelt setting would otherwise be dropped without a word and its default trained instead.
    model_config = ConfigDict(extra="forbid")


class RunIn(BaseModel):
    name: str = ""
    config: RunSettingsIn  # the images are snapshotted from the dataset


@router.get("/projects/{project_id}/runs")
def list_runs(project_id: int, conn: sqlite3.Connection = db.DB):
    rows = conn.execute("SELECT * FROM runs WHERE project_id = ? ORDER BY id DESC", (project_id,)).fetchall()
    return [_summary(conn, r) for r in rows]


@router.post("/projects/{project_id}/runs")
def create_run(project_id: int, body: RunIn, conn: sqlite3.Connection = db.DB):
    """Snapshot the project's images and captions into a new queued run."""
    images = conn.execute("SELECT * FROM images WHERE project_id = ? ORDER BY id", (project_id,)).fetchall()
    if not images:
        raise HTTPException(400, "The dataset is empty")
    if not system.trainer_status()["ready"]:
        raise HTTPException(400, f"No PyTorch with GPU support in the Python environment of {sys.executable}")

    names = conn.execute("SELECT name FROM runs WHERE project_id = ?", (project_id,)).fetchall()
    numbers = [int(n["name"][1:]) for n in names if re.fullmatch(r"#[0-9]{1,9}", n["name"])]
    # Not their count: after one was deleted, that would give a name that is taken.
    name = body.name.strip() or f"#{max(numbers, default=0) + 1}"
    try:
        config = TrainConfig(
            **body.config.model_dump(),
            images=[TrainImage(path=str(image_path(i)), caption=i["caption"]) for i in images],
        )
    except ValueError as error:
        raise HTTPException(422, str(error)) from None
    _check_model_files(config)

    cur = conn.execute(
        "INSERT INTO runs (project_id, name, config) VALUES (?, ?, ?)",
        (project_id, name, config.model_dump_json()),
    )
    row = _run(conn, cur.lastrowid)
    (run_dir(row) / "config.json").write_text(config.model_dump_json(indent=1), encoding="utf-8")
    conn.commit()
    queue.notify()
    return _summary(conn, row)


@router.get("/runs/{run_id}")
def get_run(run_id: int, conn: sqlite3.Connection = db.DB):
    return _summary(conn, _run(conn, run_id))


@router.get("/runs/{run_id}/events")
def get_events(run_id: int, offset: int = Query(0, ge=0), conn: sqlite3.Connection = db.DB):
    """Events from byte `offset` of the log. Poll with `offset` set to the `next` of the previous answer."""
    row = _run(conn, run_id)
    events, next_offset = read_events(run_dir(row), offset)
    return {"status": row["status"], "events": events, "next": next_offset}


@router.post("/runs/{run_id}/stop")
def stop_run(run_id: int, conn: sqlite3.Connection = db.DB):
    row = _run(conn, run_id)
    request_stop(conn, "runs", row, run_dir(row))
    return {"ok": True}


@router.post("/runs/{run_id}/resume")
def resume_run(run_id: int, conn: sqlite3.Connection = db.DB):
    """Queue a run that ended early again. Its trainer carries on from the state the last one saved."""
    row = _run(conn, run_id)
    if not _resumable(row):
        raise HTTPException(409, "This training has no saved state to continue from")
    config = TrainConfig.model_validate_json(row["config"])
    _check_model_files(config)
    missing = sum(not Path(image.path).is_file() for image in config.images)
    if missing:
        raise HTTPException(400, f"{missing} of the images this training uses have been deleted from the dataset")
    if not system.trainer_status()["ready"]:
        raise HTTPException(400, f"No PyTorch with GPU support in the Python environment of {sys.executable}")

    requeue(conn, "runs", run_id, run_dir(row))
    return _summary(conn, _run(conn, run_id))


class RunPatch(BaseModel):
    name: str | None = None
    notes: str | None = None
    rating: int | None = None
    best_checkpoint: str | None = None


@router.patch("/runs/{run_id}")
def update_run(run_id: int, body: RunPatch, conn: sqlite3.Connection = db.DB):
    _run(conn, run_id)
    for field, value in body.model_dump(exclude_none=True).items():
        conn.execute(f"UPDATE runs SET {field} = ? WHERE id = ?", (value, run_id))
    return _summary(conn, _run(conn, run_id))


@router.delete("/runs/{run_id}")
def delete_run(run_id: int, conn: sqlite3.Connection = db.DB):
    """Remove a finished run together with its checkpoints and preview images."""
    row = _run(conn, run_id)
    if row["status"] in ("queued", "running"):
        raise HTTPException(409, "This training is still running or queued; stop it first")
    directory = run_dir(row)
    conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))
    conn.commit()  # row first: leftover files are harmless, a row without its files is not
    shutil.rmtree(directory, ignore_errors=True)
    with _progress_lock:
        _progress.pop(str(directory), None)
        _configs.pop(run_id, None)
    return {"ok": True}


@router.get("/runs/{run_id}/samples/{name}")
def get_sample(run_id: int, name: str, conn: sqlite3.Connection = db.DB):
    file = run_dir(_run(conn, run_id)) / "samples" / Path(name).name
    if not file.is_file():
        raise HTTPException(404, "Sample not found")
    return FileResponse(file)


class ExportIn(BaseModel):
    checkpoint: str


@router.post("/runs/{run_id}/export")
def export_checkpoint(run_id: int, body: ExportIn, conn: sqlite3.Connection = db.DB):
    """Copy a checkpoint into the configured export folder under a readable name."""
    row = _run(conn, run_id)
    source = run_dir(row) / "checkpoints" / Path(body.checkpoint).name
    if not source.is_file():
        raise HTTPException(404, "Checkpoint not found")

    export_dir = load_settings(conn).export_dir
    if not export_dir or not Path(export_dir).is_dir():
        raise HTTPException(400, "Set an existing export folder in settings first")

    project = conn.execute("SELECT name FROM projects WHERE id = ?", (row["project_id"],)).fetchone()
    epoch = source.stem.rsplit("-", 1)[-1].lstrip("0") or "0"
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in f"{project['name']}_{row['name']}_e{epoch}")
    target = Path(export_dir) / f"{safe}.safetensors"
    number = 2
    while target.exists() and not filecmp.cmp(source, target, shallow=False):
        # Another LoRA, from a project or a deleted run of the same name: never replace it.
        target = Path(export_dir) / f"{safe}_{number}.safetensors"
        number += 1
    if not target.exists():
        shutil.copyfile(source, target)
    return {"path": str(target)}
