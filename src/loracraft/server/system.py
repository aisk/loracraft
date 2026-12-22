"""Settings and base model discovery."""

import functools
import importlib.util
import sqlite3
import subprocess
import sys
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ValidationError, model_validator

from . import db
from .local_tagger import DEFAULT_MODEL

router = APIRouter(prefix="/api")


class Settings(BaseModel):
    model_dirs: list[str] = []  # folders scanned for base model checkpoints
    export_dir: str = ""  # where "export" copies a finished LoRA, e.g. ComfyUI's models/loras
    # What writes the captions: a tagger model run on this machine, or a vision LLM
    tagger_backend: Literal["local", "llm"] = "local"
    tagger_local_model: str = DEFAULT_MODEL  # Hugging Face repository of a WD tagger
    # Vision LLM: any OpenAI-compatible endpoint, e.g. http://localhost:11434/v1
    tagger_base_url: str = ""
    tagger_api_key: str = ""
    tagger_model: str = ""

    @model_validator(mode="before")
    @classmethod
    def _keep_configured_llm(cls, data):
        # Settings saved before the local tagger existed: whoever set up a vision LLM keeps using it.
        if isinstance(data, dict) and "tagger_backend" not in data and data.get("tagger_base_url"):
            return data | {"tagger_backend": "llm"}
        return data


def load_settings(conn: sqlite3.Connection) -> Settings:
    row = conn.execute("SELECT value FROM settings WHERE key = 'app'").fetchone()
    return Settings.model_validate_json(row["value"]) if row else Settings()


@router.get("/settings")
def get_settings(conn: sqlite3.Connection = db.DB) -> Settings:
    return load_settings(conn)


@router.patch("/settings")
def patch_settings(body: dict[str, Any], conn: sqlite3.Connection = db.DB) -> Settings:
    """Change the settings named in the body and keep the others, so that saves from elsewhere survive."""
    unknown = body.keys() - Settings.model_fields.keys()
    if unknown:
        raise HTTPException(422, f"Unknown settings: {', '.join(sorted(unknown))}")
    conn.execute("BEGIN IMMEDIATE")  # no other save between reading the settings and writing them back
    try:
        settings = Settings.model_validate(load_settings(conn).model_dump() | body)
    except ValidationError as exc:
        raise HTTPException(422, exc.errors(include_url=False, include_context=False)) from exc
    settings.model_dirs = [d.strip() for d in settings.model_dirs if d.strip()]
    settings.export_dir = settings.export_dir.strip()
    for key in ("tagger_base_url", "tagger_api_key", "tagger_model"):
        setattr(settings, key, getattr(settings, key).strip())
    conn.execute(
        "INSERT INTO settings (key, value) VALUES ('app', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (settings.model_dump_json(),),
    )
    return settings


@functools.cache
def trainer_status() -> dict:
    """Whether this Python environment can train: PyTorch must be installed and see a GPU.

    `device` is what the trainer will use: "cuda" (also ROCm) or "mps" (Apple Silicon).

    Which PyTorch build is right depends on the GPU, so the user installs it; the usual mistake is
    ending up with the CPU-only build. Asked of a child process, because importing torch is slow
    and the server has no other use for it. Cached: a new installation needs a restart anyway.
    """
    status = {"ready": False, "problem": "missing", "torch_version": "", "device": None, "python": sys.executable}
    if importlib.util.find_spec("torch") is None:
        return status
    # The same order as trainer.device.pick_device.
    probe = (
        "import torch; print(torch.__version__); "
        "print('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'none')"
    )
    try:
        out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return status | {"problem": "broken"}
    lines = out.stdout.split()
    if out.returncode != 0 or len(lines) != 2:
        return status | {"problem": "broken"}  # installed, but the import itself fails
    if lines[1] not in ("cuda", "mps"):
        return status | {"problem": "no_gpu", "torch_version": lines[0]}
    return status | {"ready": True, "problem": None, "torch_version": lines[0], "device": lines[1]}


@router.get("/trainer")
def get_trainer_status():
    return trainer_status()
