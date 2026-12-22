"""The model files on this machine: what each one is, where they are, and which belong together."""

import functools
import json
import os
import re
import sqlite3
import struct
from collections import Counter
from pathlib import Path

from fastapi import APIRouter, HTTPException

from ..generator.config import LocalSource
from ..generator.lora_names import parse_key
from ..trainer.config import TrainConfig
from . import db
from .system import load_settings

router = APIRouter(prefix="/api")

LORA_TAGS = 8  # how many of the tags a LoRA was trained with are worth showing
MAX_HEADER_BYTES = 100 * 2**20  # real headers are well under 1 MB; a larger figure means a damaged file


def read_safetensors_header(path: Path) -> dict:
    """The JSON header of a .safetensors file: tensor names and metadata, without loading weights."""
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        if length > MAX_HEADER_BYTES:
            raise ValueError(f"Implausible safetensors header length: {length}")
        return json.loads(f.read(length))


def _shape(header: dict, key: str) -> list[int] | None:
    entry = header.get(key)
    return entry.get("shape") if isinstance(entry, dict) else None


def classify(header: dict) -> str | None:
    """What a .safetensors file holds, from its tensor names and shapes.

    "sdxl": an SDXL checkpoint. "anima": an Anima DiT (with its LLM adapter). "qwen3_06b": the
    Qwen3-0.6B text encoder Anima uses. "qwen_image_vae": the 16-channel Qwen-Image VAE (the Wan
    2.1 architecture) Anima uses. "sdxl_lora", "anima_lora": a plain LoRA for that architecture.
    None: anything else, LoRAs of other kinds (LoKr, DoRA) included.
    """
    keys = header.keys()
    # SDXL has a second text encoder under conditioner.embedders.1.
    if any(k.startswith("conditioner.embedders.1.") for k in keys):
        return "sdxl"
    if any(k.endswith("llm_adapter.out_proj.weight") for k in keys) and any(
        k.endswith("blocks.0.self_attn.q_proj.weight") for k in keys
    ):
        return "anima"
    for prefix in ("model.", ""):
        if (
            _shape(header, f"{prefix}embed_tokens.weight") == [151936, 1024]
            and f"{prefix}layers.27.mlp.up_proj.weight" in keys
        ):
            return "qwen3_06b"
    if _shape(header, "conv1.weight") == [32, 32, 1, 1, 1] and "decoder.middle.0.residual.0.gamma" in keys:
        return "qwen_image_vae"
    return _classify_lora(header)


def _classify_lora(header: dict) -> str | None:
    kind = None
    for key in header.keys() - {"__metadata__"}:
        parsed = parse_key(key)
        if parsed is None:
            return None  # the drawing worker would refuse the file
        name, part = parsed
        if part != "down":
            continue
        # What the cross-attention reads: 2048 wide in SDXL, 768 in SD 1.5, whose layers have the same names
        if re.match(r"lora_unet_(?:input|output|middle|down|up|mid)_blocks?_.*attn2_to_k$", name):
            if _shape(header, key)[1] != 2048:
                return None
            kind = "sdxl_lora"
        elif re.match(r"lora_unet_blocks_\d+_(?:cross|self)_attn_[qkv]_proj$", name):
            kind = "anima_lora"
    return kind


def _common_tags(header: dict) -> list[str]:
    """The tags most of a LoRA's training images had, the most frequent first: its trigger word is among them.

    Trainers that follow kohya record them; for other files the list is empty.
    """
    try:
        counts: Counter[str] = Counter()
        for folder in json.loads(header["__metadata__"]["ss_tag_frequency"]).values():
            for tag, count in folder.items():
                counts[tag.strip()] += count
    except (KeyError, TypeError, ValueError, AttributeError):
        return []
    return [tag for tag, _ in counts.most_common(LORA_TAGS) if tag]


@functools.lru_cache(maxsize=4096)
def _inspect(path: str, mtime_ns: int, size: int) -> dict:
    try:
        header = read_safetensors_header(Path(path))
    except (OSError, ValueError, struct.error):
        return {"kind": None, "v_prediction": False, "zero_terminal_snr": False}
    # v-pred SDXL models carry marker keys.
    return {
        "kind": classify(header),
        "v_prediction": "v_pred" in header,
        "zero_terminal_snr": "ztsnr" in header,
        "tags": _common_tags(header),
    }


def inspect_checkpoint(path: Path) -> dict:
    """What a model file is (see `classify`), and for SDXL whether it is a v-prediction model."""
    try:
        stat = path.stat()
    except OSError:
        return {"kind": None, "v_prediction": False, "zero_terminal_snr": False}
    return _inspect(str(path), stat.st_mtime_ns, stat.st_size)


# ComfyUI's model folders. A configured folder that is one of them brings its siblings along, so
# that pointing at `models/checkpoints` also finds an Anima model, text encoder, VAE and LoRAs.
COMFYUI_FOLDERS = ("checkpoints", "diffusion_models", "unet", "text_encoders", "clip", "vae", "loras")


def search_roots(model_dirs: list[str]) -> tuple[list[Path], list[str]]:
    """Folders to scan for models, and the configured ones that do not exist."""
    roots: list[Path] = []
    missing = []
    for directory in model_dirs:
        root = Path(directory)
        if not root.is_dir():
            missing.append(directory)
            continue
        candidates = [root]
        if root.name.lower() in COMFYUI_FOLDERS:
            candidates += [root.parent / name for name in COMFYUI_FOLDERS]
        for candidate in candidates:
            if candidate.is_dir() and candidate not in roots:
                roots.append(candidate)
    return roots, missing


@router.get("/models")
def list_models(conn: sqlite3.Connection = db.DB):
    """Base models found in the configured model folders, the text encoders and VAEs Anima needs, and LoRAs."""
    return find_models(load_settings(conn).model_dirs)


def find_models(model_dirs: list[str]) -> dict:
    found: dict[str, list[dict]] = {"models": [], "text_encoders": [], "vaes": [], "loras": []}
    lists = {
        "sdxl": "models",
        "anima": "models",
        "qwen3_06b": "text_encoders",
        "qwen_image_vae": "vaes",
        "sdxl_lora": "loras",
        "anima_lora": "loras",
    }
    roots, missing_dirs = search_roots(model_dirs)
    seen = set()
    for root in roots:
        for file in sorted(root.rglob("*.safetensors")):
            if file.resolve() in seen:
                continue  # also under another folder that is scanned
            seen.add(file.resolve())
            info = inspect_checkpoint(file)
            if info["kind"] not in lists:
                continue
            entry = {"path": str(file), "name": file.stem, "size_gb": round(file.stat().st_size / 2**30, 2)}
            if info["kind"] in ("sdxl", "anima"):
                entry |= {
                    "architecture": info["kind"],
                    "v_prediction": info["v_prediction"],
                    "zero_terminal_snr": info["zero_terminal_snr"],
                }
            elif lists[info["kind"]] == "loras":
                entry |= {"architecture": info["kind"].removesuffix("_lora"), "tags": info["tags"]}
            found[lists[info["kind"]]].append(entry)
    return found | {"missing_dirs": missing_dirs}


def same_file(a: str, b: str) -> bool:
    return bool(a and b) and os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def find_file(files: list[dict], path: str | None) -> dict | None:
    """The entry for `path` in a list of `find_models`. Its `path` is the spelling the UI knows."""
    return next((f for f in files if same_file(f["path"], path or "")), None)


def anima_parts(found: dict, text_encoder: str | None, vae: str | None) -> tuple[str | None, str | None]:
    """The text encoder and VAE to use: those chosen if they are still there, else the first found."""

    def pick(files: list[dict], chosen: str | None) -> str | None:
        entry = find_file(files, chosen) or next(iter(files), None)
        return entry and entry["path"]

    return pick(found["text_encoders"], text_encoder), pick(found["vaes"], vae)


def check_files(config: TrainConfig | LocalSource) -> None:
    """Refuse a job whose model files are not where its configuration says."""
    files = {"Base model": config.base_model, "Text encoder": config.text_encoder, "VAE": config.vae}
    for label, path in files.items():
        if path and not Path(path).is_file():
            raise HTTPException(400, f"{label} not found: {path}")
