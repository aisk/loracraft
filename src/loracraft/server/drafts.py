"""The settings a new training run starts from: what suits the project, its dataset and its model.

The web UI opens its training form on a draft, and a program asks for one, changes what it wants
and starts the run with it, so both start from the same advice. Changing the model in the form is
done by the UI itself (`switchModel` in web/src/lib/trainSettings.ts), which follows the same rules
as `switch_model` here: keep the two in step.
"""

import json
import math
import os
import re
import sqlite3

from fastapi import APIRouter, Depends, HTTPException

from ..tags import split_tags
from ..trainer.config import RunSettings, SamplePrompt
from . import db, system
from .system import load_settings

router = APIRouter(prefix="/api")

# How previews are rendered, by the kind of model: each as its makers recommend. Anima's turbo
# (distilled) model wants few steps and no CFG; it cannot be told from the base model by its
# contents, only by its name.
ANIMA_NEGATIVE = "worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts, sepia"
SAMPLING = {
    "sdxl": {"steps": 24, "cfg_scale": 6.0, "negative": "worst quality, low quality, lowres, bad anatomy"},
    "anima": {"steps": 30, "cfg_scale": 4.0, "negative": ANIMA_NEGATIVE},
    "anima_turbo": {"steps": 8, "cfg_scale": 1.0, "negative": ANIMA_NEGATIVE},
}
PREVIEW_SIZE = (832, 1216)  # portrait, the first of the UI's preview shapes
# Loss settings each family starts from; the other family's are reset to these on switching.
FAMILY_DEFAULTS = {
    "sdxl": {"min_snr_gamma": 5.0, "noise_offset": None},
    "anima": {"timestep_sampling": "sigmoid", "sigmoid_scale": 1.0, "discrete_flow_shift": 1.0},
}
# Rough number of steps that usually works at batch size 1, by what is being taught.
TARGET_STEPS = {"character": 1600, "style": 2400, "concept": 2000}
ROUNDS = 10  # each round saves a LoRA and renders previews; ten gives enough to choose from


def sampling_for(architecture: str, model_path: str) -> str:
    if architecture != "anima":
        return "sdxl"
    name = re.split(r"[\\/]", model_path)[-1]
    return "anima_turbo" if "turbo" in name.lower() else "anima"


def captions_are_sentences(captions: list[str]) -> bool:
    """Shuffling suits tag lists. On sentences it would scramble the clauses between commas."""
    pieces = [piece for caption in captions for piece in split_tags(caption)]
    long = sum(len(piece.split()) > 4 for piece in pieces)
    return bool(pieces) and long / len(pieces) > 0.3


def initial_settings(project: dict, captions: list[str], last_config: dict | None) -> RunSettings:
    """The last run's settings when there is one, else a start that suits the project."""
    if last_config is not None:
        # Fields added since that run take their defaults; those it had for the other family stay.
        return RunSettings.model_validate({k: v for k, v in last_config.items() if k != "images"})

    trigger = project["trigger"]
    lead = f"{trigger}, " if trigger else ""
    if project["kind"] == "style":
        prompts = [f"{lead}1girl, solo, upper body, looking at viewer", f"{lead}scenery, outdoors, no humans"]
    else:
        prompts = [
            f"{lead}solo, upper body, looking at viewer, simple background",
            f"{lead}solo, full body, standing, outdoors",
        ]
    dim = 32 if project["kind"] == "style" else 16
    # Small datasets repeat each image within a round, so that ten rounds add up to the target.
    repeats = max(1, math.floor(TARGET_STEPS[project["kind"]] / (ROUNDS * max(1, len(captions))) + 0.5))
    sampling = SAMPLING["sdxl"]
    width, height = PREVIEW_SIZE
    return RunSettings(
        base_model="",
        output_name=re.sub(r"[^\w-]+", "_", project["name"]) or "lora",
        resolution=1024,
        repeats=repeats,
        shuffle_caption=not captions_are_sentences(captions),
        keep_tokens=1 if trigger else 0,
        caption_dropout_rate=0,
        network_dim=dim,
        network_alpha=dim / 2,
        epochs=ROUNDS,
        batch_size=1,
        optimizer="adamw",
        unet_lr=1e-4,
        train_text_encoder=False,
        text_encoder_lr=5e-5,
        lr_scheduler="cosine",
        lr_warmup_steps=0,
        **FAMILY_DEFAULTS["sdxl"],
        **FAMILY_DEFAULTS["anima"],
        mixed_precision="fp16",
        seed=42,
        save_every_n_epochs=1,
        sample_every_n_epochs=1,
        sample_prompts=[
            SamplePrompt(
                prompt=prompt,
                negative_prompt=sampling["negative"],
                width=width,
                height=height,
                steps=sampling["steps"],
                cfg_scale=sampling["cfg_scale"],
                seed=1000 + i,
            )
            for i, prompt in enumerate(prompts)
        ],
    )


def switch_model(settings: RunSettings, path: str, model: dict | None) -> None:
    """Point the settings at another base model, in place.

    When the family changes, the other family's settings go back to their defaults and previews
    follow the new kind of model. Anima's text encoder and VAE are left to the caller, which knows
    which files there are.
    """
    before = sampling_for(settings.architecture, settings.base_model)
    settings.base_model = path
    if model is None:
        return
    if model["architecture"] != settings.architecture:
        for name, value in FAMILY_DEFAULTS[model["architecture"]].items():
            setattr(settings, name, value)
    settings.architecture = model["architecture"]
    if model["architecture"] == "anima":
        settings.prediction_type = "epsilon"
        settings.zero_terminal_snr = False
        settings.train_text_encoder = False
    else:
        settings.prediction_type = "v_prediction" if model["v_prediction"] else "epsilon"
        settings.zero_terminal_snr = model["zero_terminal_snr"]
        settings.text_encoder = None
        settings.vae = None
    after = sampling_for(settings.architecture, path)
    if after != before:
        # Previews made the way the new kind of model is meant to be used. A negative prompt the
        # user wrote stays; only the previous default is swapped for the new one.
        for prompt in settings.sample_prompts:
            prompt.steps = SAMPLING[after]["steps"]
            prompt.cfg_scale = SAMPLING[after]["cfg_scale"]
            if not prompt.negative_prompt.strip() or prompt.negative_prompt == SAMPLING[before]["negative"]:
                prompt.negative_prompt = SAMPLING[after]["negative"]


def same_file(a: str, b: str) -> bool:
    return bool(a and b) and os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def find_file(files: list[dict], path: str | None) -> dict | None:
    """The entry for `path` in a list of `system.find_models`. Its `path` is the spelling the UI knows."""
    return next((f for f in files if same_file(f["path"], path or "")), None)


def anima_parts(found: dict, text_encoder: str | None, vae: str | None) -> tuple[str | None, str | None]:
    """The text encoder and VAE to use: those chosen if they are still there, else the first found."""

    def pick(files: list[dict], chosen: str | None) -> str | None:
        entry = find_file(files, chosen) or next(iter(files), None)
        return entry and entry["path"]

    return pick(found["text_encoders"], text_encoder), pick(found["vaes"], vae)


@router.get("/projects/{project_id}/runs/draft")
def draft(project_id: int, base_model: str = "", fresh: bool = False, conn: sqlite3.Connection = Depends(db.get_db)):
    """Settings to start a new run from: the last run's, or (with `fresh`, or for a first run) what
    suits the project. `base_model` picks the model; otherwise the last one, or the first found.

    `problems` lists what would stop the run from starting or make it go badly.
    """
    project = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
    if project is None:
        raise HTTPException(404, "Project not found")
    captions = [r["caption"] for r in conn.execute("SELECT caption FROM images WHERE project_id = ?", (project_id,))]
    last = None
    if not fresh:
        last = conn.execute(
            "SELECT config FROM runs WHERE project_id = ? ORDER BY id DESC LIMIT 1", (project_id,)
        ).fetchone()
    settings = initial_settings(dict(project), captions, last and json.loads(last["config"]))

    found = system.find_models(load_settings(conn).model_dirs)
    models = found["models"]
    if base_model:
        if not same_file(base_model, settings.base_model):
            model = find_file(models, base_model)
            switch_model(settings, model["path"] if model else base_model, model)
    elif not find_file(models, settings.base_model):
        switch_model(settings, models[0]["path"] if models else "", models[0] if models else None)
    if listed := find_file(models, settings.base_model):
        settings.base_model = listed["path"]
    if settings.architecture == "anima":
        settings.text_encoder, settings.vae = anima_parts(found, settings.text_encoder, settings.vae)
    if system.trainer_status().get("device") == "mps":
        settings.mixed_precision = "no"  # the trainer only does full precision on Apple Silicon

    problems = []
    if not captions:
        problems.append("The dataset is empty")
    elif missing := captions.count(""):
        problems.append(f"{missing} of {len(captions)} images have no caption")
    if not settings.base_model:
        problems.append("No base model found: add the folder that holds the models to the settings (model_dirs)")
    elif not find_file(models, settings.base_model):
        problems.append(f"Not a model found in the model folders: {settings.base_model}")
    if settings.architecture == "anima" and not (settings.text_encoder and settings.vae):
        problems.append("Anima needs its text encoder (Qwen3-0.6B) and VAE (Qwen-Image) in the model folders")
    if not system.trainer_status()["ready"]:
        problems.append("This Python environment has no PyTorch that can train on a GPU")

    batches = math.ceil(len(captions) * settings.repeats / settings.batch_size)
    return {
        "config": settings,
        "num_images": len(captions),
        "total_steps": batches * settings.epochs,
        "problems": problems,
    }
