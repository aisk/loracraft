"""A training set made with another model: draw candidates, let the user pick, add those to the dataset.

What an image shows and how it looks are kept apart all the way. The style goes into the prompt and
never into the caption, so that the look binds to the trigger word; the same goes for the tags that
make a character or a concept what it is (the principle of tagging_prompt.py).

Each batch owns a directory `projects/<project>/generations/<batch>/`, in which a worker draws (see
generator/config.py for what is in it). An image is ready when its file exists.
"""

import hashlib
import json
import os
import random
import re
import shutil
import sqlite3
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from .. import prompt_syntax
from ..generator.config import GenerationConfig, ImageSpec, LocalSource, Sampling
from ..tags import join_tags, split_tags
from . import db, drafts, scenes, system
from .datasets import ProjectKind, _add_image, _image, _project, thumb_response
from .gpu_queue import JobKind, queue, read_events, request_stop, requeue
from .runs import _check_model_files
from .system import load_settings

router = APIRouter(prefix="/api")

MAX_IMAGES = 1000  # of one batch
# Images to draw by default: about what a dataset wants, and as many again for the user to discard.
DEFAULT_COUNT = {"character": 60, "style": 120, "concept": 80}
# Not wanted in training images, whatever the model.
UNWANTED = "text, watermark, signature, artist name, logo, multiple views, nsfw"
QUALITY = {
    "sdxl": "masterpiece, best quality",
    "anima": "masterpiece, best quality, score_7, safe",
    "anima_turbo": "masterpiece, best quality, score_7, safe",
}


class GenerationIn(BaseModel):
    """What to draw. Style, negative and own prompts take A1111's weight syntax; fixed tags are literal."""

    model_config = ConfigDict(extra="forbid")

    purpose: Literal["trial", "full"] = "full"  # trial: the same few images once per style, to compare
    source: LocalSource | None = None  # may be missing in a preview
    sampling: Sampling = Sampling()
    styles: list[str] = Field([""], min_length=1, max_length=8)  # more than one only for a trial
    negative: str = ""
    preset: scenes.Preset | None = None  # None: what suits the kind of project
    direction: scenes.Direction = "any"
    count: int = Field(0, ge=0, le=MAX_IMAGES)  # images whose content the preset makes up
    own_prompts: list[str] = []  # content written by the user
    images_per_prompt: int = Field(1, ge=1, le=100)  # of each own prompt
    # In every image: a character's permanent traits, or the concept. Left out of the captions of
    # those projects, kept in a style's.
    fixed_tags: list[str] = []
    seed: int | None = Field(None, ge=0, lt=2**31)  # None: a new one


# --- What to draw ----------------------------------------------------------


@dataclass
class Planned:
    style: str
    content: str
    caption: str  # without the trigger word
    width: int
    height: int
    seed: int

    @property
    def prompt(self) -> str:
        return ", ".join(part for part in (self.style, self.content) if part)


# What the WebUI takes as instructions rather than words. Nothing here follows them, and as words they
# would be drawn and captioned.
_INSTRUCTION = re.compile(r"<(?:lora|lyco|hypernet):[^<>]*>|\bBREAK\b", re.ASCII)


def _tidy(prompt: str) -> str:
    """One line, without instructions to the WebUI and the commas that people leave around tags.

    The UI does the same (`tidy` in generation.ts) to recognise a style it sent.
    """
    prompt = " ".join(_INSTRUCTION.sub(",", prompt).split())
    return re.sub(r",(?:\s*,)+", ",", prompt).strip(", ")


def _spaced(tag: str) -> str:
    """A tag as captions write it: `blue_hair` with a space, but not `score_7` or `^_^`."""
    return tag if len(tag) <= 3 or tag.lower().startswith("score_") else " ".join(tag.replace("_", " ").split())


def _fixed_tags(request: GenerationIn) -> list[str]:
    # Taken literally, but someone used to prompts may already have escaped `miku \(vocaloid\)`.
    tags = [t for tag in request.fixed_tags for t in split_tags(_unescape(tag))]
    first = {}  # of the spellings of one tag
    for tag in tags:
        first.setdefault(_spaced(tag).lower(), tag)
    return list(first.values())


def _unescape(tag: str) -> str:
    return tag.replace("\\(", "(").replace("\\)", ")")


def _is_subject(tag: str) -> bool:
    return scenes.SUBJECT_TAG.fullmatch(_spaced(tag).lower()) is not None


def _resolve(request: GenerationIn, kind: ProjectKind) -> GenerationIn:
    """The request with what it left open decided, so that it says exactly what gets drawn."""
    return request.model_copy(
        update={
            "styles": [_tidy(style) for style in request.styles],
            "negative": _tidy(request.negative),
            "own_prompts": [prompt for p in request.own_prompts if (prompt := _tidy(p))],
            "fixed_tags": _fixed_tags(request),
            "preset": request.preset or ("character" if kind == "character" else "varied"),
            "seed": random.randrange(2**31) if request.seed is None else request.seed,
        }
    )


def plan(request: GenerationIn, kind: ProjectKind) -> list[Planned]:
    """Every image of a resolved request, the user's own prompts first."""
    # Drawn as written, since a LoRA's trigger word may be spelt like `some_name`; compared and
    # captioned as the vocabulary and the captions spell tags.
    fixed = request.fixed_tags
    traits = [tag for tag in fixed if not _is_subject(tag)]
    contents: list[tuple[str, list[str], tuple[int, int]]] = []  # prompt syntax, tags, size

    for prompt in request.own_prompts:
        tags = [_spaced(tag) for tag in split_tags(prompt_syntax.strip(prompt))]
        mentioned = {tag.lower() for tag in tags}
        added = [tag for tag in fixed if _spaced(tag).lower() not in mentioned]
        content = ", ".join([*map(prompt_syntax.escape, added), prompt])
        for _ in range(request.images_per_prompt):
            contents.append((content, [*map(_spaced, added), *tags], scenes.SIZES[len(contents) % len(scenes.SIZES)]))

    # A character is in every picture of it, and so is a concept.
    nobody = kind == "style"
    spaced = [_spaced(tag) for tag in fixed]
    for scene in scenes.compose(request.preset, request.direction, request.count, request.seed, spaced, nobody):
        subject = scene.slots["subject"]
        rest = scene.tags[len(subject) :]
        content = ", ".join(map(prompt_syntax.escape, subject + traits + rest))
        contents.append((content, [*subject, *map(_spaced, traits), *rest], scene.size))

    left_out = set() if kind == "style" else {_spaced(tag).lower() for tag in traits}
    planned = []
    for style in request.styles:
        # Also when an own prompt repeats part of it. Not the subject, which is no matter of style.
        style_tags = {_spaced(t).lower() for t in split_tags(prompt_syntax.strip(style)) if not _is_subject(t)}
        for number, (content, tags, (width, height)) in enumerate(contents):
            caption = join_tags([tag for tag in tags if tag.lower() not in left_out | style_tags])
            planned.append(Planned(style, content, caption, width, height, request.seed + number))
    return planned


def with_trigger(trigger: str, caption: str) -> str:
    return join_tags(split_tags(trigger) + split_tags(caption))


def find_warnings(request: GenerationIn, project: sqlite3.Row) -> list[str]:
    """What is likely to make a poor training set, as codes the UI has texts for."""
    traits = [tag for tag in request.fixed_tags if not _is_subject(tag)]
    subject = [tag for tag in request.fixed_tags if _is_subject(tag) and tag.lower() != "solo"]
    in_style = [tag for style in request.styles for tag in split_tags(prompt_syntax.strip(style))]
    preset_draws = request.count > 0
    found = {
        # The style is left out of captions, but these are content
        "subject_in_style": any(_is_subject(tag) for tag in in_style),
        # The look would be learned together with that one character
        "single_character": project["kind"] == "style" and preset_draws and (request.preset == "character" or traits),
        # Every image would show somebody or something else
        "not_described": preset_draws and not traits and (project["kind"] != "style" or request.preset == "character"),
        # Neither 1girl nor 1boy: the model picks, perhaps differently each time
        "subject_not_counted": preset_draws and request.preset == "character" and not subject,
        "no_trigger": not project["trigger"].strip(),
    }
    return [code for code, applies in found.items() if applies]


def model_defaults(source: LocalSource) -> dict:
    """How this kind of model is best drawn with: `sampling`, `negative` and the style to start from."""
    kind = drafts.sampling_for(source.architecture, source.base_model)
    advice = drafts.SAMPLING[kind]
    if kind != "sdxl":
        sampling = Sampling(steps=advice["steps"], cfg_scale=advice["cfg_scale"])
    elif source.prediction_type == "v_prediction":
        sampling = Sampling(sampler="euler", cfg_scale=4.5)  # more burns the colours
    else:
        sampling = Sampling()
    return {"sampling": sampling, "negative": f"{advice['negative']}, {UNWANTED}", "style": QUALITY[kind]}


def _source(model: dict, found: dict, before: LocalSource | None) -> LocalSource | None:
    """`model` as listed by `system.find_models`, with the files it needs (those of `before` if it has
    them); None if they are not there."""
    if model["architecture"] == "sdxl":
        return LocalSource(
            base_model=model["path"],
            prediction_type="v_prediction" if model["v_prediction"] else "epsilon",
            zero_terminal_snr=model["zero_terminal_snr"],
        )
    text_encoder, vae = drafts.anima_parts(found, before and before.text_encoder, before and before.vae)
    if not text_encoder or not vae:
        return None
    return LocalSource(
        architecture="anima",
        base_model=model["path"],
        text_encoder=text_encoder,
        vae=vae,
    )


@router.get("/projects/{project_id}/generations/draft")
def draft(project_id: int, base_model: str = "", conn: sqlite3.Connection = Depends(db.get_db)):
    """A request to start from: the last one for candidates, or what suits the project. `base_model`
    picks the model; the settings then follow what suits it, but keep a style and negative the user wrote.

    `problems` lists what would stop it from being drawn.
    """
    project = _project(conn, project_id)
    last = conn.execute(
        "SELECT request FROM generation_batches WHERE project_id = ? AND purpose = 'full' ORDER BY id DESC LIMIT 1",
        (project_id,),
    ).fetchone()
    if last:
        request = GenerationIn.model_validate_json(last["request"])
        request.seed = None  # the same one would draw the same images again
    else:
        request = GenerationIn(count=DEFAULT_COUNT[project["kind"]])
        request.preset = "character" if project["kind"] == "character" else "varied"

    problems = []
    found = system.find_models(load_settings(conn).model_dirs)
    before = request.source
    wanted = base_model or (before.base_model if before else "")
    model = drafts.find_file(found["models"], wanted)
    if model is None and not base_model and found["models"]:
        model = found["models"][0]
    if model is None:
        request.source = None
        problems.append(
            f"Not a model found in the model folders: {wanted}"
            if wanted
            else "No model found: add the folder that holds the models to the settings (model_dirs)"
        )
    else:
        request.source = _source(model, found, before)
        if request.source is None:
            problems.append("Anima needs its text encoder (Qwen3-0.6B) and VAE (Qwen-Image) in the model folders")
        elif before and before.architecture == request.source.architecture:
            for lora in before.loras:
                if listed := drafts.find_file(found.get("loras", []), lora.path):
                    lora.path = listed["path"]
            request.source.loras = before.loras
        if before and drafts.same_file(before.base_model, model["path"]):
            if request.source:  # a VAE, and how the model predicts, may have been set by hand
                request.source = before.model_copy(
                    update=request.source.model_dump(include={"base_model", "text_encoder"})
                    | ({"vae": request.source.vae} if before.architecture == "anima" else {})
                )
        elif request.source:
            old = model_defaults(before) if before else {"sampling": None, "negative": "", "style": ""}
            new = model_defaults(request.source)
            if old["sampling"] != new["sampling"]:
                request.sampling = new["sampling"]
            if request.negative in ("", old["negative"]):
                request.negative = new["negative"]
            request.styles = [new["style"] if s in ("", old["style"]) else s for s in request.styles]
    if request.source:
        problems += [f"LoRA not found: {x.path}" for x in request.source.loras if not Path(x.path).is_file()]
    if not system.trainer_status()["ready"]:
        problems.append("This Python environment has no PyTorch that can use a GPU")
    return {"request": request, "problems": problems}


@router.post("/projects/{project_id}/generations/preview")
def preview(
    project_id: int,
    body: GenerationIn,
    limit: int = Query(12, ge=0, le=MAX_IMAGES),
    conn: sqlite3.Connection = Depends(db.get_db),
):
    """What a request would draw, without drawing it: how many images, and the first `limit` of them.

    With a `seed` the answer is always the same, and creating the batch with that seed draws exactly this.
    """
    project = _project(conn, project_id)
    request = _resolve(body, project["kind"])
    planned = plan(request, project["kind"])
    return {
        "total": len(planned),
        "seed": request.seed,
        "warnings": find_warnings(request, project),
        "images": [
            {
                "style": image.style,
                "content": image.content,
                "prompt": image.prompt,
                "caption": with_trigger(project["trigger"], image.caption),
                "width": image.width,
                "height": image.height,
                "seed": image.seed,
            }
            for image in planned[:limit]
        ],
    }


# --- Batches ---------------------------------------------------------------


def batch_dir(row: sqlite3.Row) -> Path:
    path = db.project_dir(row["project_id"]) / "generations" / str(row["id"])
    path.mkdir(parents=True, exist_ok=True)
    return path


queue.register(JobKind("generation_batches", "loracraft.generator", "generator.log", batch_dir))


def _batch(conn: sqlite3.Connection, batch_id: int) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM generation_batches WHERE id = ?", (batch_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Generation not found")
    return row


def _check_ready(source: LocalSource) -> None:
    _check_model_files(source)
    if len({os.path.normcase(os.path.abspath(lora.path)) for lora in source.loras}) < len(source.loras):
        raise HTTPException(400, "The same LoRA is listed more than once")
    for lora in source.loras:
        if not Path(lora.path).is_file():
            raise HTTPException(400, f"LoRA not found: {lora.path}")
        if system.inspect_checkpoint(Path(lora.path))["kind"] != f"{source.architecture}_lora":
            raise HTTPException(400, f"Not a LoRA for this kind of model, or of a kind not supported: {lora.path}")
    if not system.trainer_status()["ready"]:
        raise HTTPException(400, f"No PyTorch with GPU support in the Python environment of {sys.executable}")


def _drawn(directory: Path) -> set[int]:
    return {int(file.stem) for file in (directory / "images").glob("*.png")}


def _active(batch: sqlite3.Row) -> bool:
    return batch["status"] in ("queued", "running")


def _summary(conn: sqlite3.Connection, row: sqlite3.Row) -> dict:
    directory = batch_dir(row)
    total = conn.execute("SELECT COUNT(*) FROM generated_images WHERE batch_id = ?", (row["id"],)).fetchone()[0]
    drawn = _drawn(directory)

    phase, error, seconds, failed = None, None, [], set()
    for event in read_events(directory)[0]:
        if event["type"] == "resume":
            phase, error, failed = None, None, set()  # they described the session that ended
        elif event["type"] == "status":
            phase = event["phase"]
        elif event["type"] == "image":
            seconds.append(event["seconds"])
        elif event["type"] == "image_error":
            failed.add(event["index"])
        elif event["type"] == "error":
            error = event["message"]
    # Median of recent images: robust against the slow first one while kernels warm up.
    seconds_per_image = statistics.median(seconds[-50:]) if seconds else None
    eta = None
    if row["status"] == "running" and seconds_per_image is not None:
        eta = seconds_per_image * (total - len(drawn | failed))
    return dict(row) | {
        "request": json.loads(row["request"]),
        "num_images": total,
        "num_drawn": len(drawn),
        "phase": phase if row["status"] == "running" else None,
        "error": error,
        "seconds_per_image": seconds_per_image,
        "eta_seconds": eta,
        "resumable": not _active(row) and len(drawn) < total,
        "ahead": queue.ahead_of(conn, "generation_batches", row["id"]) if row["status"] == "queued" else [],
        # Where the files are, so that a program on this machine can open them: images/<index>.png under it
        "directory": str(directory),
    }


def _images(conn: sqlite3.Connection, batch: sqlite3.Row) -> list[dict]:
    directory = batch_dir(batch)
    drawn = _drawn(directory)
    messages = {e["index"]: e["message"] for e in read_events(directory)[0] if e["type"] == "image_error"}
    images = []
    for row in conn.execute("SELECT * FROM generated_images WHERE batch_id = ? ORDER BY idx", (batch["id"],)):
        image = dict(row)
        index = image["index"] = image.pop("idx")
        image["state"] = "ready" if index in drawn else "pending" if _active(batch) else "missing"
        image["error"] = messages.get(index) if image["state"] == "missing" else None
        images.append(image)
    return images


def _create(conn: sqlite3.Connection, project_id: int, request: GenerationIn, planned: list[Planned]) -> sqlite3.Row:
    """Store a batch with its images, and write what its worker needs. The caller commits."""
    try:
        config = GenerationConfig(
            source=request.source,
            sampling=request.sampling,
            images=[
                ImageSpec(
                    index=index,
                    prompt=image.prompt,
                    negative_prompt=request.negative,
                    width=image.width,
                    height=image.height,
                    seed=image.seed,
                )
                for index, image in enumerate(planned)
            ],
        )
    except ValueError as error:
        raise HTTPException(422, str(error)) from None
    batch_id = conn.execute(
        "INSERT INTO generation_batches (project_id, purpose, request) VALUES (?, ?, ?)",
        (project_id, request.purpose, request.model_dump_json()),
    ).lastrowid
    conn.executemany(
        "INSERT INTO generated_images (batch_id, idx, style, content, caption, width, height, seed) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [(batch_id, i, p.style, p.content, p.caption, p.width, p.height, p.seed) for i, p in enumerate(planned)],
    )
    row = _batch(conn, batch_id)
    (batch_dir(row) / "config.json").write_text(config.model_dump_json(indent=1), encoding="utf-8")
    return row


@router.get("/projects/{project_id}/generations")
def list_batches(project_id: int, conn: sqlite3.Connection = Depends(db.get_db)):
    rows = conn.execute("SELECT * FROM generation_batches WHERE project_id = ? ORDER BY id DESC", (project_id,))
    return [_summary(conn, row) for row in rows.fetchall()]


@router.post("/projects/{project_id}/generations")
def create_batch(project_id: int, body: GenerationIn, conn: sqlite3.Connection = Depends(db.get_db)):
    """Queue a batch of images. It is drawn when the GPU is free."""
    project = _project(conn, project_id)
    if body.source is None:
        raise HTTPException(422, "Choose the model to draw with (source)")
    if body.purpose == "full" and len(body.styles) != 1:
        raise HTTPException(422, "Choose one style; several are for a trial")
    request = _resolve(body, project["kind"])
    planned = plan(request, project["kind"])
    if not planned:
        raise HTTPException(422, "Nothing to draw: ask for some images (count) or write prompts of your own")
    if len(planned) > MAX_IMAGES:
        raise HTTPException(422, f"{len(planned)} images are too many for one go; the limit is {MAX_IMAGES}")
    _check_ready(request.source)
    row = _create(conn, project_id, request, planned)
    conn.commit()
    queue.notify()
    return _summary(conn, row)


@router.get("/generations/{batch_id}")
def get_batch(batch_id: int, conn: sqlite3.Connection = Depends(db.get_db)):
    row = _batch(conn, batch_id)
    return _summary(conn, row) | {"images": _images(conn, row)}


@router.post("/generations/{batch_id}/stop")
def stop_batch(batch_id: int, conn: sqlite3.Connection = Depends(db.get_db)):
    """End a batch after the image being drawn. What is there can be used, and the rest drawn later."""
    row = _batch(conn, batch_id)
    request_stop(conn, "generation_batches", row, batch_dir(row))
    return {"ok": True}


@router.post("/generations/{batch_id}/resume")
def resume_batch(batch_id: int, conn: sqlite3.Connection = Depends(db.get_db)):
    """Queue a batch again to draw the images it is still missing."""
    row = _batch(conn, batch_id)
    if not _summary(conn, row)["resumable"]:
        raise HTTPException(409, "This generation is still active, or has drawn all its images")
    _check_ready(GenerationIn.model_validate_json(row["request"]).source)
    requeue(conn, "generation_batches", batch_id, batch_dir(row))
    return _summary(conn, _batch(conn, batch_id))


@router.delete("/generations/{batch_id}")
def delete_batch(batch_id: int, conn: sqlite3.Connection = Depends(db.get_db)):
    """Remove a batch and its images. Those added to the dataset are copies, and stay there."""
    row = _batch(conn, batch_id)
    if _active(row):
        raise HTTPException(409, "These images are still being generated; stop that first")
    directory = batch_dir(row)
    conn.execute("DELETE FROM generation_batches WHERE id = ?", (batch_id,))
    conn.commit()  # row first: leftover files are harmless, a row without its files is not
    shutil.rmtree(directory, ignore_errors=True)
    return {"ok": True}


# --- Candidates ------------------------------------------------------------


class ImageIds(BaseModel):
    image_ids: list[int]


class DecideIn(ImageIds):
    decision: Literal["", "kept", "discarded"]


def _selected(conn: sqlite3.Connection, project_id: int, image_ids: list[int]) -> list[sqlite3.Row]:
    """The generated images with these ids, all of which must be the project's."""
    marks = ",".join("?" * len(image_ids))
    rows = conn.execute(
        "SELECT g.* FROM generated_images g JOIN generation_batches b ON b.id = g.batch_id "
        f"WHERE b.project_id = ? AND g.id IN ({marks}) ORDER BY g.id",
        (project_id, *image_ids),
    ).fetchall()
    if len(rows) != len(set(image_ids)):
        raise HTTPException(404, "Some of these images do not exist in this project")
    return rows


@router.get("/projects/{project_id}/generations/images")
def list_candidates(project_id: int, conn: sqlite3.Connection = Depends(db.get_db)):
    """The images of all the project's `full` batches, oldest first: what the user picks from."""
    _project(conn, project_id)
    batches = conn.execute(
        "SELECT * FROM generation_batches WHERE project_id = ? AND purpose = 'full' ORDER BY id", (project_id,)
    ).fetchall()
    return [image for batch in batches for image in _images(conn, batch)]


@router.post("/projects/{project_id}/generations/decide")
def decide(project_id: int, body: DecideIn, conn: sqlite3.Connection = Depends(db.get_db)):
    """Mark images as kept, discarded or undecided (''). Nothing is copied or deleted by it."""
    rows = _selected(conn, project_id, body.image_ids)
    conn.executemany(
        "UPDATE generated_images SET decision = ? WHERE id = ?", [(body.decision, row["id"]) for row in rows]
    )
    return {"ok": True}


@router.post("/projects/{project_id}/generations/add")
def add_kept(project_id: int, conn: sqlite3.Connection = Depends(db.get_db)):
    """Copy the kept images that are not in the dataset yet into it, captioned with what was drawn.

    `added` are the new dataset images; `already_there` those that had been in it as the same file.
    """
    trigger = _project(conn, project_id)["trigger"]
    waiting = conn.execute(
        "SELECT g.id FROM generated_images g JOIN generation_batches b ON b.id = g.batch_id "
        "WHERE b.project_id = ? AND g.decision = 'kept' AND g.image_id IS NULL ORDER BY g.id",
        (project_id,),
    ).fetchall()
    added, already_there = [], []
    for (generated_id,) in waiting:
        # One at a time, and looked at again under the lock: a second click must not add it twice.
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT * FROM generated_images WHERE id = ? AND decision = 'kept' AND image_id IS NULL", (generated_id,)
        ).fetchone()
        file = row and _file(conn, row)
        if not file or not file.is_file():
            conn.rollback()
            continue
        data = file.read_bytes()
        name = f"generated_{row['batch_id']}_{row['idx']:03d}.png"
        image = _add_image(conn, project_id, name, data, with_trigger(trigger, row["caption"]))
        if image is None:
            digest = hashlib.sha256(data).hexdigest()
            existing = conn.execute(
                "SELECT id FROM images WHERE project_id = ? AND sha256 = ?", (project_id, digest)
            ).fetchone()
            image = dict(_image(conn, existing["id"]))
            already_there.append(image)
        else:
            added.append(image)
        conn.execute("UPDATE generated_images SET image_id = ? WHERE id = ?", (image["id"], generated_id))
        conn.commit()
    return {"added": added, "already_there": already_there}


@router.post("/projects/{project_id}/generations/redraw")
def redraw(project_id: int, body: ImageIds, conn: sqlite3.Connection = Depends(db.get_db)):
    """Draw these images again with other seeds, in new batches (one for each they come from).

    The originals are marked as discarded, except for those already in the dataset.
    """
    rows = _selected(conn, project_id, body.image_ids)
    if not rows:
        raise HTTPException(422, "No images to draw again")
    batches = []
    for batch_id in sorted({row["batch_id"] for row in rows}):
        batch = _batch(conn, batch_id)
        if batch["purpose"] != "full":
            raise HTTPException(409, "The images of a trial are compared with each other; start another trial instead")
        drawn = _drawn(batch_dir(batch))
        if _active(batch) and any(r["batch_id"] == batch_id and r["idx"] not in drawn for r in rows):
            raise HTTPException(409, "Some of these images are still waiting to be drawn a first time")
        request = GenerationIn.model_validate_json(batch["request"])
        _check_ready(request.source)
        planned = [
            Planned(r["style"], r["content"], r["caption"], r["width"], r["height"], random.randrange(2**31))
            for r in rows
            if r["batch_id"] == batch_id
        ]
        batches.append(_create(conn, project_id, request, planned))
    conn.executemany(
        "UPDATE generated_images SET decision = 'discarded' WHERE id = ? AND image_id IS NULL",
        [(row["id"],) for row in rows],
    )
    conn.commit()
    queue.notify()
    return [_summary(conn, batch) for batch in batches]


def _file(conn: sqlite3.Connection, row: sqlite3.Row) -> Path:
    return batch_dir(_batch(conn, row["batch_id"])) / "images" / f"{row['idx']}.png"


def _ready_file(conn: sqlite3.Connection, generated_id: int) -> Path:
    row = conn.execute("SELECT * FROM generated_images WHERE id = ?", (generated_id,)).fetchone()
    if row is None or not (file := _file(conn, row)).is_file():
        raise HTTPException(404, "This image has not been drawn")
    return file


@router.get("/generated/{generated_id}/thumb")
def get_thumb(generated_id: int, conn: sqlite3.Connection = Depends(db.get_db)):
    file = _ready_file(conn, generated_id)
    thumbs = file.parents[1] / "thumbs"
    thumbs.mkdir(exist_ok=True)
    return thumb_response(file, thumbs / f"{file.stem}.webp")


@router.get("/generated/{generated_id}/file")
def get_file(generated_id: int, conn: sqlite3.Connection = Depends(db.get_db)):
    return FileResponse(_ready_file(conn, generated_id))
