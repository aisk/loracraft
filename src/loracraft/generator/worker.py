"""The generation worker. One call to `run` draws what is still missing from one batch.

Batch directory layout:
    config.json      input: a serialised GenerationConfig
    images/          output: <index>.png; a file that exists is finished
    events.jsonl     output: structured progress events
    stop             control: create this file to end after the image being drawn
"""

import os
import time
from pathlib import Path
from typing import Protocol

import torch

from ..trainer import device as devices
from ..trainer.events import EventSink
from .config import GenerationConfig, ImageSpec

MAX_FAILURES = 3  # in a row: by then it is not the image, it is the model or the machine


class Drawer(Protocol):
    vae: torch.nn.Module

    def draw(self, image: ImageSpec):
        """The finished image (PIL)."""
        ...


def load_drawer(config: GenerationConfig, device: torch.device) -> Drawer:
    # Half precision on MPS is unproven here, as in the trainer.
    dtype = torch.float32 if device.type == "mps" else torch.float16
    if config.source.architecture == "anima":
        from .anima import AnimaDrawer

        return AnimaDrawer(config.source, config.sampling, device, dtype)
    from .sdxl import SdxlDrawer

    return SdxlDrawer(config.source, config.sampling, device, dtype)


def image_file(batch_dir: Path, index: int) -> Path:
    return batch_dir / "images" / f"{index}.png"


def run(batch_dir: Path) -> None:
    config = GenerationConfig.model_validate_json((batch_dir / "config.json").read_text(encoding="utf-8"))
    events = EventSink(batch_dir)
    pid_file = batch_dir / "pid"  # lets a restarted server find out whether this batch is still being drawn
    pid_file.write_text(str(os.getpid()))
    started_at = time.time()
    try:
        stopped = _run(batch_dir, config, events)
        events.emit("done", stopped=stopped, seconds=time.time() - started_at)
    except Exception as exc:
        events.emit("error", message=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        events.close()
        pid_file.unlink(missing_ok=True)


def _run(batch_dir: Path, config: GenerationConfig, events: EventSink) -> bool:
    """Draw the missing images. True when asked to stop before the last one."""
    (batch_dir / "images").mkdir(exist_ok=True)
    missing = [image for image in config.images if not image_file(batch_dir, image.index).exists()]
    if not missing:
        return False

    stop_flag = batch_dir / "stop"
    device = devices.pick_device()
    events.emit("status", phase="loading_model")
    drawer = load_drawer(config, device)
    # As for the training previews. Decoding a whole image at once peaks at 18 GB (SDXL), and on
    # Windows that is no error to react to: the driver swaps to main memory and may end the process.
    drawer.vae.enable_tiling()

    events.emit("status", phase="drawing", total=len(missing))
    drawn, failures = 0, 0
    for image in missing:
        if stop_flag.exists():
            return True
        started_at = time.time()
        try:
            picture = drawer.draw(image)
        except Exception as exc:
            events.emit("image_error", index=image.index, message=f"{type(exc).__name__}: {exc}")
            failures += 1
            if failures == MAX_FAILURES:
                raise RuntimeError(f"{failures} images in a row failed; the last one with {exc}") from exc
            continue
        failures = 0
        path = image_file(batch_dir, image.index)
        unfinished = path.with_suffix(".tmp")
        picture.save(unfinished, format="PNG")
        os.replace(unfinished, path)
        devices.empty_cache(device)  # what decoding held on to is more than the next image has to spare
        drawn += 1
        events.emit("image", index=image.index, seconds=time.time() - started_at)
    if not drawn:
        raise RuntimeError("None of the images could be drawn")
    return False
