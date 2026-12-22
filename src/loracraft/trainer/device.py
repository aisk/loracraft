"""Which accelerator to train on, and the few calls that differ between them."""

import contextlib

import torch


def pick_device() -> torch.device:
    """The GPU to train on: CUDA (which ROCm builds also answer to), else Apple's MPS."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    raise RuntimeError("PyTorch finds no GPU: training needs a CUDA, ROCm or Apple Silicon (MPS) build")


def autocast(device: torch.device, dtype: torch.dtype | None):
    """Mixed-precision context for `device`, or nothing when training in full precision."""
    if dtype is None:
        return contextlib.nullcontext()  # not every PyTorch accepts `autocast("mps")`, even disabled
    return torch.autocast(device.type, dtype=dtype)


@contextlib.contextmanager
def on_device(device: torch.device, *modules: torch.nn.Module):
    """Keep `modules` on the GPU only while they are at work.

    Text encoder, denoiser and VAE together fit a 16 GB card only while nothing else uses it. When they
    do not, Windows moves part of them to main memory without a word, and every step takes four to
    eight times as long. Moving one in and out costs a second or two.
    """
    for module in modules:
        module.to(device)
    try:
        yield
    finally:
        for module in modules:
            module.to("cpu")
        empty_cache(device)


def empty_cache(device: torch.device) -> None:
    """Hand memory that is no longer referenced back, so the next phase can use it."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def trim_cache(device: torch.device) -> None:
    """Hand unused memory back when little is left. Pictures of changing shapes leave pieces that fit
    no other, and beyond the card's own memory Windows lends main memory, which is many times slower."""
    if device.type == "cuda" and torch.cuda.memory_reserved(device) > 0.92 * torch.cuda.mem_get_info(device)[1]:
        torch.cuda.empty_cache()
