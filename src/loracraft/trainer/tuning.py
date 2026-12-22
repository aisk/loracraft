"""Fitting the training to the GPU: a few steps are tried before it starts.

Gradient checkpointing saves memory by computing layers twice. How many layers can do without it
depends on the card, the model, the pictures and what else is running, so it is tried out. What a
run learns does not depend on the answer, only how long it takes.
"""

import logging
import time
from collections.abc import Callable

import torch

from .device import empty_cache

logger = logging.getLogger(__name__)

MEMORY_SHARE = 0.8  # of the card's memory: the rest is for other programs, and for pictures of other shapes


def tune_checkpointing(
    layers: list[torch.nn.Module], step: Callable[[], None], device: torch.device, reserve: int = 0
) -> dict | None:
    """Turn checkpointing off in as many of `layers` as fit the memory, if that is faster.

    `step` does the work of a training step without changing any weight. `reserve` is memory in bytes
    that the training will use beyond that. Returns what was found, or None where it cannot be tried.
    """
    if device.type != "cuda" or not layers:
        return None
    total = torch.cuda.mem_get_info(device)[1]
    share = MEMORY_SHARE - reserve / total
    index = torch.cuda.current_device() if device.index is None else device.index  # some calls need it

    def keep(count: int) -> None:
        for index, layer in enumerate(layers):
            layer.gradient_checkpointing = index >= count

    def seconds(tries: int) -> float:
        """The best of `tries` steps, after one to warm up."""
        times = []
        for _ in range(tries + 1):
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            step()
            torch.cuda.synchronize(device)
            times.append(time.perf_counter() - started)
        return min(times[1:])

    def fits(count: int) -> bool:
        keep(count)
        empty_cache(device)
        try:
            step()
        except torch.cuda.OutOfMemoryError:
            return False
        return True

    keep(0)
    with torch.random.fork_rng(devices=[device]):
        baseline = seconds(2)
        # Without a limit there would be no error: Windows lends main memory, and everything crawls.
        torch.cuda.set_per_process_memory_fraction(max(0.1, share), index)
        try:
            low, high = 0, len(layers)  # `low` fits (or nothing does), more than `high` do not
            while low < high:
                middle = (low + high + 1) // 2
                if fits(middle):
                    low = middle
                else:
                    high = middle - 1
        finally:
            torch.cuda.set_per_process_memory_fraction(1.0, index)
        # Another program may hold memory that is not known here. Then it is slower, not impossible.
        best, count = baseline, low
        while count:
            keep(count)
            empty_cache(device)
            taken = seconds(1)
            if taken < baseline:
                best = taken
                break
            count //= 2
    keep(count)
    empty_cache(device)
    found = {"layers": len(layers), "kept": count, "seconds_before": baseline, "seconds": best}
    logger.info("Gradient checkpointing: %s", found)
    return found
