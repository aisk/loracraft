"""Choosing how many layers go without gradient checkpointing, on a pretended GPU."""

import contextlib
from types import SimpleNamespace

import pytest
import torch

from loracraft.trainer import tuning


@pytest.fixture
def tune(monkeypatch):
    """tune(fits, slow_from) tunes 20 layers, of which `fits` have room. From `slow_from` on, memory
    that another program holds makes a step slow."""
    clock = SimpleNamespace(now=0.0)
    limits = [1.0]
    monkeypatch.setattr(tuning.time, "perf_counter", lambda: clock.now)
    monkeypatch.setattr(tuning, "empty_cache", lambda device: None)
    monkeypatch.setattr(torch.random, "fork_rng", lambda devices: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (0, 16))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda share, device: limits.append(share))

    def run(fits: int, slow_from: int = 99):
        layers = [SimpleNamespace(gradient_checkpointing=True) for _ in range(20)]

        def step():
            kept = sum(not layer.gradient_checkpointing for layer in layers)
            if kept > fits and limits[-1] < 1:
                raise torch.cuda.OutOfMemoryError
            clock.now += 100 if kept >= slow_from else 10 - kept * 0.1

        found = tuning.tune_checkpointing(layers, step, SimpleNamespace(type="cuda", index=0))
        assert limits[-1] == 1.0
        assert sum(not layer.gradient_checkpointing for layer in layers) == found["kept"]
        return found

    return run


@pytest.mark.parametrize("fits", [0, 1, 13, 20])
def test_as_many_layers_as_fit_go_without(tune, fits):
    found = tune(fits)
    assert found["kept"] == fits
    assert found["seconds"] == pytest.approx(10 - fits * 0.1)


def test_fewer_when_it_turns_out_slower(tune):
    assert tune(16, slow_from=6)["kept"] == 4
    assert tune(16, slow_from=1)["kept"] == 0


def test_other_devices_are_left_as_they_are():
    layer = SimpleNamespace(gradient_checkpointing=True)
    assert tuning.tune_checkpointing([layer], lambda: pytest.fail("tried"), torch.device("cpu")) is None
    assert layer.gradient_checkpointing
