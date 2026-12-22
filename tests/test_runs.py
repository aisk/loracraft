import json
import struct
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from loracraft.server import db, gpu_queue, model_files, runs, system


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("LORACRAFT_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(runs.queue, "start", lambda: None)  # no trainer processes in tests
    monkeypatch.setattr(system, "trainer_status", lambda: {"ready": True})  # nor a GPU
    from loracraft.server.app import app

    with TestClient(app, base_url="http://127.0.0.1") as c:
        yield c


@pytest.fixture
def run(client, tmp_path):
    """A queued run of a one-image project."""
    base_model = tmp_path / "model.safetensors"
    base_model.write_bytes(b"")
    image = tmp_path / "a.png"
    Image.new("RGB", (64, 64), "red").save(image)

    pid = client.post("/api/projects", json={"name": "Test"}).json()["id"]
    with open(image, "rb") as f:
        client.post(f"/api/projects/{pid}/images", files=[("files", ("a.png", f, "image/png"))])
    response = client.post(f"/api/projects/{pid}/runs", json={"config": {"base_model": str(base_model)}})
    assert response.status_code == 200
    return response.json()


def row_of(run_id: int):
    with db.session() as conn:
        return conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()


def write_events(run_id: int, *events: dict, tail: str = "") -> None:
    with open(runs.run_dir(row_of(run_id)) / "events.jsonl", "a", encoding="utf-8") as f:
        f.writelines(json.dumps(e) + "\n" for e in events)
        f.write(tail)


def step(n: int) -> dict:
    return {"type": "step", "step": n, "epoch": 1, "loss_avg": 0.1, "seconds": float(n)}


def test_progress_follows_the_event_log_as_it_grows(client, run):
    write_events(run["id"], {"type": "start", "total_steps": 10, "steps_per_epoch": 5}, step(1), tail='{"type": "st')
    progress = client.get(f"/api/runs/{run['id']}").json()["progress"]
    assert (progress["step"], progress["total_steps"], progress["seconds_per_step"]) == (1, 10, 1.0)
    first = client.get(f"/api/runs/{run['id']}/events").json()
    assert [e["type"] for e in first["events"]] == ["start", "step"]

    # The half-written line is completed and more follow; nothing is counted twice or lost.
    write_events(run["id"], tail='ep", "step": 2, "epoch": 1, "loss_avg": 0.1, "seconds": 2.0}\n')
    write_events(run["id"], step(3))
    progress = client.get(f"/api/runs/{run['id']}").json()["progress"]
    assert (progress["step"], progress["seconds_per_step"]) == (3, 2.0)

    second = client.get(f"/api/runs/{run['id']}/events", params={"offset": first["next"]}).json()
    assert [e["step"] for e in second["events"]] == [2, 3]
    assert client.get(f"/api/runs/{run['id']}/events", params={"offset": second["next"]}).json()["events"] == []


@pytest.mark.parametrize(
    ("events", "exit_code", "status"),
    [
        ([{"type": "done", "stopped": False}], 0, "done"),
        ([{"type": "done", "stopped": True}], 0, "stopped"),
        ([{"type": "done", "stopped": False}], 1, "failed"),
        ([], 0, "failed"),  # exited without saying it was done
        ([{"type": "done", "stopped": False}], None, "done"),  # a trainer adopted from a previous server
    ],
)
def test_finalize_judges_a_run_by_its_event_log(client, run, events, exit_code, status):
    write_events(run["id"], *events)
    runs.queue._finalize(row_of(run["id"]), exit_code, "runs")
    assert row_of(run["id"])["status"] == status


def test_a_run_stopped_while_queued_is_not_started(client, run, monkeypatch):
    picked = row_of(run["id"])  # the queue has read the row...
    client.post(f"/api/runs/{run['id']}/stop")  # ...and the user stops it before the trainer starts
    monkeypatch.setattr(gpu_queue.subprocess, "Popen", lambda *a, **k: pytest.fail("trainer was started"))
    runs.queue._execute(picked, "runs")
    assert row_of(run["id"])["status"] == "stopped"


def test_a_run_claimed_while_being_stopped_is_asked_to_stop(client, run, monkeypatch):
    # The user's stop reads the row as queued, but the queue claims it before the update lands.
    real_run = runs._run

    def claim_first(conn, run_id):
        row = real_run(conn, run_id)
        with db.session() as other:
            other.execute("UPDATE runs SET status = 'running' WHERE id = ?", (run_id,))
        return row

    monkeypatch.setattr(runs, "_run", claim_first)
    client.post(f"/api/runs/{run['id']}/stop")
    assert row_of(run["id"])["status"] == "running"  # not marked stopped under a starting trainer
    assert (runs.run_dir(row_of(run["id"])) / "stop").exists()


def test_a_stopped_run_with_saved_state_can_be_resumed(client, run):
    directory = runs.run_dir(row_of(run["id"]))
    client.post(f"/api/runs/{run['id']}/stop")
    assert client.get(f"/api/runs/{run['id']}").json()["resumable"] is False  # stopped before training began
    assert client.post(f"/api/runs/{run['id']}/resume").status_code == 409

    # As left by a trainer that was stopped, then killed while writing one more line.
    (directory / "state.pt").write_bytes(b"")
    (directory / "stop").touch()
    write_events(run["id"], step(1), {"type": "done", "stopped": True}, tail='{"type": "st')
    assert client.get(f"/api/runs/{run['id']}").json()["resumable"] is True

    resumed = client.post(f"/api/runs/{run['id']}/resume").json()
    assert (resumed["status"], resumed["resumable"], resumed["progress"]["step"]) == ("queued", False, 1)
    assert not (directory / "stop").exists()
    events = client.get(f"/api/runs/{run['id']}/events").json()["events"]
    assert [e["type"] for e in events] == ["step", "done", "resume"]

    # A trainer that dies without a word has failed, whatever it said before the run was resumed.
    runs.queue._finalize(row_of(run["id"]), exit_code=None, table="runs")
    assert row_of(run["id"])["status"] == "failed"


def test_a_run_whose_images_were_deleted_cannot_be_resumed(client, run):
    client.post(f"/api/runs/{run['id']}/stop")
    (runs.run_dir(row_of(run["id"])) / "state.pt").write_bytes(b"")
    image = client.get(f"/api/projects/{run['project_id']}/images").json()[0]
    client.post("/api/images/delete", json={"image_ids": [image["id"]]})
    assert client.post(f"/api/runs/{run['id']}/resume").status_code == 400
    assert row_of(run["id"])["status"] == "stopped"


def test_delete_run_removes_its_files_but_not_while_active(client, run):
    directory = runs.run_dir(row_of(run["id"]))
    assert client.delete(f"/api/runs/{run['id']}").status_code == 409  # still queued

    client.post(f"/api/runs/{run['id']}/stop")
    assert client.delete(f"/api/runs/{run['id']}").status_code == 200
    assert not directory.exists()
    assert client.get(f"/api/projects/{run['project_id']}/runs").json() == []


def test_impossible_settings_are_refused_when_the_run_is_created(client, run):
    config = {"base_model": run["config"]["base_model"], "batch_size": 0}
    assert client.post(f"/api/projects/{run['project_id']}/runs", json={"config": config}).status_code == 422


def test_a_run_says_where_its_files_are(client, run):
    directory = runs.run_dir(row_of(run["id"]))
    (directory / "samples").mkdir()
    (directory / "samples" / "e001_p00.png").write_bytes(b"")
    summary = client.get(f"/api/runs/{run['id']}").json()
    assert summary["directory"] == str(directory)
    assert summary["samples"] == ["e001_p00.png"]


def test_a_misspelt_setting_is_refused_rather_than_ignored(client, run):
    config = {"base_model": run["config"]["base_model"], "learning_rate": 1e-4}
    response = client.post(f"/api/projects/{run['project_id']}/runs", json={"config": config})
    assert response.status_code == 422 and "learning_rate" in response.text


def test_the_api_schema_describes_the_run_settings(client):
    schemas = client.get("/openapi.json").json()["components"]["schemas"]
    assert {"base_model", "network_dim", "sample_prompts"} <= schemas["RunSettingsIn"]["properties"].keys()


def test_damaged_checkpoint_is_not_listed_and_does_not_break_the_list(client, tmp_path):
    (tmp_path / "damaged.safetensors").write_bytes(struct.pack("<Q", 2**62) + b"x" * 100)
    assert model_files.inspect_checkpoint(tmp_path / "damaged.safetensors")["kind"] is None


def fake_safetensors(path, tensors: dict[str, list[int]]) -> None:
    """A file with only a header: enough for model discovery, which never reads the weights."""
    header = json.dumps({k: {"dtype": "BF16", "shape": v, "data_offsets": [0, 0]} for k, v in tensors.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header)) + header.encode())


def test_comfyui_folders_next_to_a_configured_one_are_searched_for_anima(client, tmp_path):
    models = tmp_path / "ComfyUI" / "models"
    fake_safetensors(models / "checkpoints" / "xl.safetensors", {"conditioner.embedders.1.model.ln_final.weight": [1]})
    fake_safetensors(
        models / "diffusion_models" / "anima.safetensors",
        {
            "net.blocks.0.self_attn.q_proj.weight": [2048, 2048],
            "net.llm_adapter.out_proj.weight": [1024, 1024],
        },
    )
    fake_safetensors(
        models / "text_encoders" / "qwen.safetensors",
        {"model.embed_tokens.weight": [151936, 1024], "model.layers.27.mlp.up_proj.weight": [3072, 1024]},
    )
    fake_safetensors(
        models / "vae" / "qwen_image_vae.safetensors",
        {"conv1.weight": [32, 32, 1, 1, 1], "decoder.middle.0.residual.0.gamma": [384, 1, 1, 1]},
    )
    # Not what Anima uses: a 64-channel VAE, and a LoRA for Anima
    fake_safetensors(
        models / "vae" / "other.safetensors",
        {"conv1.weight": [128, 128, 1, 1, 1], "decoder.middle.0.residual.0.gamma": [1152, 1, 1, 1]},
    )
    fake_safetensors(
        models / "loras" / "lora.safetensors",
        {"diffusion_model.blocks.0.self_attn.q_proj.lora_A.weight": [32, 2048]},
    )

    client.patch("/api/settings", json={"model_dirs": [str(models / "checkpoints")]})
    found = client.get("/api/models").json()
    assert [(m["name"], m["architecture"]) for m in found["models"]] == [("xl", "sdxl"), ("anima", "anima")]
    assert [m["name"] for m in found["text_encoders"]] == ["qwen"]
    assert [m["name"] for m in found["vaes"]] == ["qwen_image_vae"]


def test_an_anima_run_needs_its_text_encoder_and_vae(client, run, tmp_path):
    config = {"architecture": "anima", "base_model": run["config"]["base_model"], "vae": str(tmp_path / "missing")}
    response = client.post(f"/api/projects/{run['project_id']}/runs", json={"config": config})
    assert response.status_code == 422

    config["text_encoder"] = run["config"]["base_model"]
    response = client.post(f"/api/projects/{run['project_id']}/runs", json={"config": config})
    assert response.status_code == 400 and "VAE" in response.json()["detail"]


def test_saving_some_settings_keeps_the_others(client):
    client.patch("/api/settings", json={"export_dir": " D:/loras ", "tagger_model": "qwen"})
    saved = client.patch("/api/settings", json={"model_dirs": ["D:/models", " "]}).json()
    assert (saved["export_dir"], saved["tagger_model"], saved["model_dirs"]) == ("D:/loras", "qwen", ["D:/models"])
    assert client.get("/api/settings").json() == saved

    assert client.patch("/api/settings", json={"no_such_setting": 1}).status_code == 422
    assert client.patch("/api/settings", json={"tagger_backend": "other"}).status_code == 422
    assert client.get("/api/settings").json() == saved


def test_only_local_pages_may_use_the_api(client):
    assert client.get("/api/projects", headers={"Host": "evil.example"}).status_code == 403
    assert client.get("/api/projects", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.get("/api/projects", headers={"Origin": "http://localhost:5600"}).status_code == 200


def test_parse_ps_elapsed_time():
    assert gpu_queue._parse_etime("   00:07\n") == 7
    assert gpu_queue._parse_etime("01:02:03") == 3723
    assert gpu_queue._parse_etime("2-01:02:03") == 2 * 86400 + 3723
    with pytest.raises(ValueError):
        gpu_queue._parse_etime("")


def test_an_export_never_replaces_another_lora(client, run, tmp_path):
    folder = tmp_path / "loras"
    folder.mkdir()
    client.patch("/api/settings", json={"export_dir": str(folder)})

    def export(run_id: int, content: bytes) -> str:
        checkpoints = runs.run_dir(row_of(run_id)) / "checkpoints"
        checkpoints.mkdir(exist_ok=True)
        (checkpoints / "lora-000002.safetensors").write_bytes(content)
        body = {"checkpoint": "lora-000002.safetensors"}
        return client.post(f"/api/runs/{run_id}/export", json=body).json()["path"]

    first = export(run["id"], b"first")
    assert export(run["id"], b"first") == first  # the same one again: no second copy
    second = export(run["id"], b"second")
    assert second != first
    assert (Path(first).read_bytes(), Path(second).read_bytes()) == (b"first", b"second")


def test_a_run_is_not_named_like_another_after_one_was_deleted(client, run):
    def start() -> dict:
        return client.post(f"/api/projects/{run['project_id']}/runs", json={"config": run["config"]}).json()

    config = {key: value for key, value in run["config"].items() if key != "images"}
    run["config"] = config
    assert (run["name"], start()["name"]) == ("#1", "#2")
    with db.session() as conn:
        conn.execute("DELETE FROM runs WHERE id = ?", (run["id"],))
    assert start()["name"] == "#3"
