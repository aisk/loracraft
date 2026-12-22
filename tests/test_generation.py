import json
import os
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from safetensors.torch import save_file

from loracraft.generator.config import GenerationConfig
from loracraft.server import db, generation, gpu_queue, model_files, runs, system
from loracraft.server.generation import GenerationIn


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("LORACRAFT_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(runs.queue, "start", lambda: None)  # no worker processes in tests
    monkeypatch.setattr(system, "trainer_status", lambda: {"ready": True})  # nor a GPU
    from loracraft.server.app import app

    with TestClient(app, base_url="http://127.0.0.1") as c:
        yield c


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"")
    return {"base_model": str(path)}


def new_project(client, kind="style", trigger="inkwash") -> int:
    return client.post("/api/projects", json={"name": kind, "kind": kind, "trigger": trigger}).json()["id"]


def new_batch(client, project_id, model, **request) -> dict:
    body = {"source": model, "styles": ["ink wash"], "own_prompts": ["1girl, smile", "a cat"], "seed": 5} | request
    response = client.post(f"/api/projects/{project_id}/generations", json=body)
    assert response.status_code == 200, response.text
    return client.get(f"/api/generations/{response.json()['id']}").json()


def row_of(batch_id: int, table="generation_batches"):
    with db.session() as conn:
        return conn.execute(f"SELECT * FROM {table} WHERE id = ?", (batch_id,)).fetchone()


def set_status(batch_id: int, status: str, table="generation_batches") -> None:
    with db.session() as conn:
        conn.execute(f"UPDATE {table} SET status = ? WHERE id = ?", (status, batch_id))


def write_events(batch_id: int, *events: dict) -> None:
    with open(generation.batch_dir(row_of(batch_id)) / "events.jsonl", "a", encoding="utf-8") as f:
        f.writelines(json.dumps(e) + "\n" for e in events)


def draw(batch: dict, *indexes: int, colour=None) -> None:
    """Do the worker's part for these images."""
    directory = generation.batch_dir(row_of(batch["id"]))
    (directory / "images").mkdir(exist_ok=True)
    for index in indexes:
        Image.new("RGB", (64, 64), colour or (batch["id"], index, 0)).save(directory / "images" / f"{index}.png")
        write_events(batch["id"], {"type": "image", "index": index, "seconds": 10.0 + index})


def plan(kind="style", **request):
    return generation.plan(generation._resolve(GenerationIn(seed=1, **request), kind), kind)


# --- Prompts and captions --------------------------------------------------


def test_the_style_is_drawn_but_not_captioned():
    (image,) = plan(styles=["(ink wash:1.2), by someone, "], own_prompts=["1girl, (red hat:1.3), ink wash"])
    assert image.prompt == "(ink wash:1.2), by someone, 1girl, (red hat:1.3), ink wash"
    assert image.caption == "1girl, red hat"


def test_captions_are_split_after_the_syntax_is_removed():
    (image,) = plan(own_prompts=[r"(red hair, blue eyes:1.2), rem \(re:zero\)"])
    assert image.caption == "red hair, blue eyes, rem (re:zero)"


@pytest.mark.parametrize(
    ("kind", "caption"),
    [
        ("character", "1girl, sitting"),
        ("concept", "1girl, sitting"),
        ("style", "1girl, hatsune miku (vocaloid), aqua hair, sitting"),
    ],
)
def test_fixed_tags_are_always_drawn_and_captioned_by_kind_of_project(kind, caption):
    fixed = ["1girl", r"hatsune miku \(vocaloid\), aqua hair"]
    (image,) = plan(kind, fixed_tags=fixed, own_prompts=["sitting, Aqua hair"])
    assert image.content == r"1girl, hatsune miku \(vocaloid\), sitting, Aqua hair"
    assert image.caption.lower() == (
        caption if kind != "style" else "1girl, hatsune miku (vocaloid), sitting, aqua hair"
    )

    for image in plan(kind, fixed_tags=fixed, count=30):
        assert image.content.startswith(r"1girl, solo, hatsune miku \(vocaloid\), aqua hair, ")
        assert ("hatsune miku (vocaloid)" in image.caption) == (kind == "style")
        assert image.caption.startswith("1girl, solo, ") and "\\" not in image.caption


def test_fixed_tags_with_underscores_are_the_same_tags():
    for image in plan(
        "character", fixed_tags=["1girl, blue_hair, school_uniform"], own_prompts=["blue_hair"], count=20
    ):
        assert "blue hair" in image.prompt.replace("_", " ")
        assert not {"blue hair", "blue_hair", "school uniform"} & set(image.caption.split(", "))
        assert not {"robe", "sundress", "jacket"} & set(image.caption.split(", "))  # no second outfit


def lora_file(path, width=2048, tags=None):
    layer = {"lora_unet_input_blocks_4_1_transformer_blocks_0_attn2_to_k.lora_down.weight": torch.zeros(1, width)}
    save_file(layer, path, {"ss_tag_frequency": json.dumps({"5_x": tags})} if tags else None)
    return {"path": str(path), "weight": 0.8}


def test_loras_are_found_with_the_tags_they_were_trained_on(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "loras").mkdir()
    lora_file(tmp_path / "loras" / "a.safetensors", tags={"1girl": 3, "seras": 9})
    lora_file(tmp_path / "loras" / "sd15.safetensors", width=768)
    (found,) = model_files.find_models([str(tmp_path / "checkpoints")])["loras"]
    assert (found["name"], found["architecture"], found["tags"]) == ("a", "sdxl", ["seras", "1girl"])


def test_a_batch_is_drawn_with_the_loras_that_fit(client, model, tmp_path, monkeypatch):
    listed = {"path": model["base_model"], "architecture": "sdxl", "v_prediction": False, "zero_terminal_snr": False}
    monkeypatch.setattr(model_files, "find_models", lambda dirs: {"models": [listed], "text_encoders": [], "vaes": []})
    project_id = new_project(client)
    lora = lora_file(tmp_path / "a.safetensors")
    batch = new_batch(client, project_id, model | {"loras": [lora]})
    config = json.loads((generation.batch_dir(row_of(batch["id"])) / "config.json").read_text(encoding="utf-8"))
    assert config["source"]["loras"] == [lora]
    body = {"source": model | {"loras": [lora, lora]}, "own_prompts": ["a cat"]}
    assert client.post(f"/api/projects/{project_id}/generations", json=body).status_code == 400
    Path(lora["path"]).unlink()
    assert any("LoRA" in p for p in client.get(f"/api/projects/{project_id}/generations/draft").json()["problems"])
    for path in (tmp_path / "gone.safetensors", lora_file(tmp_path / "sd15.safetensors", width=768)["path"]):
        body = {"source": model | {"loras": [{"path": str(path)}]}, "own_prompts": ["a cat"]}
        assert client.post(f"/api/projects/{project_id}/generations", json=body).status_code == 400


@pytest.mark.parametrize(
    ("layer", "extra", "kind"),
    [
        ("unet.down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.lora_A.weight", None, "sdxl_lora"),
        ("base_model.model.up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k.lora_A.weight", None, "sdxl_lora"),
        ("transformer.transformer_blocks.0.attn2.to_k.lora_A.weight", None, None),  # a video model
        ("diffusion_model.blocks.0.cross_attn.k_proj.lora_A.weight", None, "anima_lora"),
        ("lora_unet_blocks_0_self_attn_q_proj.lora_down.weight", "x.lora_mid.weight", None),
        ("lora_unet_blocks_0_self_attn_q_proj.lora_down.weight", "x.dora_scale", None),
        ("lora_unet_blocks_0_self_attn_q_proj.lora_down.weight", "bundle_emb.x.string_to_param.*", None),
    ],
)
def test_only_loras_that_can_be_drawn_with_are_offered(layer, extra, kind):
    header = {"__metadata__": {}, layer: {"shape": [4, 2048]}} | ({extra: {"shape": [1]}} if extra else {})
    assert model_files.classify(header) == kind


def test_a_trigger_word_is_drawn_as_it_is_spelt():
    (own, made_up) = plan("character", fixed_tags=["1girl", "srsashrn_sr"], own_prompts=["smile"], count=1)
    assert "srsashrn_sr" in own.content and "srsashrn_sr" in made_up.content
    assert "srsashrn" not in own.caption + made_up.caption


def test_tags_mean_the_same_with_underscores():
    for tags in (["multiple girls", "red eyes"], ["multiple_girls", "red_eyes", "red eyes"]):
        (own, made_up) = plan("character", fixed_tags=tags, own_prompts=["smile"], count=1)
        assert own.caption == "multiple girls, smile"
        assert made_up.content.replace("_", " ").count("multiple girls") == 1
        assert made_up.content.replace("_", " ").count("red eyes") == 1
        assert made_up.caption.startswith("multiple girls, ")


def test_break_is_an_instruction_beside_any_script():
    assert generation._tidy("猫BREAK狗") == "猫,狗"  # as in generation.test.ts


def test_captions_write_tags_with_spaces_but_for_scores_and_faces():
    (image,) = plan(own_prompts=["long_hair, score_7, ^_^"])
    assert image.caption == "long hair, score_7, ^_^"


def test_instructions_to_the_webui_are_neither_drawn_nor_captioned():
    (image,) = plan(styles=["ink <lora:ink:0.8>"], own_prompts=["<lora:foo:0.8>, cat, BREAK, dog"])
    assert (image.style, image.content, image.caption) == ("ink", "cat, dog", "cat, dog")


def test_nobody_is_drawn_when_the_fixed_tags_say_so():
    for image in plan(fixed_tags=["no humans"], count=30):
        assert not {"looking at viewer", "smile", "standing", "hoodie"} & set(image.caption.split(", "))
        assert " hair" not in image.caption


def test_preset_vocabulary_is_escaped_for_the_prompt_only():
    images = plan(count=60, direction="nature")
    assert any(r"star \(sky\)" in i.content and "star (sky)" in i.caption for i in images)


def test_a_trial_draws_the_same_contents_and_seeds_in_every_style():
    images = plan(purpose="trial", styles=["ink", "oil"], count=3)
    ink, oil = images[:3], images[3:]
    assert {i.style for i in ink} == {"ink"} and {i.style for i in oil} == {"oil"}
    assert [(i.content, i.seed, i.width) for i in ink] == [(i.content, i.seed, i.width) for i in oil]
    assert len({i.seed for i in ink}) == 3


def test_own_prompts_take_turns_in_portrait_square_and_landscape():
    images = plan(own_prompts=["a", "b"], images_per_prompt=3)
    assert [i.width > i.height for i in images] == [False, False, True] * 2


def test_the_trigger_is_said_once_and_first():
    assert generation.with_trigger("ink", "1girl, ink, hat") == "ink, 1girl, hat"
    assert generation.with_trigger("", "1girl") == "1girl"


def test_preview_shows_what_the_batch_will_draw(client, model):
    pid = new_project(client)
    body = {"styles": ["ink"], "count": 40, "own_prompts": ["a cat"], "direction": "fantasy"}
    seen = client.post(f"/api/projects/{pid}/generations/preview?limit=5", json=body).json()
    assert (seen["total"], len(seen["images"]), seen["warnings"]) == (41, 5, [])
    assert seen["images"][0]["caption"] == "inkwash, a cat"

    batch = new_batch(client, pid, model, **body, seed=seen["seed"])
    for shown, image in zip(seen["images"], batch["images"], strict=False):
        assert all(shown[key] == image[key] for key in ("style", "content", "width", "height", "seed"))


def test_warnings_point_at_what_would_spoil_the_dataset(client):
    def warnings(kind, trigger="x", **body):
        pid = new_project(client, kind, trigger)
        body = {"count": 5} | body
        return client.post(f"/api/projects/{pid}/generations/preview", json=body).json()["warnings"]

    assert warnings("style", styles=["(1girl:1.1), ink"]) == ["subject_in_style"]
    assert warnings("style", fixed_tags=["blue hair"]) == ["single_character"]
    assert warnings("style", preset="character", fixed_tags=["1girl, blue hair"]) == ["single_character"]
    assert warnings("character") == ["not_described", "subject_not_counted"]
    assert warnings("character", fixed_tags=["1girl", "blue hair"]) == []
    assert warnings("concept") == ["not_described"]
    assert warnings("style", trigger="") == ["no_trigger"]


# --- Batches ---------------------------------------------------------------


def test_a_batch_is_stored_with_all_it_draws(client, model):
    batch = new_batch(client, new_project(client), model, negative="bad")
    assert (batch["status"], batch["num_images"], batch["num_drawn"], batch["resumable"]) == ("queued", 2, 0, False)
    assert [i["state"] for i in batch["images"]] == ["pending", "pending"]
    assert batch["request"]["preset"] == "varied" and batch["seconds_per_image"] is None
    directory = generation.batch_dir(row_of(batch["id"]))
    assert batch["directory"] == str(directory)
    config = GenerationConfig.model_validate_json((directory / "config.json").read_text(encoding="utf-8"))
    assert [(i.index, i.prompt, i.negative_prompt, i.seed) for i in config.images] == [
        (0, "ink wash, 1girl, smile", "bad", 5),
        (1, "ink wash, a cat", "bad", 6),
    ]


@pytest.mark.parametrize(
    ("request_", "status"),
    [
        ({"own_prompts": []}, 422),  # nothing to draw
        ({"styles": ["a", "b"]}, 422),  # several styles are for a trial
        ({"source": None}, 422),
        ({"source": {"base_model": "missing.safetensors"}}, 400),
        ({"own_prompts": ["a"] * 11, "images_per_prompt": 100}, 422),
        ({"no_such_field": 1}, 422),
    ],
)
def test_impossible_requests_are_refused(client, model, request_, status):
    pid = new_project(client)
    body = {"source": model, "own_prompts": ["a"]} | request_
    assert client.post(f"/api/projects/{pid}/generations", json=body).status_code == status
    assert client.get(f"/api/projects/{pid}/generations").json() == []


def test_karras_is_refused_for_a_zero_terminal_snr_model(client, model):
    source = model | {"prediction_type": "v_prediction", "zero_terminal_snr": True}
    body = {"source": source, "own_prompts": ["a"], "sampling": {"sampler": "dpmpp_2m_karras"}}
    response = client.post(f"/api/projects/{new_project(client)}/generations", json=body)
    assert response.status_code == 422 and "Karras" in response.json()["detail"]


def test_progress_is_judged_by_the_files_and_the_event_log(client, model):
    batch = new_batch(client, new_project(client), model, own_prompts=["a", "b", "c", "d"])
    set_status(batch["id"], "running")
    write_events(batch["id"], {"type": "status", "phase": "drawing"})
    draw(batch, 0, 1)
    write_events(batch["id"], {"type": "image_error", "index": 2, "message": "no"})
    now = client.get(f"/api/generations/{batch['id']}").json()
    assert (now["phase"], now["num_drawn"], now["seconds_per_image"], now["eta_seconds"]) == ("drawing", 2, 10.5, 10.5)
    assert [i["state"] for i in now["images"]] == ["ready", "ready", "pending", "pending"]

    set_status(batch["id"], "done")
    now = client.get(f"/api/generations/{batch['id']}").json()
    assert now["resumable"] is True  # done, but not with everything
    assert [(i["state"], i["error"]) for i in now["images"][2:]] == [("missing", "no"), ("missing", None)]


def test_a_batch_can_be_stopped_and_resumed(client, model):
    batch = new_batch(client, new_project(client), model)
    url = f"/api/generations/{batch['id']}"
    assert client.post(f"{url}/resume").status_code == 409  # still queued
    client.post(f"{url}/stop")
    assert client.get(url).json()["status"] == "stopped"

    set_status(batch["id"], "running")
    client.post(f"{url}/stop")
    directory = generation.batch_dir(row_of(batch["id"]))
    assert (directory / "stop").exists()
    draw(batch, 0)
    write_events(batch["id"], {"type": "done", "stopped": True})
    gpu_queue.queue._finalize(row_of(batch["id"]), 0, "generation_batches")

    resumed = client.post(f"{url}/resume").json()
    assert (resumed["status"], resumed["num_drawn"], resumed["resumable"]) == ("queued", 1, False)
    assert not (directory / "stop").exists()
    gpu_queue.queue._finalize(row_of(batch["id"]), None, "generation_batches")
    assert client.get(url).json()["status"] == "failed"  # this time nothing was said to be done

    draw(batch, 1)
    assert client.post(f"{url}/resume").status_code == 409  # complete


def test_a_batch_is_deleted_with_its_images_but_not_while_active(client, model):
    batch = new_batch(client, pid := new_project(client), model)
    directory = generation.batch_dir(row_of(batch["id"]))
    assert client.delete(f"/api/generations/{batch['id']}").status_code == 409
    assert client.delete(f"/api/projects/{pid}").status_code == 409
    assert client.get("/api/projects").json()[0]["active_generations"] == 1
    client.post(f"/api/generations/{batch['id']}/stop")
    assert client.delete(f"/api/generations/{batch['id']}").status_code == 200
    assert not directory.exists() and client.get(f"/api/projects/{pid}/generations/images").json() == []
    assert client.delete(f"/api/projects/{pid}").status_code == 200


# --- Queue -----------------------------------------------------------------


def test_trainings_and_generations_take_turns_by_age(client, model):
    pid = new_project(client)
    batch = new_batch(client, pid, model)
    later = new_batch(client, pid, model)
    with db.session() as conn:
        conn.execute("UPDATE generation_batches SET created_at = '2026-01-01 00:00:02' WHERE id = ?", (batch["id"],))
        conn.execute("UPDATE generation_batches SET created_at = '2026-01-01 00:00:03' WHERE id = ?", (later["id"],))
        for second in (3, 1):
            conn.execute(
                "INSERT INTO runs (project_id, name, config, created_at) VALUES (?, 'r', '{\"images\": []}', ?)",
                (pid, f"2026-01-01 00:00:0{second}"),
            )
        order = [(table, row["id"]) for table, row in gpu_queue.queue.jobs(conn, "queued")]
    assert order == [("runs", 2), ("generation_batches", 1), ("generation_batches", 2), ("runs", 1)]

    set_status(2, "running", "runs")
    ahead = client.get(f"/api/generations/{later['id']}").json()["ahead"]
    assert [(job["kind"], job["id"], job["status"]) for job in ahead] == [
        ("training", 2, "running"),
        ("generation", 1, "queued"),
    ]
    assert ahead[0]["project_name"] == "style"
    waiting = client.get("/api/runs/1").json()["ahead"]
    assert [job["kind"] for job in waiting] == ["training", "generation", "generation"]


def test_workers_of_both_kinds_are_waited_for_before_anything_starts(client, model, monkeypatch):
    pid = new_project(client)
    batch, waiting = new_batch(client, pid, model), new_batch(client, pid, model)
    set_status(batch["id"], "running")
    write_events(batch["id"], {"type": "done", "stopped": False})
    with db.session() as conn:
        conn.execute("INSERT INTO runs (project_id, name, config, status) VALUES (?, 'r', '{}', 'running')", (pid,))
    log = []
    monkeypatch.setattr(gpu_queue, "worker_alive", lambda directory: log.append(directory.parent.name))
    queue = gpu_queue.RunQueue()
    queue._kinds = gpu_queue.queue._kinds

    def execute(row, table):
        log.append((table, row["id"]))
        queue._closing = True

    monkeypatch.setattr(queue, "_execute", execute)
    queue._loop()
    assert sorted(log[:2]) == ["generations", "runs"]
    assert log[2:] == [("generation_batches", waiting["id"])]
    assert (row_of(batch["id"])["status"], row_of(1, "runs")["status"]) == ("done", "failed")


def test_the_queue_starts_the_generator_on_the_batch(client, model, monkeypatch):
    batch = new_batch(client, new_project(client), model)
    started = []

    class Process:
        pid = 1

        def __init__(self, command, **options):
            started.append(command[1:])

        def wait(self):
            write_events(batch["id"], {"type": "done", "stopped": False})
            return 0

    monkeypatch.setattr(gpu_queue.subprocess, "Popen", Process)
    gpu_queue.queue._execute(row_of(batch["id"]), "generation_batches")
    assert started == [["-m", "loracraft.generator", batch["directory"]]]
    assert row_of(batch["id"])["status"] == "done"


# --- Candidates ------------------------------------------------------------


def test_kept_images_are_added_once_with_the_current_trigger(client, model):
    pid = new_project(client)
    batch = new_batch(client, pid, model)
    draw(batch, 0, 1)
    ids = [i["id"] for i in batch["images"]]
    base = f"/api/projects/{pid}/generations"

    client.post(f"{base}/decide", json={"image_ids": ids, "decision": "kept"})
    client.post(f"{base}/decide", json={"image_ids": ids[1:], "decision": "discarded"})
    assert client.get(f"/api/projects/{pid}/images").json() == []  # deciding adds nothing
    client.patch(f"/api/projects/{pid}", json={"trigger": "newink"})
    result = client.post(f"{base}/add").json()
    assert [i["caption"] for i in result["added"]] == ["newink, 1girl, smile"]
    assert client.post(f"{base}/add").json() == {"added": [], "already_there": []}

    images = client.get(f"{base}/images").json()
    assert [(i["decision"], i["image_id"]) for i in images] == [("kept", result["added"][0]["id"]), ("discarded", None)]

    # Out of the dataset again: neither lost nor added back with the next ones.
    client.post("/api/images/delete", json={"image_ids": [result["added"][0]["id"]]})
    image = client.get(f"{base}/images").json()[0]
    assert (image["decision"], image["image_id"], image["state"]) == ("", None, "ready")


def test_an_image_already_in_the_dataset_is_linked_not_copied(client, model):
    pid = new_project(client)
    batch = new_batch(client, pid, model)
    draw(batch, 0, 1, colour="red")  # the same picture twice
    ids = [i["id"] for i in batch["images"]]
    client.post(f"/api/projects/{pid}/generations/decide", json={"image_ids": ids, "decision": "kept"})
    result = client.post(f"/api/projects/{pid}/generations/add").json()
    assert len(result["added"]) == 1 and result["already_there"] == result["added"]


def test_kept_images_that_are_not_drawn_wait(client, model):
    pid = new_project(client)
    batch = new_batch(client, pid, model)
    ids = [batch["images"][0]["id"]]
    client.post(f"/api/projects/{pid}/generations/decide", json={"image_ids": ids, "decision": "kept"})
    assert client.post(f"/api/projects/{pid}/generations/add").json()["added"] == []
    draw(batch, 0)
    assert len(client.post(f"/api/projects/{pid}/generations/add").json()["added"]) == 1


def test_images_of_another_project_cannot_be_decided_on(client, model):
    batch = new_batch(client, new_project(client), model)
    body = {"image_ids": [batch["images"][0]["id"]], "decision": "kept"}
    assert client.post(f"/api/projects/{new_project(client)}/generations/decide", json=body).status_code == 404


def test_redrawing_replaces_images_with_new_candidates(client, model):
    pid = new_project(client)
    batch = new_batch(client, pid, model)
    base = f"/api/projects/{pid}/generations"
    second = batch["images"][1]
    assert client.post(f"{base}/redraw", json={"image_ids": [second["id"]]}).status_code == 409  # still to be drawn
    draw(batch, 0, 1)
    (again,) = client.post(f"{base}/redraw", json={"image_ids": [second["id"]]}).json()
    assert (again["status"], again["num_images"]) == ("queued", 1)
    images = client.get(f"{base}/images").json()
    assert [i["decision"] for i in images] == ["", "discarded", ""]
    assert all(images[2][key] == second[key] for key in ("style", "content", "caption", "width", "height"))
    assert images[2]["seed"] != second["seed"]


def test_trials_are_not_candidates(client, model):
    pid = new_project(client)
    trial = new_batch(client, pid, model, purpose="trial", styles=["ink", "oil"])
    assert [i["style"] for i in trial["images"]] == ["ink", "ink", "oil", "oil"]
    assert client.get(f"/api/projects/{pid}/generations/images").json() == []
    draw(trial, 0)
    body = {"image_ids": [trial["images"][0]["id"]]}
    assert client.post(f"/api/projects/{pid}/generations/redraw", json=body).status_code == 409


def test_drawn_images_are_served(client, model):
    batch = new_batch(client, new_project(client), model)
    draw(batch, 0)
    ready, pending = (f"/api/generated/{i['id']}" for i in batch["images"])
    assert client.get(f"{ready}/file").headers["content-type"] == "image/png"
    assert client.get(f"{ready}/thumb").headers["content-type"] == "image/webp"
    assert client.get(f"{pending}/thumb").status_code == 404


# --- Draft -----------------------------------------------------------------


def test_the_draft_suits_the_project_and_the_model(client, monkeypatch):
    def sdxl(name, v=False):
        return {"path": f"D:/{name}", "name": name, "architecture": "sdxl", "v_prediction": v, "zero_terminal_snr": v}

    anima = {"path": "D:/anima-turbo", "name": "a", "architecture": "anima"}
    found = {
        "models": [sdxl("ill"), sdxl("noob", True), anima],
        "text_encoders": [{"path": "D:/qwen"}],
        "vaes": [{"path": "D:/vae"}],
    }
    monkeypatch.setattr(model_files, "find_models", lambda dirs: found)
    url = f"/api/projects/{new_project(client, 'character')}/generations/draft"

    draft = client.get(url).json()
    request = draft["request"]
    assert draft["problems"] == [] and request["preset"] == "character" and request["count"] > 0
    assert request["source"]["base_model"] == "D:/ill" and request["sampling"]["sampler"] == "euler_a"
    assert "watermark" in request["negative"] and request["styles"] == ["masterpiece, best quality"]

    request = client.get(url, params={"base_model": "D:/noob"}).json()["request"]
    assert request["source"]["zero_terminal_snr"] and request["sampling"]["sampler"] == "euler"
    assert request["sampling"]["cfg_scale"] == 4.5

    request = client.get(url, params={"base_model": "D:/anima-turbo"}).json()["request"]
    assert (request["source"]["text_encoder"], request["sampling"]["steps"]) == ("D:/qwen", 8)

    found["models"] = []
    draft = client.get(url).json()
    assert draft["request"]["source"] is None and draft["problems"]


def test_the_draft_carries_on_from_the_last_batch(client, model, monkeypatch):
    other = {"path": "D:/noob", "architecture": "sdxl", "v_prediction": True, "zero_terminal_snr": True}
    same = {"path": model["base_model"], "architecture": "sdxl", "v_prediction": False, "zero_terminal_snr": False}
    monkeypatch.setattr(
        model_files, "find_models", lambda dirs: {"models": [other, same], "text_encoders": [], "vaes": []}
    )
    pid = new_project(client)
    new_batch(client, pid, model, negative="mine", sampling={"steps": 20})
    url = f"/api/projects/{pid}/generations/draft"
    request = client.get(url).json()["request"]
    assert request["source"]["base_model"] == model["base_model"] and request["sampling"]["steps"] == 20
    assert request["own_prompts"] == ["1girl, smile", "a cat"] and request["seed"] is None

    request = client.get(url, params={"base_model": "D:/noob"}).json()["request"]
    assert request["sampling"]["sampler"] == "euler"
    assert (request["negative"], request["styles"]) == ("mine", ["ink wash"])  # the user's own words stay


def test_the_draft_finds_the_files_of_the_last_batch_again(client, model, monkeypatch, tmp_path):
    files = {name: tmp_path / name for name in ("te1", "te2", "old_vae")}
    for file in files.values():
        file.write_bytes(b"")
    listed = {"path": model["base_model"], "architecture": "anima"}
    found = {
        "models": [listed | {"path": "D:/first"}, listed],
        "text_encoders": [{"path": str(files["te1"])}, {"path": str(files["te2"])}],
        "vaes": [{"path": "D:/new_vae"}],
    }
    monkeypatch.setattr(model_files, "find_models", lambda dirs: found)
    pid = new_project(client)
    spelt = str(tmp_path / "." / "x" / ".." / "te2") if os.name != "nt" else str(files["te2"]).replace("\\", "/")
    source = {"architecture": "anima", "text_encoder": spelt, "vae": str(files["old_vae"])}
    new_batch(client, pid, model | source, sampling={"steps": 7})
    files["old_vae"].unlink()
    url = f"/api/projects/{pid}/generations/draft"
    draft = client.get(url).json()
    assert draft["problems"] == [] and draft["request"]["sampling"]["steps"] == 7
    source = draft["request"]["source"]
    assert (source["base_model"], source["text_encoder"], source["vae"]) == (
        model["base_model"],
        str(files["te2"]),
        "D:/new_vae",
    )
    found["vaes"] = []
    draft = client.get(url).json()
    assert draft["request"]["source"] is None and draft["problems"]
