import pytest
from fastapi.testclient import TestClient
from PIL import Image
from test_runs import fake_safetensors

from loracraft.server import drafts, runs, system
from loracraft.trainer.config import RunSettings

PROJECT = {"name": "My Hero!", "kind": "character", "trigger": "tok"}
SDXL = {"conditioner.embedders.1.model.ln_final.weight": [1]}
ANIMA = {"net.blocks.0.self_attn.q_proj.weight": [2048, 2048], "net.llm_adapter.out_proj.weight": [1024, 1024]}
QWEN3 = {"model.embed_tokens.weight": [151936, 1024], "model.layers.27.mlp.up_proj.weight": [3072, 1024]}
QWEN_VAE = {"conv1.weight": [32, 32, 1, 1, 1], "decoder.middle.0.residual.0.gamma": [384, 1, 1, 1]}


def model(path: str, architecture: str, **extra) -> dict:
    return {"path": path, "architecture": architecture, "v_prediction": False, "zero_terminal_snr": False} | extra


class TestInitialSettings:
    def test_a_fresh_project_starts_from_what_suits_it(self):
        settings = drafts.initial_settings(PROJECT, ["tok, red hair, smile"] * 20, None)
        assert settings.architecture == "sdxl"
        assert settings.output_name == "My_Hero_"
        assert (settings.network_dim, settings.network_alpha) == (16, 8)
        assert settings.repeats == 8  # 1600 target steps over ten rounds of twenty images
        assert settings.keep_tokens == 1
        assert settings.shuffle_caption is True
        assert settings.min_snr_gamma == 5
        assert settings.timestep_sampling == "sigmoid"
        assert len(settings.sample_prompts) == 2
        assert settings.sample_prompts[0].prompt.startswith("tok, ")
        assert settings.sample_prompts[0].negative_prompt == drafts.SAMPLING["sdxl"]["negative"]

    def test_a_style_gets_more_capacity_and_more_steps(self):
        settings = drafts.initial_settings(PROJECT | {"kind": "style", "trigger": ""}, ["a"] * 30, None)
        assert (settings.network_dim, settings.network_alpha) == (32, 16)
        assert settings.repeats == 8  # 2400 / (10 * 30)
        assert settings.keep_tokens == 0

    def test_captions_written_as_sentences_are_not_shuffled(self):
        captions = ["a girl with long red hair stands in the rain, holding an umbrella"]
        assert drafts.initial_settings(PROJECT, captions, None).shuffle_caption is False

    def test_the_last_run_is_inherited_with_the_fields_it_lacks(self):
        last = {"base_model": "/a.safetensors", "unet_lr": 3e-4, "images": [{"path": "x"}], "gone": 1}
        settings = drafts.initial_settings(PROJECT, [], last)
        assert (settings.base_model, settings.unet_lr) == ("/a.safetensors", 3e-4)
        assert settings.architecture == "sdxl" and settings.text_encoder is None
        assert settings.timestep_sampling == "sigmoid"


def test_sampling_tells_turbo_anima_models_by_their_file_name():
    assert drafts.sampling_for("sdxl", "/models/turbo-xl.safetensors") == "sdxl"
    assert drafts.sampling_for("anima", "/models/anima-preview.safetensors") == "anima"
    assert drafts.sampling_for("anima", "C:\\models\\Anima-Turbo.safetensors") == "anima_turbo"
    assert drafts.sampling_for("anima", "/turbo/anima-preview.safetensors") == "anima"  # not the folder's name


class TestSwitchModel:
    def test_moving_to_anima_resets_its_settings_and_swaps_preview_defaults(self):
        settings = drafts.initial_settings(PROJECT, [], None)
        drafts.switch_model(settings, "/xl", model("/xl", "sdxl", v_prediction=True, zero_terminal_snr=True))
        assert (settings.prediction_type, settings.zero_terminal_snr) == ("v_prediction", True)
        settings.min_snr_gamma = 1
        settings.timestep_sampling = "uniform"
        settings.train_text_encoder = True
        settings.sample_prompts[1].negative_prompt = "my own negative"

        drafts.switch_model(settings, "/anima", model("/anima", "anima"))
        assert (settings.architecture, settings.base_model) == ("anima", "/anima")
        assert settings.timestep_sampling == "sigmoid"
        assert settings.min_snr_gamma == 1  # not Anima's: left as it was
        assert (settings.prediction_type, settings.zero_terminal_snr) == ("epsilon", False)
        assert settings.train_text_encoder is False
        first = settings.sample_prompts[0]
        assert (first.steps, first.cfg_scale) == (30, 4)
        assert first.negative_prompt == drafts.ANIMA_NEGATIVE
        assert settings.sample_prompts[1].negative_prompt == "my own negative"

    def test_moving_back_to_sdxl_restores_its_loss_settings(self):
        settings = drafts.initial_settings(PROJECT, [], None)
        drafts.switch_model(settings, "/anima", model("/anima", "anima"))
        settings.min_snr_gamma = None
        settings.text_encoder, settings.vae = "/qwen", "/vae"
        drafts.switch_model(settings, "/xl", model("/xl", "sdxl"))
        assert (settings.min_snr_gamma, settings.noise_offset) == (5, None)
        assert (settings.text_encoder, settings.vae) == (None, None)
        assert settings.sample_prompts[0].steps == 24

    def test_an_unknown_model_only_records_its_path(self):
        settings = drafts.initial_settings(PROJECT, [], None)
        before = settings.model_dump()
        drafts.switch_model(settings, "/gone", None)
        assert settings.model_dump() == before | {"base_model": "/gone"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("LORACRAFT_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(runs.queue, "start", lambda: None)
    monkeypatch.setattr(system, "trainer_status", lambda: {"ready": True, "device": "cuda"})
    from loracraft.server.app import app

    with TestClient(app, base_url="http://127.0.0.1") as c:
        yield c


@pytest.fixture
def models(client, tmp_path):
    folder = tmp_path / "models"
    fake_safetensors(folder / "a-xl.safetensors", SDXL)
    fake_safetensors(folder / "b-anima.safetensors", ANIMA)
    fake_safetensors(folder / "qwen.safetensors", QWEN3)
    fake_safetensors(folder / "vae.safetensors", QWEN_VAE)
    client.patch("/api/settings", json={"model_dirs": [str(folder)]})
    return folder


def project_with_images(client, tmp_path, count=2, caption="tok, smile") -> int:
    pid = client.post("/api/projects", json=PROJECT).json()["id"]
    folder = tmp_path / "images"
    folder.mkdir()
    for i in range(count):
        Image.new("RGB", (64, 64), (i, 0, 0)).save(folder / f"{i}.png")
        (folder / f"{i}.txt").write_text(caption)
    client.post(f"/api/projects/{pid}/images/import", json={"path": str(folder)})
    return pid


def test_a_draft_takes_the_first_model_found_and_can_start_a_run(client, models, tmp_path):
    pid = project_with_images(client, tmp_path)
    draft = client.get(f"/api/projects/{pid}/runs/draft").json()
    assert draft["config"]["base_model"] == str(models / "a-xl.safetensors")
    assert draft["problems"] == []
    assert (draft["num_images"], draft["config"]["repeats"]) == (2, 80)
    assert draft["total_steps"] == 1600

    run = client.post(f"/api/projects/{pid}/runs", json={"config": draft["config"]})
    assert run.status_code == 200
    assert run.json()["config"]["repeats"] == 80


def test_a_draft_for_anima_picks_its_text_encoder_and_vae(client, models, tmp_path):
    pid = project_with_images(client, tmp_path)
    anima = str(models / "b-anima.safetensors")
    config = client.get(f"/api/projects/{pid}/runs/draft", params={"base_model": anima}).json()["config"]
    assert config["architecture"] == "anima"
    assert config["text_encoder"] == str(models / "qwen.safetensors")
    assert config["vae"] == str(models / "vae.safetensors")
    assert config["sample_prompts"][0]["steps"] == 30
    assert client.post(f"/api/projects/{pid}/runs", json={"config": config}).status_code == 200


def test_a_draft_follows_the_last_run_unless_asked_for_a_fresh_one(client, models, tmp_path):
    pid = project_with_images(client, tmp_path)
    config = client.get(f"/api/projects/{pid}/runs/draft").json()["config"] | {"unet_lr": 3e-4, "network_dim": 4}
    client.post(f"/api/projects/{pid}/runs", json={"config": config})

    assert client.get(f"/api/projects/{pid}/runs/draft").json()["config"]["unet_lr"] == 3e-4
    assert client.get(f"/api/projects/{pid}/runs/draft", params={"fresh": True}).json()["config"]["unet_lr"] == 1e-4


def test_a_draft_names_the_files_as_they_are_listed(client, models, tmp_path):
    pid = project_with_images(client, tmp_path)
    fake_safetensors(models / "0-first.safetensors", SDXL)
    config = client.get(f"/api/projects/{pid}/runs/draft").json()["config"]
    spelt = f"{models}/../models/a-xl.safetensors"
    assert client.post(f"/api/projects/{pid}/runs", json={"config": config | {"base_model": spelt}}).status_code == 200
    draft = client.get(f"/api/projects/{pid}/runs/draft").json()
    assert draft["config"]["base_model"] == str(models / "a-xl.safetensors")


def test_a_draft_says_what_is_missing(client, tmp_path):
    pid = client.post("/api/projects", json=PROJECT).json()["id"]
    draft = client.get(f"/api/projects/{pid}/runs/draft").json()
    assert draft["config"]["base_model"] == ""
    assert any("empty" in p for p in draft["problems"])
    assert any("No base model" in p for p in draft["problems"])
    assert RunSettings.model_validate(draft["config"])  # still a complete set of settings


def test_a_draft_flags_uncaptioned_images(client, models, tmp_path):
    pid = project_with_images(client, tmp_path, caption="")
    assert client.get(f"/api/projects/{pid}/runs/draft").json()["problems"] == ["2 of 2 images have no caption"]


def test_no_draft_for_a_project_that_does_not_exist(client):
    assert client.get("/api/projects/99/runs/draft").status_code == 404
