from collections import Counter

import pytest

from loracraft.server import scenes
from loracraft.trainer.bucketing import make_bucket_resolutions


def compose(preset="varied", direction="any", count=200, seed=7, fixed=(), **options):
    return scenes.compose(preset, direction, count, seed, list(fixed), **options)


def test_the_same_seed_gives_the_same_scenes():
    assert compose(count=20) == compose(count=20)
    assert compose(count=20) != compose(count=20, seed=8)
    assert compose(count=20) == compose(count=40)[:20]  # asking for more keeps those already shown


@pytest.mark.parametrize("direction", ["any", *scenes.DIRECTIONS])
def test_scenes_do_not_contradict_themselves(direction):
    full_body = {"standing", "sitting", "kneeling", "squatting", "walking", "running", "jumping", "lying", "boots"}
    for scene in compose(direction=direction):
        tags = set(scene.tags)
        eyes = {t for t in tags if t.endswith(" eyes")} - {"closed eyes"}
        if "from behind" in tags and "looking back" not in tags:
            assert not eyes and not scene.slots["expression"]
        if "closed eyes" in tags:
            assert not eyes and not any(t.startswith("looking") for t in tags)
        if tags & {"portrait", "upper body"}:
            assert not tags & (full_body | {"skirt", "pleated skirt", "pants", "sneakers"})
        if "indoors" in tags or "simple background" in tags:
            assert not tags & {"rain", "snowing", "sunset", "blue sky", "outdoors"}
        assert not {"indoors", "running"} <= tags
        if "no humans" in tags:
            assert not any(scene.slots[s] for s in ("appearance", "clothing", "pose", "expression"))
            assert not tags & {"solo", "portrait", "upper body", "full body"}
        assert len(tags) == len(scene.tags)  # nothing is said twice
        assert scene.size in make_bucket_resolutions(1024)


def test_values_are_used_about_equally_often():
    drawn = Counter(tag for scene in compose(count=240) for tag in scene.tags)
    assert drawn["no humans"] == 40 and drawn["1girl"] == 120 and drawn["1boy"] == 80
    colours = [n for tag, n in drawn.items() if tag.endswith(" hair") and tag.split()[0] in ("black", "red", "pink")]
    assert max(colours) - min(colours) <= 1
    everyday = Counter(tag for scene in compose(direction="everyday", count=240) for tag in scene.slots["background"])
    assert max(everyday[t] for t in ("bedroom", "kitchen", "library")) <= 2 * everyday["bedroom"]


def test_a_character_keeps_its_looks_and_is_always_there():
    fixed = ["1girl", "hatsune miku (vocaloid)", "aqua eyes", "twintails"]
    for scene in compose("character", fixed=fixed):
        assert scene.slots["subject"] == ["1girl", "solo"]
        assert scene.slots["appearance"] == []
        assert "closed eyes" not in scene.tags  # they would contradict her fixed eye colour
        assert "from behind" not in scene.tags or "looking back" in scene.tags
        assert not set(scene.tags) & (set(fixed) - {"1girl"})


def test_fixed_tags_settle_their_part_of_every_scene():
    for scene in compose(fixed=["maid", "sitting"]):  # a concept: an outfit in a pose
        assert "no humans" not in scene.tags and scene.slots["clothing"] == []
        assert not {"standing", "running", "portrait", "upper body"} & set(scene.tags)
    assert all("no humans" not in scene.tags for scene in compose(nobody=False))
    assert compose(fixed=["2girls"], count=1)[0].slots["subject"] == ["2girls"]


@pytest.mark.parametrize("direction", ["any", "everyday"])
def test_a_trial_of_a_style_shows_a_person_near_and_whole_and_a_scenery(direction):
    # TRIAL_SEED and TRIAL_CONTENTS in web/src/lib/generation.ts
    near, empty, whole = (scene.tags for scene in scenes.compose("varied", direction, 3, 2, [], True))
    assert "upper body" in near and "scenery" in empty and "full body" in whole


def test_tags_are_plain_text():
    assert any("star (sky)" in scene.tags for scene in compose(direction="nature"))
