"""Scene presets: what to draw so that a training set made with another model is varied.

A scene is made of parts (framing, stance, background...), each a small vocabulary of Danbooru tags,
all safe for work. What a tag implies about the picture is written down as traits, and pairs of
traits that contradict each other are never put together. Within that, every value of a part is used
equally often: a LoRA learns whatever its images have in common, so nothing should dominate them.
"""

import random
import re
from dataclasses import dataclass, field
from typing import Literal

from ..tags import split_tags
from .tagging_prompt import CATEGORIES

Preset = Literal["varied", "character"]
Direction = Literal["any", "everyday", "fantasy", "scifi", "nature"]
DIRECTIONS = ("everyday", "fantasy", "scifi", "nature")

PORTRAIT, SQUARE, LANDSCAPE = (832, 1216), (1024, 1024), (1216, 832)
SIZES = (PORTRAIT, SQUARE, LANDSCAPE)


@dataclass(frozen=True)
class _Option:
    tags: str  # comma-separated; empty: nothing is said about this part
    traits: frozenset[str]
    directions: frozenset[str]  # empty: suits every direction


def _o(tags: str, traits: str = "", directions: str = "") -> _Option:
    return _Option(tags, frozenset(traits.split()), frozenset(directions.split()))


# Traits that cannot be in one picture.
CONFLICTS = [
    # Nobody in the picture
    ("nobody", "someone"),
    # Seen from behind there is no face
    ("behind", "expression"),
    ("behind", "eyes"),
    ("behind", "gaze"),
    ("behind", "face"),
    ("behind", "front"),
    ("eyes_closed", "eyes"),
    ("eyes_closed", "gaze"),
    ("eyes_closed", "needs_eyes"),
    # What the frame cuts off, and what is too small to make out
    ("face", "outfit"),
    ("face", "legs"),
    ("face", "props"),
    ("upper", "legs"),
    ("cowboy", "shoes"),
    ("far", "detail"),
    ("far", "plain"),
    ("lying", "from_below"),
    ("lying", "from_behind"),
    # One body, two hands
    ("moving", "still"),
    ("moving", "stationary"),
    ("eyes_down", "eyes_up"),
    ("looks_back", "looks"),
    ("hands_busy", "hands"),
    ("lying", "upright"),
    # Places
    ("indoors", "outdoors"),
    ("plain", "outdoors"),
    ("indoors", "moving_fast"),
    ("warm", "cold"),
    ("dry", "wet"),
    ("rainy", "frozen"),
    ("snowfall", "leafy"),
    ("dark", "daylight"),
    ("overcast", "daylight"),
    ("night", "evening"),
    # Who
    ("boy", "girl"),
]
_CONFLICTS = {frozenset(pair) for pair in CONFLICTS}

# Values listed more than once are drawn that much more often. The order is the order of decisions:
# what a part rules out, later parts work around.
PARTS: dict[str, tuple[str, list[_Option]]] = {  # name -> (slot, values)
    "subject": (
        "subject",
        [
            _o("1girl, solo", "someone girl"),
            _o("1boy, solo", "someone boy"),
            _o("1girl, solo", "someone girl"),
            _o("1boy, solo", "someone boy"),
            _o("1girl, solo", "someone girl"),
            _o("no humans, scenery", "nobody"),
        ],
    ),
    "framing": (
        "composition",
        [
            _o("portrait", "someone face"),
            _o("upper body", "someone upper"),
            _o("upper body", "someone upper"),
            _o("cowboy shot", "someone cowboy"),
            _o("cowboy shot", "someone cowboy"),
            _o("full body", "someone"),
            _o("full body", "someone"),
            _o("wide shot", "someone far"),
            _o("wide shot", "nobody"),
        ],
    ),
    "angle": (
        "composition",
        [
            _o(""),
            _o(""),
            _o(""),
            _o("from side", "someone"),
            _o("from above"),
            _o("from below", "from_below"),
            _o("from behind", "someone behind from_behind"),
            _o("from behind, looking back", "someone from_behind gaze looks_back"),
            _o("dutch angle", "someone"),
        ],
    ),
    "background": (
        "background",
        [
            _o("simple background, white background", "plain someone"),
            _o("simple background, grey background", "plain someone"),
            _o("indoors, bedroom, window", "indoors", "everyday"),
            _o("indoors, classroom, desk", "indoors", "everyday"),
            _o("indoors, library, bookshelf", "indoors", "everyday fantasy"),
            _o("indoors, kitchen", "indoors", "everyday"),
            _o("indoors, cafe, table", "indoors", "everyday"),
            _o("outdoors, city, street, building", "outdoors", "everyday"),
            _o("outdoors, park, bench, tree", "outdoors", "everyday nature"),
            _o("outdoors, train station", "outdoors", "everyday"),
            _o("outdoors, rooftop, chain-link fence", "outdoors", "everyday"),
            _o("outdoors, shrine, torii, stairs", "outdoors", "everyday fantasy"),
            _o("outdoors, beach, ocean", "outdoors warm", "everyday nature"),
            _o("outdoors, castle", "outdoors", "fantasy"),
            _o("outdoors, ruins, overgrown", "outdoors", "fantasy scifi"),
            _o("outdoors, medieval, town", "outdoors", "fantasy"),
            _o("outdoors, forest, mushroom, glowing", "outdoors dark", "fantasy"),
            _o("indoors, throne, pillar", "indoors", "fantasy"),
            _o("cave, crystal", "indoors", "fantasy"),
            _o("indoors, spacecraft interior", "indoors", "scifi"),
            _o("indoors, laboratory, monitor", "indoors", "scifi"),
            _o("outdoors, science fiction, cityscape, skyscraper", "outdoors", "scifi"),
            _o("outdoors, cyberpunk, neon lights, night", "outdoors dark night", "scifi"),
            _o("outdoors, desert, ruins", "outdoors dry warm", "scifi"),
            _o("outdoors, forest, tree, dappled sunlight", "outdoors daylight", "nature fantasy"),
            _o("outdoors, mountain, grass", "outdoors", "nature fantasy"),
            _o("outdoors, field, flower field", "outdoors warm", "nature fantasy"),
            _o("outdoors, river, rock", "outdoors", "nature"),
            _o("outdoors, waterfall, rock", "outdoors", "nature"),
            _o("outdoors, lake, reflection", "outdoors", "nature"),
            _o("outdoors, snow, winter, bare tree", "outdoors cold frozen", "nature everyday"),
            _o("outdoors, autumn, autumn leaves, tree", "outdoors leafy", "nature everyday"),
            _o("outdoors, cherry blossoms, tree", "outdoors leafy", "nature everyday"),
        ],
    ),
    "weather": (
        "background",
        [
            _o(""),
            _o(""),
            _o(""),
            _o("day, blue sky, cloud", "outdoors daylight"),
            _o("sunset, orange sky", "outdoors dark evening"),
            _o("night, night sky, star (sky)", "outdoors dark night"),
            _o("cloudy sky", "outdoors overcast"),
            _o("rain", "outdoors overcast wet rainy"),
            _o("snowing", "outdoors overcast cold wet snowfall"),
        ],
    ),
    "stance": (
        "pose",
        [
            _o("standing", "someone legs still"),
            _o("standing", "someone legs still"),
            _o("sitting", "someone legs still"),
            _o("sitting, crossed legs", "someone legs still"),
            _o("squatting", "someone legs still"),
            _o("kneeling", "someone legs still"),
            _o("lying, on back", "someone legs still lying front"),
            _o("walking", "someone legs moving"),
            _o("running", "someone legs moving moving_fast"),
            _o("jumping", "someone legs moving moving_fast"),
            _o("stretching, arms up", "someone legs still hands_busy"),
        ],
    ),
    "gesture": (
        "pose",
        [
            _o("", "someone"),
            _o("", "someone"),
            _o("", "someone"),
            _o("hand on own chin", "someone hands still front"),
            _o("hand in own hair", "someone hands still front"),
            _o("waving", "someone hands front props"),
            _o("arms behind back", "someone hands still props upright"),
            _o("crossed arms", "someone hands still props upright"),
            _o("hands in pockets", "someone hands still props upright", "everyday scifi"),
            _o(
                "reading, holding book", "someone hands needs_eyes eyes_down props front stationary", "everyday fantasy"
            ),
            _o("holding cup", "someone hands props front stationary", "everyday scifi"),
            _o("holding phone, smartphone", "someone hands needs_eyes eyes_down props front", "everyday scifi"),
            _o("holding umbrella", "someone hands props upright outdoors", "everyday nature"),
            _o("holding flower", "someone hands props front", "nature fantasy"),
            _o("holding staff", "someone hands props upright", "fantasy"),
            _o("holding sword", "someone hands props upright", "fantasy"),
            _o("holding lantern", "someone hands props upright", "fantasy"),
            _o("holding tablet pc", "someone hands needs_eyes eyes_down props front", "scifi"),
        ],
    ),
    "expression": (
        "expression",
        [
            _o("smile", "someone expression"),
            _o("light smile", "someone expression"),
            _o("grin", "someone expression"),
            _o("laughing, open mouth", "someone expression"),
            _o("expressionless", "someone expression"),
            _o("serious", "someone expression"),
            _o("surprised, open mouth", "someone expression needs_eyes"),
            _o("embarrassed, blush", "someone expression"),
            _o("pout", "someone expression"),
            _o("sad", "someone expression"),
            _o("angry", "someone expression needs_eyes"),
            _o("closed eyes, light smile", "someone expression eyes_closed"),
        ],
    ),
    "gaze": (
        "expression",
        [
            _o("looking at viewer", "someone gaze"),
            _o("looking at viewer", "someone gaze"),
            _o("looking to the side", "someone gaze looks eyes_up"),
            _o("looking up", "someone gaze looks eyes_up"),
            _o("", "someone"),
        ],
    ),
    "hair colour": (
        "appearance",
        [
            _o(f"{colour} hair", "someone")
            for colour in ("black", "brown", "blonde", "red", "blue", "white", "pink", "green", "purple", "grey")
        ],
    ),
    "hair style": (
        "appearance",
        [
            _o("long hair", "someone"),
            _o("short hair", "someone"),
            _o("medium hair", "someone"),
            _o("messy hair, short hair", "someone"),
            _o("ponytail", "someone"),
            _o("wavy hair, long hair", "someone"),
            _o("twintails", "someone girl"),
            _o("bob cut, short hair", "someone girl"),
            _o("braid, long hair", "someone girl"),
            _o("hair bun", "someone girl"),
        ],
    ),
    "eye colour": (
        "appearance",
        [
            _o(f"{colour} eyes", "someone eyes detail")
            for colour in ("blue", "brown", "green", "red", "yellow", "purple", "grey")
        ],
    ),
    "clothing": (
        "clothing",
        [
            # Tops alone, for frames that show no more
            _o("hoodie", "someone", "everyday scifi"),
            _o("turtleneck, sweater", "someone cold", "everyday nature"),
            _o("collared shirt, necktie", "someone", "everyday"),
            _o("t-shirt", "someone warm", "everyday nature"),
            _o("scarf, coat", "someone cold", "everyday nature"),
            _o("hood, cloak", "someone", "fantasy nature"),
            _o("high collar, jacket", "someone", "scifi"),
            _o("headphones, jacket", "someone", "scifi everyday"),
            _o("gorget, armor", "someone", "fantasy"),
            # Whole outfits
            _o("school uniform, serafuku, pleated skirt", "someone girl outfit legs", "everyday"),
            _o("school uniform, blazer, pants", "someone boy outfit legs", "everyday"),
            _o("sundress, straw hat", "someone girl outfit warm", "everyday nature"),
            _o("hooded jacket, shorts, sneakers", "someone outfit legs shoes warm", "everyday nature"),
            _o("sweater, long skirt, boots", "someone girl outfit legs shoes", "everyday nature"),
            _o("denim jacket, t-shirt, jeans", "someone outfit legs", "everyday"),
            _o("business suit, necktie, pants", "someone outfit legs", "everyday"),
            _o("apron, shirt, pants", "someone outfit legs", "everyday"),
            _o("kimono, obi, floral print", "someone girl outfit", "everyday fantasy"),
            _o("backpack, jacket, pants, boots", "someone outfit legs shoes", "nature"),
            _o("raincoat, rubber boots", "someone outfit legs shoes outdoors", "nature everyday"),
            _o("overalls, shirt, gloves", "someone outfit legs", "nature"),
            _o("witch hat, robe", "someone girl outfit", "fantasy"),
            _o("armor, cape, gauntlets, boots", "someone outfit legs shoes", "fantasy"),
            _o("tunic, belt, pants, boots", "someone outfit legs shoes", "fantasy"),
            _o("long dress, frills, tiara", "someone girl outfit", "fantasy"),
            _o("robe, wide sleeves", "someone outfit", "fantasy"),
            _o("bodysuit, jacket, gloves", "someone outfit", "scifi"),
            _o("spacesuit", "someone outfit", "scifi"),
            _o("military uniform, belt, boots", "someone outfit legs shoes", "scifi fantasy"),
            _o("lab coat, shirt, pants", "someone outfit legs", "scifi"),
            _o("cropped jacket, cargo pants, sneakers", "someone outfit legs shoes", "scifi everyday"),
        ],
    ),
}

# Tags that say how many people there are.
SUBJECT_TAG = re.compile(r"\d\+?(?:girl|boy|other)s?|multiple (?:girls|boys|others)|solo|no humans")

# Fixed tags that already settle a part, which must then not be drawn at random as well.
_SETTLES = {
    "hair colour": re.compile(
        r"(?:.* )?(?:black|brown|blonde|red|blue|aqua|white|silver|pink|green|purple|grey|orange|multicolored|"
        r"two-tone|gradient) hair"
    ),
    "hair style": re.compile(
        r"(?:.* )?(?:(?:long|short|medium|wavy|curly|straight|messy|spiked) hair|.*twintails|.*ponytail|.*braids?|"
        r"bob cut|(?:.* )?hair buns?|drill hair|bald)"
    ),
    "eye colour": re.compile(r"(?:.* )?eyes|heterochromia"),
    "clothing": re.compile(
        r"(?:.* )?(?:\w*dress|uniform|serafuku|skirt|kimono|yukata|hanfu|armor|\w*suit|bikini|leotard|\S*shirt|jacket|"
        r"hoodie|sweater|\w*coat|robe|cloak|cape|apron|maid|overalls|pants|shorts|jeans|tunic|clothes)"
    ),
    "stance": re.compile(
        r"(?:standing|sitting|squatting|kneeling|lying|walking|running|jumping|flying|dancing|.*stretch.*|.*seiza)"
    ),
    "gesture": re.compile(r"(?:holding|hand|hands|arm|arms|waving|v|reading|drinking|eating)\b.*"),
    "expression": re.compile(r"(?:.* )?(?:smile|expressionless|pout|grin|frown|crying|angry|sad|closed eyes)"),
    "gaze": re.compile(r"looking .*|closed eyes"),
}


@dataclass
class Scene:
    slots: dict[str, list[str]] = field(default_factory=lambda: {c: [] for c in CATEGORIES if c != "style"})
    size: tuple[int, int] = PORTRAIT

    @property
    def tags(self) -> list[str]:
        return [tag for tags in self.slots.values() for tag in tags]


def _fits(option: _Option, direction: str, traits: set[str]) -> bool:
    if option.directions and direction not in option.directions:
        return False
    return not any(frozenset((a, b)) in _CONFLICTS for a in option.traits for b in traits)


def _fixed_traits(fixed: list[str]) -> set[str]:
    traits = set()
    for tag in fixed:
        if re.fullmatch(r"(?:.* )?closed eyes", tag):
            traits.add("eyes_closed")
        elif _SETTLES["eye colour"].fullmatch(tag):
            traits.add("eyes")
        if tag == "1girl":
            traits.add("girl")
        if tag == "1boy":
            traits.add("boy")
        for part in ("stance", "gesture", "expression", "clothing"):
            if _SETTLES[part].fullmatch(tag):
                # As the vocabulary describes the same tag, else as anything of that part.
                known = next((o.traits for o in PARTS[part][1] if tag in split_tags(o.tags)), None)
                generic = {"stance": "legs", "gesture": "hands", "expression": "expression", "clothing": "outfit"}
                traits |= (known or {generic[part]}) - {"girl", "boy", "warm", "cold"}
    return traits


def _size(scene: Scene) -> tuple[int, int]:
    composition, pose = scene.slots["composition"], scene.slots["pose"]
    if "wide shot" in composition or "lying" in pose:
        return LANDSCAPE
    return SQUARE if "portrait" in composition else PORTRAIT


def compose(
    preset: Preset, direction: Direction, count: int, seed: int, fixed: list[str], nobody: bool = True
) -> list[Scene]:
    """`count` scenes, the same for the same arguments. Tags are plain text, not prompt syntax.

    `fixed` are tags the caller draws in every image itself. Those that count people become the
    scenes' subject; the others are not in the scenes, but nothing that contradicts or repeats them
    is either. With `fixed`, or without `nobody`, there is somebody in every scene. A `character`
    keeps its own looks: none are invented.
    """
    rng = random.Random(seed)
    fixed = [tag.lower() for tag in fixed]
    subject = [tag for tag in fixed if SUBJECT_TAG.fullmatch(tag)]
    if all(tag in ("1girl", "1boy", "1other", "solo") for tag in subject) and len(set(subject) - {"solo"}) < 2:
        subject = [tag for tag in subject if tag != "solo"] + ["solo"]
    settled = {part for part, pattern in _SETTLES.items() if any(pattern.fullmatch(tag) for tag in fixed)}
    if preset == "character":
        settled |= {"hair colour", "hair style", "eye colour"}
    if preset == "character" or any(tag != "solo" for tag in subject):
        settled.add("subject")
    start = _fixed_traits(fixed)
    if "no humans" in subject:
        start.add("nobody")
    elif fixed or preset == "character" or not nobody:
        start.add("someone")

    options = {name: values for name, (_, values) in PARTS.items() if name not in settled}
    used = {name: [0] * len(values) for name, values in options.items()}

    scenes = []
    for number in range(count):
        # "any" takes the directions in turn: a scene that mixes them would make little sense.
        setting = DIRECTIONS[number % len(DIRECTIONS)] if direction == "any" else direction
        scene, traits = Scene(), set(start)
        if "subject" in settled:
            scene.slots["subject"] = list(subject)
        for name, values in options.items():
            allowed = [i for i, option in enumerate(values) if _fits(option, setting, traits)]
            if not allowed:
                continue
            fewest = min(used[name][i] for i in allowed)
            chosen = rng.choice([i for i in allowed if used[name][i] == fewest])
            used[name][chosen] += 1
            traits |= values[chosen].traits
            slot = scene.slots[PARTS[name][0]]
            slot.extend(tag for tag in split_tags(values[chosen].tags) if tag not in slot)
        scene.size = _size(scene)
        scenes.append(scene)
    return scenes
