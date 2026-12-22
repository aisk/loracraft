import pytest

from loracraft.prompt_syntax import escape, parse, strip


@pytest.mark.parametrize(
    ("prompt", "pieces"),
    [
        ("1girl, solo", [("1girl, solo", 1.0)]),
        ("a (b) c", [("a ", 1.0), ("b", 1.1), (" c", 1.0)]),
        ("(red hair, blue eyes:1.2), hat", [("red hair, blue eyes", 1.2), (", hat", 1.0)]),
        ("((x))", [("x", 1.21)]),
        ("[x]", [("x", 0.909091)]),
        ("[(x)]", [("x", 1.0)]),
        ("((a:1.5) b:.5)", [("a", 0.75), (" b", 0.5)]),
        (r"miku \(vocaloid\)", [("miku (vocaloid)", 1.0)]),
        (r"(miku \(vocaloid\):1.3)", [("miku (vocaloid)", 1.3)]),
        ("a, (b, c", [("a, ", 1.0), ("b, c", 1.1)]),  # never closed
        ("a), b]", [("a), b]", 1.0)]),  # never opened
        ("ratio 1:2, 16:9)", [("ratio 1:2, 16:9)", 1.0)]),
        ("(a)(b:2)", [("a", 1.1), (", ", 1.0), ("b", 2.0)]),  # groups that touch are not one word
        ("((a)[b]:2)", [("a", 2.2), (", ", 2.0), ("b", 1.818182)]),
        ("red(hat)s", [("red ", 1.0), ("hat", 1.1), (" s", 1.0)]),
        (r"(rem)\(re\)", [("rem", 1.1), ("(re)", 1.0)]),
        ("", []),
    ],
)
def test_weights_are_read_as_the_webui_reads_them(prompt, pieces):
    assert parse(prompt) == pieces


def test_escaped_text_survives_parsing():
    for tag in ("miku (vocaloid)", "[x]", "a\\b", ">:(", "saber: alter"):
        assert parse(f"a, {escape(tag)}, b") == [(f"a, {tag}, b", 1.0)]


def test_strip_leaves_the_words():
    assert strip(r"(1girl:1.2), [hat], rem \(re:zero\)") == "1girl, hat, rem (re:zero)"
