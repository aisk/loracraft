r"""The weight syntax of AUTOMATIC1111's WebUI: `(x)`, `(x:1.2)`, `[x]`, and `\(` `\)` for real parentheses.

Shared by the server, which writes captions without it, and the generator, which applies it.
Keep this free of heavy imports.
"""

import re

_TOKEN = re.compile(
    r"\\(?P<escaped>[\\()\[\]])"
    r"|(?P<open>[(\[])"
    r"|:\s*(?P<weight>[+-]?(?:\d+\.?\d*|\.\d+))\s*\)"
    r"|(?P<close>[)\]])"
    r"|[^\\()\[\]:]+|[\\:]"
)
_STEP = 1.1  # what one pair of plain parentheses multiplies by, and one pair of brackets divides by


def parse(prompt: str) -> list[tuple[str, float]]:
    """The prompt's text in pieces of one weight each. Joined, the pieces are the text to encode.

    As in the WebUI, a parenthesis never closed applies to everything after it, and one never
    opened is ordinary text. Groups that touch are kept apart, `(a)(b)` as `a, b`: the WebUI encodes
    each on its own, so there they are no single word either.
    """
    pieces: list[tuple[str, float]] = []
    opened: dict[str, list[int]] = {"(": [], "[": []}  # the piece at which each open group starts

    def close(bracket: str, factor: float) -> None:
        for i in range(opened[bracket].pop(), len(pieces)):
            pieces[i] = (pieces[i][0], pieces[i][1] * factor)

    def after_word() -> bool:
        return bool(pieces) and pieces[-1][0][-1].isalnum()

    just_closed = False
    for match in _TOKEN.finditer(prompt):
        after_group, just_closed = just_closed, False
        if match["open"]:
            if after_word():
                pieces.append((", " if after_group else " ", 1.0))
            opened[match["open"]].append(len(pieces))
        elif match["weight"] and opened["("]:
            close("(", float(match["weight"]))
            just_closed = True
        elif match["close"] == ")" and opened["("]:
            close("(", _STEP)
            just_closed = True
        elif match["close"] == "]" and opened["["]:
            close("[", 1 / _STEP)
            just_closed = True
        else:
            if after_group and after_word() and match[0][0].isalnum():
                pieces.append((" ", 1.0))
            pieces.append((match["escaped"] or match[0], 1.0))
    while opened["("]:
        close("(", _STEP)
    while opened["["]:
        close("[", 1 / _STEP)

    merged: list[tuple[str, float]] = []
    for text, weight in pieces:
        weight = round(weight, 6)  # `[(x)]` cancels out exactly
        if merged and merged[-1][1] == weight:
            merged[-1] = (merged[-1][0] + text, weight)
        else:
            merged.append((text, weight))
    return merged


def strip(prompt: str) -> str:
    """The prompt as plain text: weights gone, escaped parentheses as themselves."""
    return "".join(text for text, _ in parse(prompt))


def escape(text: str) -> str:
    """`text` written so that `parse` gives it back unchanged: `miku (vocaloid)` as `miku \\(vocaloid\\)`."""
    return re.sub(r"([\\()\[\]])", r"\\\1", text)
