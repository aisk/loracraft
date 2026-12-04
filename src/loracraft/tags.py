"""Comma-separated tag captions, shared by the server and the trainer. Keep this free of heavy imports."""


def split_tags(caption: str) -> list[str]:
    return [t.strip() for t in caption.split(",") if t.strip()]


def join_tags(tags: list[str]) -> str:
    seen = set()
    unique = [t for t in tags if not (t in seen or seen.add(t))]
    return ", ".join(unique)
