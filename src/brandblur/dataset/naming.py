"""Frame file naming. The race id is in the file name, so it survives any tool."""

import re

_RACE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_SEP = "__"


def check_race(race: str) -> str:
    """Race ids are lowercase slugs, e.g. 2026-monaco. Also blocks path traversal."""
    if not _RACE.fullmatch(race):
        msg = f"invalid race id {race!r}, expected a slug like 2026-monaco"
        raise ValueError(msg)
    return race


def frame_name(race: str, index: int) -> str:
    return f"{check_race(race)}{_SEP}{index:07d}.jpg"


def race_of(file_name: str) -> str:
    """Race id from a frame file name, with or without directories."""
    base = file_name.replace("\\", "/").rsplit("/", 1)[-1]
    race, sep, _ = base.partition(_SEP)
    if not sep:
        msg = f"{file_name!r} has no race prefix"
        raise ValueError(msg)
    return check_race(race)
