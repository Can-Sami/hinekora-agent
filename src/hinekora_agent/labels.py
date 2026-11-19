"""Hindsight labels: what the player turned out to be going for, read from the stream."""

from collections.abc import Iterable
from dataclasses import dataclass

from .world import bare


@dataclass(frozen=True)
class Break:
    """The player finished mining a block on this tick."""

    tick: int
    pos: tuple[int, int, int]
    kind: str  # block id before it broke


def find_breaks(ticks: Iterable[dict]) -> list[Break]:
    """A block changes while it was the one being dug the tick before, and it is no longer what it was.

    Another player finishing the same block at that instant is counted too; rare, and the
    behaviour up to it was still the player going for that block.
    """
    breaks: list[Break] = []
    digging: tuple[int, int, int] | None = None
    kind: str | None = None
    for index, tick in enumerate(ticks):
        if digging is not None and kind is not None:
            for event in tick.get("ev", ()):
                if event["k"] == "blk" and tuple(event["b"]) == digging and bare(event["id"]) != kind:
                    breaks.append(Break(index, digging, kind))
                    break
        dig, look = tick.get("dig"), tick.get("look")
        if dig and "auto" not in tick:
            digging = tuple(dig["b"])
            kind = bare(look["id"]) if look and look.get("b") == dig["b"] else None
        else:
            digging = kind = None
    return breaks
