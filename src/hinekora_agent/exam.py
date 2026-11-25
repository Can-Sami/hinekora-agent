"""One exam per skill: the policy is given a single command the player once carried out, and the same room.

`hka sim` asks how many blocks get mined, which takes every skill and the planner at once, so a low
number does not say which of them is short. Here nothing plans. A moment is taken from the minutes
training never saw, the command is what the player went on to do, and the policy is measured on that
alone, beside the player's own time:

- **hit**: BREAK a block, from the tick it came within reach. Does the crosshair get on it, does it go.
- **go**: GO along the way the player walked, a point six blocks on at a time. Does it get there.
- **warp**: WARP to where the player's teleport landed. Does it click, and where does it land.
- **follow**: twenty seconds of the player's own plan: their blocks in their order, GO to where they stood
  for one that is out of reach, and no going back to their state in between. What a planner that chose
  as the player does would get out of this policy; `hka sim` beside it is what the planner costs.
"""

import multiprocessing
import os
from pathlib import Path

import numpy as np
import torch

from . import geometry as geo
from .dataset import MINUTE, VAL_EVERY
from .features import Extractor
from .labels import (
    BREAK,
    CARROT,
    GO,
    REACH,
    USE,
    USE_LEAD,
    WARP,
    WARP_ITEM,
    WARP_LEAD,
    Goal,
    find_breaks,
    find_goals,
    find_uses,
    find_warps,
    slim,
)
from .live import WARM_UP, Decode, Live, load_policy
from .model import Policy
from .plan import carrot
from .rl import _crop, _plain
from .session import find_sessions, load_meta, read_ticks
from .sim import LEAD, Player, Sim, _dug, family

# HKA_SKILLS, a comma-separated list, sits only those: one skill is minutes, all of them a quarter of an hour
SKILLS = tuple(os.environ.get("HKA_SKILLS", "hit,go,warp,use,follow,reach").split(","))
PLANS = ("follow", "reach")  # the player's blocks in their order; "reach" starts on one as soon as it is in reach
FOLLOW = 400  # ticks of the player's plan
PATIENCE = 80  # ticks on one of its blocks before the next
NEAR = 1.5  # blocks from where the player stood for a block: near enough to mine it from
GO_LENGTH = 10.0  # blocks of walking a go case covers
GO_TICKS = 200  # and the longest the player may have taken over them
GO_APART = 6.0  # from one end to the other: a walk that goes somewhere, not a shuffle on the spot
ARRIVED = 1.5  # blocks from the end of the way
LANDED = 3.0  # blocks from where the player's teleport landed
_shared: dict = {}


class Fixed:
    """Stands in for the sequencer: the one command of the case, every tick."""

    def __init__(self, case: dict) -> None:
        self.case, self.far, self.can_warp, self.warp, self.mined, self.progress = case, None, False, None, 0, 0
        self.block = tuple(case["block"]) if case["skill"] == "hit" else None
        self.way = [np.array(point) for point in case.get("way", ())]
        self.plan, self.at, self.spent = case.get("plan", ()), 0, 0

    def goal(self, world, tick: dict, ents=()) -> Goal:
        case = self.case
        if case["skill"] in PLANS:
            return self._follow(world, tick)
        if case["skill"] == "hit":
            stood = tuple(case["stood"]) if case.get("stood") else None
            return Goal(BREAK, tuple(v + 0.5 for v in self.block), self.block, case["kind"], case.get("slot", -1),
                        stand=stood)  # fmt: skip
        if case["skill"] == "warp":
            return Goal(WARP, tuple(case["point"]), slot=case.get("slot", -1))
        if case["skill"] == "use":
            return Goal(USE, tuple(tick["p"]), slot=case["slot"])
        self.progress, point = carrot(self.way, np.array(tick["p"]), self.progress, CARROT)
        return Goal(GO, tuple(point.tolist()))

    def _follow(self, world, tick: dict) -> Goal:
        self.spent += 1
        while self.at < len(self.plan):
            block, kind, stood, *slot = self.plan[self.at]
            if world.names[world.block(*block)] == kind and self.spent <= PATIENCE:
                break
            self.at, self.spent = self.at + 1, 0
        else:
            self.block = None
            return Goal(GO, tuple(tick["p"]))  # the plan is done: stay
        self.block = tuple(block)
        eye = np.array(tick["p"]) + (0.0, geo.EYE_SNEAKING if tick.get("snk") else geo.EYE, 0.0)
        # "reach" is BREAK from the moment the block is in reach, as the labels are: getting to where it can be
        # hit from is then the policy's, told where that is or not
        near = self.case["skill"] == "reach" or np.linalg.norm(np.subtract(stood, tick["p"])) <= NEAR
        if np.linalg.norm(np.array(block) + 0.5 - eye) > REACH or not near:
            return Goal(GO, tuple(stood))  # from where the player stood it could be hit; from here, who knows
        return Goal(BREAK, tuple(v + 0.5 for v in block), self.block, kind, slot[0] if slot else -1, stand=tuple(stood))


def _unseen(tick: int) -> bool:
    return tick > 600 and (tick // MINUTE) % VAL_EVERY == VAL_EVERY - 1


def _hit_cases(kept: list[dict], breaks: list, goals: list) -> list[dict]:
    cases = []
    for found in breaks:
        start = found.tick
        while start > 0 and goals[start - 1] is not None and goals[start - 1].block == found.pos:
            start -= 1
        on = [i for i in range(start, found.tick) if (kept[i].get("look") or {}).get("b") == list(found.pos)]
        if _unseen(start) and found.tick - start >= 3 and on and "auto" not in kept[start]:
            cases.append({"skill": "hit", "start": start, "block": found.pos, "kind": found.kind,
                          "human": found.tick - start, "human_first": on[0] - start, "slot": found.slot,
                          "stood": found.stood,
                          "break_ticks": _dug(kept, found)})  # fmt: skip
    return cases


def _follow_cases(kept: list[dict], breaks: list) -> list[dict]:
    cases, last = [], -FOLLOW
    for index, found in enumerate(breaks):
        start = found.tick - 30
        if not (_unseen(start) and start - last >= FOLLOW and "p" in kept[start] and "auto" not in kept[start]):
            continue
        ahead = [b for b in breaks[index:] if b.tick <= start + FOLLOW]
        plan = [(b.pos, b.kind, kept[max(b.tick - _dug(kept, b), 0)].get("p", kept[start]["p"]), b.slot) for b in ahead]
        for skill in PLANS:
            cases.append({"skill": skill, "start": start, "plan": plan, "human": FOLLOW, "blocks": len(plan),
                          "kinds": sorted({name for b in ahead for name in family(b.kind)}),
                          "break_ticks": int(np.median([_dug(kept, b) for b in ahead]))})  # fmt: skip
        last = start
    return cases


def _warp_cases(warps: list, goals: list) -> list[dict]:
    cases = []
    for warp in warps:
        goal = goals[warp.click]
        start = max(warp.click - WARP_LEAD, 0)
        while start < warp.click and goals[start] != goal:
            start += 1
        if _unseen(start) and goal is not None and goal.command == WARP:
            cases.append({"skill": "warp", "start": start, "point": goal.point, "human": warp.land - start,
                          "slot": warp.slot})  # fmt: skip
    return cases


def _use_cases(kept: list[dict], uses: list) -> list[dict]:
    """Right-clicks at nothing in particular: an ability, a menu item. The command is the slot; the click is
    the answer, whatever the item is."""
    cases, last = [], -100
    for use in uses:
        start = max(use.tick - USE_LEAD, 0)
        if use.block is None and use.entity is None and use.slot >= 0 and _unseen(start) and start - last >= 40:
            if "p" in kept[start] and "auto" not in kept[start]:
                cases.append({"skill": "use", "start": start, "slot": use.slot, "item": use.item,
                              "human": use.tick - start, "held": kept[start].get("slot", -1) == use.slot})  # fmt: skip
                last = start
    return cases


def _go_cases(kept: list[dict], goals: list) -> list[dict]:
    walking = [goal is not None and goal.command == GO and "p" in tick and "auto" not in tick
               and not any(event["k"] in ("world", "gap") for event in tick["ev"])
               for goal, tick in zip(goals, kept, strict=True)]  # fmt: skip
    cases, start = [], 0
    while start < len(kept):
        if not (walking[start] and _unseen(start)):
            start += 1
            continue
        way, walked, end = [np.array(kept[start]["p"])], 0.0, start
        while end + 1 < len(kept) and walking[end + 1] and end - start < GO_TICKS and walked < GO_LENGTH:
            end += 1
            way.append(np.array(kept[end]["p"]))
            walked += float(np.linalg.norm(way[-1] - way[-2]))
        if walked >= GO_LENGTH and np.linalg.norm(way[-1] - way[0]) >= GO_APART:
            cases.append({"skill": "go", "start": start, "way": [p.tolist() for p in way[::2]], "human": end - start})
        start = end + 40
    return cases


def find_cases(session: Path) -> list[dict]:
    """Every moment of the held-out minutes a skill can be examined from, in tick order."""
    kept = slim(read_ticks(session))
    breaks, warps = find_breaks(kept), find_warps(kept)
    goals = find_goals(kept, breaks, warps)
    cases = [*_hit_cases(kept, breaks, goals), *_follow_cases(kept, breaks), *_warp_cases(warps, goals),
             *_go_cases(kept, goals), *_use_cases(kept, find_uses(kept, warps))]  # fmt: skip
    return sorted(cases, key=lambda case: case["start"])


def _looking(line: dict, block) -> bool:
    return block is not None and (line.get("look") or {}).get("b") == list(block)


def _hit_tick(case: dict, out: dict, line: dict, world, now: int) -> bool:
    looking = _looking(line, case["block"])
    out["first"] = now if out["first"] is None and looking else out["first"]
    out["on"] += looking
    gone = world.names[world.block(*case["block"])] != case["kind"]
    if gone:
        out |= {"done": True, "ticks": now}
    return gone


def _warp_tick(case: dict, out: dict, sim: Sim, now: int) -> bool:
    if sim.warped:
        away = float(np.linalg.norm(sim.player.pos - case["point"]))
        out |= {"done": away <= LANDED, "ticks": now, "clicked": True, "away": round(away, 1)}
    return bool(sim.warped)


def _use_tick(case: dict, out: dict, line: dict, now: int) -> bool:
    if "use" not in line["km"]:
        return False
    out |= {"done": line["slot"] == case["slot"], "ticks": now, "clicked": True}
    return True


def _go_tick(case: dict, out: dict, sim: Sim, now: int) -> bool:
    there = bool(np.linalg.norm(sim.player.pos - case["way"][-1]) <= ARRIVED)
    if there:
        out |= {"done": True, "ticks": now}
    return there


def _follow_tick(out: dict, line: dict, action: dict, live: Live) -> bool:
    """Where the ticks of a plan go: walking to a block, standing while told to walk, mining with the block
    in reach of the crosshair or not, and with the crosshair on it."""
    walking = (action.get("goal") or [0])[0] == GO
    mining = not walking and "goal" in action
    out["walking"] += walking
    out["still"] += walking and not {"fwd", "back", "left", "right"} & set(line["km"])
    out["hittable"] += mining and bool(live.seen["aim"][0, 0, 4])
    out["on"] += mining and _looking(line, live.sequencer.block)
    return False


def _tick(case: dict, out: dict, line: dict, action: dict, live: Live, sim: Sim, now: int) -> bool:
    """Marks the tick; True when the case is over."""
    if case["skill"] == "hit":
        return _hit_tick(case, out, line, sim.world, now)
    if case["skill"] == "warp":
        return _warp_tick(case, out, sim, now)
    if case["skill"] == "go":
        return _go_tick(case, out, sim, now)
    if case["skill"] == "use":
        return _use_tick(case, out, line, now)
    return _follow_tick(out, line, action, live)


def _begin(case: dict, tick: dict) -> dict:
    out = {"skill": case["skill"], "human": case["human"], "done": False, "wall": 0}
    if case["skill"] == "hit":
        eye = np.array(tick["p"]) + (0.0, geo.EYE_SNEAKING if tick.get("snk") else geo.EYE, 0.0)
        to = np.array(case["block"]) + 0.5 - eye
        view = geo.direction(np.array(tick["r"][0]), np.array(tick["r"][1]))
        angle = float(np.degrees(np.arccos(np.clip(to @ view / np.linalg.norm(to), -1.0, 1.0))))
        out |= {"first": None, "on": 0, "human_first": case["human_first"], "pane": "pane" in case["kind"],
                "angle": round(angle, 1), "kind": case["kind"]}  # fmt: skip
    if case["skill"] == "use":
        out |= {"held": case["held"], "item": case["item"]}
    if case["skill"] in PLANS:
        out |= {"walking": 0, "still": 0, "hittable": 0, "on": 0, "player_mined": case["blocks"]}
    return out


def run(snap: dict, case: dict, policy: Policy, vocab: dict) -> dict | None:
    """The policy sits the case; None if it cannot be sat (no teleport item in hand's reach)."""
    extractor, skill = snap["extractor"], case["skill"]
    if skill == "use" and vocab.get("commands", BREAK) < USE:
        return None  # a policy that was never told to click an item
    kinds = family(case["kind"]) if skill == "hit" else tuple(case.get("kinds", ()))
    live = Live(policy, vocab, kinds, extractor.entity_range, Decode(), 0)
    live.extractor, live.sequencer = extractor, Fixed(case)
    for line in snap["lead"]:
        live.step(line)
    live.ticks = max(live.ticks, WARM_UP)
    tick = snap["lead"][-1]
    hotbar, item = extractor.state.hotbar, extractor.items.get(WARP_ITEM, -1)
    if skill == "warp" and (item not in hotbar or vocab.get("commands", BREAK) < WARP):
        return None
    player = Player(np.array(tick["p"], dtype=np.float64), *tick["r"], slot=tick.get("slot", 0))
    sim = Sim(extractor.world, player, kinds, 0.36, case.get("break_ticks", 15),
              hotbar.index(item) if item in hotbar else -1)  # fmt: skip
    action = {"keys": [], "yaw": 0.0, "pitch": 0.0}
    limit = FOLLOW if skill in PLANS else max(3 * case["human"], 60)
    out = _begin(case, tick) | {"ticks": limit}
    for now in range(limit):
        line = sim.tick(action)
        out["wall"] += "hc" in line
        over = _tick(case, out, line, action, live, sim, now)
        if over:
            break
        action = live.step(line)
    if skill in PLANS:
        out |= {"mined": sim.broken, "done": True, "reached": live.sequencer.at}
    return out


def _session(job: tuple[str, int]) -> list[dict]:
    path, every = job
    torch.set_num_threads(1)
    policy, vocab = _shared["policy"]
    session = Path(path)
    found = find_cases(session)
    waiting = sorted((case for skill in SKILLS for case in [c for c in found if c["skill"] == skill][::every]),
                     key=lambda case: case["start"])  # fmt: skip
    base = Extractor(float(load_meta(session).get("sampling", {}).get("entityRadius", 24.0)))
    open_: list[tuple[dict, dict]] = []
    results, pos = [], None
    for index, tick in enumerate(read_ticks(session)):
        if not waiting and not open_:
            break
        base.apply(tick)
        pos = tick.get("p", pos)
        for snap, _ in open_:
            snap["lead"].append(_plain(tick))
        while waiting and waiting[0]["start"] - LEAD <= index:
            case = waiting.pop(0)
            if pos is not None and case["start"] - LEAD == index:
                open_.append(({"extractor": _crop(base, pos), "lead": []}, case))
        due = [pair for pair in open_ if pair[1]["start"] == index and "p" in tick]
        sat = [(case, run(snap, case, policy, vocab)) for snap, case in due]
        results += [result | {"session": session.name, "start": case["start"]} for case, result in sat if result]
        open_ = [pair for pair in open_ if pair[1]["start"] > index]
    return results


def _load(checkpoint: str) -> None:
    torch.set_num_threads(1)
    _shared["policy"] = load_policy(Path(checkpoint))


def sit(checkpoint: Path, recordings: Path, every: int = 1, workers: int = 6) -> list[dict]:
    jobs = [(str(session), every) for session in find_sessions(recordings)]
    # each worker loads the checkpoint itself: Windows has no fork to hand it down
    with multiprocessing.Pool(workers, initializer=_load, initargs=(str(checkpoint),)) as pool:
        return [result for results in pool.map(_session, jobs, chunksize=1) for result in results]


def _middle(values: list) -> float | None:
    return round(float(np.median(values)), 1) if len(values) else None


def _share(part: list[dict], key: str = "done") -> float:
    return round(sum(bool(r.get(key)) for r in part) / max(len(part), 1), 3)


def _hit_marks(sat: list[dict]) -> dict:
    got = [r for r in sat if r["first"] is not None]
    line = {"on_block": round(len(got) / len(sat), 3), "ticks_to_block": _middle([r["first"] for r in got]),
            "player_ticks_to_block": _middle([r["human_first"] for r in sat])}  # fmt: skip
    for name, low, high in (("near", 0, 15), ("aside", 15, 45), ("behind", 45, 181)):  # degrees off at first
        part = [r for r in sat if low <= r["angle"] < high]
        line[f"done_{name}"] = [len(part), _share(part)]
    for name, pane in (("whole", False), ("pane", True)):
        line[f"done_{name}"] = _share([r for r in sat if r["pane"] == pane])
    return line


def _follow_marks(sat: list[dict]) -> dict:
    mean = lambda key, digits: round(float(np.mean([r[key] for r in sat])), digits)  # noqa: E731
    return {"cases": len(sat), "mined": mean("mined", 2), "player_mined": mean("player_mined", 2),
            **{key: mean(key, 1) for key in ("walking", "still", "hittable", "on", "reached")}}  # fmt: skip


def marks(results: list[dict]) -> dict[str, dict]:
    """Per skill: how many cases, how many the policy carried out, and its time beside the player's."""
    out: dict[str, dict] = {}
    for skill in SKILLS:
        sat = [r for r in results if r["skill"] == skill]
        if not sat:
            continue
        if skill in PLANS:
            out[skill] = _follow_marks(sat)
            continue
        line = {"cases": len(sat), "done": _share(sat), "ticks": _middle([r["ticks"] for r in sat if r["done"]]),
                "player_ticks": _middle([r["human"] for r in sat])}  # fmt: skip
        if skill == "hit":
            line |= _hit_marks(sat)
        if skill == "warp":
            line |= {"clicked": _share(sat, "clicked"), "away": _middle([r["away"] for r in sat if "away" in r])}
        if skill == "use":  # done: clicked with the slot that was asked for; clicked: with any
            other = [r for r in sat if not r.get("held")]
            line |= {"clicked": _share(sat, "clicked"), "done_from_another_slot": [len(other), _share(other)]}
        if skill == "go":
            line["wall"] = round(float(np.mean([r["wall"] for r in sat])), 1)
        out[skill] = line
    return out
