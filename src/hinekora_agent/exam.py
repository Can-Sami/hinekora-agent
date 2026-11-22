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
    WARP,
    WARP_ITEM,
    WARP_LEAD,
    Goal,
    find_breaks,
    find_goals,
    find_warps,
    slim,
)
from .live import WARM_UP, Decode, Live, load_policy
from .model import Policy
from .plan import carrot
from .rl import _crop, _plain
from .session import find_sessions, load_meta, read_ticks
from .sim import LEAD, Player, Sim, _dug, family

SKILLS = ("hit", "go", "warp", "follow")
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

    def goal(self, world, tick: dict) -> Goal:
        case = self.case
        if case["skill"] == "follow":
            return self._follow(world, tick)
        if case["skill"] == "hit":
            return Goal(BREAK, tuple(v + 0.5 for v in self.block), self.block, case["kind"])
        if case["skill"] == "warp":
            return Goal(WARP, tuple(case["point"]))
        self.progress, point = carrot(self.way, np.array(tick["p"]), self.progress, CARROT)
        return Goal(GO, tuple(point.tolist()))


    def _follow(self, world, tick: dict) -> Goal:
        self.spent += 1
        while self.at < len(self.plan):
            block, kind, stood = self.plan[self.at]
            if world.names[world.block(*block)] == kind and self.spent <= PATIENCE:
                break
            self.at, self.spent = self.at + 1, 0
        else:
            self.block = None
            return Goal(GO, tuple(tick["p"]))  # the plan is done: stay
        self.block = tuple(block)
        eye = np.array(tick["p"]) + (0.0, geo.EYE_SNEAKING if tick.get("snk") else geo.EYE, 0.0)
        if np.linalg.norm(np.array(block) + 0.5 - eye) > REACH or np.linalg.norm(np.subtract(stood, tick["p"])) > NEAR:
            return Goal(GO, tuple(stood))  # from where the player stood it could be hit; from here, who knows
        return Goal(BREAK, tuple(v + 0.5 for v in block), self.block, kind)


def find_cases(session: Path) -> list[dict]:
    """Every moment of the held-out minutes a skill can be examined from, in tick order."""
    kept = slim(read_ticks(session))
    breaks, warps = find_breaks(kept), find_warps(kept)
    goals = find_goals(kept, breaks, warps)
    unseen = lambda tick: tick > 600 and (tick // MINUTE) % VAL_EVERY == VAL_EVERY - 1  # noqa: E731
    cases: list[dict] = []
    for found in breaks:
        start = found.tick
        while start > 0 and goals[start - 1] is not None and goals[start - 1].block == found.pos:
            start -= 1
        on = [i for i in range(start, found.tick) if (kept[i].get("look") or {}).get("b") == list(found.pos)]
        if unseen(start) and found.tick - start >= 3 and on and "auto" not in kept[start]:
            cases.append({"skill": "hit", "start": start, "block": found.pos, "kind": found.kind,
                          "human": found.tick - start, "human_first": on[0] - start,
                          "break_ticks": _dug(kept, found)})  # fmt: skip
    last = -FOLLOW
    for index, found in enumerate(breaks):
        start = found.tick - 30
        if unseen(start) and start - last >= FOLLOW and "p" in kept[start] and "auto" not in kept[start]:
            ahead = [b for b in breaks[index:] if b.tick <= start + FOLLOW]
            plan = [(b.pos, b.kind, kept[max(b.tick - _dug(kept, b), 0)].get("p", kept[start]["p"])) for b in ahead]
            cases.append({"skill": "follow", "start": start, "plan": plan, "human": FOLLOW, "blocks": len(plan),
                          "kinds": sorted({name for b in ahead for name in family(b.kind)}),
                          "break_ticks": int(np.median([_dug(kept, b) for b in ahead]))})  # fmt: skip
            last = start
    for warp in warps:
        goal = goals[warp.click]
        start = max(warp.click - WARP_LEAD, 0)
        while start < warp.click and goals[start] != goal:
            start += 1
        if unseen(start) and goal is not None and goal.command == WARP:
            cases.append({"skill": "warp", "start": start, "point": goal.point, "human": warp.land - start})
    walking = [goal is not None and goal.command == GO and "p" in tick and "auto" not in tick
               and not any(event["k"] in ("world", "gap") for event in tick["ev"])
               for goal, tick in zip(goals, kept, strict=True)]  # fmt: skip
    start = 0
    while start < len(kept):
        if not (walking[start] and unseen(start)):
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
    return sorted(cases, key=lambda case: case["start"])


def run(snap: dict, case: dict, policy: Policy, vocab: dict) -> dict | None:
    """The policy sits the case; None if it cannot be sat (no teleport item in hand's reach)."""
    extractor = snap["extractor"]
    kinds = family(case["kind"]) if case["skill"] == "hit" else tuple(case.get("kinds", ()))
    live = Live(policy, vocab, kinds, extractor.entity_range, Decode(), 0)
    live.extractor, live.sequencer = extractor, Fixed(case)
    for line in snap["lead"]:
        live.step(line)
    live.ticks = max(live.ticks, WARM_UP)
    tick = snap["lead"][-1]
    hotbar, item = extractor.state.hotbar, extractor.items.get(WARP_ITEM, -1)
    if case["skill"] == "warp" and (item not in hotbar or vocab.get("commands", BREAK) < WARP):
        return None
    player = Player(np.array(tick["p"], dtype=np.float64), *tick["r"], slot=tick.get("slot", 0))
    sim = Sim(extractor.world, player, kinds, 0.36, case.get("break_ticks", 15),
              hotbar.index(item) if item in hotbar else -1)  # fmt: skip
    action = {"keys": [], "yaw": 0.0, "pitch": 0.0}
    limit = FOLLOW if case["skill"] == "follow" else max(3 * case["human"], 60)
    out = {"skill": case["skill"], "human": case["human"], "done": False, "ticks": limit, "wall": 0}
    first, on = None, 0
    for now in range(limit):
        line = sim.tick(action)
        out["wall"] += "hc" in line
        if case["skill"] == "follow" and now:
            block, walking = live.sequencer.block, action.get("goal", [0])[0] == GO
            out["walking"] = out.get("walking", 0) + walking
            out["on"] = out.get("on", 0) + (not walking and (line.get("look") or {}).get("b") == list(block or ()))
            can = (not walking) and bool(live.seen["aim"][0, 0, 4])
            out["hittable"] = out.get("hittable", 0) + can
            out["attack"] = out.get("attack", 0) + ((not walking) and "attack" in line["km"])
            out["still"] = out.get("still", 0) + (walking and not {"fwd", "back", "left", "right"} & set(line["km"]))
        if case["skill"] == "hit":
            looking = (line.get("look") or {}).get("b") == list(case["block"])
            first = now if first is None and looking else first
            on += looking
            if extractor.world.names[extractor.world.block(*case["block"])] != case["kind"]:
                out |= {"done": True, "ticks": now}
                break
        elif case["skill"] == "warp" and sim.warped:
            away = float(np.linalg.norm(player.pos - case["point"]))
            out |= {"done": away <= LANDED, "ticks": now, "clicked": True, "away": round(away, 1)}
            break
        elif case["skill"] == "go" and np.linalg.norm(player.pos - case["way"][-1]) <= ARRIVED:
            out |= {"done": True, "ticks": now}
            break
        action = live.step(line)
    if case["skill"] == "follow":
        out |= {"mined": sim.broken, "player_mined": case["blocks"], "done": True, "ticks": limit,
                "reached": live.sequencer.at}  # fmt: skip
    if case["skill"] == "hit":
        eye = np.array(tick["p"]) + (0.0, geo.EYE_SNEAKING if tick.get("snk") else geo.EYE, 0.0)
        to = np.array(case["block"]) + 0.5 - eye
        view = geo.direction(np.array(tick["r"][0]), np.array(tick["r"][1]))
        out["angle"] = round(float(np.degrees(np.arccos(np.clip(to @ view / np.linalg.norm(to), -1.0, 1.0)))), 1)
        out |= {"first": first, "human_first": case["human_first"], "on": on, "pane": "pane" in case["kind"]}
    return out


def _session(job: tuple[str, int]) -> list[dict]:
    path, every = job
    torch.set_num_threads(1)
    policy, vocab = _shared["policy"]
    session = Path(path)
    waiting = find_cases(session)
    waiting = [case for skill in SKILLS for case in [c for c in waiting if c["skill"] == skill][::every]]
    waiting.sort(key=lambda case: case["start"])
    if not waiting:
        return []
    base = Extractor(float(load_meta(session).get("sampling", {}).get("entityRadius", 24.0)))
    open_: list[tuple[dict, dict]] = []
    results, pos = [], None
    for index, tick in enumerate(read_ticks(session)):
        base.apply(tick)
        pos = tick.get("p", pos)
        for snap, _ in open_:
            snap["lead"].append(_plain(tick))
        while waiting and waiting[0]["start"] - LEAD <= index:
            case = waiting.pop(0)
            if pos is not None and case["start"] - LEAD == index:
                open_.append(({"extractor": _crop(base, pos), "lead": []}, case))
        for snap, case in [pair for pair in open_ if pair[1]["start"] == index]:
            if "p" in tick and (result := run(snap, case, policy, vocab)) is not None:
                results.append(result | {"session": session.name, "start": case["start"]})
        open_ = [pair for pair in open_ if pair[1]["start"] > index]
        if not waiting and not open_:
            break
    return results


def sit(checkpoint: Path, recordings: Path, every: int = 1, workers: int = 6) -> list[dict]:
    _shared["policy"] = load_policy(checkpoint)
    jobs = [(str(session), every) for session in find_sessions(recordings)]
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        return [result for results in pool.map(_session, jobs, chunksize=1) for result in results]


def marks(results: list[dict]) -> dict[str, dict]:
    """Per skill: how many cases, how many the policy carried out, and its time beside the player's."""
    out: dict[str, dict] = {}
    middle = lambda values: round(float(np.median(values)), 1) if len(values) else None  # noqa: E731
    for skill in SKILLS:
        sat = [r for r in results if r["skill"] == skill]
        if not sat:
            continue
        done = [r for r in sat if r["done"]]
        line = {"cases": len(sat), "done": round(len(done) / len(sat), 3), "ticks": middle([r["ticks"] for r in done]),
                "player_ticks": middle([r["human"] for r in sat])}  # fmt: skip
        if skill == "hit":
            got = [r for r in sat if r["first"] is not None]
            line |= {"on_block": round(len(got) / len(sat), 3), "ticks_to_block": middle([r["first"] for r in got]),
                     "player_ticks_to_block": middle([r["human_first"] for r in sat])}  # fmt: skip
            for name, low, high in (("near", 0, 15), ("aside", 15, 45), ("behind", 45, 181)):  # degrees off at first
                part = [r for r in sat if low <= r["angle"] < high]
                if part:
                    line[f"done_{name}"] = [len(part), round(sum(r["done"] for r in part) / len(part), 3)]
            for name, pane in (("whole", False), ("pane", True)):
                part = [r for r in sat if r["pane"] == pane]
                if part:
                    line[f"done_{name}"] = round(sum(r["done"] for r in part) / len(part), 3)
        if skill == "warp":
            line |= {"clicked": round(sum("clicked" in r for r in sat) / len(sat), 3),
                     "away": middle([r["away"] for r in sat if "away" in r])}  # fmt: skip
        if skill == "follow":
            line = {"cases": len(sat), "mined": round(float(np.mean([r["mined"] for r in sat])), 2),
                    "player_mined": round(float(np.mean([r["player_mined"] for r in sat])), 2),
                    **{key: round(float(np.mean([r.get(key, 0) for r in sat])), 1)
                       for key in ("walking", "still", "hittable", "on", "attack", "reached")}}  # fmt: skip
        if skill == "go":
            line["wall"] = round(float(np.mean([r["wall"] for r in sat])), 1)
        out[skill] = line
    return out
