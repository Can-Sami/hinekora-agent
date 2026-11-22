# hinekora-agent

Trains a policy that plays Hypixel SkyBlock the way its owner does, from sessions
recorded by the Recorder in [hinekora-client](https://github.com/Can-Sami/hinekora-client)
(`docs/recorder.md` there describes the files).

The model is the hands, code is the plan. One network knows two commands and
does each the way its owner does:

- **GO** to a point a few blocks away: walk, turn, jump, get round what is in the way.
- **BREAK** a block that is within reach: aim at it, hold the drill on it until it goes.

Code decides which block, plans a way to a place it can be mined from, and
gives the command for each tick. The model answers with keys, a camera turn
and a hotbar slot, 20 times a second.

## Use

```
uv sync
uv run hka extract                          # ~/hinekora-data/recordings -> ~/hinekora-data/features
uv run hka train --out ~/hinekora-data/runs/first
uv run hka sim --run ~/hinekora-data/runs/first       # the checkpoint plays the simulator
uv run hka exam --run ~/hinekora-data/runs/first      # one exam per skill, beside the player
uv run hka serve --run ~/hinekora-data/runs/first     # then switch Agent on in the game
uv run python -m hinekora_agent.rl snapshot --out ~/hinekora-data/snapshots   # starts to play without the recordings
uv run pytest
```

`extract` skips sessions it has already done, so run it again after playing.
`train --overfit 8` trains and tests on eight windows; it only shows that the
pipeline is wired correctly.

Recordings, features and checkpoints stay under `~/hinekora-data`. Nothing
recorded belongs in this repository: sessions contain other players' names and chat.

## How it works

| Step | File | What it does |
|---|---|---|
| Read | `session.py`, `world.py` | Ticks in order; the world rebuilt from `chunk` and `blk` events, so any block at any tick is known |
| Label | `labels.py` | Every tick is a BREAK, a WARP or a GO, read from what the player went on to do (below) |
| Featurize | `features.py` | Per tick: own state, hotbar, the command and where its goal is, crosshair target, a 15x11x15 block grid turned to face the way the player faces, a fan of 77 sight lines, the nearest blocks of the goal's kind, the nearest 16 entities |
| Batch | `dataset.py` | Shared block and item vocabulary; windows of 128 ticks; every seventh minute held out |
| Model | `model.py` | One encoder per input, a 2-layer GRU, heads for 9 keys, hotbar slot, yaw and pitch (21 bins each) over the next 8 ticks |
| Train | `train.py` | Cross-entropy on the player's own inputs; reports how close the first predicted action is, per command |
| Plan | `plan.py`, `live.py` | Picks a block, finds a walkable way to a spot it can be mined from, gives GO (or WARP down a long open stretch), then BREAK |
| Play | `live.py` | Tick lines from the game in, the next tick's input out |
| Check | `sim.py` | A stand-in for the game: the policy plays from held-out moments of the recordings |

### The three commands

Labels come from hindsight, so nothing is labelled by hand.

- **BREAK**: the ticks before a block breaks during which the player stayed
  within 5 blocks of it (at most 5 s). The goal is the block.
- **WARP**: the 20 ticks before a click of the Aspect of the Void that moved
  the player, and the wait for the server. The goal is where they landed.
- **GO**: every other tick. The goal is where the player was once they had
  moved 6 blocks from here, or where they were 2 s later if they had not, or
  where they stood when the next BREAK began. A player standing still has a
  goal at their feet, so "stay" is learned from the same command.

When playing, `live.py` gives the same three: GO with the furthest point of
the planned way, up to 6 blocks on, that can be walked to in a straight line;
WARP, with the item on the hotbar and 14 steps of way left, to the furthest
point 6 to 10 blocks off with an open line to it; BREAK once the block is
within 5 blocks and in view. With nothing to mine in sight it heads for a
destination if it has one.

`hka train --free` is the other way to teleport: no WARP command, the policy
is given the carrot and where the walk is heading 20 blocks on, and clicking
is its own call. Trained that way it walked and never clicked.

Two rules the features follow:

- **State before, input after.** Row *i* is the state after tick *i* and the
  input of tick *i+1*; a tick's camera turn is already inside its rotation.
- **Human ticks only.** Ticks where a macro was on, a screen was open, or the
  server moved the camera are not trained on.

## The simulator

`hka sim` takes moments from the held-out minutes, 5 s before the player mined
something, and lets the checkpoint play from there for 20 s: vanilla walking
physics on the recorded world, a view that turns, wanted blocks that break
after as many ticks of being hit as the player's own took at that moment (10 in a mineshaft
with a good drill, over 20 on tungsten). It prints, per start and on average, the blocks
broken next to what the player broke in the same 20 s, the distance walked,
ticks spent against a wall, and how the camera moved (`turn`, `jitter`,
`flips`) so it can be compared with a hand on a mouse.

`hka sim --travel 15` is the other benchmark: from where the next block the
player mined was at least 15 blocks away, with the player's own route as the
guide and nothing to mine on the way, does it get there, and how fast.

It is not the game: nobody else is there and no item but the Aspect of the Void
does anything. Blocks stand as high as their shape says (a layer of snow, a
lower slab; stairs as their lower step) and are whole cubes otherwise, except to the
crosshair: a pane is as thin as in the game, so aiming beside it hits what is behind it
(on recorded ticks the simulated crosshair names the same block as the game 95% of the time). It shows whether the policy gets to a block and mines it, which
offline accuracy cannot. What it cannot show is still only known from the game.

## Playing

`hka serve` loads a checkpoint and waits on `127.0.0.1:25599`. The mod's Agent
feature starts a recording and sends each tick line as it is written; the
answer is the input for the next tick:

```
{"keys": ["fwd", "attack"], "slot": 0, "yaw": -1.8, "pitch": 0.4, "goal": [2, 12.5, 118.5, -39.5]}
```

`live.py` runs the same extractor as training on those lines, so there is no
second copy of the features to keep in step. What to mine comes from the
Agent's **Mine** setting in the game (`--kind` if the game does not say). For
the first second nothing is pressed while the chunks arrive. A tick takes
about 1 ms.

Only for a world you own. On a public server this is a bot, against the rules
there, and nothing here tries to make it look like anything else.

## Status

Works: labels, extraction, training, the planner and sequencer, the simulator,
and the loop that plays a checkpoint in the game.

On 22 Nov 2026, from 10 hours of recordings (182 held-out starts, 20 s each):

| | Player | Policy |
|---|---|---|
| Blocks mined | 20.4 | 8.3 to 9.0 trained on the recordings alone, 9.8 after a round of teaching |
| Got to a block 15+ blocks away | always, in 6 s | 74% walking, 61% when asked to teleport |

The numbers moved as the measuring was put right, so none from before this date compare:

- **Panes are thin.** To the simulator's crosshair every block was a whole cube; the policy missed panes
  in the game and scored as if it had not. On recorded ticks the simulated crosshair now names the game's
  block 95% of the time.
- **Blocks break as fast as the player's did** at that moment, not in 15 ticks whatever they are.
- **Sneaking lowers the eye.** The simulator cast the crosshair from standing height while the policy,
  like the player, mines sneaking: six degrees off at three blocks.
- **Three blocks in ten were not counted.** The server takes a block away a few ticks after its last
  hit and the player is on the next one by then; the labels only saw a block go under the crosshair.
  The player's 14 blocks were 20, and a quarter of the BREAK ticks pointed at the wrong block.

### One exam per skill (`hka exam`)

`hka sim` takes every skill and the planner at once, so a low number does not say which is short.
`hka exam --run DIR` gives the policy one command the player once carried out, in the minutes
training never saw, from the player's own position and view, and times it beside the player:

| Exam | What is asked | Policy (22 Nov, after teaching) | Player |
|---|---|---|---|
| hit | BREAK a block from the tick it came within reach | 91% go, in 13 ticks; panes 87% | all, in 13 |
| go | GO along 10 blocks of the player's own way | 82% arrive | all |
| warp | WARP to where the player's teleport landed | 99% click, 35% land within 3 blocks | all |
| follow | 20 s of the player's own blocks in their order, no going back to their state between | 5.7 blocks | 20.0 |

One block at a time, from where the player stood and looked, the policy mines nearly as the
player does, from any angle (90% with the block over 45 degrees to one side). Left to carry on
from where it put itself, with the player's own plan, it gets a third of the blocks: for four
mining ticks in ten the block cannot be hit from where it stands, and for half the rest the
crosshair is not on it. So the planner is not what is short, and neither is a skill taken by
itself: what is short is every skill from the policy's own states, and standing where the
block can be hit, which the player does without it ever being a command.

Teleporting is short by itself: the policy clicks after 7 ticks where the player takes 18,
before it has aimed. One tick in 26 of the recordings is a teleport.

### Teaching (`python -m hinekora_agent.rl`)

Trained on recordings alone the policy sits, for a quarter of its ticks, a few degrees off a block it
could hit: a spot the player never stayed in, so nothing in the recordings says how to leave it.
`rl snapshot` turns the starts into files with the blocks around the player and nothing that names
anyone, so they can be played on another machine, 180 tries in half a minute on 22 cores.
`rl improve --teach 0.6` plays them, and on every tick the policy was off a block it could hit, the
input to learn is a turn towards the part of it that shows; those ticks are learnt together with the
recordings. One round took it from 9.0 to 10.3 blocks (9.8 on the full simulator); more rounds added nothing.

Without `--teach` the same command is reinforcement: several tries per start with drawn inputs, each
tick weighted by the blocks that followed against the other tries. It made the policy worse every
round it ran (9.0 to 7.9 in two), with or without a floor under which a tick is not learnt from:
what follows a tick says more about where that try was than about the input on it.

Things tried that did not help: hiding the policy's own motion, the carrot's distance, sampling
the camera turn (it shakes; `--camera flow` flicks like the recordings but mines a quarter less),
a vocabulary entry per block shape, twice the width (`--hidden 512`), twice the weight on key
changes, and reinforcement as above. The `aim` input (the degrees from the crosshair to the part of
the block that can be hit; `--no-aim` leaves it out) adds little by itself, and is what teaching uses.

Not built yet:

- The destination when playing: it should come from the mod's path guide (`wp` events).
- Commands for opening a corpse or entering a mineshaft.
- Block shapes in the planner: it plans over whole cubes.
- Correction rounds (take over when the policy goes wrong, train on the takeovers).
