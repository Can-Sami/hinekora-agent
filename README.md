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
uv run hka serve --run ~/hinekora-data/runs/first     # then switch Agent on in the game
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
| Label | `labels.py` | Every tick is a BREAK or a GO, read from what the player went on to do (below) |
| Featurize | `features.py` | Per tick: own state, hotbar, the command and where its goal is, crosshair target, a 15x11x15 block grid turned to face the way the player faces, a fan of 77 sight lines, the nearest blocks of the goal's kind, the nearest 16 entities |
| Batch | `dataset.py` | Shared block and item vocabulary; windows of 128 ticks; every seventh minute held out |
| Model | `model.py` | One encoder per input, a 2-layer GRU, heads for 9 keys, hotbar slot, yaw and pitch (21 bins each) over the next 8 ticks |
| Train | `train.py` | Cross-entropy on the player's own inputs; reports how close the first predicted action is, per command |
| Plan | `plan.py`, `live.py` | Picks a block, finds a walkable way to a spot it can be mined from, gives GO then BREAK |
| Play | `live.py` | Tick lines from the game in, the next tick's input out |
| Check | `sim.py` | A stand-in for the game: the policy plays from held-out moments of the recordings |

### The two commands

Labels come from hindsight, so nothing is labelled by hand.

- **BREAK**: the ticks before a block breaks during which the player stayed
  within 5 blocks of it (at most 5 s). The goal is the block.
- **GO**: every other tick. The goal is where the player was once they had
  moved 6 blocks from here, or where they were 2 s later if they had not, or
  where they stood when the next BREAK began. A player standing still has a
  goal at their feet, so "stay" is learned from the same command.

When playing, `live.py` gives the same two: GO with a point 6 blocks along the
planned way, BREAK once the block is within 5 blocks and in view.

Two rules the features follow:

- **State before, input after.** Row *i* is the state after tick *i* and the
  input of tick *i+1*; a tick's camera turn is already inside its rotation.
- **Human ticks only.** Ticks where a macro was on, a screen was open, or the
  server moved the camera are not trained on.

## The simulator

`hka sim` takes moments from the held-out minutes, 5 s before the player mined
something, and lets the checkpoint play from there for 20 s: vanilla walking
physics on the recorded world, a view that turns, wanted blocks that break
after 15 ticks of being hit. It prints, per start and on average, the blocks
broken next to what the player broke in the same 20 s, the distance walked,
ticks spent against a wall, and how the camera moved (`turn`, `jitter`,
`flips`) so it can be compared with a hand on a mouse.

It is not the game: every block is a whole cube, nobody else is there, items
do nothing. It shows whether the policy gets to a block and mines it, which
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

On 21 Nov 2026, from 5 hours of recordings, the best checkpoint broke 7.7
blocks in 20 s of simulator against the player's 12.0 in the same 20 s (100
held-out starts). BREAK is the stronger half: once a block is within reach it
is on it in about 5 ticks. GO is the weaker one: given the player's own path
it gets about 60% of the way in the same time and spends much of it against
walls. In the game it has only been tried before these commands existed.

Not built yet:

- Commands other than GO and BREAK (using an item, opening a corpse, entering a mineshaft).
- Slabs, stairs, panes and fences in the planner: it sees whole cubes.
- Correction rounds (take over when the policy goes wrong, train on the takeovers).
