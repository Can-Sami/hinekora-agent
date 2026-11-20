# hinekora-agent

Trains a policy that plays Hypixel SkyBlock the way its owner does, from sessions
recorded by the Recorder in [hinekora-client](https://github.com/Can-Sami/hinekora-client)
(`docs/recorder.md` there describes the files).

One model does everything that happens in the world: walking, aiming, mining,
using items, reacting to what gets in the way. Code outside the model only
chooses what to go for next. The model is told that goal each tick and outputs
keys, a camera turn and a hotbar slot, 20 times a second.

## Use

```
uv sync
uv run hka extract                          # ~/hinekora-data/recordings -> ~/hinekora-data/features
uv run hka train --out ~/hinekora-data/runs/first
uv run hka serve --run ~/hinekora-data/runs/first --kind tungsten   # then switch Agent on in the game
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
| Label | `labels.py` | Finds every block the player finished mining. The goal of a tick is the next such block within 20 s |
| Featurize | `features.py` | Per tick: own state, hotbar, the goal, crosshair target, a 15x11x15 block grid turned to face the way the player faces, a fan of 77 sight lines, the nearest blocks of the goal's kind, the nearest 16 entities |
| Batch | `dataset.py` | Shared block and item vocabulary; windows of 128 ticks; every seventh minute held out |
| Model | `model.py` | One encoder per input, a 2-layer GRU, heads for 9 keys, hotbar slot, yaw and pitch (21 bins each) over the next 8 ticks |
| Train | `train.py` | Cross-entropy on the player's own inputs; reports how close the first predicted action is |
| Play | `live.py` | Tick lines from the game in, the next tick's input out |

Three rules the features follow:

- **Only what the player could know.** A goal's position is given from the
  tick the block first came into view. Before that the player was searching,
  and the policy sees only the goal's kind.
- **State before, input after.** Row *i* is the state after tick *i* and the
  input of tick *i+1*; a tick's camera turn is already inside its rotation.
- **Human ticks only.** Ticks where a macro was on, a screen was open, or the
  server moved the camera are not trained on.

For 30% of training sequences the goal's position is hidden on purpose, so the
policy also learns to pick a block itself when told only what kind to mine.

## Playing

`hka serve` loads a checkpoint and waits on `127.0.0.1:25599`. The mod's Agent
feature starts a recording and sends each tick line as it is written; the
answer is the input for the next tick:

```
{"keys": ["fwd", "attack"], "slot": 0, "yaw": -1.8, "pitch": 0.4, "goal": [12, 118, -40]}
```

`live.py` runs the same extractor as training on those lines, so there is no
second copy of the features to keep in step. The goal that hindsight gave in
training is picked instead: the nearest block of a wanted kind with an open
side, one in view first, kept until it is gone or 20 s have passed. Keys are
pressed when the policy gives them over half; the turn is drawn from its
predicted bins (`--temperature 0` takes the likeliest). For the first second
nothing is pressed while the chunks arrive. A tick takes about 1 ms.

Only for a world you own. On a public server this is a bot, against the rules
there, and nothing here tries to make it look like anything else.

## Status

Works: extraction, labels for mined blocks, training, offline metrics, and
the loop that plays a checkpoint in the game. How well a checkpoint plays is
not known from the offline numbers; that takes watching it.

Not built yet:

- Goals other than mining a block (entering a mineshaft, opening a corpse, walking to a place).
- Correction rounds (take over when the policy goes wrong, train on the takeovers).
