# hinekora-agent

Trains a policy that plays Hypixel SkyBlock the way its owner does, from sessions
recorded by the Recorder in [hinekora-client](https://github.com/Can-Sami/hinekora-client)
(`docs/recorder.md` there describes the files).

The model is the hands, code is the plan. One network knows five commands and
does each the way its owner does:

- **GO** to a point a few blocks away: walk, turn, jump, get round what is in the way.
- **BREAK** a block that is within reach: aim at it, hold the tool on it until it goes.
- **WARP** to a place some blocks off with an item that teleports (the Aspect of the Void, of the End).
- **ATTACK** a mob: close in, put the crosshair on it, click.
- **USE** the item in a hotbar slot: at a block, at a mob, or at nothing (an ability, a menu item).

Code decides which block or mob, plans a way to a place it can be reached from, and
gives the command for each tick: what to do, what to do it to, which hotbar slot to do it
with and, for a block, where to stand. The model answers with keys, a camera turn and a
hotbar slot, 20 times a second.

A command needs no names. The blocks of the kind to break are marked, so is the mob to hit, and
the slot is a number; in half the training windows the names of blocks, items and entities are taken
away, so the policy learns to carry a command out by what is solid, what is marked and which slot,
and plays where every name is new: another ore, a tree, another tool (below, "Without names").

## Use

```
uv sync
uv run hka extract --workers 6              # ~/hinekora-data/recordings -> ~/hinekora-data/features
uv run hka train --out ~/hinekora-data/runs/first --stand --settle 10 --cache ~/hinekora-data/cache
uv run hka sim --run ~/hinekora-data/runs/first       # the checkpoint plays the simulator
uv run hka exam --run ~/hinekora-data/runs/first      # one exam per skill, beside the player
uv run hka serve --run ~/hinekora-data/runs/first     # then switch Agent on in the game
uv run hka serve --run ~/hinekora-data/runs/first --mob zombie   # kill these instead of mining
uv run python -m hinekora_agent.rl snapshot --out ~/hinekora-data/snapshots   # starts to play without the recordings
uv run pytest
```

`extract` skips sessions it has already done, so run it again after playing.
`train --overfit 8` trains and tests on eight windows; it only shows that the
pipeline is wired correctly. `train --interface 1` trains the policy as it was before
25 Nov 2026 (three commands, names needed), to compare with.

Recordings, features and checkpoints stay under `~/hinekora-data`. Nothing
recorded belongs in this repository: sessions contain other players' names and chat.

On a 16 GB machine: ten hours of play are 3 GB of arrays. `--cache DIR` keeps them as files
that are read as needed (the same numbers come out, to the last digit); without it a training
holds 7 GB. Every process that imports torch reserves 1.4 GB on Windows, so `hka exam --workers`
above 6 beside a training runs out of memory before it runs out of cores.

## How it works

| Step | File | What it does |
|---|---|---|
| Read | `session.py`, `world.py` | Ticks in order; the world rebuilt from `chunk` and `blk` events, so any block at any tick is known |
| Label | `labels.py` | Every tick is a BREAK, a WARP, an ATTACK, a USE or a GO, read from what the player went on to do (below) |
| Featurize | `features.py` | Per tick: own state, hotbar, the command (what, at what, with which slot, from where) and where its goal is, crosshair target, a 15x11x15 block grid turned to face the way the player faces, a fan of 77 sight lines, the nearest blocks of the goal's kind, the nearest 16 entities with their kind and which one is the goal |
| Batch | `dataset.py` | Shared block, item and entity vocabulary; windows of 128 ticks; every seventh minute held out; names hidden in half the windows |
| Model | `model.py` | One encoder per input, a 2-layer GRU, heads for 9 keys, hotbar slot, yaw and pitch (21 bins each) over the next 8 ticks. 1.5 M weights |
| Train | `train.py` | Cross-entropy on the player's own inputs; reports how close the first predicted action is, per command, with names and without |
| Plan | `plan.py`, `live.py` | Picks a block or a mob, finds a walkable way to a spot it can be reached from, gives GO (or WARP down a long open stretch), then BREAK or ATTACK |
| Play | `live.py` | Tick lines from the game in, the next tick's input out; helps the aim and the walk when they stall (below, "Helping hands") |
| Check | `sim.py`, `exam.py` | A stand-in for the game: the policy plays from held-out moments of the recordings |

### The commands

Labels come from hindsight, so nothing is labelled by hand.

- **BREAK**: the ticks before a block breaks during which the player stayed
  within 5 blocks of it (at most 5 s). The goal is the block; the slot is the one it was
  mined with; the place to stand is where the player stood on its last hit.
- **WARP**: the 20 ticks before a right-click that moved the player over 3 blocks in one tick, and
  the wait for the server. The goal is where they landed. Which items teleport is read off the
  session, not off a name: one whose clicks did that three times, on a fifth of its clicks or
  more, is one (the two Aspects are without being proven).
- **ATTACK**: from 20 ticks before the first click on a mob to the last click on it, clicks no more
  than 30 ticks apart. A click begins with the crosshair on the mob: the button held down while the
  view sweeps over one is mining, not a hit. Players and name tags are not mobs. The goal is the
  mob, wherever it is each tick.
- **USE**: the 10 ticks before a right-click that is not a teleport, with the slot the item was in.
  At a block (a chest, a lever) or an entity (an NPC) the goal is that; at nothing, the command is
  only the slot.
- **GO**: every other tick. The goal is where the player was once they had
  moved 6 blocks from here, or where they were 2 s later if they had not, or
  where they stood when the next BREAK began. A player standing still has a
  goal at their feet, so "stay" is learned from the same command.

To the model a command is a verb (go, hit, use) and what it is aimed at (a point, a block, an
entity, nothing): BREAK and ATTACK are the same verb at two kinds of thing, so are WARP and USE,
and what one learns the other has.

`hka train --settle 10` changes one thing in GO: a tick after which the player did not move for
10 ticks has the goal "stay here", whatever the carrot says. The carrot looks two seconds ahead,
so a player who looks round for a second and then walks has a goal six blocks off while standing
still: on a third of the recorded ticks with a goal over a block away, no key to move is down.

When playing, `live.py` gives the same commands: GO with the furthest point of
the planned way, up to 6 blocks on, that can be walked to in a straight line;
WARP, with the item on the hotbar and 14 steps of way left, to the furthest
point with an open line to it from 6 blocks off to as far as the item carries (12 for the Aspect
of the Void, 8 for that of the End, as the recordings of each show); BREAK once the block is
within reach and some of it is in view; ATTACK once a wanted mob is within 6 blocks with
nothing between. With nothing to mine in sight it heads for a
destination if it has one, or for the nearest wanted mob.

`hka train --free` is the other way to teleport: no WARP command, the policy
is given the carrot and where the walk is heading 20 blocks on, and clicking
is its own call. Trained that way it walked and never clicked.

Two rules the features follow:

- **State before, input after.** Row *i* is the state after tick *i* and the
  input of tick *i+1*; a tick's camera turn is already inside its rotation.
- **Human ticks only.** Ticks where a macro was on, a screen was open, or the
  server moved the camera are not trained on.

**Sprint is not learnt.** The game can hold it ("Sprint: Toggle"), and players who play that way
never touch the key, so there is nothing of them in it to copy: the key has no part in the loss,
whether the player is sprinting is not shown to the policy, and at play the key is always down
(`HKA_SPRINT=0` leaves it up). `hka train --learn-sprint` trains it as before 28 Nov 2026.

**Several players.** `hka train --features A --features B` learns from two folders of sessions
together, each extracted from its own recordings (`hka extract --recordings ... --features ...`).

### Without names

What the first interface took from names, the second is told or shown:

| The policy needs to know | Interface 1 | Interface 2 |
|---|---|---|
| which blocks are the goal's | the block's id, learnt per id | a mark on every such block of the grid and the sight lines |
| which item to hold | the item's id on the hotbar | the slot, in the command |
| what a block it has no entry for is | one "?" for all of them | its archetype: solid, half (slab, stairs), thin, pane, snow, liquid, fence |
| which entity to hit | nothing | a mark on it, and its kind |

In half the training windows (`--hide 0.5`) names are hidden: every block, or a random half of
them, becomes its archetype; as often every item and every kind of entity becomes "?". The marks
are made before the names go, so they stay true. `HKA_STRESS=blocks,items,ents` plays that way in
`hka sim` and `hka exam`, to measure it.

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

It is not the game: nobody else is there, no mob moves, and no item but the two that teleport
does anything. Blocks stand as high as their shape says (a layer of snow, a
lower slab; stairs as their lower step) and are whole cubes otherwise, except to the
crosshair: a pane is as thin as in the game, so aiming beside it hits what is behind it
(on recorded ticks the simulated crosshair names the same block as the game 95% of the time). It shows whether the policy gets to a block and mines it, which
offline accuracy cannot. What it cannot show is still only known from the game.

Two things about it that the numbers below should be read with:

- Only blocks of the first block's kind break (every colour and shape of a gemstone counts as
  one kind). The player, in the same 20 s, mined whatever they liked; where they went on to
  another ore, the policy has nothing left to mine for the rest of the try. A tenth of all
  ticks go that way, so the player's 20 blocks are not all there to be had.
- The Aspect of the Void carries 12 blocks, as the 1543 recorded ones do (11.7 in the middle). It
  was 10 until 25 Nov 2026, and every simulated teleport fell two blocks short. The Aspect of the
  End carries 8 (7.9 in the middle of 658 recorded).

## Playing

`hka serve` loads a checkpoint and waits on `127.0.0.1:25599`. The mod's Agent
feature starts a recording and sends each tick line as it is written; the
answer is the input for the next tick:

```
{"keys": ["fwd", "attack"], "slot": 0, "yaw": -1.8, "pitch": 0.4, "goal": [2, 12.5, 118.5, -39.5]}
```

`live.py` runs the same extractor as training on those lines, so there is no
second copy of the features to keep in step. What to go for comes from the Agent's settings in the
game, in its first line: **Mine** (a kind it knows by name, or any blocks picked there, or nothing),
**Kill** (kinds of mob, as the recorder's `t` names them) and the hotbar slots of the tool and the
weapon. `--kind` and `--mob` are for a game that does not say. With no slot given, the first drill,
pickaxe or axe on the hotbar is the tool and the first sword the weapon. For the first second
nothing is pressed while the chunks arrive.

A tick takes about 5 ms on the Windows laptop (1 on the Mac) and a tick that plans up to 32. The game
gives up at 100. Planning took up to 50, and 110 with every core busy on something else, until the
places to mine from were looked at nearest first and the search for ways kept to the box it is in.

Only for a world you own. On a public server this is a bot, against the rules
there, and nothing here tries to make it look like anything else.

### Helping hands

Left alone, the policy loses most of its time in two places, and both are the same thing: an
input the player would have made a moment later, which the policy, a little off where the player
ever was, never makes.

- **The aim.** For four ticks in ten it has a block it could hit and the crosshair a degree or two
  off it: its expected turn is too small to count as a turn, so nothing moves. `--assist DEG`
  (`Decode.assist`): with the command's block or mob in reach of a click, the crosshair off it by no
  more than `DEG` and still off after `--patience` ticks, the turn is 0.6 of the way to the part of
  it that shows. From then to the end of that block the crosshair is kept on it: the policy's own
  turn goes through as far as it leaves the crosshair on the block (all of it, half of it or none),
  and the feet stay. Left to itself its next small turn took it off again, and a block that takes
  three ticks then never went. It works on whatever a command can be aimed at, block or mob.
- **The walk.** Sent a block or two to the next place to stand, it stands, drill held, as the
  player did for a moment before each one. `--nudge TICKS`: told to GO over a block away and not
  moved for that long, forward goes down and the view turns to the goal; against a wall it jumps.
- **The slot.** `--take TICKS`: the command names a slot, another has been in hand for that long,
  and the slot is taken.

As it plays: `--assist 30 --patience 1 --nudge 8 --take 4`. `--alone` is none of them.

The part of the block to aim at is chosen for holding on to: one with the parts around it in view
too if there is one (not the sliver nearest the crosshair), and looked at finely, a step every
fiftieth of a block, since an eighth of a block lets a line through that clips the block beside it.

`--gate DEG` holds a teleport's click back while the landing is more than that to one side. The
player clicks within 5 degrees of it 19 times in 20; the policy clicks before it has turned. It is
off: held to 5 degrees the policy lands no nearer where the player did (30% within 3 blocks against
32%) and one time in seven never clicks. Where a teleport lands is the tilt and what is in the way,
not the turn.

These are code, not learning, and they are the same rule the teaching below trains in. They are
kept apart from the policy and each can be turned off (`0`), so what the policy does by itself can
always be measured.

## Status

Works: labels, extraction, training, the planner and sequencer, the simulator,
and the loop that plays a checkpoint in the game. Not tried in the game: ATTACK and USE
(their labels, features and commands are in; the recordings hold 11 minutes of fighting,
and the simulator has no mobs to measure it on).

On 25 Nov 2026, from 10.8 hours of recordings, nearly all of them one drill in the Glacite Tunnels
and mineshafts (182 held-out starts, 20 s each; the player mined 20.4 blocks):

| Blocks mined in 20 s | The policy by itself (`--alone`) | With the helping hands, as it plays | The aim helped from any angle, at once (`--assist 180 --patience 0`) |
|---|---|---|---|
| interface 1, as on 22 Nov (no teaching) | 8.7 | 14.2 | |
| interface 2 (`--stand`) | 8.3 | 13.8 | 15.7 |
| interface 2 (`--stand --settle 10`) | 8.2 | 14.1 | 15.8 |
| the same with `--deal 0.5` | 7.5 | 14.3 | 16.6 |
| that, after one round of teaching: the run to play (`runs/general`) | 8.5 | 15.2 | 16.6 |

Each number is within half a block of itself on another draw (0.7 for the last column). On 22 Nov
the best was 9.8, after a round of teaching.

What moved it, in the order it was found:

- **The last degree of the aim.** Tick by tick, a policy that mined 9 of the player's 36 blocks spent
  a minute a degree off a block it could hit, its turn 0.0. Counted over the tries: 41% of all ticks
  with a block to hit and the crosshair off it, three quarters of those within 12 degrees. Helping
  the aim (above) is where the five blocks come from.
- **The part of the block that is aimed at.** The nearest part in view was often a sliver, and the
  check for "in view" let lines through the corner of the block beside. A part with more of the block
  showing round it, looked at finely, took one try from 9 blocks to 22 before any other help.
- **The planner looked from standing height.** The policy mines sneaking, a third of a block lower: at
  the end of the way planned for it, the block in reach and half in view, it was not told BREAK for
  ten seconds. BREAK now begins when the middle of the block or of any face of it is in view from the
  eye as it is, and a place to mine from has to see the block both standing and sneaking.
- **A block nothing of which can be hit** from where the policy has put itself is given up after 25
  ticks, not 60.
- **Teaching still helps**, a block (below), on top of hands that do at play time what it trains in.

How the view moves, over the same 20 s (degrees a tick; the player's own next 20 s from each start):

| | Player | Policy by itself | With the helping hands | Aim helped from any angle |
|---|---|---|---|---|
| turn, on average | 2.6 | 1.7 | 2.5 | 2.8 |
| turn with a block to get on to | 4.1 | 3.1 | 5.5 | 7.4 |
| the fastest turn in a hundred | 29 | 21 | 26 | 36 |
| ticks with no turn at all | 43% | 36% | 32% | 32% |
| ticks with a turn under a degree | 18% | 33% | 29% | 29% |
| change of turn from tick to tick | 1.5 | 1.0 | 1.5 | 2.1 |
| ticks the turn changes side | 3% | 8% | 6% | 5% |
| on the block: ticks with no turn | 52% | 43% | 48% | 49% |
| on the block: ticks with a step | 10% | 9% | 3% | 1% |

By itself the policy turns less than the player and dithers more. Helped as it plays, it turns as
much as the player, and on a block nearly as often; what it does not do is step while it is on one,
and it still makes more turns of under a degree than a hand does. Helped from any angle it gets on
to a block nearly twice as fast as the player and jerks more doing it, for one block and a half
more: that is why the default stops at 30 degrees and gives the policy the first tick.

What did not: the interface by itself, the place to stand, `--settle`, `--deal`. In this simulator
and on this data the four policies above are the same policy, by themselves and helped. What the
second interface buys is below: it is the same policy where the names, the tool's slot and the kind
of block are not the ones it was recorded with.

Without names (`HKA_STRESS=blocks,items,ents`: every block its archetype, every item and entity "?"),
one exam per skill, half the cases:

| | Interface 1 | Interface 1, names hidden | Interface 2 | Interface 2, names hidden |
|---|---|---|---|---|
| hit: the block goes | 85% | 77% | 86% | 89% |
| hit, panes | 79% | 62% | 78% | 83% |
| hit, tungsten / umber / glacite | 90 / 95 / 83% | 67 / 67 / 60% | 98 / 97 / 91% | 92 / 80 / 93% |
| warp: clicks | 100% | 48% | 99% | 100% |
| warp: lands within 3 blocks | 25% | 18% | 32% | 34% |
| use: clicks with the slot asked for | (no such command) | | 91% | 92% |

The first interface finds the teleport item by its name: with the name gone it clicks half the
time. The second is told the slot, and loses nothing.

The whole loop the same way (182 starts, blocks in 20 s):

| | Names | Names hidden | Names hidden and every item three slots on |
|---|---|---|---|
| interface 1 by itself | 8.7 | 4.8 | |
| interface 2 by itself | 8.3 | 8.5 | |
| interface 2 with the helping hands | 14.1 | 13.7 | |
| `--deal 0.5`, with the helping hands | 14.3 | | 14.6 |
| the run to play, with the helping hands | 15.2 | | 15.3 |

**A kind of block it was never told to break.** Two policies trained without one BREAK tick on
tungsten, umber or glacite (`--without`; they are still there to walk past) and examined on those:

| hit: the block goes | Trained on them | Never, interface 1 | Never, interface 2 | Never, with the helping hands |
|---|---|---|---|---|
| tungsten | 90 to 98% | 59% | 50% | 96 to 100% |
| umber | 95 to 97% | 66% | 56% | 100% |
| glacite | 83 to 91% | 58% | 73% | 100% |

It is not the names: the second interface needs none and does no better by itself. Those blocks
take twice as long as a gemstone (over 20 ticks against 10), and a policy that has only ever mined
ten-tick blocks lets go at ten: how long to hold on is learnt with the kind of block, not read off
the cracks in it. Holding the aim on a block it has slipped off is what the helping hand does, so
helped, a new kind of block is mined as the old ones are.

**Less recording.** The same run on the first quarter and the first half of the windows:

| Recording learnt from | Held-out loss | Blocks in 20 s by itself | With the helping hands |
|---|---|---|---|
| the first quarter (2.5 h) | 3.05 | 7.0 | 14.0 |
| the first half (5 h) | 2.78 | | 14.5 |
| all of it (10 h) | 2.67 | 8.3 | 14.0 |

More of the same recording makes the policy a little better by itself and no better helped: what the
last seven hours taught it is what the helping hands do anyway. More mining in the tunnels is not
what is missing; play of other kinds is (other tools, mobs, blocks that take longer).

**The tool in another slot.** The recordings have the drill in the first slot for ten hours, so "the
slot of the command" is learnt as that slot. Played with every item three slots on
(`HKA_STRESS=slots`), a policy trained on the hotbar as recorded holds the wrong thing: hit 86% to
61%, use 88% to 17%, 14.1 blocks to 11.7 helped. `--deal 0.5` (the default) deals the hotbar out
again in half the training windows, every slot shown, asked for and taken moving with its item:
hit is then 84% as recorded and 84% moved, use 100% as recorded and 71% moved (42% where it has to
change slot). `--take` makes up the rest, and holds the click back until the slot is in hand: use
is then 100% moved or not, and the whole loop mines 14.6 blocks with every name hidden and every
item moved, against 14.3 as recorded.

The skills one at a time, the policy by itself, every case (22 Nov's numbers were after teaching):

| Exam | Interface 1 | Interface 2 (`--stand`) | Interface 2 (`--stand --settle 10`) | Player |
|---|---|---|---|---|
| hit | 85% go, in 14 ticks; panes 79% | 86%, in 13; panes 79% | 85%, in 13; panes 80% | all, in 13 |
| go | 82% arrive | 81% | 84% | all |
| warp | 100% click, 29% land within 3 blocks | 99%, 33% | 100%, 36% | all |
| use | | 91% click with the slot asked for (90% when another was held) | 90% (88%) | all |
| follow | 5.3 blocks | 5.5 | 5.4 | 21.0 |
| reach | 6.1 blocks | 5.9 | 5.9 | 21.0 |

The run to play as it plays, helping hands on (half the cases):

| Exam | As recorded | Every name hidden, every item three slots on |
|---|---|---|
| hit | 96% go, in 13 ticks; panes 96% | 97%; panes 96% |
| go | 89% arrive | |
| warp | 100% click, 37% land within 3 blocks | 100%, 31% |
| use | 100% click with the slot asked for | 100% |

Teleporting is short by itself: the policy clicks after 7 ticks where the player takes 18,
before it has aimed. One tick in 26 of the recordings is a teleport. Holding the click until it
has turned (`--gate 5`) does not land it nearer.

### One exam per skill (`hka exam`)

`hka sim` takes every skill and the planner at once, so a low number does not say which is short.
`hka exam --run DIR` gives the policy one command the player once carried out, in the minutes
training never saw, from the player's own position and view, and times it beside the player:

| Exam | What is asked |
|---|---|
| hit | BREAK a block from the tick it came within reach |
| go | GO along 10 blocks of the player's own way |
| warp | WARP to where the player's teleport landed |
| use | USE the item in a slot, at nothing: does it take that slot and click |
| follow | 20 s of the player's own blocks in their order, no going back to their state between; GO to where they stood, BREAK from there |
| reach | the same, BREAK from the moment each block is within reach, as the labels have it |

`HKA_SKILLS=hit,warp` sits only those. One block at a time, from where the player stood and looked,
the policy mines nearly as the player does, from any angle. `follow` and `reach` are harsher than
playing is: the plan is the player's, made for the player's own positions, and a block that cannot
be hit from where the policy has put itself stays the goal for four seconds, where the planner
would have taken another.

### Teaching (`python -m hinekora_agent.rl`)

Trained on recordings alone the policy sits, for a quarter of its ticks, a few degrees off a block it
could hit: a spot the player never stayed in, so nothing in the recordings says how to leave it.
`rl snapshot` turns the starts into files with the blocks around the player and nothing that names
anyone, so they can be played on another machine, 180 tries in half a minute on 22 cores.
`rl improve --teach 0.6` plays them, and on every tick the policy was off a block it could hit, the
input to learn is a turn towards the part of it that shows; those ticks are learnt together with the
recordings. One round took it from 9.0 to 10.3 blocks (9.8 on the full simulator); more rounds added nothing.
On 25 Nov, with the helping hands doing at play time what the teaching trains in, one round still took
the run to play from 14.3 to 15.1 blocks helped (7.5 to 8.5 by itself), and added nothing where the aim
is helped from any angle. The tries it learns from are played `--alone`: the ticks it stalls on are
the ones to teach.

Without `--teach` the same command is reinforcement: several tries per start with drawn inputs, each
tick weighted by the blocks that followed against the other tries. It made the policy worse every
round it ran (9.0 to 7.9 in two), with or without a floor under which a tick is not learnt from:
what follows a tick says more about where that try was than about the input on it.

Things tried that did not help: hiding the policy's own motion, the carrot's distance, sampling
the camera turn (it shakes; `--camera flow` flicks like the recordings but mines a quarter less),
a vocabulary entry per block shape, twice the width (`--hidden 512`), twice the weight on key
changes, and reinforcement as above. The `aim` input (the degrees from the crosshair to the part of
the block that can be hit; `--no-aim` leaves it out) adds little by itself, and is what teaching
and the aim's helping hand use.

Not built yet:

- The destination when playing: it should come from the mod's path guide (`wp` events).
- A simulator with mobs in it, to measure ATTACK on.
- Commands for opening a corpse or entering a mineshaft: both are a USE at a block or an entity now,
  and nothing plans them.
- Block shapes in the planner: it plans over whole cubes.
- Correction rounds (take over when the policy goes wrong, train on the takeovers).
- Screens: one recorded tick in seven has one open (2507 clicks in them) and nothing is learnt
  from those. They are for code, as the mod's own macros are.
