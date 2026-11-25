"""The policy: one small encoder per kind of input, a GRU for memory, one head per output."""

from dataclasses import asdict, dataclass

import torch
from torch import nn

from . import features as f
from .actions import CAMERA_BINS, KEYS, SLOTS
from .dataset import BLOCK_VOCAB, ENT_VOCAB, ITEM_VOCAB
from .labels import VERB


@dataclass(frozen=True)
class Config:
    hidden: int = 256
    layers: int = 2
    horizon: int = 8  # actions predicted per tick; only the first is played, the rest shape the plan
    block_dim: int = 16
    item_dim: int = 8
    dropout: float = 0.1
    far: bool = False  # the goal input also holds where the walk is heading; checkpoints from before have none
    aim: bool = False  # and how far the crosshair is from the block to mine, of its real shape
    # 1: a command is one of GO, BREAK, WARP and the policy works out from the names of things what to hold and
    # what the goal's blocks are. 2: a command is a verb and what it is aimed at, comes with the slot to do it
    # with, and the goal's blocks and the goal's entity are marked; no name is needed to carry one out
    interface: int = 1
    stand: bool = False  # the goal input also holds where to stand to carry the command out

    def to_dict(self) -> dict:
        return asdict(self)


def _mlp(inputs: int, width: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, width), nn.GELU(), nn.Linear(width, outputs), nn.GELU())


class _Set(nn.Module):
    """A variable number of things (entities, blocks) -> one vector, whatever their order."""

    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.each = _mlp(inputs, outputs, outputs)

    def forward(self, things: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        encoded = self.each(things).masked_fill(~mask[..., None], float("-inf"))
        return torch.nan_to_num(encoded.amax(-2), neginf=0.0)


class Policy(nn.Module):
    def __init__(self, config: Config = Config()) -> None:  # noqa: B008
        super().__init__()
        self.config = config
        c = config
        general = self.general = c.interface >= 2
        self.block = nn.Embedding(BLOCK_VOCAB, c.block_dim)
        self.item = nn.Embedding(ITEM_VOCAB, c.item_dim)
        if general:
            self.verb = nn.Embedding(4, 8)
            self.target = nn.Embedding(4, 8)
            self.register_buffer("verb_of", torch.tensor([0, *(VERB[i] for i in sorted(VERB))]), persistent=False)
            self.mark = nn.Parameter(torch.randn(c.block_dim) * 0.1)  # added to a block of the goal's kind
            self.ent_kind = nn.Embedding(ENT_VOCAB, 8)
        else:
            self.goal_type = nn.Embedding(4, 8)
        # the grid's height layers become channels: 2D convolutions over (forward, right) are several
        # times faster than 3D ones here, and height is a short, fixed axis
        layers = f.SHAPES["grid"][0][0]
        self.grid = nn.Sequential(
            nn.Conv2d(layers * c.block_dim, 96, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(96, 96, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(96, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.Flatten(), nn.LazyLinear(128), nn.GELU(),
        )  # fmt: skip
        rays = f.SHAPES["ray_dist"][0][0]
        self.ray = nn.Linear(c.block_dim + 1, 8)
        self.rays = nn.Sequential(nn.GELU(), nn.Flatten(), nn.Linear(rays * 8, 128), nn.GELU())
        self.own = _mlp(f.SELF_DIM + 9 * c.item_dim, 96, 64)
        goal = f.GOAL_DIM * (1 + c.far + c.stand) + f.AIM_DIM * c.aim + c.block_dim + 8
        self.goal = _mlp(goal + (SLOTS + 1) * general, 96, 64)
        self.look = _mlp(f.LOOK_DIM + c.block_dim, 48, 32)
        self.boi = _Set(f.BOI_DIM, 64)
        self.ents = _Set(f.ENT_DIM + 8 if general else f.ENT_DIM_BEFORE, 64)
        widths = (128, 128, 64, 64, 32, 64, 64)
        # each input on the same scale before they meet, or the large ones (grid, rays) drown the goal
        self.norms = nn.ModuleList(nn.LayerNorm(w) for w in widths)
        self.mix = nn.Sequential(nn.Linear(sum(widths), c.hidden), nn.GELU(), nn.Dropout(c.dropout))
        self.memory = nn.GRU(c.hidden, c.hidden, c.layers, batch_first=True)
        sizes = {"keys": len(KEYS), "slot": SLOTS, "yaw": CAMERA_BINS, "pitch": CAMERA_BINS}
        self.heads = nn.ModuleDict({f"to_{name}": nn.Linear(c.hidden, c.horizon * n) for name, n in sizes.items()})

    def encode(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Observations [N, ...] -> [N, hidden]."""
        n = obs["self"].shape[0]
        cells = self.block(obs["grid"].long())  # [N, up, forward, right, dim]
        ray = self.block(obs["ray_kind"].long())
        if self.general:
            cells = cells + obs["grid_goal"][..., None] * self.mark
            ray = ray + obs["ray_goal"][..., None] * self.mark
            command = self.verb(self.verb_of[obs["goal_type"].long()]) + self.target(obs["goal_target"].long())
            slot = [nn.functional.one_hot(obs["goal_slot"].long(), SLOTS + 1).float()]
            ents = torch.cat([obs["ents"], self.ent_kind(obs["ent_kind"].long())], -1)
        else:
            command, slot = self.goal_type(obs["goal_type"].long()), []
            ents = obs["ents"][..., : f.ENT_DIM_BEFORE]
        grid = self.grid(cells.permute(0, 1, 4, 2, 3).flatten(1, 2))
        ray = torch.cat([ray, obs["ray_dist"][..., None]], -1)
        own = torch.cat([obs["self"], self.item(obs["hotbar"].long()).reshape(n, -1)], -1)
        goal = torch.cat([obs["goal"], *([obs["far"]] if self.config.far else []),
                          *([obs["stand"]] if self.config.stand else []),
                          *([obs["aim"]] if self.config.aim else []), self.block(obs["goal_kind"].long()),
                          command, *slot], -1)  # fmt: skip
        look = torch.cat([obs["look"], self.block(obs["look_kind"].long())], -1)
        parts = [grid, self.rays(self.ray(ray)), self.own(own), self.goal(goal), self.look(look),
                 self.boi(obs["boi"], obs["boi_mask"]), self.ents(ents, obs["ent_mask"])]  # fmt: skip
        return self.mix(torch.cat([norm(part) for norm, part in zip(self.norms, parts, strict=True)], -1))

    def forward(self, obs: dict[str, torch.Tensor], memory: torch.Tensor | None = None):
        """obs [B, T, ...] -> logits {keys [B,T,H,9], slot [B,T,H,9], yaw/pitch [B,T,H,21]}, memory."""
        b, t = obs["self"].shape[:2]
        flat = {key: obs[key].reshape(b * t, *obs[key].shape[2:]) for key in f.INPUTS if key in obs}
        now = self.encode(flat).reshape(b, t, -1)
        recalled, memory = self.memory(now, memory)
        out = now + recalled  # reacting to what is in front of it does not have to pass through the memory
        h = self.config.horizon
        return {name[3:]: head(out).reshape(b, t, h, -1) for name, head in self.heads.items()}, memory
