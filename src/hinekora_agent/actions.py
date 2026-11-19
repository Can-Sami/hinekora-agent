"""What the policy outputs each tick, and how the camera turn is binned."""

import numpy as np

KEYS = ("fwd", "back", "left", "right", "jump", "sneak", "sprint", "attack", "use")
SLOTS = 9
CAMERA_BINS = 21
YAW_MAX = 60.0  # degrees a tick; the 99.9th percentile of recorded play is 48
PITCH_MAX = 30.0
MU = 10.0  # finer bins near zero, where aiming happens


def bin_centres(limit: float) -> np.ndarray:
    u = np.linspace(-1.0, 1.0, CAMERA_BINS)
    return np.sign(u) * limit * ((1.0 + MU) ** np.abs(u) - 1.0) / MU


def to_bin(degrees: np.ndarray, limit: float) -> np.ndarray:
    centres = bin_centres(limit)
    clipped = np.clip(np.asarray(degrees, dtype=np.float32), -limit, limit)
    return np.abs(clipped[..., None] - centres).argmin(-1).astype(np.int64)


def from_bin(index: np.ndarray, limit: float) -> np.ndarray:
    return bin_centres(limit)[index]
