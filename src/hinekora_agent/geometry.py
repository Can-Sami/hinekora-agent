"""Minecraft angles and the player's own frame (right, up, forward)."""

import numpy as np

EYE = 1.62
EYE_SNEAKING = 1.27


def to_ego(delta: np.ndarray, yaw: float) -> np.ndarray:
    """World offsets [..., 3] (x, y, z) -> (right, up, forward) for a player facing `yaw` degrees."""
    a = np.radians(yaw)
    sin, cos = np.sin(a), np.cos(a)
    x, y, z = delta[..., 0], delta[..., 1], delta[..., 2]
    return np.stack([-cos * x - sin * z, y, -sin * x + cos * z], axis=-1)


def direction(yaw: np.ndarray, pitch: np.ndarray) -> np.ndarray:
    """Unit view vectors [..., 3]; yaw 0 looks along +z, pitch 90 looks down."""
    yaw, pitch = np.radians(yaw), np.radians(pitch)
    return np.stack([-np.sin(yaw) * np.cos(pitch), -np.sin(pitch), np.cos(yaw) * np.cos(pitch)], axis=-1)


def quadrant(yaw: float) -> int:
    """Which of the four axis directions the player faces most: 0 +z, 1 -x, 2 -z, 3 +x."""
    return int(np.round(yaw / 90.0)) % 4


def residual(yaw: float) -> float:
    """Degrees between the yaw and its quadrant's axis, in [-45, 45]."""
    return float(yaw - 90.0 * np.round(yaw / 90.0))


FORWARD = ((0, 1), (-1, 0), (0, -1), (1, 0))  # (dx, dz) per quadrant
RIGHT = ((-1, 0), (0, -1), (1, 0), (0, 1))
