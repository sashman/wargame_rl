"""Solid blocks of terrain: what stops a base standing, and a sight line passing.

A `Footprint` is ground a model may stand in. A wall is matter it may not. The
two are separate because a ruin is both: open floor inside, with walls on it.

`Walls` holds a whole layout's blocks as arrays, so every question here is asked
of all of them at once. Nothing in this module reads a config: whether walls are
*used* is decided by the callers, on `solid_walls` and `base_edge_shooting`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# The two ways to stretch a rectangle, and its four corners, each as the first
# axis of an array so that one pass covers them all.
_LONGER = np.array([[[1.0, 0.0]], [[0.0, 1.0]]])
_CORNERS = np.array([[[x, y]] for x in (1.0, -1.0) for y in (1.0, -1.0)])


@dataclass(frozen=True, slots=True)
class Wall:
    """A turned rectangle, grown outwards by `rounding`, standing `height` tall.

    A block without width or depth is a pillar of radius `rounding`. All lengths
    are in board units, and `angle` is in radians.
    """

    x: float
    y: float
    width: float
    depth: float
    angle: float = 0.0
    rounding: float = 0.0
    height: float = 5.0

    def mirrored(
        self, board_width: float, board_height: float, flip_x: bool, flip_y: bool
    ) -> "Wall":
        """The block reflected about the board's mid-lines."""
        return Wall(
            x=board_width - self.x if flip_x else self.x,
            y=board_height - self.y if flip_y else self.y,
            width=self.width,
            depth=self.depth,
            angle=-self.angle if flip_x != flip_y else self.angle,
            rounding=self.rounding,
            height=self.height,
        )


class Walls:
    """Every wall on the table, as arrays."""

    __slots__ = (
        "_blocks",
        "_middles",
        "_halves",
        "_cos",
        "_sin",
        "rounding",
        "height",
        "reach",
    )

    def __init__(self, blocks: Sequence[Wall] = ()) -> None:
        self._blocks = tuple(blocks)
        self._middles = np.array([(w.x, w.y) for w in blocks], float).reshape(-1, 2)
        self._halves = (
            np.array([(w.width, w.depth) for w in blocks], float).reshape(-1, 2) / 2.0
        )
        angles = np.array([w.angle for w in blocks], dtype=float)
        self._cos, self._sin = np.cos(angles), np.sin(angles)
        self.rounding = np.array([w.rounding for w in blocks], dtype=float)
        self.height = np.array([w.height for w in blocks], dtype=float)
        # No part of a wall is further than this from its centre.
        self.reach = np.linalg.norm(self._halves, axis=1) + self.rounding

    def __len__(self) -> int:
        return len(self._blocks)

    @property
    def blocks(self) -> tuple[Wall, ...]:
        return self._blocks

    @property
    def middles(self) -> np.ndarray:
        """``(W, 2)`` centres."""
        return self._middles

    def _local(self, points: np.ndarray, index: np.ndarray | slice) -> np.ndarray:
        """Points as seen from their wall's centre, along its sides."""
        offset = points - self._middles[index]
        cos, sin = self._cos[index], self._sin[index]
        return np.stack(
            [
                offset[..., 0] * cos - offset[..., 1] * sin,
                offset[..., 0] * sin + offset[..., 1] * cos,
            ],
            axis=-1,
        )

    def touch(self, point: np.ndarray, radius: float) -> bool:
        """Whether a base of this radius would overlap any wall."""
        if not len(self):
            return False
        local = self._local(np.asarray(point, dtype=float), slice(None))
        outside = np.maximum(np.abs(local) - self._halves, 0.0)
        gaps = np.linalg.norm(outside, axis=1) - self.rounding
        return bool((gaps < radius).any())

    def spans(
        self, start: np.ndarray, end: np.ndarray, radius: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """The stretches of a move on which the base overlaps a wall.

        Returns matching ``(lo, hi)`` arrays of shares of the way from `start`
        to `end`, unclipped, for the walls the line meets at all.

        A wall grown by the base's radius is a rectangle with round corners:
        two rectangles and a disc on each corner. That shape has no dents, so a
        line is inside it for one stretch, from the first entry to the last exit.
        """
        empty = np.empty(0, dtype=float)
        if not len(self):
            return empty, empty
        start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        # Only walls within the length of the move can matter to it.
        gaps = np.linalg.norm(self._middles - start, axis=1) - self.reach
        near = np.flatnonzero(gaps < radius + float(np.linalg.norm(end - start)))
        if not len(near):
            return empty, empty
        halves = self._halves[near]
        a = self._local(start, near)
        d = self._local(end, near) - a
        grown = (radius + self.rounding[near])[:, np.newaxis]
        box_lo, box_hi = _slab_span(a, d, halves + grown * _LONGER)
        disc_lo, disc_hi = _disc_span(a - halves * _CORNERS, d, grown[:, 0])
        lo = np.minimum(box_lo.min(axis=0), disc_lo.min(axis=0))
        hi = np.maximum(box_hi.max(axis=0), disc_hi.max(axis=0))
        met = lo < hi
        return lo[met], hi[met]

    def crossings(
        self, starts: np.ndarray, ends: np.ndarray, index: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The stretch of each line inside one wall, as shares of the way along.

        Args:
            starts / ends: ``(N, L, 2)`` — L lines for each of N walls.
            index: ``(N,)`` which wall each row is asked about.

        Returns ``(lo, hi)`` of shape ``(N, L)``. A line that misses has
        ``lo >= hi``. Sight treats a rounded block as the box around it.
        """
        spread = index[:, np.newaxis]
        a = self._local(starts, spread)
        d = self._local(ends, spread) - a
        halves, rounding = self._halves[spread], self.rounding[spread]
        lo, hi = _slab_span(a, d, halves + rounding[..., np.newaxis])
        pillar = (halves == 0.0).all(axis=-1)
        if pillar.any():
            disc_lo, disc_hi = _disc_span(a, d, rounding)
            lo, hi = np.where(pillar, disc_lo, lo), np.where(pillar, disc_hi, hi)
        return np.maximum(lo, 0.0), np.minimum(hi, 1.0)


def _slab_span(
    a: np.ndarray, d: np.ndarray, halves: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Where ``a + t * d`` is inside a box centred on the origin."""
    still = np.abs(d) < 1e-9
    safe = np.where(still, 1.0, d)
    one, other = (-halves - a) / safe, (halves - a) / safe
    inside = np.abs(a) <= halves
    lo = np.where(still, np.where(inside, -np.inf, np.inf), np.minimum(one, other))
    hi = np.where(still, np.where(inside, np.inf, -np.inf), np.maximum(one, other))
    low, high = lo.max(axis=-1), hi.min(axis=-1)
    missed = low >= high
    return np.where(missed, np.inf, low), np.where(missed, -np.inf, high)


def _disc_span(
    a: np.ndarray, d: np.ndarray, radius: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Where ``a + t * d`` is inside a disc centred on the origin."""
    square = (d**2).sum(axis=-1)
    along = -(a * d).sum(axis=-1)
    root = along**2 - square * ((a**2).sum(axis=-1) - radius**2)
    met = (root > 0.0) & (square > 0.0)
    safe = np.where(met, square, 1.0)
    width = np.sqrt(np.where(met, root, 0.0))
    return (
        np.where(met, (along - width) / safe, np.inf),
        np.where(met, (along + width) / safe, -np.inf),
    )
