"""Sight between bodies: any part of one base to any part of another.

`sight.py` draws one line between two centres. This is the answer used under
`base_edge_shooting`, where a model is an upright cylinder. Lines run between
several places across each base, and:

- a terrain piece blocks a line that passes through it, unless either base
  touches that piece;
- a wall blocks a line up to its height, whoever stands beside it.

One clear line is enough to be seen. A target is fully visible when every place
across it can be seen from its top to its foot.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wargame_rl.wargame.envs.domain.sight import CLEAR, COVER, HIDDEN
from wargame_rl.wargame.envs.domain.terrain import Terrain
from wargame_rl.wargame.envs.types.geometry import polygons_distance_to_points

# Lines are drawn between this many places across each base.
SIGHT_LINES = 7
# Bases can touch terrain, so lines keep this far inside them (inches).
SIGHT_MARGIN = 0.06
# Pairs traced at once, which bounds the working set on whole-board sweeps.
_CHUNK = 2048


@dataclass(frozen=True, slots=True)
class Bodies:
    """Models as sight treats them, in board units: places, radii and heights."""

    places: np.ndarray
    radii: np.ndarray
    heights: np.ndarray


def body_visibility(
    origins: Bodies,
    targets: Bodies,
    terrain: Terrain,
    candidates: np.ndarray | None = None,
    *,
    margin: float = SIGHT_MARGIN,
    fully: bool = True,
) -> np.ndarray:
    """``(P, Q)`` of HIDDEN / COVER / CLEAR for the pairs in `candidates`.

    `fully=False` stops at the first clear line, for callers that only ask
    whether a target can be seen: every seen target then reads CLEAR.
    """
    n_origins, n_targets = len(origins.places), len(targets.places)
    result = np.full((n_origins, n_targets), HIDDEN, dtype=np.int8)
    wanted = (
        np.ones((n_origins, n_targets), dtype=bool)
        if candidates is None
        else np.asarray(candidates, dtype=bool)
    )
    rows, cols = np.nonzero(wanted)
    if not len(rows):
        return result
    in_piece = _touching(origins, terrain), _touching(targets, terrain)
    for low in range(0, len(rows), _CHUNK):
        r, c = rows[low : low + _CHUNK], cols[low : low + _CHUNK]
        trace = _Trace(origins, targets, terrain, r, c, in_piece, margin)
        result[r, c] = trace.answer(fully)
    return result


def touching_pieces(
    places: np.ndarray, radii: np.ndarray, terrain: Terrain
) -> np.ndarray:
    """``(P, N)`` — whether any part of each base is in each terrain piece."""
    gaps = polygons_distance_to_points(places, terrain.outlines, terrain.vertex_counts)
    result: np.ndarray = (gaps <= 0.0) | (gaps < np.asarray(radii)[:, np.newaxis])
    return result


def _touching(bodies: Bodies, terrain: Terrain) -> np.ndarray:
    return touching_pieces(bodies.places, bodies.radii, terrain)


def _cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    result: np.ndarray = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    return result


def _near(
    middles: np.ndarray,
    reach: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    wide: np.ndarray,
) -> np.ndarray:
    """``(K, M)`` — which shapes come within `wide` of the line of each pair."""
    d = b - a
    square = (d**2).sum(axis=1)
    offset = middles[np.newaxis] - a[:, np.newaxis]
    along = (offset * d[:, np.newaxis]).sum(axis=2)
    along = np.clip(along / np.where(square > 0, square, 1.0)[:, np.newaxis], 0.0, 1.0)
    gaps = np.linalg.norm(offset - along[..., np.newaxis] * d[:, np.newaxis], axis=2)
    result: np.ndarray = gaps < reach + wide[:, np.newaxis]
    return result


class _Trace:
    """The lines between a list of pairs, and what stands in their way."""

    def __init__(
        self,
        origins: Bodies,
        targets: Bodies,
        terrain: Terrain,
        rows: np.ndarray,
        cols: np.ndarray,
        in_piece: tuple[np.ndarray, np.ndarray],
        margin: float,
    ) -> None:
        self.a = np.asarray(origins.places, dtype=float)[rows]
        self.b = np.asarray(targets.places, dtype=float)[cols]
        self.radii = origins.radii[rows], targets.radii[cols]
        self.tops = origins.heights[rows], targets.heights[cols]
        self.terrain, self.margin = terrain, margin
        wide = np.maximum(*self.radii)
        # What can matter to each pair at all. Most pairs have next to nothing
        # between them, so this is what keeps 49 lines a pair affordable.
        self.pieces = (
            _near(terrain.middles, terrain.reach, self.a, self.b, wide)
            & ~in_piece[0][rows]
            & ~in_piece[1][cols]
        )
        walls = terrain.walls
        self.walls = _near(walls.middles, walls.reach, self.a, self.b, wide)
        d = self.b - self.a
        self.span = np.linalg.norm(d, axis=1)
        safe = np.where(self.span > 0, self.span, 1.0)[:, np.newaxis]
        self.across = np.column_stack([-d[:, 1], d[:, 0]]) / safe

    def answer(self, fully: bool) -> np.ndarray:
        result = np.full(len(self.a), CLEAR, dtype=np.int8)
        busy = np.flatnonzero(
            (self.pieces.any(axis=1) | self.walls.any(axis=1)) & (self.span > 0)
        )
        if not len(busy):
            return result
        ends = np.arange(SIGHT_LINES)
        start_at, end_at = (g.ravel() for g in np.meshgrid(ends, ends, indexing="ij"))
        if not fully:
            # Most answers fall out of a few lines, so try those first.
            edge = SIGHT_LINES - 1
            outer = np.isin(start_at, (0, edge)) & np.isin(end_at, (0, edge))
            middle = (start_at == edge // 2) & (end_at == edge // 2)
            for stage in (middle, outer, ~(middle | outer)):
                if len(busy):
                    top, _ = self._clear(busy, start_at[stage], end_at[stage], False)
                    busy = busy[~top.any(axis=1)]
            result[busy] = HIDDEN
            return result
        top, foot = self._clear(busy, start_at, end_at, True)
        shape = (len(busy), SIGHT_LINES, SIGHT_LINES)
        seen = np.asarray(top.reshape(shape).any(axis=1))
        whole = np.asarray(foot.reshape(shape).any(axis=1))
        result[busy] = np.where(
            ~seen.any(axis=1),
            HIDDEN,
            np.where((seen & whole).all(axis=1), CLEAR, COVER),
        )
        return result

    def _places(self, pairs: np.ndarray, at: np.ndarray, end: int) -> np.ndarray:
        """``(K, L, 2)`` — places across each pair's base, by step number."""
        half = (SIGHT_LINES - 1) / 2
        away = np.maximum(self.radii[end][pairs] - self.margin, 0.0)
        away = away[:, np.newaxis] * ((at - half) / half)[np.newaxis]
        middle = (self.b if end else self.a)[pairs]
        result: np.ndarray = (
            middle[:, np.newaxis]
            + away[..., np.newaxis] * self.across[pairs][:, np.newaxis]
        )
        return result

    def _clear(
        self, pairs: np.ndarray, start_at: np.ndarray, end_at: np.ndarray, foot: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        """``(K, L)`` twice: lines clear to the target's top, and to its foot."""
        starts, ends = self._places(pairs, start_at, 0), self._places(pairs, end_at, 1)
        blocked = np.zeros(starts.shape[:2], dtype=bool)
        k, piece = np.nonzero(self.pieces[pairs])
        if len(k):
            np.logical_or.at(blocked, k, self._through(starts[k], ends[k], piece))
        low_blocked = blocked.copy()
        k, wall = np.nonzero(self.walls[pairs])
        if len(k):
            walls = self.terrain.walls
            lo, hi = walls.crossings(starts[k], ends[k], wall)
            met, height = lo < hi, walls.height[wall][:, np.newaxis]
            eye = self.tops[0][pairs][k][:, np.newaxis]
            top = self.tops[1][pairs][k][:, np.newaxis]
            for out, aim in ((blocked, top), (low_blocked, np.zeros_like(top))):
                if out is low_blocked and not foot:
                    continue
                at_lo, at_hi = (
                    eye + (aim - eye) * np.where(met, s, 0.0) for s in (lo, hi)
                )
                np.logical_or.at(out, k, met & (np.minimum(at_lo, at_hi) < height))
        return ~blocked, ~low_blocked

    def _through(
        self, starts: np.ndarray, ends: np.ndarray, piece: np.ndarray
    ) -> np.ndarray:
        """``(N, L)`` — whether each line passes through its terrain piece.

        Neither base touches the piece, so both ends are outside it and a line
        passes through exactly when it crosses an edge. That holds for outlines
        with dents too.
        """
        u = self.terrain.outlines[piece][:, np.newaxis]  # (N, 1, V, 2)
        v = self.terrain.edge_ends[piece][:, np.newaxis]
        p, q = starts[:, :, np.newaxis], ends[:, :, np.newaxis]  # (N, L, 1, 2)
        line, edge = q - p, v - u
        sides = (_cross(line, u - p) > 0) != (_cross(line, v - p) > 0)
        ends_apart = (_cross(edge, p - u) > 0) != (_cross(edge, q - u) > 0)
        result: np.ndarray = (sides & ends_apart).any(axis=2)
        return result
