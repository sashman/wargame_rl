"""The tables that carry walls, and showing those walls to the agent."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch
from pydantic_yaml import parse_yaml_raw_as

from scripts.fetch_map_layouts import piece_walls, render_map_yaml
from scripts.measure_maps import config_for_map, load_maps
from wargame_rl.wargame.envs.domain.terrain import Footprint, Terrain
from wargame_rl.wargame.envs.domain.walls import Walls
from wargame_rl.wargame.envs.types import TerrainMapConfig, WargameEnvConfig
from wargame_rl.wargame.envs.types.config import MapPoolConfig
from wargame_rl.wargame.envs.types.geometry import Polygon
from wargame_rl.wargame.envs.types.terrain_observation import (
    WALL_FEATURES,
    terrain_token_size,
)
from wargame_rl.wargame.envs.wargame import WargameEnv
from wargame_rl.wargame.model.common.config import TransformerConfig
from wargame_rl.wargame.model.common.observation import (
    observation_to_tensor,
    observations_to_tensor_batch,
)
from wargame_rl.wargame.model.net import TransformerNetwork

WALLED = Path("configs/evaluation/maps_walled")
HELDOUT = Path("configs/evaluation/maps_walled_heldout")
GOLDEN = Path("configs/golden/25v25_maps_coherency.yaml")
RULES = {"base_edge_shooting": True, "solid_walls": True, "hidden_units": True}


def _part(points: Sequence[tuple[float, float]], **more: Any) -> dict[str, Any]:
    part = {
        "name": "Tower",
        "material": "dense",
        "origin": {"x": 0.0, "y": 0.0},
        "rotationDeg": 0,
        "mirroredX": False,
        "mirroredY": False,
        "boundsWidthIn": max(x for x, _ in points),
        "boundsHeightIn": max(max(y for _, y in points), 0.5),
        "walls": [
            {"points": [{"x": x, "y": y} for x, y in points], "thicknessIn": 0.5}
        ],
    }
    return part | more


def _piece(part: dict[str, Any], x: float = 0, y: float = 0, turn: float = 0) -> dict:
    footprint = {"origin": {"x": x, "y": y}, "rotationDeg": turn}
    return {"footprint": footprint, "parts": [part]}


def _covers(walls: list[dict[str, float]], x: float, y: float) -> bool:
    piece = {"outline": [(0, 0), (60, 0), (60, 44)], "walls": walls}
    terrain_map = TerrainMapConfig.model_validate({"name": "t", "terrain": [piece]})
    footprint = Footprint.from_config(terrain_map.terrain[0])
    return Walls(footprint.walls).touch(np.array([x, y]), 1e-6)


# --- reading walls from a layout -----------------------------------------


def test_an_open_line_is_a_wall_just_inside_its_part() -> None:
    corner = _part([(4, 0), (0, 0), (0, 3)])
    walls = piece_walls(_piece(corner))
    assert [(w["width"], w["depth"]) for w in walls] == [(4, 0.5), (0.5, 3)]
    # The board's middle is (30, 22), where this part's corner stands.
    assert _covers(walls, 33.9, 22.4) and _covers(walls, 30.4, 24.9)
    assert not _covers(walls, 33.0, 22.6) and not _covers(walls, 29.9, 22.4)


def test_a_closed_line_is_filled() -> None:
    step = [(3, 0), (1, 0), (1, 1), (0, 1), (0, 2), (4, 2), (4, 1), (3, 1), (3, 0)]
    walls = piece_walls(_piece(_part(step)))
    assert sum(w["width"] * w["depth"] for w in walls) == pytest.approx(6)
    assert _covers(walls, 32, 23)
    assert not _covers(walls, 30.5, 22.5)


def test_parts_mirror_then_turn_and_pieces_turn_after_them() -> None:
    corner = [(4.0, 0.0), (0.0, 0.0), (0.0, 3.0)]
    mirrored = piece_walls(_piece(_part(corner, mirroredX=True)))
    assert _covers(mirrored, 33.6, 24.9) and not _covers(mirrored, 30.4, 24.9)
    # A quarter turn sends (x, y) to (-y, x), about the part's own corner.
    turned = piece_walls(_piece(_part(corner, rotationDeg=90)))
    assert _covers(turned, 29.6, 25.9) and _covers(turned, 27.1, 22.4)
    moved = _part(corner, origin={"x": 5.0, "y": 0.0})
    both = piece_walls(_piece(moved, x=1, y=2, turn=90))
    assert _covers(both, 31 - 0.4, 24 + 5 + 3.9)


def test_an_unknown_part_is_refused() -> None:
    with pytest.raises(ValueError, match="no height for 'Moat'"):
        piece_walls(_piece(_part([(2, 0), (0, 0)], name="Moat")))


def test_walls_survive_being_written_and_read() -> None:
    walls = piece_walls(_piece(_part([(4, 0), (0, 0), (0, 3)]), turn=30))
    square = [(1.0, 1.0), (3.0, 1.0), (3.0, 3.0)]
    zones = {"name": "z", "player": square, "opponent": square}
    details = [{"dense": False, "walls": walls}]
    text = render_map_yaml("t", [Polygon.from_points(square)], [], zones, details)
    text = text.replace("objectives:\n", "")
    (piece,) = parse_yaml_raw_as(TerrainMapConfig, text).terrain
    assert not piece.dense
    for read, written in zip(piece.walls, walls, strict=True):
        for key, value in written.items():
            assert getattr(read, key) == pytest.approx(value, abs=0.006)


# --- the shipped tables --------------------------------------------------


def test_every_table_has_walls() -> None:
    maps = load_maps(WALLED)
    assert [m.name for m in maps] == [f"table_{n:02d}" for n in range(1, 46)]
    for terrain_map in maps:
        assert len(terrain_map.terrain) == 16
        assert all(1 <= len(p.walls) <= 4 for p in terrain_map.terrain)
        assert {p.dense for p in terrain_map.terrain} == {True, False}
        assert len(terrain_map.objectives or ()) in (5, 6)


def test_the_held_out_tables_are_every_fifth_one() -> None:
    copies = sorted(HELDOUT.glob("*.yaml"))
    assert [c.stem for c in copies] == [f"table_{n:02d}" for n in range(5, 46, 5)]
    for copy in copies:
        assert copy.read_text() == (WALLED / copy.name).read_text()


def test_walls_stand_in_terrain_and_are_the_same_for_both_sides() -> None:
    for terrain_map in load_maps(WALLED):
        terrain = Terrain([Footprint.from_config(p) for p in terrain_map.terrain])
        for wall in terrain.walls.blocks:
            gaps = [f.distance_to_point(wall.x, wall.y) for f in terrain.footprints]
            assert min(gaps) < 0.3, terrain_map.name
        middles = terrain.walls.middles
        turned = np.array([60.0, 44.0]) - middles
        apart = np.linalg.norm(middles[:, None] - turned[None], axis=2)
        # The layouts themselves are up to 0.71in off on table_04.
        assert apart.min(axis=1).max() < 0.75, terrain_map.name


def _golden(**more: Any) -> WargameEnvConfig:
    config = parse_yaml_raw_as(WargameEnvConfig, GOLDEN.read_text())
    config.render_mode = None
    return cast(WargameEnvConfig, config.model_copy(update=more))


def test_both_armies_fit_on_every_table_without_standing_on_walls() -> None:
    for terrain_map in load_maps(WALLED):
        env = WargameEnv(config_for_map(_golden(**RULES), terrain_map))
        env.reset(seed=1)
        walls = env.solid_walls
        assert walls is not None and len(walls) > 30
        for model in (*env.wargame_models, *env.opponent_models):
            assert not walls.touch(model.location, model.base_radius)


# --- what the agent sees -------------------------------------------------


def _pool(**more: Any) -> WargameEnv:
    pool = MapPoolConfig(directory=str(WALLED), names=["table_01", "table_02"])
    env = WargameEnv(_golden(map_pool=pool, **more))
    env.reset(seed=3)
    return env


def test_walls_only_widen_the_terrain_token() -> None:
    off, on = _pool(), _pool(wall_budget=4)
    before, after = (observation_to_tensor(e.observation) for e in (off, on))
    old = terrain_token_size(None)
    assert before[4].shape == (16, old)
    assert after[4].shape == (16, 1 + 4 * WALL_FEATURES + old)
    assert torch.equal(after[4][:, -old:], before[4])
    for index in (0, 1, 2, 3, 5):
        assert torch.equal(before[index], after[index])


def test_the_token_describes_the_walls_corners() -> None:
    env = _pool(wall_budget=4)
    half = np.array([env.board_width, env.board_height]) / 2
    pieces = env.terrain.footprints
    for piece, token in zip(pieces, env.observation.terrain, strict=True):
        assert token.outline[0] == piece.dense
        rows = token.outline[1 : 1 + 4 * WALL_FEATURES].reshape(4, WALL_FEATURES)
        for index, row in enumerate(rows):
            if index >= len(piece.walls):
                assert not row.any()
                continue
            alone = Walls([piece.walls[index]])
            middle = row[:2] * half + half
            for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                corner = a * row[2:4] * half + b * row[4:6] * half
                assert alone.touch(middle + corner * 0.98, 1e-6)
                assert not alone.touch(middle + corner * 1.02, 1e-6)
            assert row[6] == pytest.approx(piece.walls[index].height / 5)


def test_a_pillar_is_as_wide_as_its_rounding() -> None:
    pillar = {"x": 20, "y": 10, "width": 0, "depth": 0, "rounding": 1.5}
    piece = {"outline": [(18, 8), (22, 8), (22, 12)], "walls": [pillar]}
    config = _golden(
        map_pool=None,
        terrain=TerrainMapConfig.model_validate(
            {"name": "t", "terrain": [piece]}
        ).terrain,
        wall_budget=1,
    )
    env = WargameEnv(config)
    env.reset(seed=0)
    token = env.observation.terrain[0].outline
    assert token[3] * env.board_width / 2 == pytest.approx(1.5)
    assert token[6] * env.board_height / 2 == pytest.approx(1.5)
    # `terrain_budget` pads with rows the network can still tell are empty.
    assert not env.observation.terrain[1].outline.any()


def test_too_many_walls_is_an_error() -> None:
    with pytest.raises(ValueError, match="wall_budget of 3"):
        _pool(wall_budget=3)
    walls = [{"x": 20, "y": 10, "width": 1, "depth": 1}] * 2
    config = _golden().model_dump(mode="json")
    config |= {
        "map_pool": None,
        "wall_budget": 1,
        "terrain": [{"outline": [(18, 8), (22, 8), (22, 12)], "walls": walls}],
    }
    with pytest.raises(ValueError, match="wall_budget"):
        WargameEnvConfig.model_validate(config)


def test_a_network_reads_the_walls() -> None:
    env = _pool(wall_budget=4)
    small = TransformerConfig(n_layers=1, n_heads=2, embedding_size=16)
    torch.manual_seed(0)
    net = TransformerNetwork.from_env(env, is_policy=False, transformer_config=small)
    net.eval()
    batch = observations_to_tensor_batch([env.observation, env.observation])
    batch = [t.to(next(net.parameters()).device) for t in batch]
    batch[4] = batch[4].clone()
    batch[4][1, 0, 1] += 0.5  # slide one wall of the second copy
    with torch.no_grad():
        first, second = net(batch)
    assert first.shape == (len(env.wargame_models),)
    assert not torch.allclose(first, second)


def test_mirroring_a_table_mirrors_the_walls_the_agent_sees() -> None:
    env = _pool(wall_budget=4)
    piece = env.terrain.footprints[0]
    flipped = piece.mirrored(env.board_width, env.board_height, True, False)
    for ours, theirs in zip(piece.walls, flipped.walls, strict=True):
        assert theirs.x == pytest.approx(env.board_width - ours.x)
        assert math.sin(theirs.angle) == pytest.approx(-math.sin(ours.angle))
