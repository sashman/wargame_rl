"""Base-to-base shooting, solid walls and hidden units: the opt-in table rules."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic_yaml import parse_yaml_raw_as

from wargame_rl.wargame.envs.domain.body_sight import Bodies, body_visibility
from wargame_rl.wargame.envs.domain.sight import CLEAR, COVER, HIDDEN
from wargame_rl.wargame.envs.domain.terrain import Footprint, Terrain
from wargame_rl.wargame.envs.domain.walls import Wall, Walls
from wargame_rl.wargame.envs.types import WargameEnvAction, WargameEnvConfig
from wargame_rl.wargame.envs.types.game_timing import BattlePhase
from wargame_rl.wargame.envs.types.geometry import Polygon
from wargame_rl.wargame.envs.wargame import WargameEnv

GUN = {
    "range": 24,
    "attacks": 1,
    "ballistic_skill": 3,
    "strength": 4,
    "ap": 0,
    "damage": 1,
}
RUIN = {"outline": [(18, 8), (22, 8), (22, 12), (18, 12)]}


def _env(**more: Any) -> WargameEnv:
    """One model each side, 20" apart, with a ruin half way."""
    config = {
        "board_width": 40,
        "board_height": 20,
        "number_of_wargame_models": 1,
        "models": [{"x": 10, "y": 10, "weapons": [GUN]}],
        "number_of_opponent_models": 1,
        "opponent_models": [{"x": 30, "y": 10, "weapons": [GUN]}],
        "opponent_policy": {"type": "random"},
        "number_of_objectives": 1,
        "objectives": [{"x": 5, "y": 5}],
        "terrain": [RUIN],
        "skip_phases": [],
        "number_of_battle_rounds": 5,
        **more,
    }
    env = WargameEnv(WargameEnvConfig.model_validate(config))
    env.reset(seed=0)
    return env


def _targetable(env: WargameEnv) -> bool:
    """Whether my unit may shoot theirs, by the mask the agent is given."""
    snapshot = env.to_snapshot().model_copy(deep=True)
    snapshot.clock.battle_phase = BattlePhase.shooting.value
    observation, _ = env.load_state(snapshot)
    shots = env.player_action_handler.shooting_slice
    assert shots is not None and observation.action_mask is not None
    return bool(observation.action_mask[0, shots.start])


def _bodies(*rows: tuple[float, float, float, float]) -> Bodies:
    table = np.array(rows, dtype=float)
    return Bodies(table[:, :2], table[:, 2], table[:, 3])


def _look(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    *wall: Wall,
) -> int:
    """How well a sees b on open ground, given (x, y, radius, height) of each."""
    far = Footprint(Polygon.from_rect(90, 90, 91, 91), wall)
    return int(body_visibility(_bodies(a), _bodies(b), Terrain([far]))[0, 0])


@pytest.mark.parametrize("path", sorted(Path("configs/golden").glob("*.yaml")))
def test_shipped_configs_leave_every_rule_off(path: Path) -> None:
    config = parse_yaml_raw_as(WargameEnvConfig, path.read_text())
    assert not (config.base_edge_shooting or config.solid_walls or config.hidden_units)


def test_with_the_rules_off_sight_is_the_ordinary_sight() -> None:
    env = _env()
    sight = env.shooting_sight(env.wargame_models, env.opponent_models)
    assert sight == env.line_of_sight_matrix
    assert env.shooting_base_gaps(env.wargame_models, env.opponent_models) is None
    assert env.solid_walls is None


# --- walls ---------------------------------------------------------------


def test_a_low_wall_hides_only_what_is_behind_and_below_it() -> None:
    a, b = (0.0, 0.0, 0.6, 2.0), (20.0, 0.0, 0.6, 2.0)

    def wall(height: float) -> Wall:
        return Wall(x=10, y=0, width=1, depth=10, height=height)

    assert _look(a, b) == CLEAR
    assert _look(a, b, wall(0.5)) == CLEAR  # under the line to its foot
    assert _look(a, b, wall(1.5)) == COVER  # hides its feet
    assert _look(a, b, wall(5.0)) == HIDDEN
    assert _look((0.0, 0.0, 2.0, 10.0), b, wall(5.0)) == COVER  # a giant looks over


def test_a_turned_wall_turns() -> None:
    a, b = (0.0, 0.0, 0.3, 2.0), (20.0, 0.0, 0.3, 2.0)
    assert _look(a, b, Wall(x=10, y=0, width=0.2, depth=8)) == HIDDEN
    assert _look(a, b, Wall(x=10, y=3, width=0.2, depth=4, angle=np.pi / 2)) == CLEAR
    assert _look(a, b, Wall(x=10, y=0, width=0, depth=0, rounding=1)) == HIDDEN


def test_wall_spans_agree_with_standing_on_the_wall() -> None:
    """The stretch of a move that is refused is exactly where the base overlaps."""
    rng = np.random.default_rng(3)
    for _ in range(200):
        x, y, width, depth = rng.uniform(0, 4, 4)
        rounding = float(rng.uniform(0, 0.5))
        walls = Walls([Wall(x, y, width, depth, float(rng.uniform(0, 6)), rounding)])
        start, end = rng.uniform(-6, 10, (2, 2))
        radius = float(rng.uniform(0.2, 1.5))
        lo, hi = walls.spans(start, end, radius)
        for t in np.linspace(0, 1, 41):
            on_wall = walls.touch(start + t * (end - start), radius)
            assert on_wall == bool(((lo < t) & (t < hi)).any())


def test_a_mirrored_piece_takes_its_walls_along() -> None:
    piece = Footprint(
        Polygon.from_rect(2, 2, 8, 6), [Wall(3, 3, 4, 1, angle=0.4)], dense=False
    )
    flipped = piece.mirrored(40, 20, True, False)
    assert not flipped.dense
    ours, theirs = Walls(piece.walls), Walls(flipped.walls)
    for x, y in np.random.default_rng(0).uniform(0, 8, (200, 2)):
        there = np.array([40 - x, y])
        assert ours.touch(np.array([x, y]), 0.3) == theirs.touch(there, 0.3)
    assert flipped.mirrored(40, 20, True, False) == piece


def _walk_east(solid: bool, x: float) -> float:
    """Where a 6" move east ends, starting at x with a wall from 15 to 17."""
    wall = {"x": 16, "y": 10, "width": 2, "depth": 6}
    env = _env(
        solid_walls=solid,
        max_move_speed=6,
        models=[{"x": x, "y": 10}],
        terrain=[{**RUIN, "walls": [wall]}],
    )
    handler = env.player_action_handler
    east = handler.encode_action(0, env.config.n_speed_bins - 1)
    handler.apply(
        WargameEnvAction(actions=[east]),
        env.wargame_models,
        env.board_width,
        env.board_height,
        handler.action_space,
        phase=BattlePhase.movement,
        enemy_models=env.opponent_models,
        walls=env.solid_walls,
    )
    return float(env.wargame_models[0].location[0])


def test_a_move_stops_short_of_a_wall_but_may_cross_it() -> None:
    radius = _env().config.base_radius
    assert _walk_east(False, 10) == pytest.approx(16)
    assert _walk_east(True, 10) == pytest.approx(15 - radius, abs=1e-3)
    assert _walk_east(True, 13) == pytest.approx(19)


def test_nobody_deploys_on_a_wall() -> None:
    walls = [{"x": x, "y": 10, "width": 2, "depth": 16} for x in (4, 9, 31, 36)]
    env = _env(
        solid_walls=True,
        number_of_wargame_models=5,
        models=None,
        number_of_opponent_models=5,
        opponent_models=None,
        terrain=[{**RUIN, "walls": walls}],
    )
    assert env.solid_walls is not None
    for seed in range(20):
        env.reset(seed=seed)
        for model in env.wargame_models:
            assert not env.solid_walls.touch(model.location, model.base_radius)


# --- shooting between bases ----------------------------------------------


def test_a_model_is_seen_when_any_part_of_its_base_is() -> None:
    peeking = {"opponent_models": [{"x": 30, "y": 12.3, "weapons": [GUN]}]}
    shooter = {"models": [{"x": 10, "y": 11.7, "weapons": [GUN]}]}
    ruin = {"terrain": [{"outline": [(18, 4), (22, 4), (22, 12.1), (18, 12.1)]}]}
    assert not _targetable(_env(**peeking, **shooter, **ruin))
    assert _targetable(_env(**peeking, **shooter, **ruin, base_edge_shooting=True))


def test_range_runs_between_bases() -> None:
    short = {**GUN, "range": 19}
    models = {"models": [{"x": 10, "y": 10, "weapons": [short]}], "terrain": None}
    assert not _targetable(_env(**models))
    assert _targetable(_env(**models, base_edge_shooting=True))


def test_contact_uses_each_models_own_base() -> None:
    env = _env(
        base_edge_shooting=True,
        engagement_range=2.0,
        opponent_models=[{"x": 15, "y": 10, "weapons": [GUN]}],
    )
    assert _targetable(env)
    env.opponent_models[0].base_radius = 2.5  # its edge is now 1.9" away
    assert not _targetable(env)


# --- hiding --------------------------------------------------------------


def _hiding(x: float = 27, dense: bool = True, can_hide: bool = True) -> WargameEnv:
    wood = {"outline": [(24, 8), (28, 8), (28, 12), (24, 12)], "dense": dense}
    foe = {"x": x, "y": 10, "weapons": [GUN], "can_hide": can_hide}
    return _env(hidden_units=True, opponent_models=[foe], terrain=[wood])


def test_a_unit_hides_only_in_dense_terrain_and_only_if_it_can() -> None:
    assert not _targetable(_hiding())
    assert _targetable(_hiding(dense=False))
    assert _targetable(_hiding(can_hide=False))
    assert _targetable(_hiding(x=22))  # out in the open


def test_a_hidden_unit_is_found_up_close() -> None:
    env = _hiding()
    env.wargame_models[0].location[0] = 12  # 13.7" between bases
    assert _targetable(env)


def test_shooting_gives_a_unit_away_until_its_own_next_turn() -> None:
    env = _hiding()
    foe = env.opponent_models[0]
    shots = env.player_action_handler.shooting_slice
    assert shots is not None
    env._resolve_shooting_action(
        WargameEnvAction(actions=[shots.start]),
        env.opponent_models,
        env.wargame_models,
        env._opponent_action_handler,
        env.config.opponent_models,
    )
    assert foe.gave_itself_away
    assert _targetable(env)  # and it survived the snapshot `_targetable` loads
    foe.begin_turn()
    assert not _targetable(env)


def test_a_full_match_runs_under_every_rule() -> None:
    env = _env(
        base_edge_shooting=True,
        solid_walls=True,
        hidden_units=True,
        track_exposure=True,
        melee={"enabled": True},
        opponent_policy={
            "type": "scripted_baseline",
            "params": {"baseline": "squad_march_shoot"},
        },
        terrain=[{**RUIN, "walls": [{"x": 20, "y": 10, "width": 2, "depth": 2}]}],
    )
    rng = np.random.default_rng(0)
    observation, _ = env.reset(seed=1)
    done = False
    while not done:
        assert observation.action_mask is not None
        choices = [
            int(rng.choice(np.flatnonzero(row))) for row in observation.action_mask
        ]
        observation, _, over, cut, _ = env.step(WargameEnvAction(actions=choices))
        done = over or cut
        for model in (*env.wargame_models, *env.opponent_models):
            assert env.solid_walls is not None
            assert not env.solid_walls.touch(model.location, model.base_radius)
