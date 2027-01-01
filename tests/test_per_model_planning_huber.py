"""The planning critic's Huber loss (#384, amendment 37): the squared error on
small misses, a bounded pull on large ones, and nothing changed when off.
"""

from __future__ import annotations

import copy

import pytest
import torch

from tests.per_model_seats import small_config
from wargame_rl.wargame.envs.per_model.env import PerModelEnv
from wargame_rl.wargame.envs.per_model.reward_timing import PerStepReward
from wargame_rl.wargame.envs.types.config import CommitmentConfig
from wargame_rl.wargame.model.per_model.agent import SetAgent
from wargame_rl.wargame.model.per_model.config import SetNetworkConfig
from wargame_rl.wargame.model.per_model.net import SetNetwork
from wargame_rl.wargame.model.per_model.ppo import (
    PerModelPPOConfig,
    UpdateStats,
    collect_rollout,
    compute_gae,
    compute_planning_gae,
    planning_value_errors,
    ppo_update,
)


@pytest.mark.parametrize(
    ("miss", "loss", "pull"),
    [(0.5, 0.25, 1.0), (-1.0, 1.0, -2.0), (3.0, 5.0, 2.0), (-10.0, 19.0, -2.0)],
)
def test_a_large_miss_pulls_no_harder_than_one_at_the_switch(
    miss: float, loss: float, pull: float
) -> None:
    value = torch.tensor([miss], requires_grad=True)
    error = planning_value_errors(value, torch.zeros(1), delta=1.0)
    error.sum().backward()
    assert value.grad is not None
    assert error.item() == pytest.approx(loss)
    assert value.grad.item() == pytest.approx(pull)


def _updated(delta: float, shift: float) -> tuple[SetNetwork, UpdateStats]:
    """One update from fixed weights, the planning targets moved by `shift`."""
    torch.manual_seed(1)
    config = PerModelPPOConfig(
        rollout_rounds=4,
        num_rollout_envs=2,
        batch_size=32,
        n_epochs=1,
        planning_huber_delta=delta,
    )
    scenario = small_config(rounds=3).model_copy(
        update={"commitments": CommitmentConfig(assignment="head")}  # type: ignore[arg-type]
    )
    envs = [PerModelEnv(scenario) for _ in range(2)]
    observations = [env.reset(seed=60 + i)[0] for i, env in enumerate(envs)]
    retimers = [PerStepReward(env, streams=True) for env in envs]
    for retimer in retimers:
        retimer.reset()
    network = SetNetwork.from_env(
        envs[0], SetNetworkConfig(n_layers=1, embedding_size=32, n_heads=4)
    )
    rollout = collect_rollout(
        envs,
        SetAgent(network),
        retimers,
        observations,
        config,
        generator=torch.Generator().manual_seed(1),
    )
    returns, advantages = compute_gae(rollout, config)
    planning_returns, planning_advantages = compute_planning_gae(rollout, config)
    trained = copy.deepcopy(network)
    stats = ppo_update(
        trained,
        torch.optim.Adam(trained.parameters(), lr=1e-3),
        rollout,
        returns,
        advantages,
        config,
        generator=torch.Generator().manual_seed(2),
        planning_returns=planning_returns + shift,
        planning_advantages=planning_advantages,
    )
    return trained, stats


def _same(first: SetNetwork, second: SetNetwork) -> bool:
    other = second.state_dict()
    return all(torch.allclose(v, other[k]) for k, v in first.state_dict().items())


def test_the_switch_bounds_the_planning_critics_share_of_the_update() -> None:
    squared, plain = _updated(delta=0.0, shift=50.0)
    huber, bounded = _updated(delta=1.0, shift=50.0)
    assert bounded.planning_large_miss_share > 0.0
    assert plain.planning_large_miss_share == 0.0
    assert bounded.planning_value_loss < plain.planning_value_loss
    assert bounded.planning_critic_grad_norm < plain.planning_critic_grad_norm / 10
    # Only the planning critic's part is bounded.
    assert bounded.members_grad_norm == pytest.approx(plain.members_grad_norm)
    assert bounded.planner_grad_norm == pytest.approx(plain.planner_grad_norm)
    assert min(bounded.members_grad_norm, bounded.planner_grad_norm) > 0.0
    assert not _same(squared, huber)


def test_a_switch_no_miss_reaches_trains_as_the_squared_error() -> None:
    squared, _ = _updated(delta=0.0, shift=0.0)
    huber, stats = _updated(delta=1000.0, shift=0.0)
    assert stats.planning_large_miss_share == 0.0
    assert _same(squared, huber)
