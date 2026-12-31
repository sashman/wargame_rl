"""The slow partner (#384, amendment 35): a running average of the run's own
weights plays one side in some rollout envs, and only the live side learns.

Four small `head` envs, a tiny trunk, one rollout, on the CPU.
"""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

from tests.per_model_seats import small_config
from wargame_rl.wargame.envs.per_model.env import PerModelEnv
from wargame_rl.wargame.envs.per_model.reward_timing import PerStepReward
from wargame_rl.wargame.envs.types.config import CommitmentConfig
from wargame_rl.wargame.model.per_model.agent import SetAgent
from wargame_rl.wargame.model.per_model.checkpoint import (
    TrainingState,
    load_training_state,
    save_checkpoint,
)
from wargame_rl.wargame.model.per_model.config import SetNetworkConfig
from wargame_rl.wargame.model.per_model.net import SetNetwork
from wargame_rl.wargame.model.per_model.ppo import (
    PartnerSeat,
    PerModelPPOConfig,
    Rollout,
    collect_rollout,
    compute_gae,
    compute_planning_gae,
    evaluate_transitions,
    partner_seats,
    ppo_update,
)

CONFIG = PerModelPPOConfig(
    rollout_rounds=4,
    num_rollout_envs=4,
    batch_size=32,
    n_epochs=1,
    partner_ema_decay=0.9,
)


def _partnered_rollout() -> tuple[SetNetwork, SetNetwork, Rollout]:
    """A live network and a DIFFERENT partner, and one rollout of the two."""
    torch.manual_seed(1)
    scenario = small_config(rounds=3).model_copy(
        update={"commitments": CommitmentConfig(assignment="head")}  # type: ignore[arg-type]
    )
    envs = [PerModelEnv(scenario) for _ in range(4)]
    observations = [env.reset(seed=60 + i)[0] for i, env in enumerate(envs)]
    retimers = [PerStepReward(env, streams=True) for env in envs]
    for retimer in retimers:
        retimer.reset()
    trunk = SetNetworkConfig(n_layers=1, embedding_size=32, n_heads=4)
    live = SetNetwork.from_env(envs[0], trunk)
    slow = SetNetwork.from_env(envs[0], trunk)
    rollout = collect_rollout(
        envs,
        SetAgent(live),
        retimers,
        observations,
        CONFIG,
        generator=torch.Generator().manual_seed(1),
        partner=SetAgent(slow),
    )
    return live, slow, rollout


def test_half_the_envs_get_a_partner_split_between_the_sides() -> None:
    none, planner, members = PartnerSeat.none, PartnerSeat.planner, PartnerSeat.members
    assert partner_seats(4, 0.5) == [none, none, planner, members]
    assert partner_seats(2, 1.0) == [planner, members]
    with pytest.raises(ValueError, match="no env for each side"):
        partner_seats(2, 0.5)


def test_only_the_live_sides_rows_train_and_they_are_the_live_policys() -> None:
    live, slow, rollout = _partnered_rollout()
    # Which rows each env carries.
    for index, seat in enumerate(partner_seats(4, 0.5)):
        rows = [t for t in rollout.transitions if t.env_index == index]
        assert any(t.has_policy for t in rows) == (seat is not PartnerSeat.members)
        assert any(t.has_commitment for t in rows) == (seat is not PartnerSeat.planner)
        assert all(t.trains_members == (seat is not PartnerSeat.members) for t in rows)
    # Every trainable row was drawn by the live network, not the partner.
    drawn = torch.tensor([t.log_prob for t in rollout.transitions])
    committed = torch.tensor([t.commit_log_prob for t in rollout.transitions])
    planned = torch.tensor([t.planning_value for t in rollout.transitions])
    with torch.no_grad():
        ours = evaluate_transitions(live, rollout.transitions)
        theirs = evaluate_transitions(slow, rollout.transitions)
    torch.testing.assert_close(ours.log_probs, drawn, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ours.commit_log_probs, committed, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ours.planning_values, planned, atol=1e-4, rtol=1e-4)
    assert not torch.allclose(theirs.log_probs, drawn, atol=1e-4)


def test_the_members_critic_ignores_the_slow_members_games() -> None:
    live, _, rollout = _partnered_rollout()
    returns, advantages = compute_gae(rollout, CONFIG)
    planning_returns, planning_advantages = compute_planning_gae(rollout, CONFIG)
    slow_rows = torch.tensor([not t.trains_members for t in rollout.transitions])
    wild = torch.where(slow_rows, returns + 100.0, returns)

    def updated(targets: torch.Tensor, played: Rollout) -> SetNetwork:
        network = copy.deepcopy(live)
        stats = ppo_update(
            network,
            torch.optim.Adam(network.parameters(), lr=1e-3),
            played,
            targets,
            advantages,
            CONFIG,
            generator=torch.Generator().manual_seed(2),
            planning_returns=planning_returns,
            planning_advantages=planning_advantages,
        )
        assert stats.commit_rows > 0
        return network

    # Absurd targets on the slow members' rows change nothing...
    plain = updated(returns, rollout).state_dict()
    ignored = updated(wild, rollout).state_dict()
    assert all(torch.equal(plain[key], ignored[key]) for key in plain)
    # ...and would have, were those rows the policy's own.
    own = replace(
        rollout,
        transitions=[replace(t, trains_members=True) for t in rollout.transitions],
    )
    trained = updated(wild, own).state_dict()
    assert any(not torch.equal(plain[key], trained[key]) for key in plain)


def test_the_partner_needs_both_sides_learning_and_enough_envs() -> None:
    with pytest.raises(ValidationError, match="both sides learning"):
        PerModelPPOConfig(partner_ema_decay=0.9, members="squad_march_committed")
    with pytest.raises(ValidationError, match="both sides learning"):
        PerModelPPOConfig(partner_ema_decay=0.9, frozen_planner="planner.pt")
    with pytest.raises(ValidationError, match="no env for each side"):
        PerModelPPOConfig(partner_ema_decay=0.9, num_rollout_envs=2)


def test_the_partner_survives_a_checkpoint(tmp_path: Path) -> None:
    live, slow, _ = _partnered_rollout()
    path = tmp_path / "last.pt"
    save_checkpoint(
        path,
        live,
        ppo_config=CONFIG,
        env_config={},
        rounds=1,
        seed=0,
        revision="test",
        training_state=TrainingState(
            optimizer_state={},
            generator_state=torch.Generator().get_state(),
            declarations_seen=0,
            approx_kl_cumulative=0.0,
            partner_state=slow.state_dict(),
        ),
    )
    restored = load_training_state(path).partner_state
    assert restored is not None
    for key, value in slow.state_dict().items():
        assert torch.equal(restored[key], value)
