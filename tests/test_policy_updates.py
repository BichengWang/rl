import math

import pytest

from rl_learning.policy_updates import (
    clipped_gradient,
    compute_gae,
    dpo_gradient,
    group_advantages,
    sigmoid,
    train,
)


def logit(p):
    return math.log(p / (1 - p))


def test_gae_carries_credit_back_to_earlier_tokens():
    advantages = compute_gae([0, 0, 0, 1], [0.3, 0.4, 0.5, 0.9, 0])
    assert advantages == pytest.approx([0.6417, 0.5703, 0.4950, 0.1], abs=1e-4)


def test_equal_rewards_give_grpo_no_signal():
    assert group_advantages([1, 1, 1, 1]) == [0, 0, 0, 0]
    assert group_advantages([1, 0, 1, 0]) == pytest.approx([1, -1, 1, -1])


@pytest.mark.parametrize(
    ("p", "advantage", "moves"),
    [
        (0.75, 1, False),  # good answer, already pushed up far enough
        (0.25, 1, True),  # good answer that became less likely: keep correcting
        (0.75, -1, True),  # bad answer that became more likely: keep correcting
        (0.25, -1, False),  # bad answer, already pushed down far enough
    ],
)
def test_clipping_only_stops_moves_in_the_favoured_direction(p, advantage, moves):
    gradient = clipped_gradient(logit(p), 0.0, ["2"], [advantage])
    assert (gradient != 0) == moves
    if moves:
        assert gradient * advantage < 0


def test_gradients_match_finite_differences():
    advantages, h = [0.5, -0.5, 0.5, -0.5], 1e-6

    def ppo_loss(z):
        p = sigmoid(z)
        return -sum(
            a * prob / 0.5 for a, prob in zip(advantages, [p, 1 - p] * 2, strict=True)
        ) / 4

    def dpo_loss(z):
        return -math.log(sigmoid(0.7 * (z - 0.1)))

    z = 0.2
    assert clipped_gradient(z, 0.0, ["2", "3"] * 2, advantages) == pytest.approx(
        (ppo_loss(z + h) - ppo_loss(z - h)) / (2 * h), abs=1e-6
    )
    assert dpo_gradient(z, 0.1, beta=0.7) == pytest.approx(
        (dpo_loss(z + h) - dpo_loss(z - h)) / (2 * h), abs=1e-6
    )


def test_only_dpo_keeps_learning_from_a_frozen_batch():
    for algorithm in ("ppo", "grpo"):
        assert train(algorithm, updates=20)[-1][1] == 0
    assert train("dpo", updates=20)[-1][1] < 0
