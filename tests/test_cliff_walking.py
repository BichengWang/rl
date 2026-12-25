import pytest

from rl_learning.cliff_walking import GOAL, START, greedy_path, step, train


@pytest.mark.parametrize(
    ("state", "action", "expected"),
    [
        (START, "<", (START, -1.0)),
        (START, ">", (START, -100.0)),
        ((2, 5), "v", (START, -100.0)),
        ((2, 11), "v", (GOAL, -1.0)),
    ],
)
def test_step(state, action, expected):
    assert step(state, action) == expected


def test_q_learning_finds_the_shortest_path():
    q, _ = train("q-learning")
    path = greedy_path(q)
    assert path[-1] == GOAL
    assert len(path) - 1 == 13


def test_sarsa_earns_more_while_exploring():
    def late_reward(algorithm):
        return sum(sum(train(algorithm, seed=seed)[1][-100:]) for seed in range(10))

    assert late_reward("sarsa") > late_reward("q-learning")
