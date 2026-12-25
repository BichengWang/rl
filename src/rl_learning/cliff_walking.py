"""Q-learning and SARSA on the cliff walk (Sutton & Barto, 2nd ed., Example 6.6).

The agent crosses a 4x12 grid from the bottom-left corner to the bottom-right one. Each step costs
1. The cells between the two corners are a cliff: stepping there costs 100 and sends the agent back
to the start.

Run: python -m rl_learning.cliff_walking
"""

import random

ROWS, COLS = 4, 12
START, GOAL = (3, 0), (3, 11)
ACTIONS = {"^": (-1, 0), "v": (1, 0), "<": (0, -1), ">": (0, 1)}

State = tuple[int, int]
QTable = dict[State, dict[str, float]]


def step(state: State, action: str) -> tuple[State, float]:
    """Return the next state and the reward. Moves into a wall leave the agent in place."""
    d_row, d_col = ACTIONS[action]
    row = min(max(state[0] + d_row, 0), ROWS - 1)
    col = min(max(state[1] + d_col, 0), COLS - 1)
    if row == ROWS - 1 and 0 < col < COLS - 1:
        return START, -100.0
    return (row, col), -1.0


def greedy(q: QTable, state: State) -> str:
    return max(q[state], key=q[state].__getitem__)


def train(
    algorithm: str,
    episodes: int = 500,
    alpha: float = 0.5,
    gamma: float = 1.0,
    epsilon: float = 0.1,
    seed: int = 0,
) -> tuple[QTable, list[float]]:
    """Learn action values with "q-learning" or "sarsa"; also return each episode's reward."""
    if algorithm not in ("q-learning", "sarsa"):
        raise ValueError(f"unknown algorithm: {algorithm!r}")
    rng = random.Random(seed)
    q: QTable = {(r, c): dict.fromkeys(ACTIONS, 0.0) for r in range(ROWS) for c in range(COLS)}

    def explore(state: State) -> str:
        return rng.choice(list(ACTIONS)) if rng.random() < epsilon else greedy(q, state)

    returns = []
    for _ in range(episodes):
        state, total = START, 0.0
        action = explore(state)
        while state != GOAL:
            next_state, reward = step(state, action)
            total += reward
            if algorithm == "sarsa":
                # On-policy: bootstrap from the action the agent will really take.
                next_action = explore(next_state)
                target = reward + gamma * q[next_state][next_action]
                q[state][action] += alpha * (target - q[state][action])
            else:
                # Off-policy: bootstrap from the best action, whatever the agent does next.
                target = reward + gamma * max(q[next_state].values())
                q[state][action] += alpha * (target - q[state][action])
                next_action = explore(next_state)
            state, action = next_state, next_action
        returns.append(total)
    return q, returns


def greedy_path(q: QTable, max_steps: int = 100) -> list[State]:
    """Follow the greedy policy from the start; stops at the goal or after max_steps."""
    path = [START]
    while path[-1] != GOAL and len(path) <= max_steps:
        path.append(step(path[-1], greedy(q, path[-1]))[0])
    return path


def render(q: QTable) -> str:
    """Draw the greedy path: arrows on visited cells, C for cliff, G for goal."""
    visited = set(greedy_path(q))

    def cell(state: State) -> str:
        if state == GOAL:
            return "G"
        if state[0] == ROWS - 1 and state != START:
            return "C"
        return greedy(q, state) if state in visited else "."

    return "\n".join(" ".join(cell((r, c)) for c in range(COLS)) for r in range(ROWS))


def main() -> None:
    for algorithm in ("q-learning", "sarsa"):
        q, returns = train(algorithm)
        path = greedy_path(q)
        outcome = f"{len(path) - 1} steps" if path[-1] == GOAL else "does not reach the goal"
        print(f"{algorithm}: greedy path {outcome}, "
              f"mean training reward over the last 100 episodes {sum(returns[-100:]) / 100:.1f}")
        print(render(q), end="\n\n")


if __name__ == "__main__":
    main()
