"""How PPO, GRPO and DPO turn feedback into a weight update, on the smallest possible model.

The prompt is "1+1=" and the model can answer "2" (correct) or "3". It has one weight, the logit z:
P(2) = sigmoid(z). Every gradient is written out by hand, so nothing hides behind autograd.

Run: python -m rl_learning.policy_updates
"""

import math

ANSWERS = ["2", "3", "2", "3"]
REWARDS = [1.0, 0.0, 1.0, 0.0]


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def compute_gae(
    rewards: list[float], values: list[float], gamma: float = 1.0, lam: float = 0.95
) -> list[float]:
    """PPO's advantage per token. values has one more entry than rewards: the terminal value."""
    advantages = [0.0] * len(rewards)
    gae = 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        gae = delta + gamma * lam * gae
        advantages[t] = gae
    return advantages


def group_advantages(rewards: list[float], eps: float = 1e-8) -> list[float]:
    """GRPO's advantage per response: its reward relative to the other answers to the prompt."""
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / len(rewards))
    return [(r - mean) / (std + eps) for r in rewards]


def clipped_gradient(
    z: float, old_z: float, answers: list[str], advantages: list[float], clip: float = 0.2
) -> float:
    """dL/dz for L = -mean(min(ratio * A, clamp(ratio) * A)), the loss PPO and GRPO share."""
    p, old_p = sigmoid(z), sigmoid(old_z)
    total = 0.0
    for answer, advantage in zip(answers, advantages, strict=True):
        prob, old_prob = (p, old_p) if answer == "2" else (1 - p, 1 - old_p)
        ratio = prob / old_prob
        clamped = min(max(ratio, 1 - clip), 1 + clip)
        if clamped * advantage < ratio * advantage:
            continue  # The clipped term is the minimum, and it is constant: no gradient.
        d_prob = p * (1 - p) if answer == "2" else -p * (1 - p)
        total -= advantage * d_prob / old_prob
    return total / len(answers)


def dpo_gradient(z: float, ref_z: float, beta: float = 1.0) -> float:
    """dL/dz for DPO with "2" chosen over "3". log P(2) - log P(3) is z itself here."""
    return beta * (sigmoid(beta * (z - ref_z)) - 1)


def train(algorithm: str, updates: int, lr: float = 0.5) -> list[tuple[float, float]]:
    """Return (P(2), gradient) before each update, reusing one frozen batch throughout."""
    if algorithm == "ppo":
        # One-token answers; the critic expects 0.5 for this prompt.
        advantages = [compute_gae([reward], [0.5, 0.0])[0] for reward in REWARDS]
    elif algorithm == "grpo":
        advantages = group_advantages(REWARDS)
    elif algorithm != "dpo":
        raise ValueError(f"unknown algorithm: {algorithm!r}")

    z, history = 0.0, []
    for _ in range(updates):
        if algorithm == "dpo":
            gradient = dpo_gradient(z, ref_z=0.0)
        else:
            gradient = clipped_gradient(z, 0.0, ANSWERS, advantages)
        history.append((sigmoid(z), gradient))
        z -= lr * gradient
    return history


def main() -> None:
    runs = {name: train(name, updates=9) for name in ("ppo", "grpo", "dpo")}
    print("update  " + "".join(f"{name.upper() + ' P(2)':>11}{'grad':>8}" for name in runs))
    for i, row in enumerate(zip(*runs.values(), strict=True)):
        print(f"{i:>6}  " + "".join(f"{p:>11.2%}{gradient:>8.3f}" for p, gradient in row))


if __name__ == "__main__":
    main()
