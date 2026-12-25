# RL learning

Learning reinforcement learning from scratch: a study path, small Python implementations, and an article on what each one taught.

[Website](https://bichengwang.github.io/rl/) · [Code](https://github.com/BichengWang/rl) · [MIT license](https://github.com/BichengWang/rl/blob/main/LICENSE)

## Quick start

You need [uv](https://docs.astral.sh/uv/) and Python 3.10 or newer. The lessons use only the standard library.

```bash
git clone https://github.com/BichengWang/rl.git
cd rl
uv run python -m rl_learning.cliff_walking
```

## The idea in one minute

An agent sees a state $s$, takes an action $a$, gets a reward $r$ and lands in a new state $s'$. It wants the policy that collects the most reward over time, with later rewards discounted by $\gamma$. The value of an action under the best policy satisfies the Bellman optimality equation:

$$
Q^*(s, a) = \mathbb{E}\left[r + \gamma \max_{a'} Q^*(s', a')\right]
$$

Many RL methods either estimate values like this one, improve a policy directly, or do both.

## Articles

What each lesson taught, with code and results you can reproduce.

| Article | What you learn | Code |
| --- | --- | --- |
| [Cliff walking: why SARSA takes the long way round](https://bichengwang.github.io/rl/articles/cliff-walking/) | On-policy and off-policy learning, and what exploration costs | [cliff_walking.py](https://github.com/BichengWang/rl/blob/main/src/rl_learning/cliff_walking.py) |
| [PPO, GRPO and DPO, one step at a time](https://bichengwang.github.io/rl/articles/ppo-grpo-dpo/) | How three ways to train a language model turn feedback into a weight update, with interactive figures | [policy_updates.py](https://github.com/BichengWang/rl/blob/main/src/rl_learning/policy_updates.py) |
| [Twelve questions about LLM post-training](https://bichengwang.github.io/rl/articles/post-training-questions/) | Choosing a method, the maths behind it, and running it in practice | |

## Study path

| Step | Topic | Read | Build |
| --- | --- | --- | --- |
| 1 | Bandits and exploration | Sutton & Barto, ch. 2 | An epsilon-greedy and a UCB bandit |
| 2 | MDPs and dynamic programming | Sutton & Barto, ch. 3–4 | Value iteration on a grid |
| 3 | Monte Carlo and temporal difference | Sutton & Barto, ch. 5–6 | [Cliff walking](https://bichengwang.github.io/rl/articles/cliff-walking/) |
| 4 | Deep Q-learning | [DQN](https://arxiv.org/abs/1312.5602) | DQN on CartPole |
| 5 | Policy gradients | Sutton & Barto, ch. 13; [GAE](https://arxiv.org/abs/1506.02438) | REINFORCE, then actor-critic |
| 6 | Stable policy updates | [TRPO](https://arxiv.org/abs/1502.05477), [PPO](https://arxiv.org/abs/1707.06347) | PPO on CartPole |
| 7 | Continuous control | [SAC](https://arxiv.org/abs/1801.01290) | SAC on Pendulum |
| 8 | RL for language models | [InstructGPT](https://arxiv.org/abs/2203.02155), [DPO](https://arxiv.org/abs/2305.18290), [GRPO](https://arxiv.org/abs/2402.03300) | GRPO on a small model |

## Resources

**Books and courses**

- [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html), Sutton & Barto. Free online, and the place to start.
- [David Silver's RL course](https://davidstarsilver.wordpress.com/teaching/), lectures that follow the book closely.
- [Spinning Up in Deep RL](https://spinningup.openai.com/en/latest/), OpenAI. A short bridge from theory to deep RL code.
- [CS 285: Deep Reinforcement Learning](https://rail.eecs.berkeley.edu/deeprlcourse/), UC Berkeley.
- [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course/unit0/introduction), hands-on.
- [RLHF Book](https://rlhfbook.com/), Nathan Lambert. Post-training for language models.

**Libraries**

- [Gymnasium](https://gymnasium.farama.org/): standard environments.
- [CleanRL](https://github.com/vwxyzjn/cleanrl): single-file implementations, good for reading.
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/en/master/): tested implementations, good for using.
- [TRL](https://huggingface.co/docs/trl/index): RL and preference tuning for language models.

## Development

```bash
uv run pytest
uv run ruff check .
uv run --group docs mkdocs serve   # preview the website
```

The website is deployed from `main`. This README is its home page, and each article is a Markdown file in `docs/articles/`. To publish one, add the file, then link it under `nav` in `mkdocs.yml` and in the Articles table above.

## License

[MIT](https://github.com/BichengWang/rl/blob/main/LICENSE)
