# Cliff walking: why SARSA takes the long way round

*December 25, 2026 · [Code](https://github.com/BichengWang/rl/blob/main/src/rl_learning/cliff_walking.py)*

Q-learning finds the shortest path along a cliff and keeps falling off it. SARSA takes a longer path and earns more while it learns. The two algorithms differ by one term, and the difference disappears when the agent stops exploring.

## The problem

This is Example 6.6 from [Sutton & Barto](http://incompleteideas.net/book/the-book-2nd.html). The agent crosses a 4×12 grid from the bottom-left corner to the bottom-right one. Each step costs 1. The cells in between are a cliff: stepping there costs 100 and sends the agent back to the start.

Both algorithms keep a table of action values $Q(s, a)$ and move each value towards a target after every step. Both explore the same way: with probability $\epsilon = 0.1$ they take a random action, and otherwise the best one they know. Only the target differs.

| Algorithm | Target | Question it answers |
| --- | --- | --- |
| Q-learning | $r + \gamma \max_{a'} Q(s', a')$ | How good is this if I act perfectly from here on? |
| SARSA | $r + \gamma Q(s', a')$ | How good is this if I keep acting the way I do now? |

Q-learning is *off-policy*: it learns about the best policy while following another one. SARSA is *on-policy*: it learns about the policy it follows, random moves included.

## What they learn

After 500 episodes, with random seed 0:

```text
q-learning (13 steps)        sarsa (17 steps)
. . . . . . . . . . . .      > > > > > > > > > > v .
. . . . . . . . . . . .      ^ . . . . . . . . . > v
> > > > > > > > > > > v      ^ . . . . . . . . . . v
^ C C C C C C C C C C G      ^ C C C C C C C C C C G
```

Beside the cliff, a random move can cost 100. SARSA's values include that risk, so it stays away. Q-learning's values assume no more random moves, so the edge looks safe.

## Exploration causes the gap

The table shows the average reward per episode over the last 100 of 500 episodes, across 100 seeds, with a step size of 0.5.

| Exploration rate | Q-learning | SARSA |
| ---: | ---: | ---: |
| 0 | -13.0 | -13.0 |
| 0.01 | -16.1 | -16.8 |
| 0.05 | -29.6 | -21.5 |
| 0.1 | -50.8 | -26.9 |
| 0.2 | -107.0 | -41.1 |

The more the agent explores, the more SARSA's caution pays. At 0.01 there is little left to be cautious about, and Q-learning is slightly ahead.

With no random moves at all, both find the shortest path on every seed. That looks odd, since the agent never explores on purpose. The reason is the starting table: every value starts at 0, which is better than any real outcome here, so an action the agent hasn't tried always looks attractive. Sutton & Barto call this *optimistic initial values*.

## A learned policy can break between episodes

At a step size of 0.5, SARSA's greedy policy (its best known action in every cell, with no random moves) did not reach the goal on 20 of 100 seeds after 500 episodes. It got stuck in a loop or against a wall.

These were not failed runs. On all 20 seeds, the greedy policy reached the goal again within 18 more episodes, and on 10 of them after just one. But at any given moment some seeds are broken: 17 of 100 after 600 episodes, 10 after 1,000 and 13 after 2,000.

A large step size lets one unlucky fall rewrite a value, and the greedy path changes with it. A smaller step size and more training fix it here: at 0.1, 5 seeds fail after 500 episodes and none after 5,000. Q-learning's greedy path was the shortest one on every seed in every setting tested.

## Takeaways

1. **Ask which policy a value describes.** Q-learning values the best policy; SARSA values the one it is following.
2. **Training reward and the final policy are separate results.** Q-learning wins on one and loses on the other.
3. **Don't judge a run by one snapshot.** Check several seeds and more than one point in training.

## Run it yourself

```bash
git clone https://github.com/BichengWang/rl.git
cd rl
uv run python -m rl_learning.cliff_walking
```

To reproduce a row of the table, change `epsilon` here and run it with `uv run python`:

```python
from rl_learning.cliff_walking import train

for algorithm in ("q-learning", "sarsa"):
    rewards = [train(algorithm, epsilon=0.05, seed=seed)[1][-100:] for seed in range(100)]
    print(algorithm, round(sum(map(sum, rewards)) / 10_000, 1))
```
