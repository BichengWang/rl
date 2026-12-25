# Twelve questions about LLM post-training

*December 25, 2026*

Post-training turns a pretrained language model into one that is useful for a task. These twelve questions cover the maths, the engineering and the product decisions. Each one starts with a short answer. If PPO, GRPO and DPO are new to you, read [the step-by-step comparison](ppo-grpo-dpo.md) first.

All product figures below are made-up examples.

**The maths:** [1](#q1) · [2](#q2) · [3](#q3) · [4](#q4) · [5](#q5) · [6](#q6)  **In practice:** [7](#q7) · [8](#q8) · [9](#q9) · [10](#q10) · [11](#q11) · [12](#q12)

## 1. When do you choose SFT, DPO, PPO or GRPO? { #q1 }

**Short answer:** choose by the feedback you have, and by whether the model needs to try things you have no examples of.

```mermaid
flowchart TD
  A(Good example answers?) -->|yes| B[SFT first, as a baseline]
  A -->|no| C(What feedback is there?)
  B --> C
  C -->|better and worse pairs| D[DPO]
  C -->|a score for any new answer| E(Can several answers to one prompt be compared?)
  E -->|yes| F[GRPO]
  E -->|no, or rewards come late| G[PPO]
```

| | SFT | DPO | PPO | GRPO |
| --- | --- | --- | --- | --- |
| Learns from | Example answers | Preference pairs | Rewards | Rewards compared within a group |
| Tries new answers while training | No | No | Yes | Yes |
| Trains a critic | No | No | Yes | No |
| Main limit | Can only imitate | Covers only the pairs | Complexity, critic cost | Sampling cost, equal rewards |

Start with SFT and measure what still fails. Add RL when trying new answers is worth its cost.

## 2. How does the policy gradient change token probabilities? { #q2 }

**Short answer:** it raises the probability of sampled tokens that did better than expected and lowers it for those that did worse.

The goal is the highest expected reward over sampled trajectories $\tau$:

$$
J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[R(\tau)]
$$

Since $\nabla P = P\, \nabla \log P$, the gradient is an average we can estimate from samples:

$$
\nabla_\theta J = \mathbb{E}\left[R(\tau)\, \nabla_\theta \log P_\theta(\tau)\right]
$$

The environment doesn't depend on $\theta$, so only the token probabilities remain. Rewards from before a token can't be its doing, and subtracting a baseline doesn't change the average. That leaves the advantage $A_t$:

$$
\nabla_\theta J = \mathbb{E}\left[\sum_t A_t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)\right]
$$

For one sampled token $a$ with logits $z$ and probabilities $p$, the loss $-A \log p_a$ has a simple gradient:

$$
\frac{\partial L}{\partial z_j} = A\,(p_j - \mathbf{1}[j = a])
$$

Say the prompt is `1+1=`, the model samples "2", and $A = 1$:

| Token | Probability | Gradient | Logit moves |
| --- | ---: | ---: | :---: |
| 1 | 0.2 | +0.2 | ↓ |
| **2** | 0.5 | −0.5 | ↑ |
| 3 | 0.3 | +0.3 | ↓ |

A negative advantage reverses every arrow. The reward itself is never differentiated; it only scales the gradient of the log-probability.

## 3. Why does PPO use both min and clip? { #q3 }

**Short answer:** clip stops a token that has already moved far enough. Min keeps the push for a token that moved the wrong way.

$$
L = \mathbb{E}_t\left[\min\big(r_t A_t,\ \operatorname{clip}(r_t, 1-\epsilon, 1+\epsilon)\, A_t\big)\right], \qquad r_t = \frac{\pi_\theta(a_t \mid s_t)}{\pi_\text{old}(a_t \mid s_t)}
$$

Move the ratio and watch where the solid line goes flat ($\epsilon = 0.2$). The dashed diagonal is the objective without clipping.

<div class="rl-widget" id="clipping">This figure needs JavaScript.</div>

Take a good token whose probability has halved, so $r = 0.5$. With clip alone the objective would be a constant 0.8, and nothing would correct the mistake. Min picks 0.5, which still has a gradient.

Clipping is not a hard limit on how far the policy moves. Track the KL divergence and the share of clipped tokens as well.

## 4. What are the current, old and reference policies? { #q4 }

**Short answer:** the current policy is being trained, the old one wrote the samples, and the reference one marks where training started.

| Policy | Purpose | Changes |
| --- | --- | --- |
| $\pi_\theta$, current | The model being trained | After every optimizer step |
| $\pi_\text{old}$, old | Wrote this batch of answers | With every new batch |
| $\pi_\text{ref}$, reference | Keeps earlier behaviour | Usually never, within a stage |

Current against old limits each batch's change, through the ratio. Current against reference limits the total drift, through a penalty on $D_\text{KL}(\pi_\theta \,\|\, \pi_\text{ref})$.

**If current and old start out identical, why does anything change?** The ratio is 1, but its gradient is not zero: $\nabla_\theta r_t = r_t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)$.

## 5. How does GAE balance bias and variance? { #q5 }

**Short answer:** $\lambda$ sets how far to trust the critic's forecast compared with the rewards that really arrived.

$$
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t), \qquad A_t = \delta_t + \gamma \lambda A_{t+1}
$$

| $\lambda$ | Relies on | Bias | Variance |
| ---: | --- | --- | --- |
| 0 | The critic, one step ahead | High if the critic is poor | Low |
| 0.95 | A mix | Medium | Medium |
| 1 | The rewards of the whole episode | Low | High |

```python
def compute_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    """values has one more entry than rewards; dones marks true episode ends."""
    advantages, gae = [0.0] * len(rewards), 0.0
    for t in reversed(range(len(rewards))):
        alive = 0.0 if dones[t] else 1.0
        delta = rewards[t] + gamma * values[t + 1] * alive - values[t]
        gae = delta + gamma * lam * alive * gae
        advantages[t] = gae
    return advantages
```

On long tasks, check how well the critic predicts before lowering $\lambda$.

## 6. What if every GRPO answer gets the same reward? { #q6 }

**Short answer:** every advantage is zero, so that group teaches nothing.

GRPO compares answers within a group. If all are right, or all are wrong, there is nothing to compare. With a success rate $p$ and $G$ independent answers, the chance of a mixed group is:

$$
P(\text{mixed}) = 1 - p^G - (1 - p)^G
$$

<div class="rl-widget" id="groups">This figure needs JavaScript.</div>

With groups of 8, a prompt solved 1% of the time gives a mixed group only 7.7% of the time. At 50% it is 99.2%.

| What you see | What to try |
| --- | --- |
| All correct | Harder prompts |
| All wrong | Easier prompts first, or better SFT examples |
| Nearly identical answers | A higher sampling temperature |
| A reward that is too coarse | Partial credit, once checked |
| Many wasted groups | Skip them and sample more, as [DAPO](https://arxiv.org/abs/2503.14476) does |

Larger groups are mixed more often, but the same budget then covers fewer prompts.

## 7. How do you assign credit in a 20-step agent task? { #q7 }

**Short answer:** start with the final outcome, add estimates for each step, and pay for replays only at the decisions that matter.

Suppose an agent picks an outdated memory at step 7 and fails at step 20. A reward for the whole run blames all 20 steps equally.

| Method | How it works | Cost | Credit for |
| --- | --- | --- | --- |
| GRPO on the outcome | Compares whole runs | Low | The run |
| PPO with GAE | A critic values each state | Medium | Each step or token |
| Process reward model | A model scores each step | Medium to high | Each step |
| Replays from one state | Tries other actions and compares | High | One decision |

Replays estimate the value of an action by averaging what follows it:

$$
Q(s_t, a_t) \approx \frac{1}{K} \sum_{k=1}^{K} R(\tau_k), \qquad A_t = Q(s_t, a_t) - V(s_t)
$$

| Step | Action | $Q$ | $V$ | Advantage |
| ---: | --- | ---: | ---: | ---: |
| 3 | Search memory | 0.85 | 0.80 | +0.05 |
| 7 | Pick the outdated memory | 0.10 | 0.75 | **−0.65** |
| 12 | Call the tool correctly | 0.12 | 0.10 | +0.02 |

Step 12 was fine even though the run failed. In the loss, include only tokens the model wrote, and mask out tool results.

## 8. Reward goes up and quality goes down. What now? { #q8 }

**Short answer:** hold the release, then find out whether the reward, the data, the training code or the serving setup is to blame.

| Suspect | Check | Fix |
| --- | --- | --- |
| The model games the reward | Read high-reward failures | A better reward |
| The reward model is biased | Compare with fresh human ratings | New preference pairs |
| Training data is unlike real use | Compare the two by segment | Rebalance the data |
| Too much optimization | Plot reward against quality and KL | Stop earlier, regularize |
| Answers all look alike | Measure entropy and diversity | Adjust exploration |
| A training bug | Audit masks, rewards and log-probabilities | Fix it |
| Serving differs from training | Run the same input through both | Align templates, tools and decoding |

For example, a reward for recalling memories can teach an agent to recall everything:

| | Before | After |
| --- | ---: | ---: |
| Training reward | 0.65 | 0.92 |
| Memory recall | 80% | 96% |
| Memory precision | 90% | 60% |
| Task success | 85% | 72% |

Reward the finished task instead, with a small cost for needless recalls. Keep one evaluation set entirely outside training: optimizing hard against a learned reward is [known to make true quality fall](https://arxiv.org/abs/2210.10760).

## 9. How do you build and check a reward model? { #q9 }

**Short answer:** treat it as its own product, with its own data, tests and monitoring.

```mermaid
flowchart LR
  A[Define what good means] --> B[Collect preference pairs]
  B --> C[Train]
  C --> D[Test offline]
  D --> E[Small RL run]
  E --> F[Human check]
  F -->|new failures| B
```

Use code to check anything code can check, such as a citation or a test result. Use a learned model for the subjective parts. The usual training loss makes the preferred answer $y_w$ score above the rejected one $y_l$, as in [InstructGPT](https://arxiv.org/abs/2203.02155):

$$
L = -\mathbb{E}\left[\log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)\right]
$$

| Test | What it catches |
| --- | --- |
| Accuracy on unseen pairs | Poor ranking |
| Calibration | False confidence |
| Other domains | Poor generalization |
| Pairs of equal length | A taste for long answers |
| Adversarial answers | Ways to game it |
| Best-of-N sampling | What happens under optimization |

A reward model can do well offline and still fail in RL, because training actively looks for its weak spots.

## 10. How do you avoid forgetting old skills? { #q10 }

**Short answer:** set a floor for every skill you need to keep, and test against it.

$$
\max_\theta J_\text{domain}(\theta) \quad \text{subject to} \quad M_k(\theta) \ge M_k(\theta_0) - \epsilon_k
$$

| Technique | What it does |
| --- | --- |
| Mix in general data | Keeps practising old skills |
| KL penalty | Limits drift from the reference model |
| Lower learning rate, early stopping | Smaller changes |
| LoRA or adapters | Fewer weights change |

InstructGPT reduced its losses on general benchmarks by mixing pretraining updates into RL. None of these techniques guarantees anything, so write the limits down before training, for example "task success up 5 points, general reasoning down no more than 1".

## 11. How do you double RL throughput on the same GPUs? { #q11 }

**Short answer:** profile the whole loop first. Sampling is often the slowest part, and speeding up one part is rarely enough.

| Part | Now | Target |
| --- | ---: | ---: |
| Sample answers | 70 s | 28 s |
| Rewards and tools | 10 s | 5 s |
| Train | 15 s | 13 s |
| Sync weights | 5 s | 4 s |
| **Total** | **100 s** | **50 s** |

Amdahl's law shows why. Doubling the speed of sampling alone, at 70% of the time, gives:

$$
S = \frac{1}{0.3 + 0.7 / 2} = 1.54
$$

| Bottleneck | What to try |
| --- | --- |
| Sampling | Continuous batching, prefix caching |
| A few very long answers | Group by length, schedule asynchronously |
| Tools and rewards | Run in parallel, batch, cache where safe |
| Padding in training | Pack sequences together |
| Idle GPUs | Overlap sampling with training |
| Weight sync | Faster resharding, as in [HybridFlow](https://arxiv.org/abs/2409.19256) |

Overlapping means some answers come from a slightly older model, so watch the ratios, KL and clipped share. The number to improve is quality gained per GPU-hour, not tokens per second.

## 12. Improve the model, the harness, retrieval or the data? { #q12 }

**Short answer:** replace one part at a time with a perfect version, and see how much the result improves.

The *harness* is the code around the model: prompts, tools and control flow.

| Experiment | Task success | Gain |
| --- | ---: | ---: |
| Baseline | 62% | |
| Perfect retrieval | 84% | **+22** |
| Perfect tool choice | 70% | +8 |
| Stronger model | 68% | +6 |
| Better examples | 66% | +4 |
| Perfect retrieval and stronger model | 91% | +29 |

Here retrieval comes first. Then check how much of the 22 points a real improvement can win. The gains don't simply add up, because the parts affect each other.

| Failure | Where to work |
| --- | --- |
| The model lacks a current fact | Retrieval |
| The fact was found but never reached the model | Context building |
| The model had the evidence and ignored it | SFT, DPO or RL |
| It keeps choosing the wrong tool | Harness or training |
| No example shows the behaviour | Training data |
| A fixed workflow keeps failing | Harness |

## Read more

- [Spinning Up: Introduction to Policy Optimization](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html) (question 2)
- [Spinning Up: PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html) (questions 3 and 4)
- [Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438) (questions 5 and 7)
- [DeepSeekMath](https://arxiv.org/abs/2402.03300) (questions 1, 4 and 6)
- [HybridFlow](https://arxiv.org/abs/2409.19256) (question 11)

<script src="../../assets/post-training.js"></script>
