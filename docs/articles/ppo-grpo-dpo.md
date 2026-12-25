# PPO, GRPO and DPO, one step at a time

*December 25, 2026 · [Code](https://github.com/BichengWang/rl/blob/main/src/rl_learning/policy_updates.py)*

PPO, GRPO and DPO all train a language model from feedback, and all end in the same place: a gradient that changes the weights. They differ in where the learning signal comes from. This page follows one tiny example, `1+1=`, from the prompt to the weight update.

## The nine steps of PPO and GRPO

Press **Play**, or click a step.

<div class="rl-widget" id="walkthrough">This figure needs JavaScript.</div>

Steps 4 to 6 are the whole difference:

- **PPO** trains a second model, the *critic*, to predict the reward. It gives each token its own credit.
- **GRPO** samples several answers to the same prompt and compares them with each other. It needs no critic, but every token in an answer gets the same credit.

Steps 7 to 9 are shared. GRPO removes the critic, not the old policy.

## Advantages in numbers

An *advantage* says how much better something went than expected. PPO computes it with generalized advantage estimation (GAE), working backwards from the last token:

$$
\delta_t = r_t + \gamma V_{t+1} - V_t, \qquad A_t = \delta_t + \gamma \lambda A_{t+1}
$$

GRPO normalizes each answer's reward within its group:

$$
A_i = \frac{R_i - \operatorname{mean}(R)}{\operatorname{std}(R) + \varepsilon}
$$

For the correct answer in the figure, with $\gamma = 1$ and $\lambda = 0.95$:

| | The | answer | is | 2 |
| --- | ---: | ---: | ---: | ---: |
| Reward | 0 | 0 | 0 | 1 |
| Critic's guess | 0.3 | 0.4 | 0.5 | 0.9 |
| **PPO advantage** | 0.642 | 0.570 | 0.495 | 0.100 |
| **GRPO advantage** | 1 | 1 | 1 | 1 |

The final token gets little credit from PPO, because by then the critic already expected a correct answer.

## From advantage to weights

Now shrink the model to a single weight $z$, with $P(2) = \sigma(z)$ and $P(3) = 1 - P(2)$. It starts at $z = 0$, so both answers have a 50% chance. The learning rate is 0.5.

PPO and GRPO use the same loss, where $\rho$ is the new probability of an answer divided by its old one:

$$
L = -\operatorname{mean}\big[\min(\rho A,\ \operatorname{clip}(\rho, 0.8, 1.2)\, A)\big]
$$

DPO skips rewards and advantages. It takes a pair, "2" preferred to "3", and widens the gap between them relative to a frozen reference model:

$$
L = -\log \sigma\left(\beta \left[\log\frac{\pi_\theta(\text{2})}{\pi_\text{ref}(\text{2})} - \log\frac{\pi_\theta(\text{3})}{\pi_\text{ref}(\text{3})}\right]\right)
$$

Here is the first update, with $\beta = 1$ and four sampled answers: 2, 3, 2, 3.

| | PPO | GRPO | DPO |
| --- | ---: | ---: | ---: |
| Signal for "2" and "3" | +0.5, −0.5 | +1, −1 | chosen, rejected |
| Loss before | 0 | 0 | 0.693 |
| Gradient | −0.25 | −0.50 | −0.50 |
| New $z$ | 0.125 | 0.250 | 0.250 |
| **New P(2)** | **53.12%** | **56.22%** | **56.22%** |

Two things are easy to misread here:

- **A loss of zero is not a gradient of zero.** The good and bad answers cancel in the loss, but their gradients push the same way.
- **GRPO isn't faster by nature.** Its step is twice as large because it normalizes advantages. PPO is often run with normalized advantages too.

## Keep updating

Click **Update once** a few times. Then click **New batch**, which sets $\pi_\text{old}$ to the current model.

<div class="rl-widget" id="simulator">This figure needs JavaScript.</div>

What to look for:

1. **PPO and GRPO stop on their own.** Once "2" is more than 1.2 times as likely as before, the clipped loss goes flat. PPO stops at 62.09% and GRPO at 62.16%. Both are past 60%, because clipping removes the push but isn't a hard limit.
2. **A new batch starts them again.** The ratio goes back to 1.
3. **DPO never stops.** Its gradient only shrinks, so it can keep training on the same pair. That is one reason to watch for overfitting.
4. **Set all four rewards to the same value.** GRPO's signal disappears. PPO still learns if the critic's guess was wrong.

The simulator keeps the same four answers in every batch. Real training samples new ones from the current model.

## Three policies, three jobs

| Model | What it is for | PPO | GRPO | DPO |
| --- | --- | :---: | :---: | :---: |
| $\pi_\theta$, current | The model being trained | Yes | Yes | Yes |
| $\pi_\text{old}$, old | Wrote the answers; refreshed each batch | Yes | Yes | No |
| $\pi_\text{ref}$, reference | Frozen anchor that limits drift | Common | Common | Yes |
| $V_\phi$, critic | Predicts the reward | Yes | No | No |

In practice nobody keeps a second full model for $\pi_\text{old}$. Its log-probabilities are saved when the answers are sampled.

## The same thing in PyTorch

Only the source of the signal changes. Backpropagation and the optimizer step are identical.

```python
import torch
import torch.nn.functional as F


def policy_loss(logp, old_logp, advantage, clip=0.2):  # PPO and GRPO
    ratio = torch.exp(logp - old_logp)
    return -torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage).mean()


def dpo_loss(logp, ref_logp, beta=1.0):  # index 0 is chosen, index 1 is rejected
    return -F.logsigmoid(beta * ((logp[0] - logp[1]) - (ref_logp[0] - ref_logp[1])))


answers = torch.tensor([0, 1, 0, 1])  # 0 means "2", 1 means "3"
rewards = torch.tensor([1.0, 0.0, 1.0, 0.0])
frozen = torch.log(torch.tensor([0.5, 0.5]))  # the old and the reference policy
advantages = {
    "PPO": rewards - 0.5,  # the critic guessed 0.5
    "GRPO": (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-8),
}

for name in ("PPO", "GRPO", "DPO"):
    z = torch.tensor(0.0, requires_grad=True)
    optimizer = torch.optim.SGD([z], lr=0.5)
    for _ in range(5):
        logp = F.log_softmax(torch.stack([z, torch.zeros_like(z)]), dim=0)
        if name == "DPO":
            loss = dpo_loss(logp, frozen)
        else:
            loss = policy_loss(logp[answers], frozen[answers], advantages[name])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(name, f"P(2) = {torch.sigmoid(z).item():.2%}")
```

It prints 62.09%, 62.16% and 72.77%. The [version in this repo](https://github.com/BichengWang/rl/blob/main/src/rl_learning/policy_updates.py) writes out the gradients by hand and needs only the standard library:

```bash
uv run python -m rl_learning.policy_updates
```

## Which one to use

| | PPO | GRPO | DPO |
| --- | --- | --- | --- |
| Needs | A reward for each answer | A reward for each answer | Pairs of better and worse answers |
| Samples new answers while training | Yes | Yes | No |
| Credit | Per token | Per answer | Per pair |
| Main cost or risk | Training a good critic | Groups where every reward is equal | Limited to what the pairs cover |
| A good first try when | Rewards come late, over many steps | Answers can be checked automatically | You already have preference data |

These are starting points. Test them on your own task.

## Read more

- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) (PPO)
- [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438) (GAE)
- [DeepSeekMath](https://arxiv.org/abs/2402.03300) (GRPO)
- [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) (DPO)

Next: [twelve questions about LLM post-training](post-training-questions.md).

<script src="../../assets/policy-updates.js"></script>
