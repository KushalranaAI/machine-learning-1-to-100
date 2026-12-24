---
title: Multi-Armed Bandits
order: 1
summary: The exploration-exploitation dilemma in its purest form - action values, incremental means, ε-greedy, UCB1, Thompson sampling and regret.
level: intermediate
minutes: 40
why: Every A/B test, recommendation slot and ad auction is a bandit problem - and the exploration strategies here (optimism, randomisation, posterior sampling) reappear in all of reinforcement learning.
background: Thompson proposed posterior sampling in 1933 for clinical trials. Robbins formalised bandits in 1952; Lai & Robbins (1985) proved regret lower bounds; Auer et al. introduced UCB1 (2002).
use_cases:
  - Adaptive A/B testing (send more traffic to the winning variant)
  - News/ads/recommendation slot selection
  - Clinical trials, dynamic pricing
where_used:
  - 05-digit-recognizer
code:
  - mlscratch/rl.py:MultiArmedBandit
demo: demo.py
workflow: |
  flowchart LR
    A[estimates Q a, counts N a] --> B{choose arm}
    B -->|ε-greedy| C[random with prob ε else argmax Q]
    B -->|UCB| D[argmax Q + c√ ln t / N]
    B -->|Thompson| E[sample from posterior, argmax]
    C & D & E --> F[pull, observe reward r]
    F --> G[Q ← Q + r − Q / N]
    G --> A
---

You have ten options, each pays a noisy reward with an unknown average, and every round spent learning about one option is a round not spent on the best one. This is the **multi-armed bandit** problem, and it isolates the trade-off between exploration and exploitation with nothing else in the way: there are no states and no delayed consequences. Estimating each option takes one line of arithmetic. Deciding how many rounds to spend on options that look worse is the whole problem, and the three standard answers, randomise, be optimistic, or sample from a posterior, reappear in every method later in this part.

## The problem

There are $k$ **arms** (the options; the name comes from slot machines), and arm $a$ has an unknown mean reward $q_*(a)$. In round $t$ you pull one arm $a_t$ and observe a reward drawn from that arm's distribution. You learn nothing about the arms you did not pull. That is the difference from supervised learning, where every example comes with its label: here the data you collect depends on your own choices, and an arm you stop pulling never gets the chance to correct an unlucky early estimate.

Performance is measured by **regret**, the expected reward given up by not pulling the best arm every time:

$$
\text{Regret}(T) = T\,q_* - \sum_{t=1}^T q_*(a_t), \qquad q_* = \max_a q_*(a)
$$

Regret uses the true means, not the sampled rewards, so only a simulation that knows the means can compute it. Each pull of arm $a$ adds its **gap** $\Delta_a = q_* - q_*(a)$. A strategy that keeps pulling any worse arm at a constant rate has regret that grows linearly in $T$. Lai and Robbins (1985) proved that no strategy can do better than logarithmic growth, so a good strategy is one whose regret is $O(\log T)$: its average loss per round goes to zero.

## Estimating action values incrementally

The natural estimate of an arm's value is the mean of the rewards it has paid, $Q_n = \frac1n\sum_{i=1}^n r_i$. It can be updated without storing the rewards:

$$
Q_{n+1} = Q_n + \frac{1}{n+1}\big(r_{n+1} - Q_n\big) \qquad \text{new estimate = old + step × (target − old)}
$$

Take rewards $1.0$, $0.0$, $2.0$. The estimates are $Q_1 = 1.0$, then $Q_2 = 1.0 + \tfrac12(0.0 - 1.0) = 0.5$, then $Q_3 = 0.5 + \tfrac13(2.0 - 0.5) = 1.0$, which is the mean of the three. Each arm needs two numbers, its estimate and its count, and the line `values[a] += (r - values[a]) / counts[a]` in `mlscratch/rl.py` is this formula.

The step size $1/n$ weights every past reward equally, which is correct only while the arm's mean stays fixed. If it drifts, as the click rate of an advert does over weeks, replace $1/n$ with a constant $\alpha$. A reward that is $j$ steps old then has weight $\alpha(1-\alpha)^j$, and with $\alpha = 0.1$ its influence halves about every 6.6 steps. The price is an estimate that never settles, because the newest reward always moves it by a tenth of the error. This "move towards the target" form, with a constant $\alpha$, is the template for the temporal-difference updates in lesson 3.

## Strategies

**Greedy** always pulls the arm with the highest estimate. It fails because it never tests its own beliefs. In `MultiArmedBandit.run` every estimate starts at 0 and ties go to the lowest index, so greedy pulls arm 0 first and stays on it for as long as its estimate remains above the untouched zeros of the others. **ε-greedy** repairs that with randomness: with probability $\varepsilon$ it pulls an arm uniformly at random, otherwise it pulls the greedy one. Every arm is sampled forever, so every estimate converges. The cost is that a constant $\varepsilon$ spends that fraction of all rounds on random arms however much has been learned, which makes the regret linear with slope at least $\varepsilon$ times the average gap.

**UCB1** explores by optimism. It adds to each estimate a bonus the width of a confidence interval and pulls the arm with the highest total:

$$
a_t = \arg\max_a\left[Q_t(a) + c\sqrt{\frac{\ln t}{N_t(a)}}\right]
$$

$N_t(a)$ is the number of pulls of arm $a$ so far. Quadrupling it halves the bonus, and $\ln t$ in the numerator makes the bonus of a neglected arm creep upwards until it is tried again. At $t = 100$, an arm with $Q = 0.7$ and $N = 80$ scores $0.7 + \sqrt{4.605/80} = 0.940$ with $c = 1$, and an arm with $Q = 0.5$ and $N = 5$ scores $0.5 + \sqrt{4.605/5} = 1.460$, so the second is pulled although its estimate is lower. An arm is explored only while it might still be the best. Auer, Cesa-Bianchi and Fischer (2002) proved logarithmic regret for rewards in $[0, 1]$ with $c = \sqrt2$.

**Thompson sampling** keeps a posterior distribution over each arm's mean, draws one sample from each posterior, and pulls the arm whose sample is largest. An arm is therefore chosen with the probability that it is the best one under the current beliefs. The code uses a Gaussian posterior and samples from $\mathcal N\big(Q(a),\, 1/(N(a)+1)\big)$, whose standard deviation shrinks as the arm is pulled. For click data the usual posterior is a Beta distribution over the click rate.

| Strategy | How it explores | Regret |
|----------|-----------------|--------|
| Greedy | never | linear |
| ε-greedy, constant ε | uniformly at random, forever | linear, slope ≥ ε × mean gap |
| UCB1 | bonus that shrinks with $N_t(a)$ | logarithmic |
| Thompson sampling | sampling from the posterior | logarithmic |

## Worked example: ten arms, 5,000 pulls

`demo.py` runs every strategy on ten arms with means $0.2, 0.5, 0.45, 0.8, 0.3, 0.75, 0.1, 0.6, 0.35, 0.55$ and rewards drawn from $\mathcal N(\text{mean}, 1)$, and averages the exact regret over 30 seeds. The best arm pays $0.8$ and the runner-up $0.75$. That gap of $0.05$ is one twentieth of the noise, which is what makes the problem hard.

The demo records which arm was chosen at each step and adds up the gaps of those arms, so the regret it reports is exact and carries no reward noise. It prints the regret at two checkpoints because their ratio identifies the growth rate. From step 1,000 to step 5,000, linear regret multiplies by 5 and logarithmic regret by $\ln 5000 / \ln 1000 = 1.23$. Before reading the table, predict which strategy pulls the best arm most often, and whether a larger exploration constant helps UCB1.

| Strategy | Pulls of the best arm | Regret at 1,000 | Regret at 5,000 |
|----------|----------------------|-----------------|-----------------|
| Greedy | 23.2% | 288.1 | 1,428.1 |
| ε-greedy, ε = 0.1 | 54.6% | 120.1 | 343.8 |
| UCB1, c = 1 | 68.2% | 103.7 | 188.4 |
| UCB1, c = 2 | 50.7% | 181.7 | 464.1 |
| Thompson sampling | 72.1% | 103.5 | 202.6 |

Greedy's regret multiplies by 4.96, about $0.29$ per pull: it is linear. ε-greedy exploits on 90% of rounds and still pulls the best arm only 54.6% of the time, because, counting pulls per arm in the same runs, 30.3% go to the $0.75$ arm. The reason is sample size. Exploration gives each arm about $5000 \times 0.1 / 10 = 50$ random pulls, and after 50 pulls the standard error of an estimate is $1/\sqrt{50} = 0.14$, nearly three times the gap it has to resolve. Its regret rises by $(343.8 - 120.1)/4000 = 0.056$ per pull between the two checkpoints and would continue at that rate.

UCB1 with $c = 1$ and Thompson sampling add $0.021$ and $0.025$ per pull over the same interval, less than half of ε-greedy's rate. Their ratios are 1.8 and 2.0, between the two reference values: after 5,000 pulls they are still separating the $0.75$ arm from the best one. UCB1 with $c = 2$ ends worse than ε-greedy. Its bonus is twice as wide, so it keeps returning to arms that the data has already ruled out. The constant $c$ encodes an assumption about how noisy the rewards are, and a wrong assumption costs more here than the choice between UCB1 and Thompson sampling.

## What it costs and where it breaks

Each strategy needs something the problem statement does not give. ε-greedy needs a schedule for $\varepsilon$, and decaying it too fast returns it to greedy. UCB1 needs the scale of the noise to set $c$, and Thompson sampling needs a likelihood model with a noise variance. All three assume the means are fixed; when they drift, the counts $N(a)$ grow without limit, the bonuses and posteriors shrink to nothing, and the strategy stops noticing change. The constant-$\alpha$ update is the standard repair. Close arms are a separate cost: the pulls needed to separate two arms grow as $1/\Delta^2$, so an arm $0.05$ from the best needs 100 times the samples of an arm $0.5$ away.

The mistake teams make first is reading the final estimates of a bandit as if they came from an A/B test. The samples were collected adaptively: an arm that had bad luck early received few pulls and never recovered, so the estimates of losing arms are biased low and standard confidence intervals do not apply. If the goal is a trustworthy effect size, run a fixed split. Use a bandit when the goal is to lose as little as possible while choosing. The second mistake is using one bandit when the best arm depends on who is asking. That is a contextual bandit, and it needs a model per arm instead of one mean per arm.

## In production

Chapelle and Li ("An Empirical Evaluation of Thompson Sampling", NeurIPS 2011) compared Thompson sampling with UCB on display advertising and news article recommendation tasks and found that it matched or beat UCB. Their experiment with delayed feedback is the part that matters for deployment. A web system does not observe a reward after each pull: clicks are logged, and the estimates are updated in batches minutes or hours later. UCB is deterministic, so between two updates it shows the same arm on every request. Thompson sampling draws a new sample per request and keeps spreading traffic over the plausible arms while it waits, and the paper reports that it lost less than UCB as the delay grew. If your rewards arrive in batches, start with Thompson sampling, and simulate your real update delay before trusting a regret curve that assumes instant feedback.

## Exercises

1. Run the demo; compare the cumulative regret curves. Which strategies have logarithmic regret?
2. Make two arms very close in value; how does that change the regret?
3. Implement ε-greedy with a decaying ε = 1/t and compare.
