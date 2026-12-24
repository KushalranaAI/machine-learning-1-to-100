---
title: MDPs, Bellman Equations & Dynamic Programming
order: 2
summary: Markov decision processes, returns and discounting, value functions, the Bellman expectation and optimality equations, value iteration and policy iteration with convergence arguments.
level: advanced
minutes: 55
why: Every RL algorithm is an approximation of the Bellman equations. When the environment's model is known, dynamic programming solves them exactly - the gold standard that learning methods like Q-learning try to reach from experience.
background: Bellman formulated dynamic programming and his equation in the 1950s; Howard introduced policy iteration (1960). Sutton & Barto's textbook (1998, 2018) is the classic reference.
use_cases:
  - Planning with a known model (inventory control, routing, robotics in simulation)
  - Computing optimal policies to benchmark learning agents
where_used:
  - 05-digit-recognizer
prerequisites:
  - 12-reinforcement-learning/01-multi-armed-bandits
code:
  - mlscratch/rl.py:GridWorld
  - mlscratch/rl.py:value_iteration
  - mlscratch/rl.py:policy_iteration
demo: demo.py
workflow: |
  flowchart LR
    A[MDP: S, A, P, R, γ] --> B{method}
    B --> C[value iteration: V ← max_a Σ P r + γV]
    B --> D[policy iteration: evaluate π exactly, then act greedily]
    C & D --> E[V* and π*]
---

A bandit repeats one decision. Most problems have consequences: an action changes the situation you face next, and a reward can arrive many steps after the move that earned it. A **Markov decision process** (MDP) is the model for that setting, and when its transition probabilities are known, dynamic programming computes the best behaviour exactly, with no data at all. Every learning method in the next lesson is an approximation of the two equations derived here.

## Markov decision process

An MDP is a tuple $(\mathcal S, \mathcal A, P, R, \gamma)$: a set of states, a set of actions, transition probabilities $P(s'\mid s, a)$, rewards $R(s, a, s')$ and a discount $\gamma\in[0, 1)$. The **Markov property** says the next state and reward depend only on the current state and action, not on the history before them. It is a requirement on how you define the state. If the outcome depends on something the state leaves out, such as the velocity of an object when the state records only its position, the model is wrong, and the repair is to put that quantity into the state. A **policy** $\pi(a\mid s)$ is the agent's rule: the probability of choosing action $a$ in state $s$.

The agent maximises the **return**, the discounted sum of future rewards, $G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \dots$. Discounting does two jobs. It keeps the sum finite: if every reward is at most $R_{max}$ in size, the return is at most $R_{max}/(1-\gamma)$. And it sets a horizon. A reward $k$ steps away is weighted by $\gamma^k$, so a reward of 1 arriving six steps from now is worth $0.95^6 = 0.735$ today, and $1/(1-\gamma)$ is roughly how far ahead the agent looks: 20 steps for $\gamma = 0.95$, 100 for $\gamma = 0.99$. The discount is part of the problem definition. Changing it changes which policy is optimal.

## Value functions

A value function scores states or actions by the return that follows them under a given policy:

$$
V^\pi(s) = \mathbb E_\pi[G_t\mid s_t = s], \qquad Q^\pi(s, a) = \mathbb E_\pi[G_t\mid s_t = s, a_t = a]
$$

$V^\pi(s)$ is the expected return from state $s$ when following $\pi$. $Q^\pi(s, a)$ is the expected return when the first action is $a$ and $\pi$ is followed afterwards. The two differ in what they need at decision time. To act from $V$ you must look one step ahead, which requires $P$. To act from $Q$ you compare the entries of one row and take the largest, with no model. That is why planning with a known model works with $V$, which has $|\mathcal S|$ entries, and the model-free methods of lesson 3 learn $Q$, which has $|\mathcal S| \times |\mathcal A|$.

The optimal value function is $V^*(s) = \max_\pi V^\pi(s)$. In a finite MDP a single deterministic policy achieves $V^*(s)$ in every state at once, which the definition alone does not promise. The Markov property is the reason: the best action in a state cannot depend on how the agent arrived there, so no policy has to trade one state against another.

## Bellman equations

The return satisfies $G_t = r_{t+1} + \gamma G_{t+1}$: the first reward plus the discounted return from the next state. Taking expectations of both sides turns that identity into an equation that relates the value of a state to the values of its successors:

$$
V^\pi(s) = \sum_a\pi(a\mid s)\sum_{s'}P(s'\mid s,a)\big[R(s,a,s') + \gamma V^\pi(s')\big] \qquad\text{(expectation)}
$$

Read it from the inside out: the reward for one transition plus the discounted value of the state it lands in, averaged over the states the environment may produce and over the actions the policy may take. For a fixed policy this is $|\mathcal S|$ linear equations in $|\mathcal S|$ unknowns, which linear algebra solves directly.

$$
V^*(s) = \max_a\sum_{s'}P(s'\mid s,a)\big[R(s,a,s') + \gamma V^*(s')\big] \qquad\text{(optimality)}
$$

The optimality equation replaces the average over the policy's actions with a maximum. The maximum makes the system non-linear, so there is no single solve, and the two algorithms below are two ways around that. Once $V^*$ is known, the optimal policy is the one that acts greedily with respect to it: $\pi^*(s) = \arg\max_a\sum_{s'}P(s'\mid s,a)[R + \gamma V^*(s')]$.

## Value iteration

Value iteration turns the optimality equation into an assignment and applies it to every state, again and again, until the values stop changing. One pass over all states is a **sweep**:

$$
V_{k+1}(s) \leftarrow \max_a\sum_{s'}P(s'\mid s,a)\big[R(s,a,s') + \gamma V_k(s')\big]
$$

It converges because the update is a $\gamma$-contraction in the max-norm, $\|TV - TU\|_\infty \le \gamma\|V - U\|_\infty$: applying it to two value functions brings them closer by at least a factor $\gamma$. $V^*$ is unchanged by the update, so the distance from any $V_k$ to $V^*$ shrinks by at least $\gamma$ per sweep, and Banach's fixed-point theorem gives a unique limit. The factor is an upper bound on the error, not the measured rate. With $\gamma = 0.95$ the bound allows up to $\ln(10^{-8})/\ln(0.95) = 359$ sweeps to reduce the error by a factor of $10^8$. The demo needs 8 and 37.

`value_iteration` in `mlscratch/rl.py` differs from the formula in one detail: it updates $V$ in place, so a state updated late in a sweep already uses the new values of earlier ones. That variant also converges, usually in fewer sweeps. It stops when the largest change in a sweep falls below $10^{-8}$ and then reads off the greedy policy.

## Policy iteration

Policy iteration separates the two operations that value iteration mixes. It holds a complete policy and alternates between two steps. **Evaluation** scores the current policy exactly: the expectation equation is linear, so the code solves $(I - \gamma P_\pi)V = R_\pi$ with `np.linalg.solve`. **Improvement** replaces the policy with the one that is greedy with respect to that $V$. The loop ends when improvement changes nothing.

The policy improvement theorem guarantees that the greedy policy is at least as good as the one it replaces in every state. A finite MDP has finitely many deterministic policies, $4^{14} \approx 2.7 \times 10^8$ for the grid below, so the loop must terminate, and in practice it does so after a handful of rounds: 7 and 4 in the demo.

The trade-off against value iteration is the cost per round: the linear solve is $O(|\mathcal S|^3)$, against at most $O(|\mathcal S|^2|\mathcal A|)$ for a sweep. With a million states the matrix $I - \gamma P_\pi$ has $10^{12}$ entries and cannot be solved densely, so large problems use value iteration, or policy iteration with the exact solve replaced by a few evaluation sweeps.

## Worked example: the grid world

`mlscratch.rl.GridWorld` is a 4 × 5 grid with a start `S`, a goal `G`, one hole `H` and four walls `#`. Entering the goal pays $+1$, entering the hole $-1$, and every other move $-0.04$, so the reward is paid on arrival and the first step away from `S` already costs something. Both `G` and `H` end the episode. That leaves 16 states, 14 of them non-terminal.

The four actions are up, right, down and left. With probability `slip` the agent moves at a right angle to the action it chose, half to each side, and a move into a wall or off the grid leaves it where it is, still paying the step cost. On the layout below, find the shortest route from `S` to `G` before reading on. It is seven moves: right twice, down three times, right twice.

```
S . . # .
. # . . .
. . . # H
. # . . G
```

With `slip = 0` and $\gamma = 0.95$ the values can be computed by hand, backwards from the goal. The cell left of the goal is worth $1$: one move, reward $+1$, and the terminal state is worth 0. The cell before it is worth $-0.04 + 0.95 \times 1 = 0.910$, the next $-0.04 + 0.95 \times 0.910 = 0.8245$, then $0.7433$, $0.6661$, $0.5928$ and $0.5232$. The start is seven moves from the goal, and the demo prints `V(start) = 0.523`. The same chain explains the sweep count. In a synchronous sweep the goal's reward travels one cell, so the largest change is $1, 0.95, 0.9025, \dots, 0.7351$ over sweeps 1 to 7 and exactly 0 in sweep 8.

With `slip = 0.3` the value of the start falls to $0.290$, value iteration takes 37 sweeps and policy iteration 4. The printed policy differs from the `slip = 0` policy in one cell only, the start. There the actions right and down tie at $0.5232$ without slip, and down wins by $0.2901$ to $0.2900$ with it. Slip changes the values far more than the arrows. The cell directly above the hole falls from $0.593$ to $0.133$, because its best move, left, slides into the hole 15% of the time. The demo's last block measures the contraction: over sweeps 11 to 40 the largest change shrinks by a median factor of $0.645$ per sweep, and the worst ratio is $0.771$. Both are inside the bound of $0.95$.

## What it costs and where it breaks

Dynamic programming needs two things that most problems do not supply. The first is the model: $P$ and $R$ are known for board games, simulators and some inventory and routing problems, and unknown almost everywhere else. The second is a table with one entry per state. The number of states grows exponentially with the number of variables that describe a state, which Bellman named the curse of dimensionality: ten variables with ten values each make $10^{10}$ states.

Two mistakes are common in a first implementation. A terminal state must have value 0, which the code enforces with `is_terminal`; a goal modelled as a self-loop that pays its reward again on every step climbs to $1/(1-\gamma) = 20$ and swamps every other value. And a difference between two printed policies is not evidence of a different decision until you compare the action values behind the arrows, as the tie at the start cell shows.

## In production

Silver et al. ("Mastering the game of Go with deep neural networks and tree search", Nature, 2016) begin where this lesson does: the rules of Go are a perfectly known model, so in principle the optimal value function follows from the recursion above. They state why it cannot be computed. The game tree contains about $b^d$ move sequences, with breadth $b \approx 250$ and depth $d \approx 150$ for Go, against $b \approx 35$ and $d \approx 80$ for chess. AlphaGo keeps the Bellman structure and replaces both exact parts: a neural network approximates the value function where this lesson uses a table, and Monte Carlo tree search samples part of the tree where this lesson sweeps every state. Before choosing a method, count your states. If $|\mathcal S| \times |\mathcal A|$ fits in memory, run value iteration and keep its answer as the exact baseline for anything you train later.

## Exercises

1. Run the demo; compare the policies for slip = 0 and slip = 0.3. Why do they differ?
2. Plot $\|V_{k+1} - V_k\|_\infty$ per sweep on a log scale - is the decay rate close to γ?
3. Change γ to 0.5. What happens to the agent's willingness to take a long safe route?
