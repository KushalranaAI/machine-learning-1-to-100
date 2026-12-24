---
title: Q-Learning & SARSA
order: 3
summary: Learning optimal behaviour from experience without a model - temporal-difference learning, the Q-learning and SARSA updates, ε-greedy exploration, on- vs off-policy, and the bridge to deep Q-networks.
level: advanced
minutes: 50
why: In most real problems you don't know the transition probabilities. Q-learning learns optimal action values purely from trial and error, and with neural networks in place of the table it became DQN, which learned to play Atari games from pixels.
background: Temporal-difference learning (Sutton, 1988), Q-learning (Watkins, 1989; convergence proof 1992), SARSA (Rummery & Niranjan, 1994). DeepMind's DQN (Mnih et al., 2015) scaled Q-learning with deep networks.
use_cases:
  - Game playing, robotics control, resource allocation
  - Recommendation and ad bidding as sequential decisions
  - Any problem with a simulator but no explicit model
where_used:
  - 05-digit-recognizer
prerequisites:
  - 12-reinforcement-learning/02-mdps-dynamic-programming
code:
  - mlscratch/rl.py:epsilon_greedy
  - mlscratch/rl.py:q_learning
demo: demo.py
widgets:
  - q-learning
pros:
  - Model-free; converges to the optimal Q* (tabular, enough exploration, decaying α)
cons:
  - Tables don't scale to large/continuous states (→ function approximation, DQN)
  - Sample-inefficient; sensitive to α, γ, ε
workflow: |
  flowchart LR
    A[state s] --> B[ε-greedy action a]
    B --> C[env: reward r, next state s′]
    C --> D[TD target: r + γ max Q s′,·  or  r + γ Q s′,a′]
    D --> E[Q s,a ← Q s,a + α target − Q s,a]
    E --> A
---

Dynamic programming needs $P(s'\mid s, a)$ for every state and action. For a robot, a game seen through its screen or a market, nobody can write that table down. What you can do is act and observe: each step produces one tuple $(s, a, r, s')$. **Temporal-difference learning** updates value estimates from those tuples one step at a time, and Q-learning and SARSA are its two control algorithms. They differ in a single term of the update, and that term decides whether the agent learns the values of the best policy or of the policy it is actually following.

## Temporal-difference learning

A Monte Carlo method waits until an episode ends and uses the observed return as the target for every state it visited. The target is unbiased, but it depends on every random event in the rest of the episode, so it is noisy, and nothing is learned until the episode is over. A TD method **bootstraps**: it builds its target from one real reward and its own current estimate of the next state. The difference between that target and the current estimate is the TD error:

$$
\delta = \underbrace{r + \gamma\,V(s')}_{\text{TD target}} - V(s)
$$

The update is $V(s) \leftarrow V(s) + \alpha\,\delta$, the "move towards the target" form of the bandit average. It works because the Bellman expectation equation says $V(s)$ is the expected value of $r + \gamma V(s')$, and one observed transition is one draw from that expectation. Small steps towards many draws average them. The step size $\alpha$ stays constant because the target itself keeps changing while $V(s')$ is being learned. The cost of bootstrapping is bias: as long as $V(s')$ is wrong, so is the target. When $s'$ is terminal there is no next value, and the target is $r$ alone.

## Q-learning (off-policy)

Control needs action values, since choosing from $Q(s, \cdot)$ requires no model. Q-learning applies the TD idea to $Q$ with the best next action in the target:

$$
Q(s, a) \leftarrow Q(s, a) + \alpha\Big[r + \gamma\max_{a'}Q(s', a') - Q(s, a)\Big]
$$

This is a sampled, incremental version of the Bellman **optimality** equation. The maximum is taken over the agent's estimates, whatever action it goes on to choose. Two policies are therefore involved. The **behaviour policy** picks the actions and has to explore, so it is ε-greedy. The **target policy** is the one whose values are being learned, and it is greedy. A method in which the two differ is **off-policy**: the agent learns $Q^*$ while behaving sub-optimally.

Watkins and Dayan (1992) proved that the table converges to $Q^*$ with probability 1 if every state-action pair keeps being updated and the step sizes satisfy $\sum\alpha = \infty$ and $\sum\alpha^2 < \infty$, for example $\alpha = 1/n$. Practical code, including `q_learning` in `mlscratch/rl.py`, uses a constant $\alpha = 0.1$ instead. The estimates then fluctuate slightly around $Q^*$ and learning never slows to a halt.

## SARSA (on-policy)

SARSA changes one term. Its target uses the action $a'$ that the behaviour policy has actually selected in $s'$:

$$
Q(s, a) \leftarrow Q(s, a) + \alpha\Big[r + \gamma\,Q(s', a') - Q(s, a)\Big]
$$

The name lists what one update consumes: state, action, reward, state, action. Because the target follows the agent's real next move, exploratory moves included, SARSA learns $Q^\pi$ for the ε-greedy policy it is running. Behaviour and target policy are the same, which makes it **on-policy**. In the code the whole difference is one expression: `Q[s2, a2] if sarsa else Q[s2].max()`.

The difference matters when exploring is dangerous. Sutton and Barto's cliff-walking example (Example 6.6 in their textbook) is a grid whose shortest route runs along an edge where one wrong step costs $-100$. Q-learning learns the values of the edge route, which is optimal for an agent that never explores, and while it still acts ε-greedily it keeps falling off. SARSA learns that the cells beside the edge are bad for an agent that moves randomly one time in ten, takes the longer route, and collects more reward per episode during training. Use Q-learning when the greedy policy is what you will deploy, and SARSA when exploration continues in use or mistakes during learning are expensive.

## Worked example: two updates, then the demo

Start with a table of zeros, $\alpha = 0.1$ and $\gamma = 0.99$, on the grid world of lesson 2. The agent is in the cell left of the goal, moves right and arrives: $r = +1$ and the episode ends, so the target is $1$ and $Q \leftarrow 0 + 0.1(1 - 0) = 0.1$. The second such visit gives $0.1 + 0.1(1 - 0.1) = 0.19$, and after $n$ visits the entry is $1 - 0.9^n$, which takes 22 visits to reach $0.90$. Now take the cell before it, moving right into that cell with $r = -0.04$. The Q-learning target is $-0.04 + 0.99 \times 0.19 = 0.148$, so $Q \leftarrow 0.0148$. For SARSA, suppose the next action drawn is an exploratory one whose entry is still 0. Its target is $-0.04$ and $Q \leftarrow -0.004$. The same transition has produced two different updates, and in both cases value has moved back by one cell per visit, which is why tabular TD needs many episodes.

`demo.py` trains both on the grid with `slip = 0.1`. ε starts at 1 and is multiplied by $0.995$ after each episode down to a floor of $0.05$, which it reaches after 598 episodes; after 100 episodes it is still $0.61$. The table shows the share of the 14 non-terminal states where the greedy policy matches value iteration, and the average return of that greedy policy over 500 test episodes. Predict before reading: which of the two numbers settles first?

| Episodes | Q-learning | SARSA |
|----------|------------|-------|
| 100 | 86% agreement, return $+0.720$ | 79%, $+0.720$ |
| 500 | 93%, $+0.720$ | 86%, $+0.721$ |
| 3,000 | 93%, $+0.720$ | 86%, $+0.721$ |

The optimal policy earns $+0.721$, so both reach the optimal return within 100 episodes while still disagreeing with the optimal policy on two or three states. Those disagreements are ties. At the start cell the true values of right and down are both $0.662$, and Q-learning's estimates after 3,000 episodes are $0.657$ and $0.656$. Agreement with a reference policy is a poor metric, and return is the one to track. The on-policy effect appears in the values and not in the route: SARSA's best start value is $0.642$ against Q-learning's $0.657$, lower because it prices in the random moves it still makes. This layout has no hazard beside the best route, so both learn the same path.

## Exploration

The ε schedule exists because a table of zeros gives the greedy choice nothing to go on. In the 3,000-episode Q-learning run, the average return over the first 100 episodes is $-1.09$: with ε near 1 the agent wanders until it hits the hole or the step limit. Over the last 100 episodes it is $+0.71$, slightly below the greedy policy's $+0.72$, because one move in twenty is still random. The floor is not allowed to reach zero during training. The convergence result requires every pair to keep being visited, and a pair that is never tried keeps whatever value it started with.

Optimistic initial values are the second device. Initialise every entry above any return the task can pay, here anything above 1, and each action the agent has tried looks worse than the ones it has not, so greedy selection explores without randomness. It applies only to tables and to tasks that do not change, since the optimism is spent once and never renewed.

## From tables to deep RL

The grid's table has $16 \times 4 = 64$ entries. An Atari screen reduced to four stacked $84 \times 84$ grey images has more possible states than any table can index, and nearly all of them are never seen twice. The table is replaced by a network $Q(s, a;\theta)$ trained to reduce the squared TD error $(r + \gamma\max_{a'}Q(s', a';\theta^-) - Q(s,a;\theta))^2$, so that an update for one state also moves the values of similar states.

Two assumptions of gradient training fail at once. Consecutive transitions are strongly correlated, and the target is computed by the network being trained, so it shifts with every step. DQN answers the first with an **experience replay** buffer, which stores transitions and trains on random samples of them, and the second with a **target network** $\theta^-$, a copy of the weights that is refreshed only occasionally. A further problem is that the maximum over noisy estimates is biased upwards, which Double Q-learning (van Hasselt, 2010) reduces by choosing the action with one estimate and scoring it with another.

## What engineers get wrong first

The most common bug is bootstrapping from a terminal state. The line `target = r if done else ...` matters: without it, the goal's entry includes the value of a future that does not exist, and every state upstream inherits the error. A time limit is a different case. An episode cut off at `max_steps` has not ended in the environment's sense, so its last transition should still bootstrap, and the code does that by leaving `done` false.

The second mistake is measuring the wrong policy. The return logged during training comes from the ε-greedy behaviour policy and understates the greedy one, $+0.71$ against $+0.72$ here and far more early on. Evaluate with exploration switched off, on separate episodes, as the demo's `evaluate` function does.

## In production

DQN (Mnih et al., "Human-level control through deep reinforcement learning", Nature, 2015) is Q-learning with the two repairs above, and the paper publishes the settings that made it work. One network architecture and one set of hyper-parameters learned 49 Atari games from pixels. The replay memory held the most recent 1 million frames, the target network was copied every 10,000 updates, and ε was annealed from $1.0$ to $0.1$ over the first million frames. Each game was trained on 50 million frames, which the authors equate to about 38 days of play. That last number is the practical limit of the method. Before you reach for Q-learning with a network, check that you can generate tens of millions of transitions, which in practice means you have a fast simulator.

## Exercises

1. In the widget, train with Q-learning, then switch to SARSA with ε = 0.3. Compare the routes near the holes.
2. Run the demo: how many episodes does Q-learning need to match value iteration's policy?
3. Set ε to 0 from the start. Does the agent still find the goal?
