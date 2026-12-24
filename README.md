# How much of a frozen lake does an agent need to explore?

This repository contains the Python code and Jupyter notebook I used for [the second post in my Substack series](https://grahaminnocent.substack.com/p/7985cdd2-a751-4a3b-a8bb-9155316c0fd5), *Signal in the Static*.

In [Part 1](https://grahaminnocent.substack.com/p/signal-in-the-static-part-1), I used value iteration to work out how well an agent could expect to do on each lake. How close can a neural network get to those results by learning from its own experience?

In [DQNExperiments.ipynb](DQNExperiments.ipynb), I start with a Deep Q-Network (DQN) and let the agent follow its advice from the first move. I then repeat the experiment, letting the agent learn from 10,000 random steps before it starts taking the network’s advice. I compare this second approach with Proximal Policy Optimisation (PPO) on 4×4 and 8×8 lakes at 0%, 40% and 80% slip.

On the 4×4 lake, both DQN and PPO try every available move from every reachable non-terminal square during those 10,000 steps. Why do they then perform so differently? I look at the paths they take and how often they reach the goal.

[DQN.py](DQN.py) and [PPO.py](PPO.py) implement the two learning methods. [ExperimentUtils.py](ExperimentUtils.py) helps measure how much of each lake the agents explore.

To repeat the experiments, open the notebook in Jupyter and run the cells in order. The first cell checks for missing packages and installs them from [requirements.txt](requirements.txt) if needed.
