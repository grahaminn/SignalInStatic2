# How much of a frozen lake does an agent need to explore?

This repository contains the Python code and Jupyter notebook I used for [the second post in my Substack series](https://grahaminnocent.substack.com/p/7985cdd2-a751-4a3b-a8bb-9155316c0fd5), *Signal in the Static*.

In [Part 1](https://grahaminnocent.substack.com/p/signal-in-the-static-part-1), I used value iteration to work out how well an agent could expect to do on each lake. How close can a neural network get to those results by learning from its own experience?

In [ExplorationExperiments.ipynb](ExplorationExperiments.ipynb), I start with a Deep Q-Network (DQN) and let the agent follow its advice from the first move. I then repeat the experiment, letting the agent learn from 10,000 random steps before it starts taking the network’s advice. I use the same ten seeds on the 4×4 and 8×8 deterministic lakes.

Can we let the agent decide how much to explore without first choosing a length for the warm-up? I try four ways of using an ensemble of ten heads to guide exploration. I compare how much of each lake the agents explore and how close they get to the optimal return.

[DQN.py](DQN.py) defines the network and [ReplayBuffer.py](ReplayBuffer.py) stores the agent’s experiences. [ExperimentUtils.py](ExperimentUtils.py) helps measure how much of each lake the agents explore.

To repeat the experiments, open the notebook in Jupyter and run the cells in order. The first cell checks for missing packages and installs them from [requirements.txt](requirements.txt) if needed.
