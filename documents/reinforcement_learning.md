# Reinforcement Learning

## Core Concepts
Reinforcement learning (RL) is a paradigm where an agent interacts with an environment, receives rewards (or penalties), and learns an optimal policy to maximize cumulative reward. Unlike supervised learning, the agent must discover good actions through trial and error.

Key components:
- **State (s)**: Current observation of the environment
- **Action (a)**: Decision made by the agent
- **Reward (r)**: Scalar feedback signal from the environment
- **Policy (π)**: Mapping from states to actions (π(a|s))
- **Value Function (V)**: Expected cumulative future reward from a state
- **Q-Function (Q)**: Expected cumulative reward for taking action a in state s

The Bellman equation provides the recursive relationship: V(s) = max_a [R(s,a) + γ·V(s')], where γ is the discount factor (typically 0.99) that determines the importance of future rewards.

## Exploration vs Exploitation
A fundamental dilemma in RL: should the agent exploit known good actions or explore new actions that might yield higher rewards? Common strategies:
- ε-greedy: Take random action with probability ε, best known action otherwise
- UCB (Upper Confidence Bound): Optimistic exploration based on uncertainty
- Thompson Sampling: Bayesian approach, sample from posterior over Q-values
- Intrinsic motivation: Reward novelty or prediction error

## Q-Learning
A model-free, off-policy algorithm that directly learns the action-value function Q(s,a). Update rule: Q(s,a) ← Q(s,a) + α[r + γ·max_a' Q(s',a') - Q(s,a)]

"Off-policy" means it learns the optimal policy regardless of the agent's current behavior policy. This allows learning from replay buffers of past experience. Deep Q-Networks (DQN) use neural networks to approximate Q-values for high-dimensional state spaces.

Key DQN innovations: Experience replay (break correlations in sequential data), target networks (stabilize training), double Q-learning (reduce overestimation), prioritized replay (focus on surprising transitions), dueling architecture (separate state value and advantage streams).

## Policy Gradient Methods
Instead of learning a value function, policy gradient methods directly optimize the policy parameters by computing the gradient of expected reward. The REINFORCE algorithm uses: ∇J(θ) = E[∇log π(a|s) · R], where R is the return.

On-policy: Learns from actions actually taken by the current policy. This means data cannot be reused after a policy update, making training sample-inefficient but more stable.

Modern algorithms:
- **PPO (Proximal Policy Optimization)**: Clips policy updates to prevent too-large changes. The default algorithm for most RL applications including RLHF.
- **A2C/A3C**: Actor-critic with advantage estimation, parallel environments
- **SAC (Soft Actor-Critic)**: Maximum entropy framework, off-policy

## RLHF (Reinforcement Learning from Human Feedback)
Used to align language models with human preferences. The process:
1. Supervised Fine-Tuning (SFT) on demonstrations
2. Train a reward model from human preference comparisons
3. Optimize the policy (LLM) using PPO against the reward model, with a KL penalty to prevent divergence from the SFT model

RLHF has been instrumental in training ChatGPT, Claude, and other aligned assistants. Alternatives like DPO (Direct Preference Optimization) skip the explicit reward model by directly optimizing preferences.

## Multi-Agent RL
Multiple agents interact in shared environments. Challenges include non-stationarity (other agents are learning too), credit assignment, and communication. Applications include game playing (AlphaGo, OpenAI Five), autonomous driving coordination, and multi-robot systems.
