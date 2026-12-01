# Implementation-of-Q-Learning-Control-Algorithm-using-Gymnasium

## Aim

To implement the **Q-Learning control algorithm** using the Gymnasium `FrozenLake-v1` environment and learn an optimal action-value function that enables the agent to select suitable actions for reaching the goal state while avoiding holes.

---

## Problem Statement
To implement the Q-Learning algorithm using the CliffWalking-v1 environment and train an agent to find the shortest safe path from the starting position to the goal while avoiding the cliff and minimizing cumulative penalties using the epsilon-greedy action selection strategy.


## Software Requirements
   1.Programming Language: Python 3.x
   2.Development Platform: Jupyter Notebook / Google Colab
   3.Gymnasium: To create the reinforcement learning environment.
   4.NumPy: To initialize and update the Q-table.
   5.Matplotlib: To visualize the learning curve.



## Environment Description
The CliffWalking-v1 environment consists of a 4 × 12 grid containing 48 states and four possible actions. The agent starts at the bottom-left corner and aims to reach the bottom-right corner while avoiding the cliff.


## Theory

Q-Learning estimates the optimal action-value function directly.

The action-value function $Q(s,a)$ represents the expected return obtained when the agent takes action $a$ in state $s$, and then follows the best possible policy afterward.

The Q-Learning update rule is:

$$
Q(S_t,A_t) \leftarrow Q(S_t,A_t) + \alpha
\left[
R_{t+1} + \gamma \max_{a} Q(S_{t+1},a) - Q(S_t,A_t)
\right]
$$

Where:

| Symbol | Meaning |
|---|---|
| $S_t$ | Current state |
| $A_t$ | Current action |
| $R_{t+1}$ | Reward received after taking action $A_t$ |
| $S_{t+1}$ | Next state |
| $\alpha$ | Learning rate |
| $\gamma$ | Discount factor |
| $Q(s,a)$ | Action-value function |
| $max_{a} Q(S_{t+1},a)$ | Maximum action value in the next state |

---

## Epsilon-Greedy Action Selection

During training, the agent uses epsilon-greedy action selection.

With probability $\epsilon$, the agent explores by selecting a random action.

With probability $1-\epsilon$, the agent exploits by selecting the action with the highest Q-value.

$$
a =
\begin{cases}
\text{random action}, & \text{with probability } \epsilon \\
\arg\max_{a} Q(s,a), & \text{with probability } 1-\epsilon
\end{cases}
$$

---

## Algorithm



## Python Program

```python
# -------------------------------------------------
# Imports
# -------------------------------------------------

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt


# -------------------------------------------------
# Create CliffWalking Environment
# -------------------------------------------------

env = gym.make("CliffWalking-v1")

n_states = env.observation_space.n
n_actions = env.action_space.n

rows = 4
cols = 12

np.random.seed(42)
env.action_space.seed(42)


# -------------------------------------------------
# Hyperparameters
# -------------------------------------------------

learning_rate = 0.1
gamma = 0.95

epsilon = 1.0
epsilon_min = 0.01
epsilon_decay = 0.999

num_episodes = 10000
max_steps = 200


# -------------------------------------------------
# Initialize Q-table
# -------------------------------------------------

Q = np.zeros((n_states, n_actions))


# -------------------------------------------------
# Epsilon-Greedy Action Selection
# -------------------------------------------------

def choose_action(state, epsilon):

    if np.random.random() < epsilon:
        return env.action_space.sample()

    return int(np.argmax(Q[state]))


# -------------------------------------------------
# Q-Learning Training
# -------------------------------------------------

episode_rewards = []

for episode in range(num_episodes):

    state, _ = env.reset()
    total_reward = 0

    for step in range(max_steps):

        # Select action using epsilon-greedy strategy
        action = choose_action(state, epsilon)

        # Take action in the environment
        next_state, reward, terminated, truncated, _ = (
            env.step(action)
        )

        # Calculate Q-Learning target
        if terminated:
            target = reward
        else:
            target = reward + gamma * np.max(Q[next_state])

        # Update Q-value
        Q[state, action] += learning_rate * (
            target - Q[state, action]
        )

        # Move to next state
        state = next_state

        total_reward += reward

        if terminated or truncated:
            break

    # Store total reward of the episode
    episode_rewards.append(total_reward)

    # Reduce exploration gradually
    epsilon = max(
        epsilon_min,
        epsilon * epsilon_decay
    )


# -------------------------------------------------
# State-Value Function and Learned Policy
# -------------------------------------------------

state_values = np.max(Q, axis=1)

learned_policy = np.argmax(Q, axis=1)


# -------------------------------------------------
# Display Functions
# -------------------------------------------------

def print_value_function(values):

    print("\nEstimated State-Value Function:")

    print(
        np.round(
            values.reshape(rows, cols),
            2
        )
    )


def print_policy(policy):

    action_symbols = {
        0: "U",
        1: "R",
        2: "D",
        3: "L"
    }

    policy_grid = np.array(
        [
            action_symbols[action]
            for action in policy
        ]
    ).reshape(rows, cols)

    # Mark cliff positions
    policy_grid[3, 1:11] = "C"

    # Mark goal position
    policy_grid[3, 11] = "G"

    print("\nLearned Policy:")

    print(policy_grid)


# -------------------------------------------------
# Output
# -------------------------------------------------

print("\nEnvironment: CliffWalking-v1")

print("Number of states:", n_states)

print("Number of actions:", n_actions)

print("Q-table shape:", Q.shape)

print("\nFinal Q-table (First 10 States):")

print("    Up     Right    Down     Left")

print(np.round(Q[:10], 2))

print_value_function(state_values)

print_policy(learned_policy)

average_reward = np.mean(
    episode_rewards[-1000:]
)

print(
    "\nAverage reward over last 1000 episodes:",
    round(average_reward, 2)
)


# -------------------------------------------------
# Plot Learning Curve
# -------------------------------------------------

window = 500

moving_average = np.convolve(
    episode_rewards,
    np.ones(window) / window,
    mode="valid"
)

plt.figure(figsize=(8, 5))

plt.plot(
    np.arange(window, num_episodes + 1),
    moving_average
)

plt.xlabel("Episode")

plt.ylabel("Average Reward")
print("Name: Yaswanth R")
print("Reg no: 212225040499")
plt.title("Q-Learning Curve - CliffWalking-v1")
plt.grid(True)
plt.show()
env.close()



```
---

## Output

```text
Final Q-table:
<img width="382" height="380" alt="image" src="https://github.com/user-attachments/assets/9b88eb89-20f4-454a-aa4a-223a6cc0759f" />





Estimated State-Value Function:
<img width="720" height="215" alt="image" src="https://github.com/user-attachments/assets/04cf7b33-9d49-4064-8482-8486493dc97d" />






Learned Policy:
<img width="506" height="125" alt="image" src="https://github.com/user-attachments/assets/8beb1b63-6928-4243-824e-9f47aed7d2dd" />




Average reward over last 1000 episodes:
<img width="922" height="640" alt="image" src="https://github.com/user-attachments/assets/65df2ea5-7fcd-4316-aafa-7904dcd8218b" />

```

---

## Result
The Q-Learning algorithm was successfully implemented using the CliffWalking-v1 environment, generating the Q-table, state-value function, learned policy and learning curve.

## Inference
The negative Q-values represent expected cumulative penalties. The agent learns to minimize these penalties by selecting optimal actions to reach the goal through the shortest safe path while avoiding the cliff.

---

