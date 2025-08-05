import random
import numpy as np
import gymnasium as gym

if not hasattr(np, "bool8"):
    np.bool8 = np.bool_

# Creating environment
env = gym.make("CliffWalking-v1")

# Get number of states and actions

states = env.observation_space.n
actions = env.action_space.n
Q_value = np.zeros((states, actions))


alpha = 0.25
gamma = 0.999

epsilon = 1.0

epsilon_decay = 0.9999
epsilon_min = 0.01
episodes = 10000

# Epsilon-greedy policy
def take_action(state, epsilon):
    if random.uniform(0, 1) <  epsilon:
        return env.action_space.sample()  # random action
    else:
        return np.argmax(Q_value[state])

# Training loop
for episode in range(episodes):
    state, info = env.reset()
    total_reward = 0
    
    done = False

    for step in range(200):  # Max steps per episode
        action = take_action(state, epsilon)

        #New Gymnasium  API : step returns 5 values
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        # updating in Q-value
        Q_value[state][action ] += alpha * (reward + gamma * np.max(Q_value[next_state]) - Q_value[state][action])

        state = next_state
        total_reward += reward

        if done:
            break

    # Decay epsilon
    epsilon = max(epsilon_min, epsilon * epsilon_decay)

    # print the progress every 1000 episodes
    if (episode + 1) % 1000 == 0:
        print(f"Episode {episode + 1}: Total Reward = {total_reward}, epsilon = {epsilon:.4f}")

