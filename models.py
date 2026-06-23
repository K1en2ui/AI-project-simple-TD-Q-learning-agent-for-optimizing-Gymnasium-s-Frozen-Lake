import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# Initialise the environment
env = gym.make(
    'FrozenLake-v1',
    desc=None,
    map_name="4x4",
    is_slippery=True,
    success_rate=4.0/5.0,
    reward_schedule=(2, -1, -0.01),
)
# Reset the environment to get the initial observation
observation, info = env.reset()

# get terminal states
flat_map = env.unwrapped.desc.flatten()

# Find the indices for terminal states
terminal_states = set()
goal_state = None

for state_idx, tile_bytes in enumerate(flat_map):
    # Gym represents map tiles as bytes, e.g., b'H' or b'G'
    if tile_bytes in [b'H', b'G']:
        terminal_states.add(state_idx)
    if tile_bytes == b'G':
        goal_state = state_idx

state_space_size = env.observation_space.n
action_space_size = env.action_space.n

class QLearningAgent:
    def __init__(self, state_space_size, action_space_size, learning_rate=0.1, discount_factor=0.99, exploration_rate=1.0, exploration_decay=0.9985, use_shaped_rewards=False, shaping_function = "linear", shaped_reward_factor=0.1):
        self.state_space_size = state_space_size
        self.action_space_size = action_space_size
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.exploration_rate = exploration_rate
        self.exploration_decay = exploration_decay
        self.q_table = np.zeros((state_space_size, action_space_size)) # store Q-values for each state-action pair
        self.use_shaped_rewards = use_shaped_rewards
        self.shaping_function = shaping_function
        self.shaped_reward_factor = shaped_reward_factor
        self.actions = list(range(action_space_size)) # list of possible actions

    def get_q_value(self, state, action):
        ## Returns the Q-value for a state-action pair, defaulting to 0.0.
        return self.q_table[state][action]
    
        ## we can try to shape the reward function
    def get_distance_to_goal(self, observation):
        # For a 4x4 grid:
        player_x = observation % 4
        player_y = observation // 4
        
        # The goal is at tile 15, which is coordinate (3, 3)
        goal_x = 3
        goal_y = 3
        
        # Calculate Manhattan Distance (total grid blocks away)
        distance = abs(goal_x - player_x) + abs(goal_y - player_y)
        return distance

    def shaping_reward_function(self, observation, next_observation, discount_factor, reward, shaping_factor=0.1, function_type="linear"):
        # Example of reward shaping: give a small positive reward for moving closer to the goal
        def state_potential_linear(observation):
            if observation in terminal_states or observation == goal_state:
                return 0
            return -self.get_distance_to_goal(observation)
        if function_type == "linear":
            distance_reward = discount_factor *state_potential_linear(next_observation) - state_potential_linear(observation)
        elif function_type == "quadratic":
            distance_reward = - discount_factor * (state_potential_linear(next_observation) ** 2) + (state_potential_linear(observation) ** 2)
        elif function_type == "hyperbolic":
            distance_reward = discount_factor * (1 / (1 + np.exp(-state_potential_linear(next_observation)))) - (1 / (1 + np.exp(-state_potential_linear(observation))))
        return distance_reward * shaping_factor + reward

    def choose_action(self, state):
        if np.random.rand() < self.exploration_rate:
            return np.random.choice(self.action_space_size) # Explore: choose a random action
        else:
            return np.argmax(self.q_table[state])  # Exploit: choose the action with the highest Q-value

    def learn(self, state, action, reward, next_state): # learn process at 1 state-action pair
        if self.use_shaped_rewards:
            reward = self.shaping_reward_function(state, next_state, self.discount_factor, reward, self.shaped_reward_factor, self.shaping_function)
        # find best next Q-value
        best_next_q = np.max(self.q_table[next_state]) if next_state in self.q_table else 0.0
        # Q-learning update rule
        self.q_table[state][action] = (self.q_table[state][action]) +  self.learning_rate * (reward + self.discount_factor * best_next_q - self.q_table[state][action])

    def decay_exploration(self):
        self.exploration_rate *= self.exploration_decay

    def print_optimal_policy_table(self):
        print("Optimal Policy (0=Left, 1=Down, 2=Right, 3=Up):")
        for state in range(self.state_space_size):
            best_action = np.argmax(self.q_table[state])
            print(f"State {state}: Action {best_action}")

    def print_learned_policy(agent, grid_size=4):
        """
        Extracts and prints the optimal policy from the agent's Q-table 
        in a readable grid format. Sorry but i AI-gen'ed this one
        """
        # Gymnasium FrozenLake standard action mapping
        action_arrows = {0: "←", 1: "↓", 2: "→", 3: "↑"}
        
        print("\n" + "="*25)
        print("      LEARNED POLICY      ")
        print("="*25)
        
        for row in range(grid_size):
            grid_row = []
            for col in range(grid_size):
                state = row * grid_size + col
                
                # Handle both dictionary and numpy array Q-tables safely
                if isinstance(agent.q_table, dict):
                    q_values = agent.q_table.get(state, np.zeros(4))
                else:
                    q_values = agent.q_table[state]
                
                # If all Q-values are 0, it's either an unvisited state or a terminal state (Hole/Goal)
                if np.all(q_values == 0):
                    grid_row.append("·") 
                else:
                    best_action = np.argmax(q_values)
                    grid_row.append(action_arrows[best_action])
                    
            print("  " + "   ".join(grid_row))
        print("="*25 + "\n")


## Main training loop

if __name__ == "__main__":
    # Q-Learning loop
    agent = QLearningAgent(state_space_size, action_space_size, learning_rate=0.04, discount_factor=0.99, exploration_rate=1.0, exploration_decay=0.9995, use_shaped_rewards=True, shaping_function="linear", shaped_reward_factor=0.2)
    training_episodes = 10000
    episode_rewards = []
    training_history = [] # to store episode number, average reward, and exploration rate for plotting
    
    print("Starting Q-Learning training:" + "learning_rate=" + str(agent.learning_rate) + ", discount_factor=" + str(agent.discount_factor) + ", exploration_decay=" + str(agent.exploration_decay) + ", use_shaped_rewards=" + str(agent.use_shaped_rewards) + ", shaping_function=" + str(agent.shaping_function) + ", shaped_reward_factor=" + str(agent.shaped_reward_factor))
    for episode in range(training_episodes):
        should_render = False
        # should_render = (episode + 1) % 100 == 0 # Render every 100 episodes
        if should_render:
            env = gym.make(
                'FrozenLake-v1',
                desc=None,
                map_name="4x4",
                is_slippery=True,
                success_rate=4.0/5.0,
                reward_schedule=(2, -1, -0.01),
                render_mode="human"
            )
        else:
            # Create no rendering
            env = gym.make(
                'FrozenLake-v1',
                desc=None,
                map_name="4x4",
                is_slippery=True,
                success_rate=4.0/5.0,
                reward_schedule=(2, -1, -0.01),
            )
        observation, info = env.reset() # reset environment at the start of each episode
        #start 1 episode
        total_reward = 0
        episode_over = False
        while not episode_over:

            # training 1 episode
            last_observation = observation
            action = agent.choose_action(last_observation)
            observation, reward, terminated, truncated, info = env.step(action)

            # Update total reward and learn from the experience
            total_reward += reward
    
            # think, Agent, THINK!!
            # test a shaped reward learning
            agent.learn(last_observation, action, reward, observation)

            episode_over = terminated or truncated

        # append total reward for this episode and decay exploration rate
        episode_rewards.append(total_reward)    
        agent.decay_exploration()

    # print result every 200 episodes
        if (episode + 1) % 200 == 0:
            # Calculate the average score over the last 200 episodes
            avg_reward = sum(episode_rewards[-200:]) / 200
            training_history.append((episode + 1, avg_reward, agent.exploration_rate))
            print(f"Episode: {episode + 1:4d} | "
                f"Average Reward (Last 200): {avg_reward:6.2f} | "
                f"Exploration Rate (Epsilon): {agent.exploration_rate:.3f}",
                flush=True
                )
    # print the learned policy
    agent.print_learned_policy()

    # Plot training history
    episodes = [item[0] for item in training_history]
    rewards = [item[1] for item in training_history]
    epsilons = [item[2] for item in training_history]

    fig, ax1 = plt.subplots(figsize=(10, 6), dpi=100)

    # Styling the layout
    plt.title(str("Q-Learning Training Progress (FrozenLake-v1)" + ", Shaped Rewards" if agent.use_shaped_rewards else ""), fontsize=14, fontweight='bold', pad=15)
    ax1.set_xlabel("Episodes", fontsize=12)

    # Primary Y-Axis: Average Reward
    color_reward = "#176dab" # Clean blue
    ax1.set_ylabel("Average Reward (Last 200 Episodes)", color=color_reward, fontsize=12)
    line1 = ax1.plot(episodes, rewards, color=color_reward, linewidth=2, label="Avg Reward")
    ax1.tick_params(axis='y', labelcolor=color_reward)
    ax1.grid(True, linestyle='--', alpha=0.6) # Add a grid for scannability

    # Secondary Y-Axis: Epsilon Decay
    ax2 = ax1.twinx() 
    color_epsilon = '#ff7f0e' 
    ax2.set_ylabel("Exploration Rate (Epsilon)", color=color_epsilon, fontsize=12)
    line2 = ax2.plot(episodes, epsilons, color=color_epsilon, linewidth=1.5, linestyle=':', label="Epsilon")
    ax2.tick_params(axis='y', labelcolor=color_epsilon)

    # Align legends into a single box
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper left', frameon=True, facecolor='white', edgecolor='none')

    # Clean layout spacing and display
    plt.tight_layout()
    plt.show()   
