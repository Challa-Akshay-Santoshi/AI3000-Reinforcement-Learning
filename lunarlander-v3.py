# EXECUTE USING python3 lunarlander-v3.py --env LunarLander-v3 --use_rtg --num_iterations 150 --batch_size 32

import numpy as np
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import argparse
import matplotlib.pyplot as plt
import os

class PolicyNetwork(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(PolicyNetwork, self).__init__()
        self.layer1 = nn.Linear(input_dim, 128)
        self.layer2 = nn.Linear(128, output_dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        x = torch.relu(self.layer1(x))
        x = self.layer2(x)
        return self.softmax(x)

class PolicyGradientAgent:
    def __init__(self, env, use_rtg=False, use_adv_norm=False, num_iterations=1000, batch_size=64, gamma=0.99, lr=0.01):
        self.env = env
        self.use_rtg = use_rtg
        self.use_adv_norm = use_adv_norm
        self.num_iterations = num_iterations
        self.batch_size = batch_size
        self.gamma = gamma
        self.lr = lr

        self.input_dim = env.observation_space.shape[0]
        self.output_dim = env.action_space.n
        self.policy = PolicyNetwork(self.input_dim, self.output_dim)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.lr)

    def compute_returns(self, rewards):
        returns = []
        G = 0
        for reward in reversed(rewards):
            G = reward + self.gamma * G
            returns.insert(0, G)
        returns = torch.tensor(returns, dtype=torch.float32)
        if self.use_rtg:
            return returns
        return torch.full_like(returns, returns[0])  

    def compute_advantages(self, returns):
        baseline = torch.mean(returns)  
        advantages = returns - baseline
        if self.use_adv_norm:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        return advantages

    def train(self):
        avg_rewards = []

        for iteration in range(self.num_iterations):
            batch_obs, batch_actions, batch_advantages = [], [], []
            episode_rewards = []

            for _ in range(self.batch_size):
                obs, _ = self.env.reset()
                rewards, observations, actions = [], [], []

                while True:
                    obs_tensor = torch.tensor(obs, dtype=torch.float32)
                    action_probs = self.policy(obs_tensor)
                    dist = Categorical(action_probs)
                    action = dist.sample()

                    next_obs, reward, terminated, truncated, _ = self.env.step(action.item())
                    observations.append(obs)
                    actions.append(action)
                    rewards.append(reward)
                    obs = next_obs

                    if terminated or truncated:
                        break

                returns = self.compute_returns(rewards)
                advantages = self.compute_advantages(returns)

                batch_obs.extend(observations)
                batch_actions.extend(actions)
                batch_advantages.extend(advantages)
                episode_rewards.append(sum(rewards))

            loss = 0
            for obs, action, advantage in zip(batch_obs, batch_actions, batch_advantages):
                obs_tensor = torch.tensor(obs, dtype=torch.float32)
                action_prob = self.policy(obs_tensor)[action]
                loss -= torch.log(action_prob) * advantage

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            avg_rewards.append(np.mean(episode_rewards))
            if iteration % 10 == 0:
                print(f"Iteration {iteration}/{self.num_iterations}, Avg Reward: {avg_rewards[-1]}")

        return avg_rewards

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Policy Gradient on LunarLander-v3")
    parser.add_argument("--env", default="LunarLander-v3", help="Gym environment")
    parser.add_argument("--use_rtg", action="store_true", help="Use reward-to-go functionality")
    parser.add_argument("--use_adv_norm", action="store_true", help="Use advantage normalization")
    parser.add_argument("--num_iterations", type=int, default=1000, help="Number of training iterations")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for training")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate")

    args = parser.parse_args()

    env = gym.make(args.env)

    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)

    configs = [
        {"use_rtg": False, "use_adv_norm": False},
        {"use_rtg": True, "use_adv_norm": False},
        {"use_rtg": False, "use_adv_norm": True},
        {"use_rtg": True, "use_adv_norm": True},
    ]
    rewards_history = []

    for config in configs:
        print(f"\nTraining with config: RTG={config['use_rtg']}, Adv Norm={config['use_adv_norm']}")
        agent = PolicyGradientAgent(
            env,
            use_rtg=config['use_rtg'],
            use_adv_norm=config['use_adv_norm'],
            num_iterations=args.num_iterations,
            batch_size=args.batch_size,
            gamma=args.gamma,
            lr=args.lr
        )
        rewards = agent.train()
        rewards_history.append((config, rewards))
        filename = f"{results_dir}/rewards_rtg_{config['use_rtg']}_advnorm_{config['use_adv_norm']}.npy"
        np.save(filename, rewards)

    plt.figure(figsize=(10, 6))
    for config, rewards in rewards_history:
        label = f"RTG={config['use_rtg']}, Adv Norm={config['use_adv_norm']}"
        plt.plot(rewards, label=label)

    plt.title("Policy Gradient Training on LunarLander-v2")
    plt.xlabel("Iterations")
    plt.ylabel("Average Return")
    plt.legend()
    plt.grid(True)
    plt.savefig("learning_curves.png")
    plt.show()
