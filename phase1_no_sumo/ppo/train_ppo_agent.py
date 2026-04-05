import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from gym_env_wrapper import TrafficSingleAgentEnv

MODELS_DIR = "../models"

def train_mode(traffic_mode):

    print(f"\nTraining PPO for {traffic_mode.upper()} traffic")

    env = DummyVecEnv([lambda: TrafficSingleAgentEnv(traffic_mode)])

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        gamma=0.99,
    )

    model.learn(total_timesteps=200000)

    save_path = os.path.join(MODELS_DIR, f"ppo_single_rl_{traffic_mode}")

    model.save(save_path)

    print("Model saved:", save_path)


def train():

    for mode in ["low", "high"]:
        train_mode(mode)


if __name__ == "__main__":
    train()