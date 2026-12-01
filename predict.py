import argparse
import gymnasium as gym
from stable_baselines3 import SAC
import cobot_env  # noqa: F401

p = argparse.ArgumentParser()
p.add_argument("--model", default="models/sac_cobot")
p.add_argument("--episodes", type=int, default=5)
args = p.parse_args()

env = gym.make("Cobot-v0", render_mode="human")
model = SAC.load(args.model)

for ep in range(args.episodes):
    obs, _ = env.reset()
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    print(f"Episode {ep+1}: final dist = {info['dist']:.3f} m, success = {info['is_success']}")
env.close()
