import numpy as np
import json
import os
from stable_baselines3 import PPO
from gym_env_wrapper import TrafficSingleAgentEnv

EVAL_EPISODES = 10
RESULTS_DIR   = "../results"


def evaluate_mode(traffic_mode):

    print(f"\nEvaluating PPO for {traffic_mode.upper()} traffic")

    model_path = f"../models/ppo_single_rl_{traffic_mode}"

    env = TrafficSingleAgentEnv(traffic_mode)

    model = PPO.load(model_path)

    all_rewards = []
    all_wt      = []
    all_ql      = []

    for ep in range(EVAL_EPISODES):

        obs, _ = env.reset()

        ep_reward = 0
        ep_wt     = 0
        ep_ql     = 0

        for step in range(100):

            action, _ = model.predict(obs, deterministic=True)

            obs, reward, done, _, info = env.step(action)

            ep_reward += reward
            ep_wt     += info.get("total_waiting_time", 0)
            ep_ql     += info.get("total_queue_length", 0)

            if done:
                break

        all_rewards.append(ep_reward)
        all_wt.append(ep_wt)
        all_ql.append(ep_ql)

    results = {
        "WT(s)": int(np.mean(all_wt)),
        "QL":    int(np.mean(all_ql)),
    }

    print(f"  Avg Reward : {np.mean(all_rewards):.2f}")
    print(f"  WT(s)      : {results['WT(s)']:,}")
    print(f"  QL (veh)   : {results['QL']:,}")

    # Save individual result
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"ppo_results_{traffic_mode}.json")
    with open(out_path, "w") as f:
        json.dump({"PPO-Single-RL": results}, f, indent=2)
    print(f"  Saved → {out_path}")

    return results


def evaluate():

    all_results = {}

    for mode in ["low", "high"]:
        all_results[mode] = evaluate_mode(mode)

    # Add PPO row into table1_full_{mode}.json so step6 plots it
    for mode in ["low", "high"]:
        table_path = os.path.join(RESULTS_DIR, f"table1_full_{mode}.json")
        if os.path.exists(table_path):
            with open(table_path) as f:
                table = json.load(f)
            table["PPO-Single-RL"] = all_results[mode]
            with open(table_path, "w") as f:
                json.dump(table, f, indent=2)
            print(f"  Updated {table_path} with PPO row")

    # Save combined
    combined_path = os.path.join(RESULTS_DIR, "ppo_results_combined.json")
    with open(combined_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Combined results saved → {combined_path}")


if __name__ == "__main__":
    evaluate()