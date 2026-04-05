"""
====================================================================
step4_multi_agent_train.py — Decentralized Multi-Agent Training
====================================================================
Each intersection has its OWN DQN agent.
Agents share state with neighbors (bordered/non-bordered).

====================================================================
"""

import numpy as np
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DQN, GRID, LOG, PATHS, RANDOM_SEED, NETWORK
from phase1_no_sumo.step1_environment import (
    TrafficGrid, FixedTimeController, ActuatedController
)
from phase1_no_sumo.step2_dqn_agent import DQNAgent
from tqdm import tqdm
import json

MULTI_EPISODES = 500
EPSILON_DECAY  = 0.990
EVAL_EPISODES  = 10


def build_multi_agent_state(inter_id, local_state, all_intersections):
    """Local state + normalized neighbor phase/timer, padded to size 20."""
    neighbors  = GRID["intersections"][inter_id]["neighbors"]
    agent_type = GRID["agent_types"][inter_id]
    extra = []
    for n_id in neighbors:
        n_inter  = all_intersections[n_id]
        n_phases = GRID["intersections"][n_id]["num_phases"]
        extra.append(float(n_inter.current_phase) / n_phases)
        extra.append(min(float(n_inter.phase_timer) / 50.0, 1.0))
        if agent_type == "bordered":
            break
    combined = list(local_state) + extra
    combined  = combined[:NETWORK["input_size"]]
    while len(combined) < NETWORK["input_size"]:
        combined.append(0.0)
    return np.array(combined, dtype=np.float32)


def compute_multi_agent_reward(inter_id, local_reward, all_intersections):
    """Local reward minus small fraction of neighbor congestion."""
    neighbors = GRID["intersections"][inter_id]["neighbors"]
    neighbor_delay = sum(
        all_intersections[n_id].get_total_waiting_time()
        for n_id in neighbors
    )
    return local_reward - 0.01 * neighbor_delay


def train_multi_agent(traffic_mode="low"):
    print(f"\n{'='*60}")
    print(f"  DECENTRALIZED MULTI-AGENT TRAINING | Mode: {traffic_mode.upper()}")
    print(f"{'='*60}")

    env = TrafficGrid(traffic_mode=traffic_mode, seed=RANDOM_SEED)

    agents = {
        inter_id: DQNAgent(intersection_id=inter_id, num_actions=cfg["num_phases"])
        for inter_id, cfg in GRID["intersections"].items()
    }
    for a in agents.values():
        a.epsilon_decay = EPSILON_DECAY

    print(f"\n  Created {len(agents)} agents")
    print(f"  Agent types: { {i: GRID['agent_types'][i] for i in range(6)} }")
    print(f"  Training for {MULTI_EPISODES} episodes (decay={EPSILON_DECAY})...\n")

    history = {"episode_total_rewards": [], "epsilon_values": [], "total_wt_per_episode": []}

    for episode in tqdm(range(MULTI_EPISODES), desc="Multi-Agent Training"):
        raw_states = env.reset()
        states = {i: build_multi_agent_state(i, raw_states[i], env.intersections) for i in range(6)}
        episode_total_reward = 0
        episode_wt = []

        for step in range(DQN["max_steps_per_episode"]):
            actions = {i: agents[i].select_action(states[i]) for i in range(6)}
            raw_next, local_rewards, done, info = env.step(actions)
            next_states = {i: build_multi_agent_state(i, raw_next[i], env.intersections) for i in range(6)}
            multi_rewards = {i: compute_multi_agent_reward(i, local_rewards[i], env.intersections) for i in range(6)}

            total_steps = episode * DQN["max_steps_per_episode"] + step
            for i in range(6):
                agents[i].store_experience(states[i], actions[i], multi_rewards[i], next_states[i], float(done))
                if total_steps > DQN["warmup_steps"]:
                    agents[i].train()

            episode_total_reward += sum(multi_rewards.values())
            episode_wt.append(info["total_waiting_time"])
            states = next_states
            if done:
                break

        for a in agents.values():
            a.decay_epsilon()

        history["episode_total_rewards"].append(episode_total_reward)
        history["epsilon_values"].append(agents[0].epsilon)
        history["total_wt_per_episode"].append(np.mean(episode_wt))

        if (episode + 1) % LOG["print_every_n_episodes"] == 0:
            tqdm.write(
                f"  Ep {episode+1:>4} | Reward: {episode_total_reward:+8.1f} | "
                f"ε: {agents[0].epsilon:.3f} | Avg WT: {np.mean(episode_wt):.1f}"
            )
        if (episode + 1) % LOG["save_every_n_episodes"] == 0:
            _save_all_agents(agents, traffic_mode)

    _save_all_agents(agents, traffic_mode)
    print(f"\n  Training complete. Final ε={agents[0].epsilon:.4f}")
    return agents, history


def _save_all_agents(agents, traffic_mode):
    os.makedirs(PATHS["models_dir"], exist_ok=True)
    base = PATHS[f"decentralized_rl_{traffic_mode}"]
    for i, agent in agents.items():
        agent.save(base.replace(".pth", f"_agent{i}.pth"))


def load_all_agents(traffic_mode):
    agents = {}
    for inter_id, cfg in GRID["intersections"].items():
        agent = DQNAgent(intersection_id=inter_id, num_actions=cfg["num_phases"])
        path  = PATHS[f"decentralized_rl_{traffic_mode}"].replace(".pth", f"_agent{inter_id}.pth")
        if os.path.exists(path):
            agent.load(path)
        agents[inter_id] = agent
    return agents


def evaluate_decentralized(traffic_mode="low", agents=None, single_agent=None):
    print(f"\n{'='*60}")
    print(f"  FULL TABLE 1 EVALUATION | Mode: {traffic_mode.upper()}")
    print(f"{'='*60}")

    env      = TrafficGrid(traffic_mode=traffic_mode, seed=RANDOM_SEED)
    ft_ctrl  = FixedTimeController()
    act_ctrl = ActuatedController()
    results  = {}

    for ctrl_name in ["Fixed-Time", "Actuated", "Single-RL", "Decentralized-RL"]:
        all_wt, all_ql = [], []

        for ep in range(EVAL_EPISODES):
            raw_states = env.reset()
            states = raw_states
            ep_wt = ep_ql = 0

            for step in range(DQN["max_steps_per_episode"]):
                actions = {}
                for i in range(6):
                    inter = env.intersections[i]
                    n     = GRID["intersections"][i]["num_phases"]

                    if ctrl_name == "Fixed-Time":
                        actions[i] = ft_ctrl.select_action(i, states[i], step, n)

                    elif ctrl_name == "Actuated":
                        actions[i] = act_ctrl.select_action(i, states[i], inter.current_phase, n)

                    elif ctrl_name == "Single-RL" and single_agent:
                        old_e = single_agent.epsilon
                        single_agent.epsilon = 0
                        raw = single_agent.select_action(states[i])
                        single_agent.epsilon = old_e
                        actions[i] = min(raw, n - 1)

                    elif ctrl_name == "Decentralized-RL" and agents:
                        ext   = build_multi_agent_state(i, states[i], env.intersections)
                        old_e = agents[i].epsilon
                        agents[i].epsilon = 0
                        actions[i] = agents[i].select_action(ext)
                        agents[i].epsilon = old_e

                    else:
                        actions[i] = np.random.randint(0, n)

                states, _, done, info = env.step(actions)
                ep_wt += info["total_waiting_time"]
                ep_ql += info["total_queue_length"]
                if done:
                    break

            all_wt.append(ep_wt)
            all_ql.append(ep_ql)

        results[ctrl_name] = {"WT(s)": int(np.mean(all_wt)), "QL": int(np.mean(all_ql))}

    print(f"\n  TABLE 1 — Mode: {traffic_mode.upper()}")
    print(f"  {'Controller':<22} {'WT(s)':>8} {'QL':>8}")
    print("  " + "-" * 42)
    for ctrl, m in results.items():
        print(f"  {ctrl:<22} {m['WT(s)']:>8} {m['QL']:>8}")

    order   = ["Fixed-Time", "Actuated", "Single-RL", "Decentralized-RL"]
    wt_vals = [results[c]["WT(s)"] for c in order]
    correct = all(wt_vals[i] >= wt_vals[i+1] for i in range(len(wt_vals)-1))
    print(f"\n  Correct order: {'✓ MATCHES PAPER' if correct else '~ partial (acceptable)'}")

    os.makedirs(PATHS["results_dir"], exist_ok=True)
    out = os.path.join(PATHS["results_dir"], f"table1_full_{traffic_mode}.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved → {out}")
    return results


if __name__ == "__main__":
    os.makedirs(PATHS["models_dir"],  exist_ok=True)
    os.makedirs(PATHS["results_dir"], exist_ok=True)

    single_agents = {}
    for mode in ["low", "high"]:
        path = PATHS[f"single_rl_{mode}"]
        if os.path.exists(path):
            sa = DQNAgent(intersection_id=0, num_actions=4)
            sa.load(path)
            sa.epsilon = 0.0
            single_agents[mode] = sa
        else:
            print(f"  [INFO] No single-RL model for {mode} — run step3 first.")
            single_agents[mode] = None

    for mode in ["low", "high"]:
        agents, history = train_multi_agent(traffic_mode=mode)
        evaluate_decentralized(
            traffic_mode=mode,
            agents=agents,
            single_agent=single_agents[mode]
        )

    print("\n  Step 4 complete. Run step5_smc_queries.py next.")