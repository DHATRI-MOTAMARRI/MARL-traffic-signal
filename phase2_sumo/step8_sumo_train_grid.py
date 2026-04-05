"""
====================================================================
step8_sumo_train_grid.py — Train DQN Agents with SUMO (Grid Network)
====================================================================
Trains DQN agents using REAL SUMO microscopic simulation.
Evaluates Fixed-Time, Actuated, Single-RL, and Decentralized-RL
PRE-REQUISITE
-------------
Run step7_sumo_env.py first and confirm it prints:
  "STEP 7 COMPLETE — SUMO ready for step 8"

Only then run this file:
  python step8_sumo_train_grid.py

NETWORK DEPENDENCY
------------------
This file uses your verified files in sumo_configs/grid/ EXACTLY as-is.
It will NEVER call SumoNetworkGenerator or overwrite any file.
If a config file is missing it prints a clear error and skips that mode.


EVP (Emergency Vehicle Priority) — inherited from step7
---------------------------------------------------------
Detection  : step7 scans all vehicles within 150 m via vClass="emergency"
Override   : RL action is replaced with the green phase serving the EV lane
Reward     : EV waiting time weighted ×5 vs regular cars
State flag : state[19] = 1.0 when EV is approaching
All EVP logic lives in SumoTrafficEnv (step7); step8 receives it transparently.
====================================================================
"""

import numpy as np
import sys
import os
import json
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DQN, GRID, LOG, PATHS, RANDOM_SEED, NETWORK

try:
    from phase1_no_sumo.step2_dqn_agent import DQNAgent
except ImportError:
    from step2_dqn_agent import DQNAgent # type: ignore

try:
    from phase2_sumo.step7_sumo_env import SumoTrafficEnv, SUMO_AVAILABLE
except ImportError:
    from step7_sumo_env import SumoTrafficEnv, SUMO_AVAILABLE

SUMO_EPISODES = 200
EPSILON_DECAY  = 0.990
EVAL_EPISODES  = 5
SIGNAL_STEP    = 5   # seconds per RL action (= min_green_time from config)


# ══════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════
def _check_config(cfg_path):
    """
    Return True if the config file exists, False otherwise (with clear message).
    Step8 NEVER generates files — it only checks and reports.
    """
    if not os.path.exists(cfg_path):
        print(f"\n  ERROR: Config file not found: {cfg_path}")
        print(f"  Your sumo_configs/grid/ files are missing.")
        print(f"  Do NOT run SumoNetworkGenerator — use your verified files.")
        print(f"  Make sure these files exist:")
        print(f"    sumo_configs/grid/grid_low.sumocfg")
        print(f"    sumo_configs/grid/grid_high.sumocfg")
        print(f"    sumo_configs/grid/grid.net.xml")
        print(f"    sumo_configs/grid/grid_low.rou.xml")
        print(f"    sumo_configs/grid/grid_high.rou.xml")
        return False
    print(f"  [OK] Using existing config: {cfg_path}")
    return True


def build_multi_agent_state(inter_id, local_state, env=None):
    """Ensure state array is exactly NETWORK['input_size'] = 20 elements."""
    state = list(local_state)
    while len(state) < NETWORK["input_size"]:
        state.append(0.0)
    return np.array(state[:NETWORK["input_size"]], dtype=np.float32)


# ══════════════════════════════════════════════════════════════════
# BASELINE CONTROLLERS
# ══════════════════════════════════════════════════════════════════
class SumoFixedTimeController:
    """Fixed-time: cycle through phases every CYCLE seconds."""
    CYCLE = 30   # seconds per phase

    def select_action(self, inter_id, state, sim_time, num_phases):
        return int(sim_time // self.CYCLE) % num_phases


class SumoActuatedController:
    
    MAX_GREEN = 60   # seconds

    def __init__(self):
        self.phase_time = {}

    def select_action(self, inter_id, state, current_phase, num_phases):
        if inter_id not in self.phase_time:
            self.phase_time[inter_id] = 0

        # Check if there are vehicles waiting in the current phase's lane
        idx              = min(current_phase * 2, len(state) - 1)
        vehicles_waiting = state[idx] > 0

        self.phase_time[inter_id] += SIGNAL_STEP

        if vehicles_waiting and self.phase_time[inter_id] < self.MAX_GREEN:
            return current_phase               # extend current phase
        else:
            self.phase_time[inter_id] = 0
            return (current_phase + 1) % num_phases   # advance to next phase


# ══════════════════════════════════════════════════════════════════
# TRAINING: SINGLE AGENT (SUMO)
# ══════════════════════════════════════════════════════════════════
def train_single_agent_sumo(traffic_mode="low", cfg_path=None):
    """
    Train a single DQN agent using SUMO simulation.

    Architecture: one shared agent (num_actions=4) applied at every
    intersection.     
    """
    print(f"\n{'='*60}")
    print(f"  SINGLE-AGENT SUMO TRAINING  |  Mode: {traffic_mode.upper()}")
    print(f"{'='*60}")

    if not SUMO_AVAILABLE:
        print("  [SKIP] SUMO not available — install SUMO and re-run step7 first.")
        return None, {}

    
    env   = SumoTrafficEnv(config_file=cfg_path, use_gui=False)
    agent = DQNAgent(intersection_id=0, num_actions=4)
    agent.epsilon_decay = EPSILON_DECAY

    history = {"episode_rewards": [], "episode_losses": [], "total_wt": []}
    print(f"  Training for {SUMO_EPISODES} episodes...")

    for episode in tqdm(range(SUMO_EPISODES), desc="SUMO Single-Agent"):
        # env.reset() restarts SUMO from t=0 (fresh vehicle arrivals)
        states    = env.reset()
        ep_reward = 0
        ep_wt     = []

        for step in range(DQN["max_steps_per_episode"]):
            actions = {}
            for tl_id, idx in env.intersection_map.items():
                if idx in states:
                    
                    #   TL0/TL1/TL2 (idx 0-2): 3-legged → 4 phases → max action = 3
                    #   TL3/TL4/TL5 (idx 3-5): 4-legged → 5 phases → max action = 4
                    n            = GRID["intersections"][idx]["num_phases"]
                    raw          = agent.select_action(states[idx])
                    actions[idx] = min(raw, n - 1)

            next_states, rewards, done, info = env.step(actions)

            total_steps = episode * DQN["max_steps_per_episode"] + step
            for idx in actions:
                if idx in states and idx in next_states:
                    agent.store_experience(
                        states[idx], actions[idx],
                        rewards.get(idx, 0.0),
                        next_states[idx], float(done)
                    )

            if total_steps > DQN["warmup_steps"]:
                agent.train()

            ep_reward += sum(rewards.values())
            ep_wt.append(info["total_waiting_time"])
            states = next_states
            if done:
                break

        agent.decay_epsilon()

        history["episode_rewards"].append(ep_reward)
        history["episode_losses"].append(agent.get_avg_loss())
        history["total_wt"].append(np.mean(ep_wt) if ep_wt else 0)

        if (episode + 1) % LOG["print_every_n_episodes"] == 0:
            tqdm.write(
                f"  Ep {episode+1:>3} | Reward: {ep_reward:+8.1f} | "
                f"ε: {agent.epsilon:.3f} | "
                f"Avg WT: {history['total_wt'][-1]:.1f}s"
            )

    env.close()

    os.makedirs(PATHS["models_dir"], exist_ok=True)
    save_path = f"models/sumo_single_rl_{traffic_mode}.pth"
    agent.save(save_path)
    print(f"  Model saved: {save_path}")

    os.makedirs(PATHS["results_dir"], exist_ok=True)
    with open(f"results/sumo_single_history_{traffic_mode}.json", "w") as f:
        json.dump(history, f, indent=2)

    return agent, history


# ══════════════════════════════════════════════════════════════════
# TRAINING: DECENTRALIZED MULTI-AGENT (SUMO)
# ══════════════════════════════════════════════════════════════════
def train_multi_agent_sumo(traffic_mode="low", cfg_path=None):
    """
    Train decentralized multi-agent DQN with SUMO.

    One DQNAgent per intersection, each with its correct num_phases
    (4 for 3-legged, 5 for 4-legged).
    """
    print(f"\n{'='*60}")
    print(f"  DECENTRALIZED MULTI-AGENT SUMO TRAINING  |  Mode: {traffic_mode.upper()}")
    print(f"{'='*60}")

    if not SUMO_AVAILABLE:
        print("  [SKIP] SUMO not available — install SUMO and re-run step7 first.")
        return None, {}

   
    env    = SumoTrafficEnv(config_file=cfg_path, use_gui=False)
    agents = {}
    for inter_id, cfg in GRID["intersections"].items():
        agents[inter_id] = DQNAgent(
            intersection_id=inter_id,
            num_actions=cfg["num_phases"]   # 4 for top row, 5 for bottom row
        )
        agents[inter_id].epsilon_decay = EPSILON_DECAY

    print(f"  Created {len(agents)} agents")
    for idx, a in agents.items():
        itype = GRID["intersections"][idx]["type"]
        print(f"    Agent {idx} ({itype}): {a.num_actions} actions")
    print(f"  Training for {SUMO_EPISODES} episodes...")

    history = {"episode_total_rewards": [], "total_wt": []}

    for episode in tqdm(range(SUMO_EPISODES), desc="SUMO Multi-Agent"):
        states          = env.reset()
        ep_total_reward = 0
        ep_wt           = []

        for step in range(DQN["max_steps_per_episode"]):
            actions = {}
            for tl_id, idx in env.intersection_map.items():
                if idx in agents and idx in states:
                    n            = GRID["intersections"][idx]["num_phases"]
                    raw          = agents[idx].select_action(states[idx])
                    actions[idx] = min(raw, n - 1)

            next_states, rewards, done, info = env.step(actions)

            total_steps = episode * DQN["max_steps_per_episode"] + step
            for idx in actions:
                if idx in agents and idx in states and idx in next_states:
                    agents[idx].store_experience(
                        states[idx], actions[idx],
                        rewards.get(idx, 0.0),
                        next_states[idx], float(done)
                    )
                    if total_steps > DQN["warmup_steps"]:
                        agents[idx].train()

            ep_total_reward += sum(rewards.values())
            ep_wt.append(info["total_waiting_time"])
            states = next_states
            if done:
                break

        
        for a in agents.values():
            a.decay_epsilon()

        history["episode_total_rewards"].append(ep_total_reward)
        history["total_wt"].append(np.mean(ep_wt) if ep_wt else 0)

        if (episode + 1) % LOG["print_every_n_episodes"] == 0:
            tqdm.write(
                f"  Ep {episode+1:>3} | Reward: {ep_total_reward:+8.1f} | "
                f"ε: {agents[0].epsilon:.3f} | "
                f"Avg WT: {history['total_wt'][-1]:.1f}s"
            )

   
    env.close()

    os.makedirs(PATHS["models_dir"], exist_ok=True)
    for idx, agent in agents.items():
        agent.save(f"models/sumo_dec_rl_{traffic_mode}_agent{idx}.pth")
    print("  All agent models saved.")

    os.makedirs(PATHS["results_dir"], exist_ok=True)
    with open(f"results/sumo_multi_history_{traffic_mode}.json", "w") as f:
        json.dump(history, f, indent=2)

    return agents, history


# ══════════════════════════════════════════════════════════════════
# EVALUATION: ALL CONTROLLERS
# ══════════════════════════════════════════════════════════════════
def evaluate_all_sumo(traffic_mode="low", cfg_path=None,
                      single_agent=None, dec_agents=None):
   
    print(f"\n{'='*60}")
    print(f"  SUMO TABLE 1 EVALUATION  |  Mode: {traffic_mode.upper()}")
    print(f"{'='*60}")

    if not SUMO_AVAILABLE:
        print("  [SKIP] SUMO not available.")
        return {}

    import traci as _traci

    
    if single_agent is not None:
        single_agent.epsilon = 0.0
        print("  [OK] Single-RL agent: epsilon forced to 0.0")
    if dec_agents is not None:
        for a in dec_agents.values():
            a.epsilon = 0.0
        print("  [OK] Decentralized-RL agents: epsilon forced to 0.0")

    ctrl_names = ["Fixed-Time", "Actuated"]
    if single_agent is not None:
        ctrl_names.append("Single-RL")
    if dec_agents is not None:
        ctrl_names.append("Decentralized-RL")

    results = {}

    for ctrl_name in ctrl_names:
        print(f"\n  Evaluating: {ctrl_name}")
        all_wt, all_ql = [], []

        for ep in range(EVAL_EPISODES):
            ft_ctrl  = SumoFixedTimeController()
            act_ctrl = SumoActuatedController()

            # Fresh SUMO instance per eval episode for fair comparison
            env      = SumoTrafficEnv(config_file=cfg_path, use_gui=False)
            states   = env.reset()
            ep_wt    = 0.0
            ep_ql    = 0
            sim_time = 0

            for step in range(DQN["max_steps_per_episode"]):
                actions = {}
                for tl_id, idx in env.intersection_map.items():
                    n  = GRID["intersections"].get(idx, {}).get("num_phases", 4)
                    st = states.get(idx, np.zeros(20))

                    if ctrl_name == "Fixed-Time":
                        actions[idx] = ft_ctrl.select_action(idx, st, sim_time, n)

                    elif ctrl_name == "Actuated":
                        
                        try:
                            cur_phase = _traci.trafficlight.getPhase(tl_id)
                        except Exception:
                            cur_phase = 0
                        actions[idx] = act_ctrl.select_action(idx, st, cur_phase, n)

                    elif ctrl_name == "Single-RL" and single_agent is not None:
                        raw          = single_agent.select_action(st)
                        actions[idx] = min(raw, n - 1)

                    elif ctrl_name == "Decentralized-RL" and dec_agents is not None:
                        if idx in dec_agents:
                            raw          = dec_agents[idx].select_action(st)
                            actions[idx] = min(raw, n - 1)
                        else:
                            actions[idx] = 0
                    else:
                        actions[idx] = 0

                states, _, done, info = env.step(actions)

                try:
                    veh_ids = _traci.vehicle.getIDList()
                    step_wt = sum(_traci.vehicle.getWaitingTime(v) for v in veh_ids)
                    step_ql = sum(1 for v in veh_ids
                                  if _traci.vehicle.getSpeed(v) < 0.1)
                except Exception:
                    step_wt = info["total_waiting_time"]
                    step_ql = info["total_queue_length"]

                ep_wt    += step_wt
                ep_ql    += step_ql
                sim_time += SIGNAL_STEP

                if done:
                    break

            env.close()   # close per eval episode (intentional, see docstring)
            all_wt.append(ep_wt)
            all_ql.append(ep_ql)
            print(f"    ep{ep+1}: WT={ep_wt:>10,.0f}  QL={ep_ql:>8,}")

        results[ctrl_name] = {
            "WT(s)": int(np.mean(all_wt)),
            "QL":    int(np.mean(all_ql)),
        }
        print(f"  → MEAN  WT={results[ctrl_name]['WT(s)']:>10,}  "
              f"QL={results[ctrl_name]['QL']:>8,}")

    # ── Print Table 1 ──────────────────────────────────────────────
    print(f"\n  TABLE 1 (SUMO)  —  Mode: {traffic_mode.upper()}")
    print(f"  {'Controller':<22} {'WT(s)':>12} {'QL':>10}")
    print("  " + "-" * 48)
    for ctrl, m in results.items():
        print(f"  {ctrl:<22} {m['WT(s)']:>12,} {m['QL']:>10,}")

    # Paper reference for sanity check
    paper_ref = {
        "low":  {
            "Fixed-Time":       8498,
            "Actuated":         6375,
            "Single-RL":        4206,
            "Decentralized-RL": 3728,
        },
        "high": {
            "Fixed-Time":       20887,
            "Actuated":         14404,
            "Single-RL":        10273,
            "Decentralized-RL": 8340,
        },
    }
    print(f"\n  Paper Table 1 reference ({traffic_mode}):")
    for ctrl, val in paper_ref.get(traffic_mode, {}).items():
        got = results.get(ctrl, {}).get("WT(s)", "N/A")
        print(f"  {ctrl:<22} paper={val:>8,}  got={got}")

    os.makedirs(PATHS["results_dir"], exist_ok=True)
    out = f"results/sumo_table1_{traffic_mode}.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved → {out}")
    return results


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":

    if not SUMO_AVAILABLE:
        print("\n  ERROR: SUMO not installed or SUMO_HOME not set.")
        print("  Run step7_sumo_env.py first to diagnose the installation.")
        sys.exit(1)

    os.makedirs("models",  exist_ok=True)
    os.makedirs("results", exist_ok=True)

    for mode in ["low", "high"]:
        cfg_path = PATHS.get(f"grid_config_test_{mode}", f"sumo_configs/grid/grid_{mode}_test.sumocfg")

        if not _check_config(cfg_path):
            # Missing file — skip this mode entirely, do not generate anything
            continue

        # ── Train single agent ──────────────────────────────────────
        single_agent, _ = train_single_agent_sumo(
            traffic_mode=mode, cfg_path=cfg_path
        )

        # ── Train decentralized multi-agent ────────────────────────
        dec_agents, _ = train_multi_agent_sumo(
            traffic_mode=mode, cfg_path=cfg_path
        )

        # ── Evaluate all controllers → Table 1 ─────────────────────
        evaluate_all_sumo(
            traffic_mode=mode,
            cfg_path=cfg_path,
            single_agent=single_agent,
            dec_agents=dec_agents,
        )

    print("\n  Step 8 complete.")
    print("  Results saved to results/sumo_table1_low.json and results/sumo_table1_high.json")