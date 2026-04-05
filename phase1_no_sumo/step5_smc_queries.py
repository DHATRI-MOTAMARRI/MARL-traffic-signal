"""
====================================================================
step5_smc_queries.py — Statistical Model Checking
====================================================================
Simplified Python version of MultiVeStA's SMC queries.

  Query 1:
    "What is the probability that green time of a phase crossed
     the threshold when vehicles are waiting in other directions?"
    → Checks FAIRNESS / LIVENESS

  Query 2:
    "What is the probability that the current phase will be
     prolonged, given that vehicle difference > threshold?"
    → Checks GROUPING POTENTIAL

The output of these queries is fed back into the reward function
to create the SMC-enhanced RL agent.


====================================================================
"""

import numpy as np
import sys
import os
from tqdm import tqdm
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import SMC, REWARD, GRID, DQN, PATHS, RANDOM_SEED
from phase1_no_sumo.step1_environment import TrafficGrid
from phase1_no_sumo.step2_dqn_agent import DQNAgent


# ──────────────────────────────────────────────
# HELPER — safe waiting vehicle sum
# ──────────────────────────────────────────────
def _waiting_in_phase(intersection, phase):
    """Sum of waiting vehicles in a given phase (safe dict access)."""
    return sum(intersection.waiting_vehicles.get(phase, []))


def _waiting_in_all_other_phases(intersection):
    """Sum of waiting vehicles in every phase except the current one."""
    return sum(
        sum(lanes)
        for phase_id, lanes in intersection.waiting_vehicles.items()
        if phase_id != intersection.current_phase
    )


# ──────────────────────────────────────────────
# SMC QUERY 1 — Fairness / Liveness
# ──────────────────────────────────────────────
def query1_green_time_exceeded(intersection, threshold=None):
    """
    EMG query:

    P(green time of current phase > threshold
      AND vehicles are waiting in other directions)

    Detects UNFAIRNESS: one direction monopolises green time
    while other directions queue up.

    Returns:
        int: 1 if condition satisfied this step, 0 otherwise.
    """
    if threshold is None:
        threshold = SMC["green_time_threshold"]

    gt_exceeded = intersection.phase_timer > threshold
    other_phases_waiting = _waiting_in_all_other_phases(intersection) > 0

    return int(gt_exceeded and other_phases_waiting)


def estimate_query1_probability(env, policy_fn, n_simulations=None):
    """
    Run N simulations and estimate P(Query 1 satisfied).


    Returns:
        avg_prob   (float) — mean over all 6 intersections
        per_inter  (dict)  — per-intersection probabilities
    """
    if n_simulations is None:
        n_simulations = SMC["num_simulations"]

    satisfied_counts = {i: 0 for i in range(6)}
    total_steps      = {i: 0 for i in range(6)}

    for _ in range(n_simulations):
        states = env.reset()
        for step in range(DQN["max_steps_per_episode"]):
            actions = policy_fn(states, env.intersections)
            states, _, done, _ = env.step(actions)

            for i, inter in env.intersections.items():
                satisfied_counts[i] += query1_green_time_exceeded(inter)
                total_steps[i] += 1

            if done:
                break

    probabilities = {
        i: satisfied_counts[i] / max(total_steps[i], 1)
        for i in range(6)
    }
    avg_prob = float(np.mean(list(probabilities.values())))
    return avg_prob, probabilities


# ──────────────────────────────────────────────
# SMC QUERY 2 — Until Operator
# ──────────────────────────────────────────────
def query2_until_prolonged(intersection, threshold=None):
    """
    P(current phase will be prolonged UNTIL
      |vehicles_current - vehicles_other| > threshold)

    Detects GROUPING: current phase has meaningfully more vehicles
    than all other phases combined — worth extending it.

    Returns:
        int: 1 if condition satisfied this step, 0 otherwise.
    """
    if threshold is None:
        threshold = SMC["vehicle_diff_threshold"]

    current_waiting = _waiting_in_phase(intersection, intersection.current_phase)
    other_waiting   = _waiting_in_all_other_phases(intersection)

    diff = abs(current_waiting - other_waiting)
    return int(diff > threshold)


def estimate_query2_probability(env, policy_fn, n_simulations=None):
    """
    Estimate P(Query 2 satisfied) across N simulations.

    Paper Table 2 reference values:
      Without SMC  Low: 0.68, High: 0.76
      With    SMC  Low: 0.72, High: 0.88
    Higher is better (more informed phase decisions).

    Returns:
        avg_prob   (float) — mean over all 6 intersections
        per_inter  (dict)  — per-intersection probabilities
    """
    if n_simulations is None:
        n_simulations = SMC["num_simulations"]

    satisfied_counts = {i: 0 for i in range(6)}
    total_steps      = {i: 0 for i in range(6)}

    for _ in range(n_simulations):
        states = env.reset()
        for step in range(DQN["max_steps_per_episode"]):
            actions = policy_fn(states, env.intersections)
            states, _, done, _ = env.step(actions)

            for i, inter in env.intersections.items():
                satisfied_counts[i] += query2_until_prolonged(inter)
                total_steps[i] += 1

            if done:
                break

    probabilities = {
        i: satisfied_counts[i] / max(total_steps[i], 1)
        for i in range(6)
    }
    avg_prob = float(np.mean(list(probabilities.values())))
    return avg_prob, probabilities


# ──────────────────────────────────────────────
# SMC-ENHANCED REWARD FUNCTION
# ──────────────────────────────────────────────
def compute_smc_reward(base_reward, intersection, use_smc=True):
    """
    Paper modified reward (Section 4):

      reward = base_reward
             + weight_q1 * Q1    (weight_q1 = -1, penalty for unfairness)
             + weight_q2 * Q2    (weight_q2 = +1, bonus for smart grouping)

    Config values (config.py):
        REWARD["smc_weight_query1"] = -1
        REWARD["smc_weight_query2"] = +1

    
        base - weight_q1 * q1 + weight_q2 * q2
        = base - (-1)*q1 + (+1)*q2
        = base + q1 + q2   <-- WRONG: double negation removed the penalty.
    Corrected formula uses addition directly:
        base + weight_q1 * q1 + weight_q2 * q2
        = base + (-1)*q1 + (+1)*q2
        = base - q1 + q2   <-- correct: q1 penalises, q2 rewards.
    """
    if not use_smc:
        return base_reward

    q1 = query1_green_time_exceeded(intersection)
    q2 = query2_until_prolonged(intersection)

    smc_reward = (
        base_reward
        + REWARD["smc_weight_query1"] * q1   # -1 * q1  -> penalise unfairness
        + REWARD["smc_weight_query2"] * q2   # +1 * q2  -> reward smart grouping
    )
    return smc_reward


# ──────────────────────────────────────────────
# LOAD HELPER — background agents for eval
# ──────────────────────────────────────────────
def _load_background_agents(traffic_mode):
    """
    Load previously trained decentralized agents (step 4) for all
    intersections so they provide a realistic traffic context.
    Falls back to random-action agents if models are missing.
    """
    agents = {}
    for inter_id, cfg in GRID["intersections"].items():
        agent = DQNAgent(intersection_id=inter_id,
                         num_actions=cfg["num_phases"])
        path = (PATHS[f"decentralized_rl_{traffic_mode}"]
                .replace(".pth", f"_agent{inter_id}.pth"))
        if os.path.exists(path):
            agent.load(path)
        else:
            print(f"  [WARN] No model at {path} — using random agent {inter_id}")
        agent.epsilon = 0.0   # greedy during evaluation
        agents[inter_id] = agent
    return agents


# ──────────────────────────────────────────────
# SMC-ENHANCED AGENT TRAINING
# ──────────────────────────────────────────────
def train_with_smc(traffic_mode="low"):
    """
    Train a DQN agent for intersection 0 with and without the
    SMC-modified reward.  Reproduces paper Table 2.

    Design:
    - Intersection 0 is the focal agent (SMC reward applied here).
    - Intersections 1-5 use trained decentralised agents from step 4
      as background (or random if models are absent), so the
      environment dynamics are realistic rather than all-random.
    - Quick eval uses 100 simulations; full SMC run uses 1000.
    """
    print(f"\n{'='*60}")
    print(f"  SMC-ENHANCED TRAINING | Mode: {traffic_mode.upper()}")
    print(f"{'='*60}")

    # Load background agents once — shared across both training runs
    bg_agents = _load_background_agents(traffic_mode)

    results = {}

    for use_smc in [False, True]:
        label = "With-SMC" if use_smc else "Without-SMC"
        print(f"\n  --- Training: {label} ---")

        env   = TrafficGrid(traffic_mode=traffic_mode, seed=RANDOM_SEED)
        agent = DQNAgent(intersection_id=0, num_actions=4)

        for episode in tqdm(range(DQN["num_episodes"]),
                            desc=f"  {label}", leave=True):
            states = env.reset()

            for step in range(DQN["max_steps_per_episode"]):
                # Action for focal intersection 0
                action_0 = agent.select_action(states[0])

                # Actions for background intersections (greedy, no SMC)
                actions = {}
                for i in range(6):
                    if i == 0:
                        actions[i] = action_0
                    else:
                        actions[i] = bg_agents[i].select_action(states[i])

                next_states, base_rewards, done, _ = env.step(actions)

                # SMC-modified reward for intersection 0 only
                reward_0 = compute_smc_reward(
                    base_reward=base_rewards[0],
                    intersection=env.intersections[0],
                    use_smc=use_smc
                )

                agent.store_experience(
                    states[0], action_0, reward_0, next_states[0], float(done)
                )

                total_steps = episode * DQN["max_steps_per_episode"] + step
                if total_steps > DQN["warmup_steps"]:
                    agent.train()

                states = next_states
                if done:
                    break

            agent.decay_epsilon()

        # ── Evaluation ──────────────────────────────────────────
        print(f"  Evaluating {label}...")

        # Build a closure so the policy captures the right agent object
        def make_policy(focal_agent, background_agents):
            def policy_fn(states, intersections):
                old_e = focal_agent.epsilon
                focal_agent.epsilon = 0.0
                a0 = focal_agent.select_action(states[0])
                focal_agent.epsilon = old_e

                acts = {}
                for i in range(6):
                    acts[i] = (a0 if i == 0
                               else background_agents[i].select_action(states[i]))
                return acts
            return policy_fn

        policy = make_policy(agent, bg_agents)

        eval_env = TrafficGrid(traffic_mode=traffic_mode, seed=RANDOM_SEED)

        # 100 simulations for query probabilities (fast)
        q1_prob, q1_per = estimate_query1_probability(
            eval_env, policy, n_simulations=100)
        q2_prob, q2_per = estimate_query2_probability(
            eval_env, policy, n_simulations=100)

        # Waiting time over 10 evaluation episodes
        total_wt_list = []
        for _ in range(10):
            states_e = eval_env.reset()
            ep_wt    = 0
            ep_steps = 0
            for step in range(DQN["max_steps_per_episode"]):
                acts_e = policy(states_e, eval_env.intersections)
                states_e, _, done_e, info_e = eval_env.step(acts_e)
                ep_wt    += info_e["total_waiting_time"]
                ep_steps += 1
                if done_e:
                    break
            total_wt_list.append(ep_wt / max(ep_steps, 1))

        results[label] = {
            "Query-1 Prob": round(q1_prob, 3),
            "Query-2 Prob": round(q2_prob, 3),
            "WT(s)":        round(float(np.mean(total_wt_list)), 3),
            "Q1 per intersection": {str(k): round(v, 3)
                                    for k, v in q1_per.items()},
            "Q2 per intersection": {str(k): round(v, 3)
                                    for k, v in q2_per.items()},
        }

        # Save focal agent
        os.makedirs(PATHS["models_dir"], exist_ok=True)
        suffix = "smc" if use_smc else "nosmc"
        agent.save(
            os.path.join(PATHS["models_dir"],
                         f"smc_agent0_{suffix}_{traffic_mode}.pth")
        )

    # ── Print Table 2 ───────────────────────────────────────
    print(f"\n  TABLE 2 — Mode: {traffic_mode.upper()}")
    print(f"  {'Model':<20} {'Q1 Prob':>10} {'Q2 Prob':>10} {'WT(s)':>10}")
    print("  " + "-" * 54)
    for model, m in results.items():
        print(f"  {model:<20} {m['Query-1 Prob']:>10.3f} "
              f"{m['Query-2 Prob']:>10.3f} {m['WT(s)']:>10.3f}")

    print("\n  Paper Table 2 expected direction:")
    print("  Without-SMC:  Q1 higher   | Q2 lower  | WT baseline")
    print("  With-SMC:     Q1 lower    | Q2 higher | WT similar or slightly higher")
    print("  (SMC trades a tiny WT increase for much better fairness)")

    os.makedirs(PATHS["results_dir"], exist_ok=True)
    out = os.path.join(PATHS["results_dir"], f"table2_{traffic_mode}.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved -> {out}")

    return results


# ──────────────────────────────────────────────
# FULL SMC PROBABILITY ESTIMATION (standalone)
# ──────────────────────────────────────────────
def run_full_smc_queries(traffic_mode="low", agents=None):
    """
    Run the full SMC query estimation (1000 simulations by default)
    using already-trained decentralised agents from step 4.
    Useful for reproducing Table 2 without re-training.

    Args:
        traffic_mode: "low" or "high"
        agents: dict of DQNAgent (if None, loads from disk)
    """
    print(f"\n{'='*60}")
    print(f"  FULL SMC QUERY RUN | Mode: {traffic_mode.upper()}")
    print(f"  Simulations: {SMC['num_simulations']}")
    print(f"{'='*60}")

    if agents is None:
        agents = _load_background_agents(traffic_mode)

    def policy_fn(states, intersections):
        return {i: agents[i].select_action(states[i]) for i in range(6)}

    env = TrafficGrid(traffic_mode=traffic_mode, seed=RANDOM_SEED)

    print("  Running Query 1 (fairness)...")
    q1_avg, q1_per = estimate_query1_probability(
        env, policy_fn, n_simulations=SMC["num_simulations"])

    print("  Running Query 2 (grouping)...")
    q2_avg, q2_per = estimate_query2_probability(
        env, policy_fn, n_simulations=SMC["num_simulations"])

    print(f"\n  Query 1 (unfairness probability) — avg: {q1_avg:.4f}")
    for i, p in q1_per.items():
        print(f"    Intersection {i}: {p:.4f}")

    print(f"\n  Query 2 (grouping probability)   — avg: {q2_avg:.4f}")
    for i, p in q2_per.items():
        print(f"    Intersection {i}: {p:.4f}")

    out = {
        "mode": traffic_mode,
        "query1_avg": round(q1_avg, 4),
        "query1_per_intersection": {str(k): round(v, 4)
                                    for k, v in q1_per.items()},
        "query2_avg": round(q2_avg, 4),
        "query2_per_intersection": {str(k): round(v, 4)
                                    for k, v in q2_per.items()},
    }

    os.makedirs(PATHS["results_dir"], exist_ok=True)
    path = os.path.join(PATHS["results_dir"],
                        f"smc_full_queries_{traffic_mode}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Saved -> {path}")
    return out


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs(PATHS["results_dir"], exist_ok=True)
    os.makedirs(PATHS["models_dir"],  exist_ok=True)

    all_results = {}

    for mode in ["low", "high"]:
        # Part A: Full SMC query run on decentralised agents from step 4
        run_full_smc_queries(traffic_mode=mode)

        # Part B: SMC-enhanced training and Table 2
        results = train_with_smc(traffic_mode=mode)
        all_results[mode] = results

    # Save combined results
    combined_path = os.path.join(PATHS["results_dir"], "table2_combined.json")
    with open(combined_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Combined results saved -> {combined_path}")

    print("\n  Step 5 complete. Run step6_analysis.py next.")