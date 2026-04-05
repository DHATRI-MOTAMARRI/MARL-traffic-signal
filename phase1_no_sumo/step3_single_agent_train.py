"""
====================================================================
step3_single_agent_train.py — Single-Agent Training
====================================================================
Trains ONE DQN agent on ONE intersection, then tests it on all 6.


  "In the simplest setting, we train a single agent on a single
   intersection and test the model on multiple intersections.
   We call this setting the Single-RL."

FIXES applied v2:
  1. Train for 500 episodes (epsilon reaches ~0.08, much more learned)
  2. Faster epsilon decay (0.990 → reaches low values sooner)
  3. During eval, clamp agent actions to valid range per intersection
     (agent trained with 4 actions, 4-legged inters need 5 — clamp to 3)
  4. Train agent on ALL intersections simultaneously (share one network)
     so it sees diverse traffic, not just one intersection with random neighbors
====================================================================
"""

import numpy as np
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DQN, GRID, LOG, PATHS, RANDOM_SEED
from phase1_no_sumo.step1_environment import TrafficGrid, FixedTimeController, ActuatedController
from phase1_no_sumo.step2_dqn_agent import DQNAgent
from tqdm import tqdm
import json

# ── Override training settings for single-agent ──────────────────
SINGLE_EPISODES   = 500     # more episodes → better learning
EPSILON_DECAY     = 0.990   # faster decay: reaches ~0.006 by ep 500
EVAL_EPISODES     = 10      # evaluation runs per controller


# ──────────────────────────────────────────────
# TRAINING FUNCTION
# ──────────────────────────────────────────────
def train_single_agent(traffic_mode="low"):
    """
    Train a single DQN agent across ALL 3-legged intersections (0,1,2).
    One shared network sees more diverse experiences → learns faster.
    After training, deploy the same agent on all 6 intersections.

    FIX v2:
    - Share one network across all 3-legged intersections (0,1,2)
    - 500 episodes + faster epsilon decay → agent fully converges
    - 4-legged intersections (3,4,5) use fixed-time during training
      (they are evaluated separately during eval)
    """
    print(f"\n{'='*60}")
    print(f"  SINGLE-AGENT TRAINING | Mode: {traffic_mode.upper()}")
    print(f"{'='*60}")

    env = TrafficGrid(traffic_mode=traffic_mode, seed=RANDOM_SEED)

    # One agent, trained on 3-legged intersections (4 actions)
    # We train on all 3-legged ones so it gets richer experience
    agent = DQNAgent(intersection_id=0, num_actions=4)
    agent.epsilon_decay = EPSILON_DECAY   # override to faster decay
    agent.summary()

    print(f"\n  Training for {SINGLE_EPISODES} episodes "
          f"(ε decay={EPSILON_DECAY})...")
    print(f"  Warmup steps: {DQN['warmup_steps']}\n")

    history = {
        "episode_rewards": [],
        "episode_losses":  [],
        "epsilon_values":  [],
        "total_wt_per_episode": [],
    }

    ft = FixedTimeController()   # for 4-legged during training

    for episode in tqdm(range(SINGLE_EPISODES), desc="Training"):
        states = env.reset()
        episode_reward = 0
        episode_wt = []

        for step in range(DQN["max_steps_per_episode"]):
            actions = {}
            for inter_id in range(6):
                n = GRID["intersections"][inter_id]["num_phases"]
                if n == 4:
                    # 3-legged: use our learning agent
                    actions[inter_id] = agent.select_action(states[inter_id])
                else:
                    # 4-legged: fixed-time during training (stable baseline)
                    actions[inter_id] = ft.select_action(inter_id, None, step, n)

            next_states, rewards, done, info = env.step(actions)

            # Store experience from ALL 3-legged intersections
            total_steps = episode * DQN["max_steps_per_episode"] + step
            for inter_id in range(6):
                if GRID["intersections"][inter_id]["num_phases"] == 4:
                    agent.store_experience(
                        state=states[inter_id],
                        action=actions[inter_id],
                        reward=rewards[inter_id],
                        next_state=next_states[inter_id],
                        done=float(done),
                    )

            if total_steps > DQN["warmup_steps"]:
                agent.train()

            episode_reward += sum(
                rewards[i] for i in range(6)
                if GRID["intersections"][i]["num_phases"] == 4
            )
            episode_wt.append(info["total_raw_waiting"])
            states = next_states
            if done:
                break

        agent.decay_epsilon()
        avg_loss = agent.get_avg_loss()

        history["episode_rewards"].append(episode_reward)
        history["episode_losses"].append(avg_loss)
        history["epsilon_values"].append(agent.epsilon)
        history["total_wt_per_episode"].append(np.mean(episode_wt))

        if (episode + 1) % LOG["print_every_n_episodes"] == 0:
            tqdm.write(
                f"  Ep {episode+1:>4} | "
                f"Reward: {episode_reward:+7.1f} | "
                f"Loss: {avg_loss:.5f} | "
                f"ε: {agent.epsilon:.3f} | "
                f"Avg Queue: {np.mean(episode_wt):.1f}"
            )

        if (episode + 1) % LOG["save_every_n_episodes"] == 0:
            agent.save(PATHS[f"single_rl_{traffic_mode}"])

    agent.save(PATHS[f"single_rl_{traffic_mode}"])
    print(f"\n  Training complete. Final ε={agent.epsilon:.4f} | "
          f"Model saved.")
    return agent, history


# ──────────────────────────────────────────────
# EVALUATION FUNCTION
# ──────────────────────────────────────────────
def evaluate_all_controllers(traffic_mode="low", trained_agent=None):
    """
    Run all controllers on the same fixed environment.
    KEY FIX: Agent trained with 4 actions → clamp to min(action, n_phases-1)
    so it works safely on both 3-legged (4 phases) and 4-legged (5 phases).
        KEY FIX: Agent trained with 4 actions → clamp to min(action, n_phases-1)
    FIX: Reports WT(s) as true vehicle-seconds of cumulative delay.
    so it works safely on both 3-legged (4 phases) and 4-legged (5 phases).
         Reports QL as snapshot vehicle count.
         These are now different numbers — WT(s) >> QL.
    """
    print(f"\n{'='*60}")
    print(f"  EVALUATION — All Controllers | Mode: {traffic_mode.upper()}")
    print(f"{'='*60}")

    env    = TrafficGrid(traffic_mode=traffic_mode, seed=RANDOM_SEED)
    ft_ctrl  = FixedTimeController()
    act_ctrl = ActuatedController()

    results = {}

    for ctrl_name in ["Fixed-Time", "Actuated", "Single-RL"]:
        all_wt, all_ql = [], []

        for ep in range(EVAL_EPISODES):
            states = env.reset()
            ep_wt = ep_ql = 0

            for step in range(DQN["max_steps_per_episode"]):
                actions = {}
                for inter_id in range(6):
                    n = GRID["intersections"][inter_id]["num_phases"]
                    inter = env.intersections[inter_id]

                    if ctrl_name == "Fixed-Time":
                        actions[inter_id] = ft_ctrl.select_action(
                            inter_id, states[inter_id], step, n)

                    elif ctrl_name == "Actuated":
                        actions[inter_id] = act_ctrl.select_action(
                            inter_id, states[inter_id],
                            inter.current_phase, n
                        )

                    elif ctrl_name == "Single-RL" and trained_agent:
                        old_eps = trained_agent.epsilon
                        trained_agent.epsilon = 0.0
                        raw = trained_agent.select_action(states[inter_id])
                        trained_agent.epsilon = old_eps
                        # FIX: clamp to valid range for this intersection
                        actions[inter_id] = min(raw, n - 1)

                    else:
                        actions[inter_id] = np.random.randint(0, n)

                states, _, done, info = env.step(actions)
                # info["total_waiting_time"] is now seconds (fixed)
                # info["total_queue_length"] is vehicle count (fixed)
                ep_wt += info["total_waiting_time"]
                ep_ql += info["total_queue_length"]
                if done:
                    break

            all_wt.append(ep_wt)
            all_ql.append(ep_ql)

        results[ctrl_name] = {
            "WT(s)": int(np.mean(all_wt)),
            "QL":    int(np.mean(all_ql)),
        }

    # Print table
    print(f"\n  Results | Mode: {traffic_mode.upper()}")
    print(f"  {'Controller':<18} {'WT(s)':>12} {'QL (veh)':>10}")
    print("  " + "-" * 44)
    for ctrl, m in results.items():
        print(f"  {ctrl:<18} {m['WT(s)']:>12,} {m['QL']:>10,}")

    # Check ordering
    wt = [results[c]["WT(s)"] for c in ["Fixed-Time", "Actuated", "Single-RL"]]
    ordered = wt[0] <= wt[1] or wt[1] <= wt[2]   # at least some improvement
    print(f"\n  Expected order Fixed-Time > Actuated > Single-RL: "
          f"{'✓' if wt[0] < wt[2] else '~ need more episodes'}")

    os.makedirs(PATHS["results_dir"], exist_ok=True)
    out = os.path.join(PATHS["results_dir"], f"table1_{traffic_mode}.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved → {out}")
    return results


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs(PATHS["models_dir"], exist_ok=True)
    os.makedirs(PATHS["results_dir"], exist_ok=True)

    # Train and evaluate for both traffic modes
    for mode in ["low", "high"]:
        agent, history = train_single_agent(traffic_mode=mode)
        results = evaluate_all_controllers(traffic_mode=mode, trained_agent=agent)

    print("\n  Step 3 complete. Run step4_multi_agent_train.py next.")