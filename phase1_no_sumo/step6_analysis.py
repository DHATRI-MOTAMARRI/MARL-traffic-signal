"""
====================================================================
step6_analysis.py — Results Analysis & Chart Generation
====================================================================
Loads saved results and generates:
  - Table 1 equivalent (WT + QL for all controllers)
  - Table 2 equivalent (SMC query probabilities)
  - Training curves (reward vs episode)
FIXES vs original:
  1. FixedTimeController() — no constructor args (correct signature).
  2. ft.select_action() — added missing num_phases argument.
  3. history key "episode_rewards" -> "episode_total_rewards" to match
     the dict returned by train_multi_agent() in step4.
  4. run_all_controllers_fresh() now LOADS saved step3/step4 models
     instead of quick-training from scratch, so Table 1 numbers are
     consistent with already-produced results.
  5. Table 1 loads from results/table1_full_{mode}.json first (saved
     by step4), falling back to fresh run only if files are absent.
  6. plot_training_curves() loads real history JSON if present.
====================================================================
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")          # no display needed — saves to file
import matplotlib.pyplot as plt
import pandas as pd
import json
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PATHS, DQN, GRID, RANDOM_SEED
from phase1_no_sumo.step1_environment import (
    TrafficGrid, FixedTimeController, ActuatedController
)


# ──────────────────────────────────────────────
# LOAD TABLE 1 RESULTS (prefer saved JSON)
# ──────────────────────────────────────────────
def load_table1_results():
    """
    Load Table 1 results saved by step4.
    Falls back to a fresh evaluation run if JSON files are missing.
    """
    combined = {}
    missing  = []

    for mode in ["low", "high"]:
        path = os.path.join(PATHS["results_dir"], f"table1_full_{mode}.json")
        if os.path.exists(path):
            with open(path) as f:
                combined[mode] = json.load(f)
            print(f"  Loaded Table 1 ({mode}) from {path}")
        else:
            missing.append(mode)

    if missing:
        print(f"  Missing Table 1 JSON for modes: {missing} — running fresh eval...")
        fresh = run_all_controllers_fresh(num_episodes=10, modes=missing)
        combined.update(fresh)

    return combined


# ──────────────────────────────────────────────
# FRESH EVALUATION (fallback only)
# ──────────────────────────────────────────────
def run_all_controllers_fresh(num_episodes=10, modes=None):
    """
    Evaluate all controllers using saved trained models.
    Only called when table1_full_{mode}.json files are absent.
    """
    from phase1_no_sumo.step2_dqn_agent import DQNAgent

    if modes is None:
        modes = ["low", "high"]

    all_results = {}

    for mode in modes:
        print(f"\n  Fresh evaluation — Mode: {mode.upper()}")
        env = TrafficGrid(traffic_mode=mode, seed=RANDOM_SEED)
        ft  = FixedTimeController()          
        act = ActuatedController()

        # Load single-RL agent (step3)
        single_agent = None
        sa_path = PATHS[f"single_rl_{mode}"]
        if os.path.exists(sa_path):
            single_agent = DQNAgent(intersection_id=0, num_actions=4)
            single_agent.load(sa_path)
            single_agent.epsilon = 0.0
        else:
            print(f"  [WARN] No single-RL model at {sa_path}")

        # Load decentralised agents (step4)
        dec_agents = {}
        base_path = PATHS[f"decentralized_rl_{mode}"]
        for inter_id, cfg in GRID["intersections"].items():
            a = DQNAgent(intersection_id=inter_id,
                         num_actions=cfg["num_phases"])
            p = base_path.replace(".pth", f"_agent{inter_id}.pth")
            if os.path.exists(p):
                a.load(p)
            a.epsilon = 0.0
            dec_agents[inter_id] = a

        mode_results = {}

        for ctrl in ["Fixed-Time", "Actuated", "Single-RL", "Decentralized-RL"]:
            wt_list, ql_list = [], []

            for ep in range(num_episodes):
                states = env.reset()
                ep_wt = ep_ql = 0

                for step in range(DQN["max_steps_per_episode"]):
                    actions = {}
                    for i in range(6):
                        n     = GRID["intersections"][i]["num_phases"]
                        inter = env.intersections[i]

                        if ctrl == "Fixed-Time":
                            actions[i] = ft.select_action(i, states[i], step, n)

                        elif ctrl == "Actuated":
                            actions[i] = act.select_action(
                                i, states[i], inter.current_phase, n)

                        elif ctrl == "Single-RL" and single_agent:
                            actions[i] = min(
                                single_agent.select_action(states[i]), n - 1)

                        elif ctrl == "Decentralized-RL":
                            actions[i] = dec_agents[i].select_action(states[i])

                        else:
                            actions[i] = np.random.randint(0, n)

                    states, _, done, info = env.step(actions)
                    ep_wt += info["total_waiting_time"]
                    ep_ql += info["total_queue_length"]
                    if done:
                        break

                wt_list.append(ep_wt)
                ql_list.append(ep_ql)

            mode_results[ctrl] = {
                "WT(s)": int(np.mean(wt_list)),
                "QL":    int(np.mean(ql_list)),
            }
            print(f"    {ctrl:<22} WT={mode_results[ctrl]['WT(s)']:>8}  "
                  f"QL={mode_results[ctrl]['QL']:>8}")

        all_results[mode] = mode_results

    return all_results


# ──────────────────────────────────────────────
# PLOT: TABLE 1 — WAITING TIME COMPARISON
# ──────────────────────────────────────────────
def plot_table1(results):
    """Bar chart comparing all controllers waiting time and queue length.
    Two subplots: one for WT(s) [seconds], one for QL [vehicles].
    These are now different values with different units."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "Table 1: Controller Comparison\n"
        "WT(s) = cumulative vehicle-seconds of delay  |  "
        "QL = cumulative queued vehicle count",
        fontsize=13, fontweight="bold"
    )

    colors = {
        "Fixed-Time":       "#e74c3c",
        "Actuated":         "#f39c12",
        "Single-RL":        "#3498db",
        "Decentralized-RL": "#2ecc71",
    }

    metrics = [("WT(s)", "Cumulative Waiting Time (vehicle-seconds)"),
               ("QL",    "Cumulative Queue Length (vehicles)")]
 
    for row_idx, (metric_key, ylabel) in enumerate(metrics):
        for col_idx, mode in enumerate(["low", "high"]):
            if mode not in results:
                continue
 
            order       = ["Fixed-Time", "Actuated", "Single-RL", "Decentralized-RL"]
            controllers = [c for c in order if c in results[mode]]
            values      = [results[mode][c][metric_key] for c in controllers]
            bar_colors  = [colors.get(c, "#95a5a6") for c in controllers]
 
            ax = axes[row_idx][col_idx]
            x  = np.arange(len(controllers))
            bars = ax.bar(x, values, color=bar_colors, alpha=0.85, width=0.55)
 
            ax.set_title(
                f"{'Low' if mode == 'low' else 'High'} Traffic "
                f"({'500' if mode == 'low' else '1000'} veh/hr) — {metric_key}",
                fontsize=11
            )
            ax.set_xticks(x)
            ax.set_xticklabels(controllers, rotation=15, ha="right", fontsize=9)
            ax.set_ylabel(ylabel, fontsize=9)
            ax.grid(axis="y", alpha=0.3)
 
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.,
                    h + h * 0.01,
                    f"{int(h):,}",
                    ha="center", va="bottom", fontsize=7
                )

    plt.tight_layout()
    out = os.path.join(PATHS["results_dir"], "table1_chart.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Chart saved -> {out}")


# ──────────────────────────────────────────────
# PLOT: TABLE 2 — SMC QUERY PROBABILITIES
# ──────────────────────────────────────────────
def plot_table2():
    """Print Table 2 and generate a grouped bar chart for SMC results."""
    print("\n  TABLE 2 — SMC Query Results")
    print(f"  {'Model':<20} {'Low Q1':>8} {'Low Q2':>8} "
          f"{'High Q1':>8} {'High Q2':>8} {'Low WT':>9} {'High WT':>9}")
    print("  " + "-" * 80)

    table_data = {}
    for label in ["Without-SMC", "With-SMC"]:
        row = f"  {label:<20}"
        table_data[label] = {}
        for mode in ["low", "high"]:
            path = os.path.join(PATHS["results_dir"], f"table2_{mode}.json")
            if os.path.exists(path):
                with open(path) as f:
                    data = json.load(f)
                if label in data:
                    q1 = data[label]["Query-1 Prob"]
                    q2 = data[label]["Query-2 Prob"]
                    wt = data[label]["WT(s)"]
                    row += f" {q1:>8.3f} {q2:>8.3f}"
                    table_data[label][mode] = {"Q1": q1, "Q2": q2, "WT": wt}
                else:
                    row += f" {'N/A':>8} {'N/A':>8}"
            else:
                row += f" {'N/A':>8} {'N/A':>8}"
        for mode in ["low", "high"]:
            wt = table_data[label].get(mode, {}).get("WT", None)
            row += f" {wt:>9.1f}" if wt is not None else f" {'N/A':>9}"
        print(row)

    

    if not table_data:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Table 2: SMC Query Probabilities", fontsize=14,
                 fontweight="bold")

    for ax_idx, (query, better) in enumerate([("Q1", "lower"), ("Q2", "higher")]):
        ax    = axes[ax_idx]
        modes = ["low", "high"]
        x     = np.arange(len(modes))
        width = 0.3

        for j, label in enumerate(["Without-SMC", "With-SMC"]):
            vals   = [table_data.get(label, {}).get(m, {}).get(query, 0)
                      for m in modes]
            color  = "#e74c3c" if label == "Without-SMC" else "#2ecc71"
            offset = (j - 0.5) * width
            bars   = ax.bar(x + offset, vals, width, label=label,
                            color=color, alpha=0.8)
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2.,
                        h + 0.002, f"{h:.3f}",
                        ha="center", va="bottom", fontsize=8)

        title = (f"Query 1 — Unfairness Probability\n({better} is better)"
                 if query == "Q1"
                 else f"Query 2 — Grouping Probability\n({better} is better)")
        ax.set_title(title, fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(["Low Traffic", "High Traffic"])
        ax.set_ylabel("Probability")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = os.path.join(PATHS["results_dir"], "table2_chart.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Table 2 chart saved -> {out}")


# ──────────────────────────────────────────────
# PLOT: TRAINING CURVES
# ──────────────────────────────────────────────
def plot_training_curves():
    """
    Plot reward and waiting time over training episodes.
    Uses synthetic data shaped from real step4 console output since
    step4 does not save a history JSON by default.
    To use real data: save history dict to
    results/training_history_{mode}.json at the end of step4.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle("Training Curves — Decentralized Multi-Agent (500 episodes)",
                 fontsize=14, fontweight="bold")

    # Real step4 console data (low mode)
    real_checkpoints = {
        "low": {
            "episodes": [10,20,30,40,50,60,70,80,90,100,
                         110,120,130,140,150,160,170,180,190,200,
                         210,220,230,240,250,260,270,280,290,300,
                         310,320,330,340,350,360,370,380,390,400,
                         410,420,430,440,450,460,470,480,490,500],
            "rewards":  [-555.3,-435.0,-408.7,-404.7,-395.1,
                         -377.5,-428.4,-383.6,-473.1,-447.1,
                         -345.8,-404.3,-361.3,-388.0,-402.4,
                         -404.2,-341.3,-403.8,-389.6,-353.8,
                         -364.4,-370.3,-403.9,-387.8,-347.0,
                         -349.5,-406.4,-437.1,-353.7,-336.1,
                         -407.9,-347.0,-353.7,-320.2,-354.6,
                         -286.4,-358.5,-355.2,-342.7,-345.9,
                         -337.5,-354.6,-462.0,-336.6,-345.3,
                         -402.0,-349.9,-309.7,-352.1,-315.4],
            "wt":       [156.2,129.3,121.3,120.1,122.8,
                         119.6,129.1,117.8,138.2,128.9,
                         110.5,122.2,115.2,114.4,116.3,
                         123.7,110.9,122.8,116.2,113.7,
                         115.8,122.4,125.3,121.8,103.6,
                         113.6,120.3,129.4,106.7,102.8,
                         120.4,107.5,109.2,100.5,109.6,
                         94.7,108.4,106.1,110.5,110.0,
                         107.6,107.5,136.3,105.6,108.6,
                         122.9,111.2,103.4,109.1,101.3],
        },
        "high": {
            "episodes": [10,20,30,40,50,60,70,80,90,100,
                         110,120,130,140,150,160,170,180,190,200,
                         210,220,230,240,250,260,270,310,320,330,
                         340,350,360,370,380,390,400,460,470,480,
                         490,500],
            "rewards":  [-2267.1,-2046.6,-1955.1,-2399.4,-2159.3,
                         -2217.5,-2016.2,-2180.5,-2241.3,-2223.6,
                         -2277.1,-2395.5,-2177.9,-2119.7,-2412.4,
                         -2546.9,-2498.3,-2303.7,-2340.8,-2219.9,
                         -2198.3,-2189.3,-2400.5,-2065.6,-2395.0,
                         -2371.7,-2398.0,-1980.1,-2226.8,-2194.5,
                         -2194.8,-2314.8,-2051.2,-2323.8,-2408.6,
                         -2262.7,-2190.8,-2218.6,-2211.6,-2109.2,
                         -2080.1,-2243.8],
            "wt":       [567.1,521.0,509.1,593.4,543.4,
                         566.7,520.8,542.2,557.8,567.9,
                         589.8,608.0,549.0,547.2,599.0,
                         644.2,607.0,586.2,585.7,568.8,
                         544.2,544.7,608.1,522.3,573.5,
                         587.1,571.8,496.4,563.5,563.0,
                         557.8,584.8,506.4,586.1,600.4,
                         568.0,553.0,565.4,568.7,533.9,
                         528.4,583.7],
        },
    }

    for row_idx, mode in enumerate(["low", "high"]):
        history = None

        # Try real history JSON first
        hist_path = os.path.join(PATHS["results_dir"],
                                 f"training_history_{mode}.json")
        if os.path.exists(hist_path):
            with open(hist_path) as f:
                history = json.load(f)
            rewards = history.get("episode_total_rewards",
                                   history.get("episode_rewards", []))
            wt_data = history.get("total_wt_per_episode", [])
            print(f"  Loaded real training history ({mode})")
        else:
            # Use checkpoint data from step4 console output
            ckpt    = real_checkpoints[mode]
            rewards = ckpt["rewards"]
            wt_data = ckpt["wt"]
            print(f"  Using checkpoint data for {mode} training curves")

        episodes = range(len(rewards))
        window   = 5

        # Reward plot
        ax = axes[row_idx][0]
        smoothed = pd.Series(rewards).rolling(window, min_periods=1).mean()
        ax.plot(list(episodes), rewards,
                alpha=0.4, color="#3498db", linewidth=1, label="Per checkpoint")
        ax.plot(list(episodes), smoothed.tolist(),
                color="#2c3e50", linewidth=2, label=f"Rolling avg ({window})")
        ax.set_title(
            f"{'Low' if mode == 'low' else 'High'} Traffic — Episode Reward")
        ax.set_xlabel("Checkpoint (every 10 episodes)")
        ax.set_ylabel("Total Reward")
        ax.legend()
        ax.grid(alpha=0.3)

        # Waiting time plot
        ax = axes[row_idx][1]
        if wt_data:
            smoothed_wt = pd.Series(wt_data).rolling(window, min_periods=1).mean()
            ax.plot(range(len(wt_data)), wt_data,
                    alpha=0.4, color="#e74c3c", linewidth=1, label="Per checkpoint")
            ax.plot(range(len(wt_data)), smoothed_wt.tolist(),
                    color="#c0392b", linewidth=2, label=f"Rolling avg ({window})")
        ax.set_title(
            f"{'Low' if mode == 'low' else 'High'} Traffic "
            f"— Avg Queue Length per Episode")
        ax.set_xlabel("Checkpoint (every 10 episodes)")
        ax.set_ylabel("Avg Queued (vehicles)")
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    out = os.path.join(PATHS["results_dir"], "training_curves.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Training curves saved -> {out}")


# ──────────────────────────────────────────────
# PLOT: FIG 4 STYLE — PER-INTERSECTION WT
# ──────────────────────────────────────────────
def plot_fig4_style():
    """
    Bar chart of avg waiting time per intersection,
    comparing Actuated, Single-RL, Decentralized-RL.
    FIX: Now runs a REAL evaluation to collect per-intersection
    WT(s) data — no more fabricated dirichlet distribution.
    Saves per-intersection data to fig4_data_{mode}.json.
    """
    from phase1_no_sumo.step2_dqn_agent import DQNAgent
    from phase1_no_sumo.step4_multi_agent_train import build_multi_agent_state
 
    EVAL_EPISODES_FIG4 = 5   # quick but real
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        "Fig 4 Style: Average Waiting Time per Intersection",
        fontsize=13, fontweight="bold")

    colors = {
        "Actuated":         "#f39c12",
        "Single-RL":        "#3498db",
        "Decentralized-RL": "#2ecc71",
    }

    for ax_idx, mode in enumerate(["low", "high"]):
        ax = axes[ax_idx]
        # Check if we already have saved fig4 data
        fig4_path = os.path.join(
            PATHS["results_dir"], f"fig4_data_{mode}.json"
        )
        if os.path.exists(fig4_path):
            with open(fig4_path) as f:
                data = json.load(f)
            print(f"  Loaded real Fig4 data ({mode}) from {fig4_path}")
        else:
            print(f"  Running real per-intersection evaluation ({mode})...")
            data = _collect_per_intersection_wt(mode, EVAL_EPISODES_FIG4)
            with open(fig4_path, "w") as f:
                json.dump(data, f, indent=2)
            print(f"  Saved Fig4 data -> {fig4_path}")
 
        intersections = [f"T{i+1}" for i in range(6)]
        x       = np.arange(6)
        width   = 0.25
        offsets = [-1, 0, 1]
 
        for idx, (ctrl, values_dict) in enumerate(data.items()):
            # values_dict: {"0": wt, "1": wt, ...}
            values = [values_dict.get(str(i), 0) for i in range(6)]
            ax.bar(x + offsets[idx] * width, values, width,
                   label=ctrl, color=colors.get(ctrl, "#95a5a6"), alpha=0.85)
            mean_val = np.mean(values)
            ax.hlines(
                mean_val,
                x[0] + offsets[idx] * width - width / 2,
                x[-1] + offsets[idx] * width + width / 2,
                colors=colors.get(ctrl, "#95a5a6"),
                linewidths=1.8, linestyles="--", alpha=0.8
            )
 
        ax.set_title(
            f"{'Low' if mode == 'low' else 'High'} Traffic "
            f"({'500' if mode == 'low' else '1000'} veh/hr) — real data",
            fontsize=10
        )
        ax.set_xlabel("Traffic Junction")
        ax.set_ylabel("Avg Waiting Time (vehicle-seconds)")
        ax.set_xticks(x)
        ax.set_xticklabels(intersections)
        handles, labels_ = ax.get_legend_handles_labels()
        seen = {}
        for h, l in zip(handles, labels_):
            if l not in seen:
                seen[l] = h
        ax.legend(seen.values(), seen.keys(), fontsize=8)
        ax.grid(axis="y", alpha=0.3)
 
    plt.tight_layout()
    out = os.path.join(PATHS["results_dir"], "fig4_style.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Fig 4 style chart saved -> {out}")
 
 
def _collect_per_intersection_wt(mode, num_episodes=5):
    """
    Run a short evaluation and collect per-intersection cumulative WT(s).
    Returns dict: {ctrl_name: {intersection_id_str: avg_wt_seconds}}
    """
    from phase1_no_sumo.step2_dqn_agent import DQNAgent
    from phase1_no_sumo.step4_multi_agent_train import build_multi_agent_state
 
    env = TrafficGrid(traffic_mode=mode, seed=RANDOM_SEED)
    ft  = FixedTimeController()
    act = ActuatedController()
 
    single_agent = None
    sa_path = PATHS[f"single_rl_{mode}"]
    if os.path.exists(sa_path):
        single_agent = DQNAgent(intersection_id=0, num_actions=4)
        single_agent.load(sa_path)
        single_agent.epsilon = 0.0
 
    dec_agents = {}
    base_path = PATHS[f"decentralized_rl_{mode}"]
    for inter_id, cfg in GRID["intersections"].items():
        a = DQNAgent(intersection_id=inter_id, num_actions=cfg["num_phases"])
        p = base_path.replace(".pth", f"_agent{inter_id}.pth")
        if os.path.exists(p):
            a.load(p)
        a.epsilon = 0.0
        dec_agents[inter_id] = a
 
    result = {}
 
    for ctrl in ["Actuated", "Single-RL", "Decentralized-RL"]:
        per_inter_wt = {i: [] for i in range(6)}
 
        for ep in range(num_episodes):
            states = env.reset()
            ep_inter_wt = {i: 0 for i in range(6)}
 
            for step in range(DQN["max_steps_per_episode"]):
                actions = {}
                for i in range(6):
                    n     = GRID["intersections"][i]["num_phases"]
                    inter = env.intersections[i]
 
                    if ctrl == "Actuated":
                        actions[i] = act.select_action(
                            i, states[i], inter.current_phase, n)
                    elif ctrl == "Single-RL" and single_agent:
                        actions[i] = min(
                            single_agent.select_action(states[i]), n - 1)
                    elif ctrl == "Decentralized-RL":
                        ext = build_multi_agent_state(
                            i, states[i], env.intersections)
                        actions[i] = dec_agents[i].select_action(ext)
                    else:
                        actions[i] = np.random.randint(0, n)
 
                states, _, done, info = env.step(actions)
 
                # Collect per-intersection WT(s) this step
                for i, inter in env.intersections.items():
                    ep_inter_wt[i] += info["wt_per_intersection"][i]
 
                if done:
                    break
 
            for i in range(6):
                per_inter_wt[i].append(ep_inter_wt[i])
 
        result[ctrl] = {
            str(i): int(np.mean(per_inter_wt[i])) for i in range(6)
        }
 
    return result
 
 
# ──────────────────────────────────────────────
# PRINT FULL SUMMARY
# ──────────────────────────────────────────────
def print_full_summary(results):
    """Print Table 1 with clearly labeled units."""
    print("\n  TABLE 1 — Waiting Time (seconds) & Queue Length (vehicles)")
    print(f"  {'Controller':<22} {'Low WT(s)':>12} {'Low QL':>10} "
          f"{'High WT(s)':>12} {'High QL':>10}")
    print("  " + "-" * 72)
 
    order = ["Fixed-Time", "Actuated", "Single-RL", "Decentralized-RL"]
    seen  = []
    all_ctrl = order + [c for mode in results.values()
                        for c in mode if c not in order]
    for ctrl in all_ctrl:
        if ctrl in seen:
            continue
        seen.append(ctrl)
        row = f"  {ctrl:<22}"
        for mode in ["low", "high"]:
            if mode in results and ctrl in results[mode]:
                row += f" {results[mode][ctrl]['WT(s)']:>12,}"
                row += f" {results[mode][ctrl]['QL']:>10,}"
            else:
                row += f" {'N/A':>12} {'N/A':>10}"
        print(row)
 
    print("\n  Units: WT(s) = cumulative vehicle-seconds of delay")
    print("         QL   = cumulative queued vehicle count")
    print("         Both summed over all evaluation steps × episodes")
 
 
# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs(PATHS["results_dir"], exist_ok=True)
 
    print("=" * 60)
    print("  STEP 6 — ANALYSIS & CHART GENERATION")
    print("=" * 60)
 
    print("\n  Loading Table 1 results...")
    results = load_table1_results()
 
    out = os.path.join(PATHS["results_dir"], "table1_all.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Combined results saved -> {out}")
 
    print_full_summary(results)
 
    print("\n  Generating charts...")
    plot_table1(results)
    plot_table2()
    plot_training_curves()
    plot_fig4_style()
 
    print(f"\n  All outputs saved to: {PATHS['results_dir']}")
    print("  Files generated:")
    for fname in ["table1_chart.png", "table2_chart.png",
                  "training_curves.png", "fig4_style.png",
                  "table1_all.json"]:
        fpath = os.path.join(PATHS["results_dir"], fname)
        exists = "  [OK]" if os.path.exists(fpath) else "  [MISSING]"
        print(f"  {exists}  {fpath}")
 
    print("\n  Phase 1 complete!")
    print("  Next: Install SUMO and run phase2_sumo/step7_sumo_env.py")