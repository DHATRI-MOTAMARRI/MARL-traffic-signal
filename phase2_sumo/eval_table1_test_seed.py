"""
====================================================================
eval_table1_test_seed.py  —  Standalone Table 1 Evaluation on TEST seed
====================================================================
PURPOSE
-------
Re-evaluates all four controllers (Fixed-Time, Actuated, Single-RL,
Decentralized-RL) using the TEST traffic configs (seed=99), WITHOUT
re-training any models.

This is the correct evaluation for your paper — models trained on
seed=42 are tested on unseen traffic (seed=99) to prove generalization.

HOW TO RUN
----------
  Place this file in your phase2_sumo/ folder, then run:
      cd phase2_sumo
      python eval_table1_test_seed.py

WHAT IT DOES
------------
  1. Loads already-trained models from models/ (never re-trains)
  2. Runs evaluate_all_sumo() with grid_{mode}_test.sumocfg (seed=99)
  3. Overwrites results/sumo_table1_low.json and sumo_table1_high.json
     with the corrected test-seed results

PREREQUISITE
------------
  - SUMO installed and SUMO_HOME set
  - Models already trained (sumo_single_rl_low.pth, sumo_dec_rl_low_agent*.pth etc.)
  - Test route files generated (run generate_test_routes.py if not done)
====================================================================
"""

import os
import sys
import json
import numpy as np

# ── path setup ────────────────────────────────────────────────────
_THIS_DIR    = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_THIS_DIR)
sys.path.insert(0, _PROJECT_DIR)
sys.path.insert(0, _THIS_DIR)

from config import DQN, GRID, NETWORK, PATHS, RANDOM_SEED_TEST

try:
    from phase1_no_sumo.step2_dqn_agent import DQNAgent
except ImportError:
    from step2_dqn_agent import DQNAgent  # type: ignore

try:
    from phase2_sumo.step7_sumo_env import SumoTrafficEnv, SUMO_AVAILABLE
    from phase2_sumo.step8_sumo_train_grid import (
        SumoFixedTimeController, SumoActuatedController,
        evaluate_all_sumo, SIGNAL_STEP
    )
except ImportError:
    from step7_sumo_env import SumoTrafficEnv, SUMO_AVAILABLE  # type: ignore
    from step8_sumo_train_grid import (                         # type: ignore
        SumoFixedTimeController, SumoActuatedController,
        evaluate_all_sumo, SIGNAL_STEP
    )


def load_models(traffic_mode: str):
    """
    Load already-trained models from models/ folder.
    Does NOT train anything — purely loads .pth files.
    Returns (single_agent | None, dec_agents dict | {})
    """
    models_dir = os.path.join(_THIS_DIR, "models")

    # ── single agent ──────────────────────────────────────────────
    sa_path = os.path.join(models_dir, f"sumo_single_rl_{traffic_mode}.pth")
    single_agent = None
    if os.path.exists(sa_path):
        single_agent = DQNAgent(intersection_id=0, num_actions=4)
        single_agent.load(sa_path)
        single_agent.epsilon = 0.0   # greedy evaluation
        print(f"  [OK] Single-RL loaded:       {sa_path}")
    else:
        print(f"  [WARN] Single-RL not found:  {sa_path}")

    # ── decentralized agents ──────────────────────────────────────
    dec_agents = {}
    for inter_id, cfg in GRID["intersections"].items():
        path = os.path.join(
            models_dir,
            f"sumo_dec_rl_{traffic_mode}_agent{inter_id}.pth"
        )
        if os.path.exists(path):
            agent = DQNAgent(
                intersection_id=inter_id,
                num_actions=cfg["num_phases"]
            )
            agent.load(path)
            agent.epsilon = 0.0   # greedy evaluation
            dec_agents[inter_id] = agent

    if dec_agents:
        print(f"  [OK] Decentralized-RL loaded: {len(dec_agents)} agents")
    else:
        print(f"  [WARN] No decentralized agents found in {models_dir}")

    return single_agent, dec_agents


def main():
    print("\n" + "=" * 65)
    print("  EVAL TABLE 1 — TEST SEED (seed=99, unseen traffic)")
    print("  Models are loaded from disk — NO re-training")
    print("=" * 65)

    if not SUMO_AVAILABLE:
        print("\n  ERROR: SUMO not available.")
        print("  Install SUMO and set SUMO_HOME, then run step7_sumo_env.py.")
        sys.exit(1)

    os.makedirs(os.path.join(_THIS_DIR, "results"), exist_ok=True)

    for mode in ["low", "high"]:

        # ── pick test config (seed=99) ─────────────────────────────
        test_cfg = os.path.join(
            _THIS_DIR, "sumo_configs", "grid",
            f"grid_{mode}_test.sumocfg"
        )

        # fallback: if test config missing, warn clearly and skip
        if not os.path.exists(test_cfg):
            print(f"\n  [ERROR] Test config not found: {test_cfg}")
            print(f"  Run generate_test_routes.py first to create it.")
            print(f"  Skipping {mode} traffic.")
            continue

        print(f"\n  [{mode.upper()} traffic]  config = {os.path.basename(test_cfg)}")

        # ── load models (no training) ──────────────────────────────
        single_agent, dec_agents = load_models(mode)

        # ── evaluate all four controllers ──────────────────────────
        # evaluate_all_sumo() is imported directly from step8 —
        # it only runs episodes, never touches training logic
        results = evaluate_all_sumo(
            traffic_mode=mode,
            cfg_path=test_cfg,
            single_agent=single_agent,
            dec_agents=dec_agents,
        )

        # ── save — overwrites old train-seed results ───────────────
        out_path = os.path.join(_THIS_DIR, "results", f"sumo_table1_{mode}.json")
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n  Saved (test-seed) → {out_path}")

    print("\n" + "=" * 65)
    print("  Evaluation complete.")
    print("  sumo_table1_low.json and sumo_table1_high.json updated.")
    print("  Re-run step10_paper_figures.py to regenerate all figures.")
    print("=" * 65)


if __name__ == "__main__":
    main()