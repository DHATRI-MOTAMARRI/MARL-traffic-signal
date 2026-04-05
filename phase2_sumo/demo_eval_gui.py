"""
====================================================================
demo_eval_gui.py — Evaluation Demo with SUMO-GUI + Dashboard Support
====================================================================
Loads already-trained models and runs EVALUATION with SUMO-GUI
This is the TESTING phase — models are already trained (step 8).
This script just loads .pth files and tests them.
SUMO-GUI Controls:
  - Green PLAY button = start
  - Speed slider (top) = drag right to speed up
  - Scroll wheel = zoom
---------------------
  - Writes controller name and per-intersection states to
    dashboard_data.json so demo_dashboard.py can show live
    SHAP-based explanations ("why did TL2 go green?")
  - Everything else unchanged

Run from phase2_sumo folder:
  Terminal 1: python demo_eval_gui.py
  Terminal 2: streamlit run demo_dashboard.py
====================================================================
"""

import os
import sys
import time
import numpy as np
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DQN, GRID, PATHS, RANDOM_SEED
from phase1_no_sumo.step2_dqn_agent import DQNAgent

try:
    from phase2_sumo.step7_sumo_env import SumoTrafficEnv, SUMO_AVAILABLE
    from phase2_sumo.step8_sumo_train_grid import SumoFixedTimeController, SumoActuatedController, SIGNAL_STEP
except ImportError:
    from step7_sumo_env import SumoTrafficEnv, SUMO_AVAILABLE  # type: ignore
    from step8_sumo_train_grid import SumoFixedTimeController, SumoActuatedController, SIGNAL_STEP  # type: ignore

import traci

TRAFFIC_MODE = "low"    # change to "high" if needed
EVAL_STEPS   = 100      # full episode = 100 steps × 5s = 500s simulation

# ── dashboard data file path ──────────────────────────────────────
_THIS_DIR  = os.path.dirname(os.path.abspath(__file__))
DASH_FILE  = os.path.join(os.path.dirname(_THIS_DIR), "dashboard_data.json")


def write_dashboard(step, ctrl_name, mode, states, actions,
                    inter_data, total_wt, total_ql):
    """
    Write current simulation state to dashboard_data.json.
    demo_dashboard.py reads this every second to update the live view.
    Now includes per-intersection states so SHAP can explain decisions.
    """
    try:
        # convert numpy arrays to plain lists for JSON
        states_serializable = {
            str(k): v.tolist() if hasattr(v, 'tolist') else list(v)
            for k, v in states.items()
        }

        payload = {
            "step":               step,
            "controller":         ctrl_name,
            "mode":               mode,
            "total_waiting_time": round(total_wt, 2),
            "total_queue_length": total_ql,
            "total_vehicles":     len(traci.vehicle.getIDList()),
            "states":             states_serializable,   # NEW — for SHAP
            "actions":            {str(k): int(v) for k, v in actions.items()},
            "intersections":      inter_data,
        }

        with open(DASH_FILE, "w") as f:
            json.dump(payload, f)
    except Exception:
        pass   # never crash the simulation for dashboard reasons


def load_agents(traffic_mode):
    single_agent = None
    sa_path = f"models/sumo_single_rl_{traffic_mode}.pth"
    if os.path.exists(sa_path):
        single_agent = DQNAgent(intersection_id=0, num_actions=4)
        single_agent.load(sa_path)
        single_agent.epsilon = 0.0
        print(f"  [OK] Single agent loaded")
    else:
        print(f"  [WARN] No single agent at {sa_path}")

    dec_agents = {}
    for inter_id, cfg in GRID["intersections"].items():
        path = f"models/sumo_dec_rl_{traffic_mode}_agent{inter_id}.pth"
        if os.path.exists(path):
            agent = DQNAgent(intersection_id=inter_id,
                             num_actions=cfg["num_phases"])
            agent.load(path)
            agent.epsilon = 0.0
            dec_agents[inter_id] = agent
    print(f"  [OK] {len(dec_agents)} decentralized agents loaded")
    return single_agent, dec_agents


def evaluate_with_gui(ctrl_name, cfg_path, single_agent, dec_agents):
    """
    Run one controller with SUMO-GUI open.
    Writes live data to dashboard_data.json every step.
    """
    print(f"\n{'='*60}")
    print(f"  NOW TESTING: {ctrl_name}")
    print(f"  → SUMO-GUI window will open")
    print(f"  → Press the GREEN PLAY button in the window to start")
    print(f"  → dashboard_data.json updated every step for live dashboard")
    print(f"{'='*60}")

    ft_ctrl  = SumoFixedTimeController()
    act_ctrl = SumoActuatedController()

    env      = SumoTrafficEnv(config_file=cfg_path, use_gui=True)
    states   = env.reset()
    sim_time = 0
    total_wt = 0.0
    total_ql = 0
    actions  = {}

    for step in range(EVAL_STEPS):
        actions = {}
        for tl_id, idx in env.intersection_map.items():
            n  = GRID["intersections"].get(idx, {}).get("num_phases", 4)
            st = states.get(idx, np.zeros(20))

            if ctrl_name == "Fixed-Time":
                actions[idx] = ft_ctrl.select_action(idx, st, sim_time, n)

            elif ctrl_name == "Actuated":
                try:
                    cur_phase = traci.trafficlight.getPhase(tl_id)
                except Exception:
                    cur_phase = 0
                actions[idx] = act_ctrl.select_action(idx, st, cur_phase, n)

            elif ctrl_name == "Single-RL" and single_agent:
                raw = single_agent.select_action(st)
                actions[idx] = min(raw, n - 1)

            elif ctrl_name == "Decentralized-RL" and dec_agents:
                if idx in dec_agents:
                    raw = dec_agents[idx].select_action(st)
                    actions[idx] = min(raw, n - 1)
                else:
                    actions[idx] = 0
            else:
                actions[idx] = 0

        time.sleep(0.5)

        states, _, done, info = env.step(actions)

        step_wt = info.get("total_waiting_time", 0)
        step_ql = info.get("total_queue_length", 0)

        total_wt += step_wt
        total_ql += step_ql
        sim_time += SIGNAL_STEP

        # ── build per-intersection data for dashboard ──────────────
        inter_data = {}
        for tl_id, idx in env.intersection_map.items():
            try:
                ev_list = info.get("ev_active", [])
                has_ev  = tl_id in ev_list
                inter_data[tl_id] = {
                    "current_phase": actions.get(idx, 0),
                    "queue_length":  int(traci.lane.getLastStepHaltingNumber(
                        traci.trafficlight.getControlledLanes(tl_id)[0]
                    )) if traci.trafficlight.getControlledLanes(tl_id) else 0,
                    "waiting_time":  round(step_wt / max(len(env.intersection_map), 1), 2),
                    "ev_active":     has_ev,
                }
            except Exception:
                inter_data[tl_id] = {
                    "current_phase": actions.get(idx, 0),
                    "queue_length":  0,
                    "waiting_time":  0,
                    "ev_active":     False,
                }

        # ── write to dashboard every step ─────────────────────────
        write_dashboard(
            step=step + 1,
            ctrl_name=ctrl_name,
            mode=TRAFFIC_MODE,
            states=states,
            actions=actions,
            inter_data=inter_data,
            total_wt=total_wt,
            total_ql=total_ql,
        )

        # Print live stats every 10 steps
        if (step + 1) % 10 == 0:
            try:
                n_veh = len(traci.vehicle.getIDList())
            except Exception:
                n_veh = 0
            print(f"  Step {step+1:>3}/{EVAL_STEPS} | "
                  f"Vehicles in network: {n_veh:>3} | "
                  f"Currently Waiting: {step_wt:>7.1f}s | "
                  f"Queued: {step_ql:>3}")

        if done:
            print(f"  (Simulation ended at step {step+1})")
            break

    env.close()
    print(f"\n  ── {ctrl_name} FINAL RESULT ──")
    print(f"  Total Waiting Time : {total_wt:>10,.0f} s")
    print(f"  Total Queue Length : {total_ql:>10,}")
    return total_wt, total_ql


def main():
    print("\n" + "="*60)
    print("  EVALUATION DEMO WITH SUMO-GUI + LIVE DASHBOARD")
    print(f"  Traffic Mode: {TRAFFIC_MODE.upper()}")
    print("="*60)
    print(f"\n  TIP: Run in a second terminal:")
    print(f"       streamlit run demo_dashboard.py")
    print(f"  This will show live SHAP explanations for each decision.\n")

    if not SUMO_AVAILABLE:
        print("  ERROR: SUMO not available.")
        return

    cfg_path = f"sumo_configs/grid/grid_{TRAFFIC_MODE}_test.sumocfg"
    if not os.path.exists(cfg_path):
        print(f"  ERROR: Test config not found at {cfg_path}")
        return

    print("\n  Loading trained models...")
    single_agent, dec_agents = load_agents(TRAFFIC_MODE)

    controllers = ["Fixed-Time", "Actuated", "Single-RL", "Decentralized-RL"]
    results = {}

    for ctrl in controllers:
        if ctrl == "Single-RL" and single_agent is None:
            print(f"\n  [SKIP] {ctrl} — model not found")
            continue
        if ctrl == "Decentralized-RL" and not dec_agents:
            print(f"\n  [SKIP] {ctrl} — models not found")
            continue

        input(f"\n  Press ENTER to test '{ctrl}' → SUMO-GUI will open...")
        wt, ql = evaluate_with_gui(ctrl, cfg_path, single_agent, dec_agents)
        results[ctrl] = {"WT(s)": int(wt), "QL": int(ql)}

    # ── Final Table ──────────────────────────────────────────────
    print("\n" + "="*60)
    print(f"  TABLE 1 — SUMO Evaluation Results ({TRAFFIC_MODE.upper()} traffic)")
    print("="*60)
    print(f"  {'Controller':<22} {'WT(s)':>14} {'QL':>10}")
    print("  " + "-"*48)
    for ctrl, m in results.items():
        print(f"  {ctrl:<22} {m['WT(s)']:>14,} {m['QL']:>10,}")

    os.makedirs("results", exist_ok=True)
    out = f"results/demo_eval_{TRAFFIC_MODE}.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved → {out}")
    print("\n  Demo complete!")


if __name__ == "__main__":
    main()