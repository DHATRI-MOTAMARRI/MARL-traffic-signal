"""
====================================================================
step9_evp_evaluation.py  —  Emergency Vehicle Priority (EVP) Evaluation
====================================================================
PURPOSE
-------
Quantify the benefit of Emergency Vehicle Priority (EVP) by comparing
two conditions for each controller and traffic mode:

  EVP ENABLED  — current behaviour in step7/step8:
                   • EV approaching → RL action overridden to green phase
                   • EV waiting time weighted ×5 in the reward
                   • state[19] = 1.0 signals EV presence

  EVP DISABLED — EVP "switched off":
                   • No action override (RL/fixed/actuated decides phase)
                   • EV WT weight = 1.0  (treated same as regular vehicles)
                   • state[19] always 0.0 (EV flag suppressed)

METRICS COLLECTED (per controller, per mode, per EVP condition)
---------------------------------------------------------------
  EV metrics  (emergency vehicles only):
    • ev_count          — total EVs that appeared in the simulation
    • ev_total_wt       — sum of waiting time of all EVs across all steps
    • ev_avg_wt         — ev_total_wt / ev_count  (0 if no EVs seen)
    • ev_max_wt         — worst single EV waiting time observed in one step
    • ev_cleared_fast   — fraction of steps where EVP override fired (≥1 EV got green)

  Regular vehicle metrics:
    • reg_total_wt      — sum of waiting time for non-EV vehicles
    • reg_avg_wt        — reg_total_wt / total steps

  Combined:
    • total_wt          — overall unweighted waiting time  (= Table 1 metric)
    • total_ql          — total queue length across episode

OUTPUT
------
  results/evp_results_low.json
  results/evp_results_high.json

  Printed summary table in terminal.

HOW TO RUN
----------
  cd phase2_sumo
  python step9_evp_evaluation.py

  Requires: trained models in models/ and SUMO_CONFIGS in sumo_configs/grid/
  This script does NOT train anything — it only loads models and evaluates.

====================================================================
"""

import os
import sys
import json
import numpy as np

# ── path setup ───────────────────────────────────────────────────────
_THIS_DIR    = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_THIS_DIR)
sys.path.insert(0, _PROJECT_DIR)
sys.path.insert(0, _THIS_DIR)

from config import DQN, GRID, NETWORK, PATHS, RANDOM_SEED, EVP

try:
    from phase1_no_sumo.step2_dqn_agent import DQNAgent
except ImportError:
    from step2_dqn_agent import DQNAgent          # type: ignore

try:
    from phase2_sumo.step7_sumo_env import SumoTrafficEnv, SUMO_AVAILABLE
    from phase2_sumo.step8_sumo_train_grid import (
        SumoFixedTimeController, SumoActuatedController, SIGNAL_STEP
    )
except ImportError:
    from step7_sumo_env import SumoTrafficEnv, SUMO_AVAILABLE          # type: ignore
    from step8_sumo_train_grid import (                                 # type: ignore
        SumoFixedTimeController, SumoActuatedController, SIGNAL_STEP
    )

# ── evaluation config ────────────────────────────────────────────────
EVAL_EPISODES  = 3      # episodes to average over per (controller × EVP condition)
                        # increase to 5 for more stable results (takes longer)
EVAL_STEPS     = DQN["max_steps_per_episode"]   # 100 steps × 5 s = 500 s per episode
CONTROLLERS    = ["Fixed-Time", "Actuated", "Single-RL", "Decentralized-RL"]


# ════════════════════════════════════════════════════════════════════
#  MODEL LOADER
# ════════════════════════════════════════════════════════════════════
def load_models(traffic_mode: str):
    """
    Load trained single-agent and decentralized agents for the given mode.
    Returns (single_agent | None, dec_agents dict | {}).
    """
    models_dir = os.path.join(_THIS_DIR, "models")

    # ── single agent ──────────────────────────────────────────────
    sa_path = os.path.join(models_dir, f"sumo_single_rl_{traffic_mode}.pth")
    single_agent = None
    if os.path.exists(sa_path):
        single_agent = DQNAgent(intersection_id=0, num_actions=4)
        single_agent.load(sa_path)
        single_agent.epsilon = 0.0
        print(f"  [OK] Single-RL loaded  : {sa_path}")
    else:
        print(f"  [WARN] Single-RL model not found: {sa_path}")

    # ── decentralized agents ──────────────────────────────────────
    dec_agents = {}
    for inter_id, cfg in GRID["intersections"].items():
        path = os.path.join(models_dir, f"sumo_dec_rl_{traffic_mode}_agent{inter_id}.pth")
        if os.path.exists(path):
            agent = DQNAgent(intersection_id=inter_id, num_actions=cfg["num_phases"])
            agent.load(path)
            agent.epsilon = 0.0
            dec_agents[inter_id] = agent
    print(f"  [OK] Decentralized-RL : {len(dec_agents)} agents loaded")

    return single_agent, dec_agents


# ════════════════════════════════════════════════════════════════════
#  EVP-AWARE ENVIRONMENT WRAPPER
# ════════════════════════════════════════════════════════════════════
class EVPDisabledEnv(SumoTrafficEnv):
    """
    Subclass of SumoTrafficEnv that disables all EVP logic:
      1. No action override   (_get_emergency_vehicle_action always returns None)
      2. EV WT weight = 1.0  (_get_waiting_time treats EVs like regular cars)
      3. state[19] = 0.0     (_get_state suppresses the EV flag)
    Used to measure performance WITHOUT emergency vehicle priority.
    """

    def _get_emergency_vehicle_action(self, tl_id):
        """Override: never trigger EV action override."""
        return None

    def _get_waiting_time(self, tl_id):
        """Override: use weight=1.0 for all vehicles (no EV premium)."""
        try:
            import traci
            controlled_lanes = traci.trafficlight.getControlledLanes(tl_id)
            total_wt, seen   = 0.0, set()
            for lane in controlled_lanes:
                for veh_id in traci.lane.getLastStepVehicleIDs(lane):
                    if veh_id not in seen:
                        seen.add(veh_id)
                        wt = traci.vehicle.getWaitingTime(veh_id)
                        total_wt += wt   # weight = 1.0 always
        except Exception:
            total_wt = 0.0
        return total_wt

    def _detect_ev_approach(self, tl_id):
        """Override: always return False so state[19] stays 0.0."""
        return False


# ════════════════════════════════════════════════════════════════════
#  EV-SPECIFIC METRIC COLLECTOR  (needs live traci connection)
# ════════════════════════════════════════════════════════════════════
def _collect_ev_metrics_from_traci(ev_types):
    """
    Query traci for per-vehicle stats.
    Returns:
        ev_wt_sum  — total waiting time of all EV vehicles this step
        ev_count   — number of distinct EV vehicles in network this step
        ev_max_wt  — maximum individual EV waiting time this step
        reg_wt_sum — total waiting time of regular vehicles this step
        ev_override_fire — True if any EV is present (regardless of override)
    """
    try:
        import traci as _tc
        veh_ids     = _tc.vehicle.getIDList()
        ev_wt_sum   = 0.0
        reg_wt_sum  = 0.0
        ev_count    = 0
        ev_max_wt   = 0.0
        ev_override_fire = False

        for v in veh_ids:
            try:
                wt    = _tc.vehicle.getWaitingTime(v)
                vtype = _tc.vehicle.getTypeID(v)
                if vtype in ev_types:
                    ev_wt_sum  += wt
                    ev_count   += 1
                    ev_max_wt   = max(ev_max_wt, wt)
                    ev_override_fire = True
                else:
                    reg_wt_sum += wt
            except Exception:
                pass

        return ev_wt_sum, ev_count, ev_max_wt, reg_wt_sum, ev_override_fire

    except Exception:
        return 0.0, 0, 0.0, 0.0, False


# ════════════════════════════════════════════════════════════════════
#  SINGLE EVALUATION EPISODE
# ════════════════════════════════════════════════════════════════════
def _run_episode(ctrl_name, env, single_agent, dec_agents):
    """
    Run one full episode for a given controller.
    Returns a dict of raw episode totals.
    """
    import traci as _tc

    ft_ctrl  = SumoFixedTimeController()
    act_ctrl = SumoActuatedController()

    states   = env.reset()
    sim_time = 0

    ep = {
        "total_wt":       0.0,
        "total_ql":       0,
        "ev_wt_sum":      0.0,
        "ev_count_steps": 0,     # EV vehicles present (summed over steps)
        "ev_count_unique": 0,    # unique EV IDs seen this episode
        "ev_max_wt":      0.0,
        "reg_wt_sum":     0.0,
        "ev_override_steps": 0,  # steps where at least one EV was present
        "total_steps":    0,
    }
    ev_seen_ids = set()          # track unique EVs

    for step in range(EVAL_STEPS):
        actions = {}

        for tl_id, idx in env.intersection_map.items():
            n  = GRID["intersections"].get(idx, {}).get("num_phases", 4)
            st = states.get(idx, np.zeros(NETWORK["input_size"]))

            if ctrl_name == "Fixed-Time":
                actions[idx] = ft_ctrl.select_action(idx, st, sim_time, n)

            elif ctrl_name == "Actuated":
                try:
                    cur_phase = _tc.trafficlight.getPhase(tl_id)
                except Exception:
                    cur_phase = 0
                actions[idx] = act_ctrl.select_action(idx, st, cur_phase, n)

            elif ctrl_name == "Single-RL" and single_agent is not None:
                raw          = single_agent.select_action(st)
                actions[idx] = min(raw, n - 1)

            elif ctrl_name == "Decentralized-RL" and dec_agents:
                if idx in dec_agents:
                    raw          = dec_agents[idx].select_action(st)
                    actions[idx] = min(raw, n - 1)
                else:
                    actions[idx] = 0
            else:
                actions[idx] = 0

        states, _, done, info = env.step(actions)

        # ── collect EV/regular vehicle stats for THIS step ──────────
        ev_wt_s, ev_cnt_s, ev_max_s, reg_wt_s, ev_present = \
            _collect_ev_metrics_from_traci(EVP["vehicle_types"])

        # track unique EV ids
        try:
            all_vehs = _tc.vehicle.getIDList()
            for v in all_vehs:
                vt = _tc.vehicle.getTypeID(v)
                if vt in EVP["vehicle_types"]:
                    ev_seen_ids.add(v)
        except Exception:
            pass

        ep["total_wt"]       += info.get("total_waiting_time", 0)
        ep["total_ql"]       += info.get("total_queue_length", 0)
        ep["ev_wt_sum"]      += ev_wt_s
        ep["ev_count_steps"] += ev_cnt_s
        ep["ev_max_wt"]       = max(ep["ev_max_wt"], ev_max_s)
        ep["reg_wt_sum"]     += reg_wt_s
        if ev_present:
            ep["ev_override_steps"] += 1

        ep["total_steps"] += 1
        sim_time          += SIGNAL_STEP

        if done:
            break

    ep["ev_count_unique"] = len(ev_seen_ids)
    return ep


# ════════════════════════════════════════════════════════════════════
#  FULL EVALUATION  (one traffic mode, all controllers, both EVP conditions)
# ════════════════════════════════════════════════════════════════════
def evaluate_evp(traffic_mode: str, cfg_path: str,
                 single_agent, dec_agents) -> dict:
    """
    Run EVAL_EPISODES episodes for every (controller × EVP condition).
    Returns nested dict: results[controller][evp_condition] = metrics.
    """
    print(f"\n{'='*65}")
    print(f"  EVP EVALUATION  —  Mode: {traffic_mode.upper()}")
    print(f"{'='*65}")

    results = {}

    for ctrl_name in CONTROLLERS:
        if ctrl_name == "Single-RL" and single_agent is None:
            print(f"\n  [SKIP] {ctrl_name} — model not found")
            continue
        if ctrl_name == "Decentralized-RL" and not dec_agents:
            print(f"\n  [SKIP] {ctrl_name} — models not found")
            continue

        results[ctrl_name] = {}

        for evp_on in [True, False]:
            cond_label = "EVP_ON" if evp_on else "EVP_OFF"
            env_class  = SumoTrafficEnv if evp_on else EVPDisabledEnv

            print(f"\n  ── {ctrl_name}  [{cond_label}]  ({EVAL_EPISODES} episodes) ──")

            ep_totals = {
                "total_wt":           [],
                "total_ql":           [],
                "ev_wt_sum":          [],
                "ev_count_unique":    [],
                "ev_max_wt":          [],
                "reg_wt_sum":         [],
                "ev_override_steps":  [],
                "total_steps":        [],
            }

            for ep_idx in range(EVAL_EPISODES):
                print(f"    Episode {ep_idx+1}/{EVAL_EPISODES} ...", end=" ", flush=True)

                env = env_class(config_file=cfg_path, use_gui=False)
                try:
                    ep_data = _run_episode(ctrl_name, env, single_agent, dec_agents)
                except Exception as exc:
                    print(f"\n  [ERROR] Episode failed: {exc}")
                    env.close()
                    continue
                env.close()

                for k in ep_totals:
                    ep_totals[k].append(ep_data.get(k, 0))

                # brief per-episode summary
                ev_cnt = ep_data.get("ev_count_unique", 0)
                ev_wt  = ep_data.get("ev_wt_sum", 0.0)
                print(
                    f"total_wt={ep_data['total_wt']:>9,.1f}  "
                    f"ev_seen={ev_cnt:>3}  "
                    f"ev_wt={ev_wt:>8,.1f}"
                )

            if not ep_totals["total_wt"]:
                continue

            # ── aggregate over episodes ────────────────────────────
            n_ep    = len(ep_totals["total_wt"])
            avg_wt  = float(np.mean(ep_totals["total_wt"]))
            avg_ql  = float(np.mean(ep_totals["total_ql"]))

            total_ev_unique = int(np.sum(ep_totals["ev_count_unique"]))
            total_ev_wt     = float(np.sum(ep_totals["ev_wt_sum"]))
            # per-EV-appearance average waiting time
            ev_avg_wt = (total_ev_wt / max(total_ev_unique, 1))
            ev_max_wt = float(np.max(ep_totals["ev_max_wt"]))

            total_reg_wt      = float(np.sum(ep_totals["reg_wt_sum"]))
            total_steps       = int(np.sum(ep_totals["total_steps"]))
            ev_override_steps = int(np.sum(ep_totals["ev_override_steps"]))

            # fraction of steps where at least one EV was in network
            ev_presence_frac = (ev_override_steps / max(total_steps, 1)) * 100

            results[ctrl_name][cond_label] = {
                # regular Table 1 metrics
                "total_wt":            int(avg_wt),
                "total_ql":            int(avg_ql),
                # EV-specific metrics
                "ev_count":            total_ev_unique,
                "ev_total_wt":         round(total_ev_wt, 2),
                "ev_avg_wt":           round(ev_avg_wt, 2),
                "ev_max_wt":           round(ev_max_wt, 2),
                # regular vehicle metrics
                "reg_total_wt":        round(total_reg_wt, 2),
                "reg_avg_wt":          round(total_reg_wt / max(total_steps, 1), 2),
                # EVP override activity
                "ev_presence_pct":     round(ev_presence_frac, 1),
                "ev_override_steps":   ev_override_steps,
                "total_eval_steps":    total_steps,
                "num_episodes":        n_ep,
            }

            r = results[ctrl_name][cond_label]
            print(f"\n  SUMMARY  {ctrl_name}  [{cond_label}]")
            print(f"    Total WT (all vehicles) : {r['total_wt']:>10,}")
            print(f"    Total QL                : {r['total_ql']:>10,}")
            print(f"    EV count (unique)       : {r['ev_count']:>10,}")
            print(f"    EV total WT             : {r['ev_total_wt']:>10,.1f}")
            print(f"    EV avg WT               : {r['ev_avg_wt']:>10,.2f}")
            print(f"    EV max WT               : {r['ev_max_wt']:>10,.2f}")
            print(f"    EV presence (% steps)   : {r['ev_presence_pct']:>9.1f}%")

    return results


# ════════════════════════════════════════════════════════════════════
#  COMPARISON TABLE PRINTER
# ════════════════════════════════════════════════════════════════════
def print_comparison_table(results: dict, traffic_mode: str):
    """Print a clean comparison table showing EVP ON vs OFF."""
    print(f"\n{'='*80}")
    print(f"  EVP IMPACT TABLE  —  {traffic_mode.upper()} traffic")
    print(f"{'='*80}")
    header = (
        f"  {'Controller':<22}"
        f"{'EV Count':>9}"
        f"{'EV WT (ON)':>12}"
        f"{'EV WT (OFF)':>12}"
        f"{'EV WT Δ%':>10}"
        f"{'TotalWT(ON)':>12}"
        f"{'TotalWT(OFF)':>13}"
    )
    print(header)
    print("  " + "-" * 78)

    for ctrl, conds in results.items():
        on  = conds.get("EVP_ON",  {})
        off = conds.get("EVP_OFF", {})
        if not on or not off:
            continue

        ev_cnt  = on.get("ev_count", 0)
        ev_on   = on.get("ev_total_wt", 0)
        ev_off  = off.get("ev_total_wt", 0)
        twt_on  = on.get("total_wt", 0)
        twt_off = off.get("total_wt", 0)

        if ev_off > 0:
            delta_pct = ((ev_on - ev_off) / ev_off) * 100
        else:
            delta_pct = 0.0

        print(
            f"  {ctrl:<22}"
            f"{ev_cnt:>9,}"
            f"{ev_on:>12,.1f}"
            f"{ev_off:>12,.1f}"
            f"{delta_pct:>+9.1f}%"
            f"{twt_on:>12,}"
            f"{twt_off:>13,}"
        )

    print()
    print("  EV WT Δ% < 0  →  EVP reduced EV waiting time  (desired)")
    print("  EV WT Δ% > 0  →  EVP unexpectedly increased EV WT")
    print("  Total WT difference shows trade-off cost to regular traffic")


# ════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════
def main():
    print("\n" + "="*65)
    print("  STEP 9 — EVP EVALUATION")
    print("  Compares EVP ENABLED vs EVP DISABLED for all controllers")
    print("="*65)

    if not SUMO_AVAILABLE:
        print("\n  ERROR: SUMO not available.")
        print("  Install SUMO and set SUMO_HOME, then run step7_sumo_env.py.")
        return

    os.makedirs(os.path.join(_THIS_DIR, "results"), exist_ok=True)
    all_results = {}

    for mode in ["low", "high"]:
        cfg_path = os.path.join(_THIS_DIR, "sumo_configs", "grid",
                                f"grid_{mode}_test.sumocfg")

        # Fall back to training config if test config missing
        if not os.path.exists(cfg_path):
            cfg_path = os.path.join(_THIS_DIR, "sumo_configs", "grid",
                                    f"grid_{mode}.sumocfg")

        if not os.path.exists(cfg_path):
            print(f"\n  [SKIP] No config found for mode={mode}")
            print(f"  Expected: sumo_configs/grid/grid_{mode}_test.sumocfg")
            continue

        print(f"\n  Loading models for mode={mode} ...")
        single_agent, dec_agents = load_models(mode)

        results = evaluate_evp(mode, cfg_path, single_agent, dec_agents)

        print_comparison_table(results, mode)

        all_results[mode] = results

        # ── save per-mode JSON ─────────────────────────────────────
        out_path = os.path.join(_THIS_DIR, "results", f"evp_results_{mode}.json")
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n  Saved → {out_path}")

    # ── combined JSON ──────────────────────────────────────────────
    combined_path = os.path.join(_THIS_DIR, "results", "evp_results_combined.json")
    with open(combined_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"  Saved → {combined_path}")

    print("\n  Step 9 complete.")
    print("  Now run: python step10_paper_figures.py  to generate all graphs.")


if __name__ == "__main__":
    main()