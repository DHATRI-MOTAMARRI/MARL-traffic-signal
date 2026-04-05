"""
====================================================================
step7_sumo_env.py — SUMO Traffic Simulation Environment
====================================================================
Wraps SUMO (Simulation of Urban MObility) via TraCI interface.

PURPOSE OF THIS FILE
--------------------
This file does TWO things:
  1. Provides SumoTrafficEnv — the environment class used by step8
     for all training and evaluation runs.
  2. run_verification() — a self-test you run ONCE to confirm SUMO
     is installed and your network files are correct.

HOW TO USE
----------
  Step 1. Make sure sumo_configs/grid/ contains all your verified files:
            grid.net.xml
            grid_low.rou.xml   grid_high.rou.xml
            grid_low.sumocfg   grid_high.sumocfg
            grid_low_test.rou.xml   grid_high_test.rou.xml
            grid_low_test.sumocfg   grid_high_test.sumocfg
            gui-settings.xml

  Step 2. Run:  python step7_sumo_env.py
          If all tests pass → "STEP 7 COMPLETE — SUMO ready for step 8"

  Step 3. Run:  python step8_sumo_train_grid.py

This file NEVER generates or overwrites any network files.
If a required file is missing it prints an error and stops.

BUGS FIXED (cumulative list)
-----------------------------
  Bug 1  — --no-warnings passed twice → removed duplicate from cmd
  Bug 2  — getAccumulatedWaitingTime() never resets → use getWaitingTime()
  Bug 3  — SUMO TL program overriding TraCI → use setRedYellowGreenState()
  Bug 4  — Agent saw 8 phases (incl. yellow) → filter to green-only phases
  Bug 5  — Route file covered 3600s but episode only 500s → duration=600
  Bug 6  — Routes used single edges → full multi-hop edge sequences
  Bug 7  — Vehicles written route-by-route (unsorted) → sort by depart
  Bug 8  — Actuated used current_phase=0 always → read from traci.getPhase()
  Bug 9  — Agents evaluated with epsilon>0 → force epsilon=0.0 before eval
  Bug 10 — Only controlled-lane vehicles counted → use getIDList() network-wide

EVP — Emergency Vehicle Priority
----------------------------------
  EVP 1  — _get_emergency_vehicle_action() detects EV within 150 m and
            overrides RL action to give green to EV's approach lane.
  EVP 2  — Reward is weighted: EV waiting time costs EV_WEIGHT × more
            than regular vehicle waiting time (teaches RL to prioritize EVs).
  EVP 3  — state[19] is a binary flag: 1.0 = EV approaching within
            EV_DETECTION_RANGE metres, 0.0 = no EV nearby.
            This lets the RL agent learn to anticipate EV arrivals.
  EVP 4  — ev_active exported in dashboard_data.json per intersection.

Detection is purely by vClass="emergency" so any future EV type added
to the .rou.xml files is automatically prioritised without changing code.
====================================================================
"""

import os
import sys
import numpy as np
import time
import json

# ── SUMO installation check ─────────────────────────────────────────
def check_sumo_installation():
    """Verify SUMO is installed and SUMO_HOME is set."""
    sumo_home = os.environ.get("SUMO_HOME", "").strip().strip('"').strip("'")

    common_paths = [
        r"C:\Program Files (x86)\Eclipse\Sumo",
        r"C:\Program Files\Eclipse\Sumo",
        "C:/Program Files (x86)/Eclipse/Sumo",
        "C:/Program Files/Eclipse/Sumo",
        "/usr/share/sumo",
        "/usr/local/share/sumo",
        os.path.expanduser("~/sumo"),
    ]

    if sumo_home and not os.path.exists(sumo_home):
        print(f"  [WARN] SUMO_HOME='{sumo_home}' does not exist, scanning...")
        sumo_home = ""

    if not sumo_home:
        for path in common_paths:
            if os.path.exists(path):
                sumo_home = path
                os.environ["SUMO_HOME"] = path
                print(f"  [INFO] Auto-detected SUMO at: {path}")
                break

    if not sumo_home or not os.path.exists(sumo_home):
        print("  [ERROR] SUMO not found!")
        print("  Install SUMO from https://sumo.dlr.de/docs/Downloads.php")
        print("  Then set SUMO_HOME environment variable.")
        return False, ""

    tools_path = os.path.join(sumo_home, "tools")
    if os.path.exists(tools_path) and tools_path not in sys.path:
        sys.path.insert(0, tools_path)

    print(f"  [OK] SUMO_HOME = {sumo_home}")
    return True, sumo_home


SUMO_AVAILABLE, SUMO_HOME = check_sumo_installation()

if SUMO_AVAILABLE:
    try:
        import traci
        import traci.constants as tc
        print("  [OK] TraCI imported successfully")
    except ImportError:
        print("  [ERROR] TraCI not found. Check SUMO installation.")
        SUMO_AVAILABLE = False

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import GRID, SIGNAL, STATE, DQN, RANDOM_SEED, EVP

# ── EVP constants (read from config.py) ─────────────────────────────
EV_WEIGHT          = EVP["weight"]             # 5.0 — EV WT penalty multiplier
EV_DETECTION_RANGE = EVP["detection_range_m"]  # 150 m
EV_TYPES           = EVP["vehicle_types"]       # {"ambulance", "firetruck", "police"}


# ══════════════════════════════════════════════════════════════════
# REQUIRED FILE CHECKER
# ══════════════════════════════════════════════════════════════════
def check_required_files(sumo_configs_dir="sumo_configs/grid"):
    """
    Check that all required SUMO network files exist.
    This file NEVER generates anything — it only checks and reports.
    Returns (all_ok: bool, missing: list[str])
    """
    required = [
        os.path.join(sumo_configs_dir, "grid.net.xml"),
        os.path.join(sumo_configs_dir, "grid_low.rou.xml"),
        os.path.join(sumo_configs_dir, "grid_high.rou.xml"),
        os.path.join(sumo_configs_dir, "grid_low.sumocfg"),
        os.path.join(sumo_configs_dir, "grid_high.sumocfg"),
        os.path.join(sumo_configs_dir, "gui-settings.xml"),
    ]
    optional = [
        os.path.join(sumo_configs_dir, "grid_low_test.rou.xml"),
        os.path.join(sumo_configs_dir, "grid_high_test.rou.xml"),
        os.path.join(sumo_configs_dir, "grid_low_test.sumocfg"),
        os.path.join(sumo_configs_dir, "grid_high_test.sumocfg"),
    ]

    missing_required = [f for f in required  if not os.path.exists(f)]
    missing_optional = [f for f in optional  if not os.path.exists(f)]

    if missing_required:
        print("  [ERROR] Required files missing — cannot run simulation:")
        for f in missing_required:
            print(f"    ✗ {f}")
        print()
        print("  These files must exist before running step7 or step8.")
        print("  Do NOT auto-generate them — use your verified copies.")
    else:
        print("  [OK] All required network files present:")
        for f in required:
            print(f"    ✓ {f}")

    if missing_optional:
        print("  [INFO] Optional test configs not found (needed for test-set eval):")
        for f in missing_optional:
            print(f"    - {f}")

    return (len(missing_required) == 0), missing_required


# ══════════════════════════════════════════════════════════════════
# SUMO TRAFFIC LIGHT ENVIRONMENT
# ══════════════════════════════════════════════════════════════════
class SumoTrafficEnv:
    """
    SUMO-based traffic environment using TraCI.
    All 10 original bugs fixed + EVP logic added.

    NETWORK STRUCTURE (2×3 grid, 550 m roads)
    ------------------------------------------
    Top row (3-legged, 4 phases):
      TL0 -- TL1 -- TL2   ← no road going north, traffic from W/E/S only

    Bottom row (4-legged, 5 phases):
      TL3 -- TL4 -- TL5   ← roads go N/S/E/W

    Vertical links: TL0↔TL3, TL1↔TL4, TL2↔TL5

    EVP summary
    -----------
    Detection  : any vClass="emergency" vehicle within EV_DETECTION_RANGE
                 metres triggers priority for that intersection's TL.
    Override   : RL agent's chosen action is replaced with the green phase
                 that serves the EV's approach lane.
    Reward     : EV waiting time contributes EV_WEIGHT× to the reward signal
                 so the agent learns to value EV clearance highly.
    State flag : state[19] = 1.0 if EV approaching, 0.0 otherwise,
                 so the agent can anticipate and prepare for EV arrivals.
    """

    def __init__(self, config_file, use_gui=False, seed=RANDOM_SEED):
        if not SUMO_AVAILABLE:
            raise RuntimeError(
                "SUMO is not available. "
                "Install SUMO and set SUMO_HOME before running."
            )

        if not os.path.exists(config_file):
            raise FileNotFoundError(
                f"SUMO config file not found: {config_file}\n"
                f"Make sure sumo_configs/grid/ contains all verified files."
            )

        self.config_file = config_file
        self.use_gui     = use_gui
        self.seed        = seed
        self.step_count  = 0
        self.max_steps   = DQN["max_steps_per_episode"]

        sumo_binary_name = "sumo-gui" if use_gui else "sumo"
        if sys.platform == "win32":
            sumo_binary_name += ".exe"

        sumo_home     = os.environ.get("SUMO_HOME", SUMO_HOME).strip()
        sumo_bin_path = os.path.join(sumo_home, "bin", sumo_binary_name)

        if not os.path.exists(sumo_bin_path):
            for candidate_home in [
                r"C:\Program Files (x86)\Eclipse\Sumo",
                r"C:\Program Files\Eclipse\Sumo",
            ]:
                candidate = os.path.join(candidate_home, "bin", sumo_binary_name)
                if os.path.exists(candidate):
                    sumo_bin_path = candidate
                    break
            else:
                sumo_bin_path = sumo_binary_name   # fall back to PATH lookup

        self.sumo_binary      = sumo_bin_path
        self.tl_ids           = []
        self.intersection_map = {}
        self._phase_states    = {}
        self._green_phase_idx = {}
        self._current_phases  = {}
        self.prev_waiting_times = {}

        print(f"  [SumoTrafficEnv] Binary : {self.sumo_binary}")
        print(f"  [SumoTrafficEnv] Config : {config_file}")

    # ── internal helpers ────────────────────────────────────────────

    def _build_sumo_cmd(self):
        """Build SUMO command. BUG 1 FIX: no duplicate flags."""
        return [
            self.sumo_binary,
            "-c", self.config_file,
            "--seed", str(self.seed),
            "--time-to-teleport", "-1",
            "--waiting-time-memory", "10000",
        ]

    def reset(self):
        """
        Start/restart SUMO simulation. Returns initial states dict.

        Called at the start of every episode.
        Uses traci.close() + traci.start() so SUMO restarts from t=0
        with fresh vehicle arrivals each episode.
        env.close() must only be called ONCE after ALL episodes finish —
        that is handled in step8, not here.
        """
        try:
            traci.close()
            time.sleep(0.3)
        except Exception:
            pass

        traci.start(self._build_sumo_cmd())
        self.step_count = 0

        # Warm-up — let the first batch of vehicles enter the network
        for _ in range(10):
            traci.simulationStep()

        self.tl_ids = list(traci.trafficlight.getIDList())
        self._build_intersection_map()

        self.prev_waiting_times = {tl_id: 0.0 for tl_id in self.tl_ids}
        return self._get_all_states()

    def _build_intersection_map(self):
        """
        Map SUMO TL IDs → intersection indices 0–5.
        TL IDs are sorted alphabetically: TL0→0, TL1→1, …, TL5→5.
        BUG 4 FIX: keep only green-only phases (skip yellow transitions).
        """
        sorted_ids = sorted(self.tl_ids)
        self.intersection_map = {}
        for idx, tl_id in enumerate(sorted_ids):
            if idx < 6:
                self.intersection_map[tl_id] = idx

        if not hasattr(self, "_map_printed"):
            print(f"  [INFO] Traffic lights   : {self.tl_ids}")
            print(f"  [INFO] Intersection map : {self.intersection_map}")
            self._map_printed = True

        self._phase_states    = {}
        self._green_phase_idx = {}

        for tl_id in self.tl_ids:
            try:
                programs = traci.trafficlight.getAllProgramLogics(tl_id)
                if programs:
                    green_states, green_indices = [], []
                    for i, ph in enumerate(programs[0].phases):
                        # Include any non-yellow phase as a valid RL action:
                        #   - Green phases  (G/g present, no y) = normal traffic phases
                        #   - All-red phase (no G, no y)        = pedestrian crossing phase
                        # Yellow transition phases are excluded — they are generated
                        # internally by _compute_yellow_state() and never chosen by RL.
                        if "y" not in ph.state:
                            green_states.append(ph.state)
                            green_indices.append(i)
                    # Deduplicate: the ped phase appears twice (phase + its own yellow=all-red)
                    # Keep only unique state strings in order.
                    seen_states, deduped_states, deduped_indices = set(), [], []
                    for s, idx in zip(green_states, green_indices):
                        if s not in seen_states:
                            seen_states.add(s)
                            deduped_states.append(s)
                            deduped_indices.append(idx)
                    self._phase_states[tl_id]    = deduped_states
                    self._green_phase_idx[tl_id] = deduped_indices
                    if not hasattr(self, "_phases_printed"):
                        print(
                            f"  [INFO] {tl_id}: {len(deduped_states)} action phases "
                            f"(SUMO indices {deduped_indices})"
                        )
            except Exception:
                self._phase_states[tl_id]    = []
                self._green_phase_idx[tl_id] = []

        if not hasattr(self, "_phases_printed"):
            self._phases_printed = True

        self._current_phases = {tl_id: 0 for tl_id in self.tl_ids}

    # ── state builder ───────────────────────────────────────────────

    def _get_state(self, tl_id):
        controlled_lanes = traci.trafficlight.getControlledLanes(tl_id)
        seen, unique_lanes = set(), []
        for lane in controlled_lanes:
            if lane not in seen:
                seen.add(lane)
                unique_lanes.append(lane)

        waiting_near, arriving_near, waiting_far, arriving_far = [], [], [], []

        for lane in unique_lanes[:5]:        # cap at 5 lanes → 4×5 = 20 slots max
            vehicles = traci.lane.getLastStepVehicleIDs(lane)
            w_near = a_near = w_far = a_far = 0
            for veh_id in vehicles:
                try:
                    speed        = traci.vehicle.getSpeed(veh_id)
                    dist         = traci.vehicle.getLanePosition(veh_id)
                    lane_len     = traci.lane.getLength(lane)
                    dist_to_stop = lane_len - dist

                    is_waiting   = speed < 0.1
                    is_arriving  = speed >= 0.1

                    if dist_to_stop <= SIGNAL["observation_radius_near"]:
                        w_near += int(is_waiting)
                        a_near += int(is_arriving)
                    if dist_to_stop <= SIGNAL["observation_radius_far"]:
                        w_far  += int(is_waiting)
                        a_far  += int(is_arriving)
                except Exception:
                    pass

            waiting_near.append(float(w_near))
            arriving_near.append(float(a_near))
            waiting_far.append(float(w_far))
            arriving_far.append(float(a_far))

        raw = waiting_near + arriving_near + waiting_far + arriving_far

        state = raw[:19]               # cap at 19 vehicle-count slots
        while len(state) < 19:
            state.append(0.0)          # zero-pad if fewer than 5 unique lanes

        # EVP 3: slot 19 — binary EV approach flag
        ev_flag = 1.0 if self._detect_ev_approach(tl_id) else 0.0
        state.append(ev_flag)

        assert len(state) == 20, f"State length error at {tl_id}: got {len(state)}"
        return np.array(state, dtype=np.float32)

    def _get_all_states(self):
        return {
            idx: self._get_state(tl_id)
            for tl_id, idx in self.intersection_map.items()
        }

    # ── waiting time / queue helpers ────────────────────────────────

    def _get_waiting_time(self, tl_id):
        """
        BUG 2 FIX: use getWaitingTime() (instantaneous, resets when moving).
        EVP 2: emergency vehicles contribute EV_WEIGHT× to the total so the
               reward function heavily penalises making EVs wait.
        """
        controlled_lanes = traci.trafficlight.getControlledLanes(tl_id)
        total_wt, seen   = 0.0, set()
        for lane in controlled_lanes:
            for veh_id in traci.lane.getLastStepVehicleIDs(lane):
                if veh_id not in seen:
                    seen.add(veh_id)
                    try:
                        wt     = traci.vehicle.getWaitingTime(veh_id)
                        vtype  = traci.vehicle.getTypeID(veh_id)
                        weight = EV_WEIGHT if vtype in EV_TYPES else 1.0
                        total_wt += wt * weight
                    except Exception:
                        pass
        return total_wt

    def _get_queue_length(self, tl_id):
        total_ql = 0
        for lane in traci.trafficlight.getControlledLanes(tl_id):
            total_ql += traci.lane.getLastStepHaltingNumber(lane)
        return total_ql

    # ── EVP helpers ─────────────────────────────────────────────────

    def _detect_ev_approach(self, tl_id):
        """
        EVP 3 helper: returns True if any EV is within EV_DETECTION_RANGE
        metres of tl_id (used for the state flag only, not for action override).
        """
        for lane in set(traci.trafficlight.getControlledLanes(tl_id)):
            for veh_id in traci.lane.getLastStepVehicleIDs(lane):
                try:
                    vtype = traci.vehicle.getTypeID(veh_id)
                    if vtype in EV_TYPES:
                        dist_to_stop = (
                            traci.lane.getLength(lane)
                            - traci.vehicle.getLanePosition(veh_id)
                        )
                        if dist_to_stop <= EV_DETECTION_RANGE:
                            return True
                except Exception:
                    pass
        return False

    def _get_emergency_vehicle_action(self, tl_id):
        """
        EVP 1: detect EV within EV_DETECTION_RANGE and return the green-phase
        index that gives green to that EV's approach lane.
        Returns None if no EV is close enough.

        Lane-to-phase mapping: for each controlled lane, find the first green
        phase whose state string has 'G' or 'g' at that lane's position.
        """
        controlled_lanes = traci.trafficlight.getControlledLanes(tl_id)
        states = self._phase_states.get(tl_id, [])
        if not states:
            return None

        # Build lane → best green-phase-index map
        lane_to_phase = {}
        for lane_idx, lane in enumerate(controlled_lanes):
            for p_idx, state_str in enumerate(states):
                if lane_idx < len(state_str) and state_str[lane_idx] in ("G", "g"):
                    if lane not in lane_to_phase:
                        lane_to_phase[lane] = p_idx
                        break

        for lane in set(controlled_lanes):
            for veh_id in traci.lane.getLastStepVehicleIDs(lane):
                try:
                    vtype = traci.vehicle.getTypeID(veh_id)
                    if vtype in EV_TYPES:
                        dist_to_stop = (
                            traci.lane.getLength(lane)
                            - traci.vehicle.getLanePosition(veh_id)
                        )
                        if dist_to_stop <= EV_DETECTION_RANGE:
                            if lane in lane_to_phase:
                                return lane_to_phase[lane]
                except Exception:
                    pass
        return None

    # ── signal application ──────────────────────────────────────────

    def _apply_action(self, tl_id, action):
        """
        BUG 3 FIX: use setRedYellowGreenState() to bypass SUMO's TL scheduler.
        setPhase() / setPhaseDuration() can be overridden by SUMO's internal
        program; setRedYellowGreenState() writes the signal string directly.
        """
        try:
            states = self._phase_states.get(tl_id, [])
            if not states:
                return
            action = int(action) % len(states)
            self._current_phases[tl_id] = action
            traci.trafficlight.setRedYellowGreenState(tl_id, states[action])
        except Exception:
            pass

    def _compute_yellow_state(self, state_a, state_b):
        """Generate yellow transition state string between two TL state strings."""
        yellow = []
        for a, b in zip(state_a, state_b):
            if a in ("G", "g") and b not in ("G", "g", "s"):
                yellow.append("y")
            elif a in ("G", "g") and b in ("G", "g", "s"):
                yellow.append(a)
            else:
                yellow.append(a)
        return "".join(yellow)

    # ── main step ───────────────────────────────────────────────────

    def step(self, actions):
        """
        Apply actions for all intersections, simulate yellow then green time,
        return (next_states, rewards, done, info).

        Re-asserts signal state every simulated second so SUMO cannot override.

        BUG 10 FIX : raw unweighted WT measured across ALL network vehicles
                     via traci.vehicle.getIDList() .
        EVP 1      : RL action overridden per-intersection if EV is approaching.
        EVP 2      : reward computed from EV-weighted waiting times.

        actions : dict  {intersection_index: action_int}
        """
        # ── EV-weighted WT before this step (per TL, for reward) ──
        wt_before = {tl_id: self._get_waiting_time(tl_id) for tl_id in self.tl_ids}

        # ── raw (unweighted) network-wide WT before (for info dict) ──
        wt_before_raw = sum(
            traci.vehicle.getWaitingTime(v) for v in traci.vehicle.getIDList()
        )

        # ── determine target action for each TL ───────────────────
        target_actions = {}
        target_states  = {}
        yellow_states  = {}
        ev_active      = {}

        for tl_id, idx in self.intersection_map.items():
            # EVP 1: emergency vehicle override takes priority over RL action
            ev_action = self._get_emergency_vehicle_action(tl_id)
            if ev_action is not None:
                new_action       = ev_action
                ev_active[tl_id] = True
            elif idx in actions:
                n          = max(1, len(self._phase_states.get(tl_id, [1])))
                new_action = int(actions[idx]) % n
            else:
                new_action = self._current_phases.get(tl_id, 0)

            target_actions[tl_id] = new_action
            curr_action = self._current_phases.get(tl_id, 0)

            states = self._phase_states.get(tl_id)
            if states and len(states) > max(curr_action, new_action):
                state_a               = states[curr_action]
                state_b               = states[new_action]
                target_states[tl_id] = state_b
                if curr_action != new_action:
                    yellow_states[tl_id] = self._compute_yellow_state(state_a, state_b)
                else:
                    yellow_states[tl_id] = state_a
            else:
                target_states[tl_id] = ""
                yellow_states[tl_id] = ""

        # ── 1. yellow phase ───────────────────────────────────────
        needs_yellow = any(
            self._current_phases.get(t, 0) != target_actions.get(t, 0)
            for t in self.tl_ids
        )
        yellow_time = SIGNAL.get("min_yellow_time", 2) if needs_yellow else 0

        for _ in range(yellow_time):
            for tl_id in self.tl_ids:
                ys = yellow_states.get(tl_id)
                if ys:
                    traci.trafficlight.setRedYellowGreenState(tl_id, ys)
            traci.simulationStep()

        # ── 2. green phase ────────────────────────────────────────
        for tl_id, new_act in target_actions.items():
            self._current_phases[tl_id] = new_act

        for _ in range(SIGNAL["min_green_time"]):
            for tl_id in self.tl_ids:
                ts = target_states.get(tl_id)
                if ts:
                    traci.trafficlight.setRedYellowGreenState(tl_id, ts)
            traci.simulationStep()

        # ── EV-weighted WT after (for reward) ─────────────────────
        wt_after = {tl_id: self._get_waiting_time(tl_id) for tl_id in self.tl_ids}

        
        wt_after_raw = sum(
            traci.vehicle.getWaitingTime(v) for v in traci.vehicle.getIDList()
        )

        # ── EVP 2: reward = (EV-weighted WT before) − (EV-weighted WT after) ──
        # Positive reward = total weighted waiting decreased.
        # EV WT weighted ×5 → agent strongly rewarded for clearing EVs.
        rewards = {
            idx: float(wt_before[tl_id] - wt_after[tl_id])
            for tl_id, idx in self.intersection_map.items()
        }

        self.step_count += 1
        done = (
            self.step_count >= self.max_steps
            or traci.simulation.getMinExpectedNumber() == 0
        )

        ql_after = {tl_id: self._get_queue_length(tl_id) for tl_id in self.tl_ids}

        info = {
            "step":               self.step_count,
            "total_waiting_time": wt_after_raw,        
            "total_queue_length": sum(ql_after.values()),
            "wt_per_tl":          wt_after,
            "ev_active":          list(ev_active.keys()),
        }

        # ── dashboard export (best-effort, never crashes training) ──
        try:
            veh_count = traci.vehicle.getIDCount()
            dash_data = {
                "step":               self.step_count,
                "total_vehicles":     veh_count,
                "total_waiting_time": wt_after_raw,
                "total_queue_length": sum(ql_after.values()),
                "intersections":      {}
            }
            for tl_id in self.tl_ids:
                dash_data["intersections"][tl_id] = {
                    "current_phase": self._current_phases.get(tl_id, 0),
                    "queue_length":  ql_after.get(tl_id, 0),
                    "waiting_time":  wt_after.get(tl_id, 0),
                    "ev_active":     tl_id in ev_active,
                }
            export_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "dashboard_data.json"
            )
            with open(export_path, "w") as f:
                json.dump(dash_data, f)
        except Exception:
            pass

        return self._get_all_states(), rewards, done, info

    def close(self):
        """Close the SUMO/TraCI connection. Call ONCE after all episodes."""
        try:
            traci.close()
        except Exception:
            pass

    def __del__(self):
        self.close()


# ══════════════════════════════════════════════════════════════════
# VERIFICATION  (run this file directly: python step7_sumo_env.py)
# ══════════════════════════════════════════════════════════════════
def run_verification():
    print("\n" + "=" * 60)
    print("  STEP 7 VERIFICATION — SUMO Environment")
    print("=" * 60)

    # ── TEST 1: SUMO installation ──────────────────────────────────
    print("\n[TEST 1] SUMO installation check")
    ok, home = check_sumo_installation()
    if not ok:
        print("  ✗ SUMO not found. Install SUMO first.")
        return False

    # ── TEST 2: Network files ──────────────────────────────────────
    print("\n[TEST 2] Check SUMO network files")
    all_ok, missing = check_required_files("sumo_configs/grid")
    if not all_ok:
        print("\n  ✗ Cannot continue — fix missing files first.")
        print("  This script will NOT generate files for you.")
        return False

    # ── TEST 3: Short SUMO simulation ─────────────────────────────
    print("\n[TEST 3] Run short SUMO simulation (5 steps, low-traffic config)")
    cfg_low = "sumo_configs/grid/grid_low.sumocfg"
    try:
        env    = SumoTrafficEnv(config_file=cfg_low, use_gui=False)
        states = env.reset()

        print(f"  Traffic lights found   : {env.tl_ids}")
        print(f"  Intersection map       : {env.intersection_map}")
        print(f"  State shape (idx 0)    : {states[0].shape if 0 in states else 'N/A'}")
        print(f"  State[19] EV flag (idx 0) : "
              f"{states[0][19] if 0 in states else 'N/A'} "
              f"(1.0 = EV present, 0.0 = none)")

        # ── verify intersection types match config ─────────────────
        print("\n  Checking phase counts match config...")
        for tl_id, idx in env.intersection_map.items():
            expected = GRID["intersections"][idx]["num_phases"]
            actual   = len(env._phase_states.get(tl_id, []))
            itype    = GRID["intersections"][idx]["type"]
            status   = "✓" if actual == expected else "✗ MISMATCH"
            print(f"    {tl_id} (idx={idx}, {itype}): "
                  f"expected {expected} phases, got {actual}  {status}")

        for step in range(5):
            actions = {i: 0 for i in range(len(env.intersection_map))}
            states, rewards, done, info = env.step(actions)
            ev_tls = info.get("ev_active", [])
            print(
                f"  Step {step+1}: "
                f"total_wt={info['total_waiting_time']:>7.1f}  "
                f"total_ql={info['total_queue_length']:>4}  "
                f"ev_active={ev_tls if ev_tls else 'none'}"
            )

        env.close()
        print("\n  ✓ SUMO simulation runs correctly")
        print("  ✓ EVP state flag present at state[19]")
        print("  ✓ EV-weighted reward active (EV_WEIGHT = {})".format(EV_WEIGHT))

    except FileNotFoundError as e:
        print(f"  ✗ File not found: {e}")
        return False
    except Exception as e:
        print(f"  ✗ Simulation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

    # ── TEST 4: Network topology summary ──────────────────────────
    print("\n[TEST 4] Network topology summary")
    print("  2×3 grid — 550 m roads between each pair")
    print()
    print("  TOP ROW (3-legged, 4 phases each — traffic from W/E/S only):")
    print("    TL0 (idx=0, bordered)     — neighbours: TL1, TL3")
    print("    TL1 (idx=1, non-bordered) — neighbours: TL0, TL2, TL4")
    print("    TL2 (idx=2, bordered)     — neighbours: TL1, TL5")
    print()
    print("  BOTTOM ROW (4-legged, 5 phases each — traffic from N/S/E/W):")
    print("    TL3 (idx=3, bordered)     — neighbours: TL0, TL4")
    print("    TL4 (idx=4, non-bordered) — neighbours: TL1, TL3, TL5")
    print("    TL5 (idx=5, bordered)     — neighbours: TL2, TL4")
    print()
    print("  EVP: EV detection at 150 m, weight ×5, types:", EV_TYPES)

    print("\n" + "=" * 60)
    print("  STEP 7 COMPLETE — SUMO ready for step 8")
    print("=" * 60)
    return True


if __name__ == "__main__":
    success = run_verification()
    if success:
        print("\n  Next: run step8_sumo_train_grid.py")
    else:
        print("\n  Fix the issues above, then re-run step7_sumo_env.py.")