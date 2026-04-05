"""
====================================================================
step1_environment.py — Traffic Grid Environment
====================================================================
Simulates a 6-intersection 2×3 grid traffic network.
Uses Weibull distribution (seeded) to generate vehicle arrivals,
exactly matching the paper's approach for reproducible results.


  - 6 intersections, 550m grid
  - Weibull distribution: 500 veh/hr (Low), 1000 veh/hr (High)
  - State: array size 20
  - Reward: change in cumulative waiting time

FIX: Separated Waiting Time (seconds) from Queue Length (vehicles).
  - get_total_waiting_time()        → vehicles currently queued (used for reward)
  - get_true_waiting_time_seconds() → cumulative vehicle-seconds of delay
  - get_queue_length()              → snapshot vehicle count (genuinely separate)
  Each step, time_in_queue tracks how many extra seconds each queued
  vehicle has been waiting (1 step = 5 seconds per SIGNAL config).
====================================================================
"""

import numpy as np
from scipy.stats import weibull_min
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RANDOM_SEED, TRAFFIC, GRID, SIGNAL, STATE


# ──────────────────────────────────────────────
# WEIBULL TRAFFIC DATA GENERATOR
# ──────────────────────────────────────────────
class TrafficDataGenerator:
    """
    Generates vehicle arrival data using Weibull distribution.
    Using a fixed seed ensures the SAME data every run → reproducible.
    Weibull because real traffic inter-arrival times
    follow this distribution (not purely random/uniform).
    """

    def __init__(self, mode="low", seed=RANDOM_SEED):
        self.mode = mode
        self.rng = np.random.default_rng(seed)   # seeded RNG
        self.cfg = TRAFFIC[mode]

    def generate_arrivals_for_step(self, num_lanes, step_duration_sec=5):
        """
        Generate how many vehicles arrive per lane in one time step.
        Uses Weibull inter-arrival times.

        Args:
            num_lanes: number of lanes to generate for
            step_duration_sec: duration of one time step in seconds

        Returns:
            np.array of vehicle counts per lane
        """
        arrivals = []
        for _ in range(num_lanes):
            inter_arrivals = weibull_min.rvs(
                c=self.cfg["weibull_shape"],
                scale=self.cfg["weibull_scale"],
                size=50,
                random_state=self.rng.integers(0, 10000)
            )
            count = int(np.sum(np.cumsum(inter_arrivals) <= step_duration_sec))
            arrivals.append(count)
        return np.array(arrivals)

    def generate_initial_state(self, num_phases, lanes_per_phase=2):
        """
        Generate initial vehicle counts at simulation start.
        Uses 5s warmup → ~1 vehicle/lane = manageable initial queue.
        """
        state = {}
        for phase in range(num_phases):
            state[phase] = list(self.generate_arrivals_for_step(
                lanes_per_phase, step_duration_sec=5
            ))
        return state


# ──────────────────────────────────────────────
# INTERSECTION CLASS
# ──────────────────────────────────────────────
class Intersection:
    """
    Represents one traffic intersection.
    - Phases: 4 for 3-legged, 5 for 4-legged
    - State: 20-element array
    - Actions: select next phase
    - Reward: reduction in cumulative waiting time

    Metrics:
    - waiting_vehicles: current vehicle counts per lane (used for reward signal)
    - time_in_queue:    cumulative vehicle-steps each lane has been delayed
                        → multiply by SIGNAL["min_green_time"] (5s) to get seconds
    """

    def __init__(self, intersection_id, traffic_generator):
        self.id = intersection_id
        self.config = GRID["intersections"][intersection_id]
        self.agent_type = GRID["agent_types"][intersection_id]
        self.num_phases = self.config["num_phases"]
        self.gen = traffic_generator

        # Phase state
        self.current_phase = 0
        self.phase_timer = 0
        self.is_yellow = False
        self.yellow_timer = 0
        self._pending_phase = 0

        # Neighbor info (for multi-agent, added in step 4)
        self.neighbor_phases = {}
        self.neighbor_elapsed = {}

        # Initialize vehicles using generator
        self._init_vehicles()

        # History for reward calc
        self.wt_history = []

    def _init_vehicles(self):
        """Set initial vehicle counts using Weibull generator."""
        initial = self.gen.generate_initial_state(
            num_phases=self.num_phases, lanes_per_phase=2
        )
        self.waiting_vehicles  = {p: list(v) for p, v in initial.items()}
        self.arriving_vehicles = {p: [max(0, x // 2) for x in v]
                                   for p, v in initial.items()}
       
        # Each step a vehicle waits = 1 step × 5 seconds = 5 seconds of delay
        self.time_in_queue = {
            p: [0] * len(v) for p, v in initial.items()
        }

    def get_state(self):
        """
        Build 20-element state array.

        State includes: waiting + arriving vehicles for all phases,
        padded/truncated to size 20.
        """
        state = []

        for phase in sorted(self.waiting_vehicles.keys()):
            for v in self.waiting_vehicles[phase]:
                state.append(float(v))

        for phase in sorted(self.arriving_vehicles.keys()):
            for v in self.arriving_vehicles[phase]:
                state.append(float(v))

        state = state[:STATE["size"]]
        while len(state) < STATE["size"]:
            state.append(0.0)

        return np.array(state, dtype=np.float32)

    def get_total_waiting_time(self):
        """
        Total vehicles currently queued across all lanes and phases.
        Used as the reward signal (reduction in this = positive reward).
        This is a vehicle COUNT, not seconds.
        """
        return sum(sum(lanes) for lanes in self.waiting_vehicles.values())

    def get_true_waiting_time_seconds(self):
        """
        Cumulative waiting time in SECONDS for all vehicles.

        Each unit in time_in_queue = 1 step that a vehicle-count has
        been waiting. Multiplying by SIGNAL["min_green_time"] (5s/step)
        converts to seconds.

        """
        total_vehicle_steps = sum(
            sum(lane_times) for lane_times in self.time_in_queue.values()
        )
        return total_vehicle_steps * SIGNAL["min_green_time"]

    def get_queue_length(self):
        """
        Snapshot count of vehicles currently waiting.
        This is a genuine vehicle COUNT — separate from waiting time seconds.
        Used for Queue Length (QL) column .
        """
        return sum(sum(lanes) for lanes in self.waiting_vehicles.values())

    def reset_time_in_queue(self):
        """Reset cumulative wait tracker. Called on env.reset()."""
        self.time_in_queue = {
            p: [0] * len(lanes)
            for p, lanes in self.waiting_vehicles.items()
        }

    def step(self, action):
        """
        Execute one action (choose phase), simulate traffic flow.

        Paper reward formula (Section 4):
        reward = Σ(WT_t-minGT to t) - Σ(WT_t to t+minGT)
        i.e., reduction in cumulative waiting time

        Also updates time_in_queue: every vehicle still waiting after
        this step accumulates one more step of delay.

        Returns:
            reward (float), done (bool)
        """
        wt_before = self.get_total_waiting_time()

        if self.is_yellow:
            self.yellow_timer -= 1
            if self.yellow_timer <= 0:
                self.is_yellow = False
                self.current_phase = self._pending_phase
                self.phase_timer = 0
        else:
            if action == self.current_phase:
                self.phase_timer += SIGNAL["min_green_time"]
            else:
                self.is_yellow = True
                self.yellow_timer = SIGNAL["min_yellow_time"]
                self._pending_phase = action

            self._simulate_flow(self.current_phase)
            self._generate_new_arrivals()

        # For every lane, add the current waiting vehicle count to
        # the cumulative tracker — each waiting vehicle earns +1 step of delay.
        for phase in self.waiting_vehicles:
            lanes = self.waiting_vehicles[phase]
            # Ensure time_in_queue has matching length (arrivals may add lanes)
            while len(self.time_in_queue[phase]) < len(lanes):
                self.time_in_queue[phase].append(0)
            for i, count in enumerate(lanes):
                self.time_in_queue[phase][i] += count

        wt_after = self.get_total_waiting_time()
        reward = float(wt_before - wt_after)
        self.wt_history.append(wt_after)
        return reward, False

    def _simulate_flow(self, green_phase):
        """
        Green phase: vehicles leave. Red phases: vehicles accumulate.

        Calibration (from paper's traffic rates):
        - Green discharge: 3 vehicles/lane/step
          (at 5s/step, 550m road, vehicles clear at ~13.89 m/s)
        - Red arrivals: capped at arriving_vehicles (Weibull-sampled)
        """
        for phase in self.waiting_vehicles:
            if phase == green_phase:
                self.waiting_vehicles[phase] = [
                    max(0, v - 3) for v in self.waiting_vehicles[phase]
                ]
            else:
                self.waiting_vehicles[phase] = [
                    w + a for w, a in zip(
                        self.waiting_vehicles[phase],
                        self.arriving_vehicles[phase]
                    )
                ]

    def _generate_new_arrivals(self):
        """Update arriving vehicle counts for next step using Weibull."""
        for phase in self.arriving_vehicles:
            self.arriving_vehicles[phase] = list(
                self.gen.generate_arrivals_for_step(
                    num_lanes=len(self.arriving_vehicles[phase])
                )
            )


# ──────────────────────────────────────────────
# TRAFFIC GRID — MAIN ENVIRONMENT
# ──────────────────────────────────────────────
class TrafficGrid:
    """
    The full 6-intersection environment.
    This is what the RL agent(s) interact with.
    - 6 intersections, 2×3 grid, 550m road length
    - Low: 500 veh/hr | High: 1000 veh/hr
    """

    def __init__(self, traffic_mode="low", seed=RANDOM_SEED):
        self.traffic_mode = traffic_mode
        self.seed = seed
        self.step_count = 0
        self.max_steps = 100
        self._build_intersections()

        print(f"\n{'='*55}")
        print(f"  TrafficGrid | Mode: {traffic_mode.upper()} | Seed: {seed}")
        print(f"  Intersections: {GRID['num_intersections']} | "
              f"Max steps: {self.max_steps}")
        print(f"{'='*55}\n")

    def _build_intersections(self):
        """Create all intersections with their own seeded generators."""
        self.intersections = {}
        for i in range(GRID["num_intersections"]):
            gen = TrafficDataGenerator(
                mode=self.traffic_mode,
                seed=self.seed + i
            )
            self.intersections[i] = Intersection(i, gen)

    def reset(self):
        """
        Reset to initial state.
        Rebuilds intersections (resets vehicle counts) AND resets
        the time_in_queue tracker so WT seconds start fresh each episode.
        Returns all states.
        """
        self.step_count = 0
        self._build_intersections()
        # time_in_queue is initialised inside _init_vehicles → already reset
        return self.get_all_states()

    def get_all_states(self):
        """Returns {intersection_id: state_array} for all intersections."""
        return {i: inter.get_state() for i, inter in self.intersections.items()}

    def step(self, actions):
        """
        Apply one action per intersection.

        Args:
            actions (dict): {intersection_id: phase_index}

        Returns:
            states  (dict)
            rewards (dict)
            done    (bool)
            info    (dict) — metrics for analysis
        """
        rewards = {}
        for inter_id, action in actions.items():
            reward, _ = self.intersections[inter_id].step(action)
            rewards[inter_id] = reward

        self.step_count += 1
        done = self.step_count >= self.max_steps
        info = self._compute_metrics()

        return self.get_all_states(), rewards, done, info

    def _compute_metrics(self):
        """
        Compute aggregate metrics .

        FIX: WT(s) is now cumulative vehicle-seconds of delay.
             QL is current snapshot vehicle count.
             These are now genuinely different numbers.
        """
        wt_seconds_per_intersection = {
            i: inter.get_true_waiting_time_seconds()
            for i, inter in self.intersections.items()
        }
        ql_per_intersection = {
            i: inter.get_queue_length()
            for i, inter in self.intersections.items()
        }
        total_wt_seconds = sum(wt_seconds_per_intersection.values())
        total_ql = sum(ql_per_intersection.values())

        # Also track raw vehicle counts for reward shaping consistency
        raw_wt_per_intersection = {
            i: inter.get_total_waiting_time()
            for i, inter in self.intersections.items()
        }
        total_raw_wt = sum(raw_wt_per_intersection.values())

        return {
            "step": self.step_count,
            "total_waiting_time":    total_wt_seconds,   # seconds — for reporting
            "total_queue_length":    total_ql,            # vehicles — for reporting
            "total_raw_waiting":     total_raw_wt,        # vehicle count — internal
            "avg_waiting_time":      total_wt_seconds / GRID["num_intersections"],
            "wt_per_intersection":   wt_seconds_per_intersection,
            "ql_per_intersection":   ql_per_intersection,
        }

    def render(self):
        """Print current grid state in a readable table."""
        print(f"\n  Step {self.step_count:>3} | Mode: {self.traffic_mode.upper()}")
        print(f"  {'ID':<5} {'Type':<12} {'AgentType':<14} "
              f"{'Phase':<8} {'WT(s)':>10} {'QL':>8}")
        print("  " + "-" * 64)
        for i, inter in self.intersections.items():
            print(
                f"  {i:<5} "
                f"{inter.config['type']:<12} "
                f"{inter.agent_type:<14} "
                f"P{inter.current_phase:<7} "
                f"{inter.get_true_waiting_time_seconds():>10.0f} "
                f"{inter.get_queue_length():>8}"
            )
        m = self._compute_metrics()
        print(f"\n  Total WT: {m['total_waiting_time']:.0f}s | "
              f"Total QL: {m['total_queue_length']} vehicles | "
              f"Avg WT: {m['avg_waiting_time']:.1f}s\n")


# ──────────────────────────────────────────────
# BASELINE CONTROLLERS
# ──────────────────────────────────────────────
class FixedTimeController:
    """
    Traditional fixed-time controller.
    Cycles through phases on a fixed schedule regardless of traffic.
    
    """
    CYCLE_STEPS = 20

    def select_action(self, intersection_id, state, step, num_phases):
        return (step // self.CYCLE_STEPS) % num_phases


class ActuatedController:
    """
    Actuated controller: stays on current phase while vehicles are present,
    switches after MAX_WAIT steps to prevent starvation.
    
    """
    MAX_WAIT = 15

    def __init__(self):
        self.phase_timers = {}

    def select_action(self, intersection_id, state, current_phase, num_phases):
        if intersection_id not in self.phase_timers:
            self.phase_timers[intersection_id] = 0

        current_waiting = (state[current_phase * 2]
                           if current_phase * 2 < len(state) else 0)
        self.phase_timers[intersection_id] += 1

        if (current_waiting <= 0
                or self.phase_timers[intersection_id] >= self.MAX_WAIT):
            self.phase_timers[intersection_id] = 0
            return (current_phase + 1) % num_phases
        else:
            return current_phase


# ──────────────────────────────────────────────
# VERIFICATION TEST
# ──────────────────────────────────────────────
def run_verification_test():
    """
    Verifies the environment works correctly.
    Now also checks that WT(s) ≠ QL after a few steps.
    """
    print("\n" + "=" * 60)
    print("  STEP 1 VERIFICATION — Weibull Traffic, Fixed Seed")
    print("=" * 60)

    # ── Test 1: Reproducibility ─────────────────────────────
    print("\n[TEST 1] Reproducibility — same seed = same data")
    env_a = TrafficGrid(traffic_mode="low", seed=42)
    env_b = TrafficGrid(traffic_mode="low", seed=42)
    states_a = env_a.get_all_states()
    states_b = env_b.get_all_states()
    all_same = all(
        np.array_equal(states_a[i], states_b[i]) for i in range(6)
    )
    print(f"  States identical across two instances with same seed: "
          f"{'✓ PASS' if all_same else '✗ FAIL'}")

    # ── Test 2: State shape ─────────────────────────────────
    print("\n[TEST 2] State shape — must be (20,) for all intersections")
    env = TrafficGrid(traffic_mode="low", seed=42)
    states = env.get_all_states()
    for i, s in states.items():
        ok = s.shape == (20,)
        print(f"  Intersection {i}: shape={s.shape}  {'✓' if ok else '✗'}")

    # ── Test 3: Initial render ──────────────────────────────
    print("\n[TEST 3] Initial grid state:")
    env.render()

    # ── Test 4: WT(s) vs QL are now different ───────────────
    print("[TEST 4] WT(s) ≠ QL after 10 steps — verifying fix")
    env.reset()
    ft = FixedTimeController()
    for step in range(10):
        actions = {i: ft.select_action(i, None, step,
                   env.intersections[i].num_phases) for i in range(6)}
        _, _, _, info = env.step(actions)

    wt = info["total_waiting_time"]
    ql = info["total_queue_length"]
    print(f"  WT(s) = {wt:.0f} seconds")
    print(f"  QL    = {ql} vehicles")
    print(f"  WT ≠ QL: {'✓ PASS — fix working' if wt != ql else '✗ FAIL — still equal'}")

    # ── Test 5: Low vs High traffic ─────────────────────────
    print("\n[TEST 5] Low vs High traffic — High should have more waiting")
    env_low  = TrafficGrid(traffic_mode="low",  seed=42)
    env_high = TrafficGrid(traffic_mode="high", seed=42)
    ft2 = FixedTimeController()
    for step in range(20):
        actions_l = {i: ft2.select_action(i, None, step,
                     env_low.intersections[i].num_phases) for i in range(6)}
        actions_h = {i: ft2.select_action(i, None, step,
                     env_high.intersections[i].num_phases) for i in range(6)}
        _, _, _, m_low  = env_low.step(actions_l)
        _, _, _, m_high = env_high.step(actions_h)

    print(f"  Low  traffic total WT: {m_low['total_waiting_time']:.0f}s  "
          f"QL: {m_low['total_queue_length']}")
    print(f"  High traffic total WT: {m_high['total_waiting_time']:.0f}s  "
          f"QL: {m_high['total_queue_length']}")
    ok = m_high["total_waiting_time"] >= m_low["total_waiting_time"]
    print(f"  High > Low: {'✓ PASS' if ok else '✗ FAIL'}")

    # ── Test 6: Fixed-time controller ──────────────────────
    print("\n[TEST 6] Fixed-time controller — 10 step episode")
    env.reset()
    ft = FixedTimeController()
    act = ActuatedController()
    total_wt = []
    for step in range(10):
        actions = {
            i: ft.select_action(i, None, step,
                                env.intersections[i].num_phases)
            for i in range(6)
        }
        _, _, _, info = env.step(actions)
        total_wt.append(info["total_waiting_time"])
    print(f"  Waiting times over 10 steps: {total_wt}")

    # ── Test 7: Controller ordering ─────────────────────────
    print("\n[TEST 7] Controller ordering — Fixed-Time > Actuated")
    ft_wt, act_wt = 0, 0
    env.reset()
    for step in range(100):
        actions = {i: ft.select_action(i, None, step,
                   env.intersections[i].num_phases) for i in range(6)}
        _, _, _, info = env.step(actions)
        ft_wt += info["total_waiting_time"]

    env.reset()
    act_ctrl = ActuatedController()
    for step in range(100):
        states = env.get_all_states()
        actions = {
            i: act_ctrl.select_action(i, states[i],
               env.intersections[i].current_phase,
               env.intersections[i].num_phases)
            for i in range(6)
        }
        _, _, _, info = env.step(actions)
        act_wt += info["total_waiting_time"]

    print(f"  Fixed-Time cumWT : {ft_wt:>12,.0f} s")
    print(f"  Actuated   cumWT : {act_wt:>12,.0f} s")
    print(f"  Fixed-Time > Actuated: "
          f"{'✓ PASS' if ft_wt > act_wt else '✗ FAIL'}")
    print(f"  RL target to beat: < {act_wt:,.0f} s cumulative WT")

    print("\n" + "=" * 60)
    print("  ALL TESTS DONE — Environment ready for Step 2 (DQN Agent)")
    print("=" * 60)


if __name__ == "__main__":
    run_verification_test()