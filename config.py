"""
====================================================================
config.py — Central Configuration
====================================================================
ALL settings for the entire project live here.
Change values here to affect every file automatically.
====================================================================
"""

import numpy as np

# ──────────────────────────────────────────────
# REPRODUCIBILITY
# ──────────────────────────────────────────────
RANDOM_SEED = 42          # Fixed seed → same data every run (matches paper's approach)
np.random.seed(RANDOM_SEED)

# ──────────────────────────────────────────────
# TRAFFIC GENERATION (Weibull distribution)
# ──────────────────────────────────────────────
TRAFFIC = {
    "low": {
        "vehicles_per_hour": 500,
        "weibull_shape": 1.5,         # k parameter
        "weibull_scale": 7.2,         # λ parameter (seconds between arrivals)
    },
    "high": {
        "vehicles_per_hour": 1000,
        "weibull_shape": 1.5,
        "weibull_scale": 3.6,
    },
}

# ──────────────────────────────────────────────
# GRID NETWORK
# ──────────────────────────────────────────────
# Physical layout (2 rows × 3 columns, 550m between each pair):
#
#   TL0 (x=0,   y=550) --- TL1 (x=550, y=550) --- TL2 (x=1100, y=550)
#        |                       |                        |
#   TL3 (x=0,   y=0  ) --- TL4 (x=550, y=0  ) --- TL5 (x=1100, y=0  )
#
# Top row  (TL0, TL1, TL2) = 3-legged intersections (no road to the north)
#   → traffic comes from West, East, South only  → 4 signal phases
# Bottom row (TL3, TL4, TL5) = 4-legged intersections (road goes North+South)
#   → traffic comes from West, East, North, South → 5 signal phases
#
# External entry/exit stubs (priority nodes, not traffic lights):
#   ext_left_0  / ext_right_0  : west/east ends of the TOP row
#   ext_left_1  / ext_right_1  : west/east ends of the BOTTOM row
#   ext_bottom_0/1/2            : south entry for TL3/TL4/TL5
#
# Neighbor sharing (which intersections are directly connected by road):
#   TL0 ↔ TL1 (horizontal), TL0 ↔ TL3 (vertical)
#   TL1 ↔ TL0, TL1 ↔ TL2, TL1 ↔ TL4
#   TL2 ↔ TL1, TL2 ↔ TL5
#   TL3 ↔ TL0, TL3 ↔ TL4
#   TL4 ↔ TL3, TL4 ↔ TL1, TL4 ↔ TL5
#   TL5 ↔ TL4, TL5 ↔ TL2

GRID = {
    "num_intersections": 6,
    "road_length_m": 550,             # meters between intersections
    "layout": "2x3",                  # 2 rows × 3 columns

    # Intersection types and neighbor connections
    #   [0] -- [1] -- [2]
    #    |      |      |
    #   [3] -- [4] -- [5]
    "intersections": {
        0: {"type": "3-legged", "neighbors": [1, 3],    "num_phases": 4},
        1: {"type": "3-legged", "neighbors": [0, 2, 4], "num_phases": 4},
        2: {"type": "3-legged", "neighbors": [1, 5],    "num_phases": 4},
        3: {"type": "4-legged", "neighbors": [0, 4],    "num_phases": 5},
        4: {"type": "4-legged", "neighbors": [1, 3, 5], "num_phases": 5},
        5: {"type": "4-legged", "neighbors": [2, 4],    "num_phases": 5},
    },

    # Agent type for multi-agent model
    # bordered = receives data from 1 neighbor only
    # non-bordered = receives data from 2 neighbors (on major/arterial road)
    "agent_types": {
        0: "bordered",
        1: "non-bordered",
        2: "bordered",
        3: "bordered",
        4: "non-bordered",
        5: "bordered",
    },
}

# ──────────────────────────────────────────────
# TRAFFIC SIGNAL TIMING
# ──────────────────────────────────────────────
SIGNAL = {
    "min_green_time": 5,              # seconds (minimum green per phase)
    "min_yellow_time": 2,             # seconds (yellow between phase switches)
    "observation_radius_near": 100,   # meters (vehicles counted within 100m)
    "observation_radius_far": 400,    # meters (vehicles counted within 400m)
}

# ──────────────────────────────────────────────
# STATE REPRESENTATION
# ──────────────────────────────────────────────
STATE = {
    "size": 20,                       # Fixed array size
    # Slots 0-18: vehicle counts across up to 5 unique controlled lanes
    # Contents: [waiting_vehicles_100m, arriving_vehicles_100m,
    #            waiting_vehicles_400m, arriving_vehicles_400m]
    # + current_phase (one-hot) + neighbor_phase + elapsed_time
    # Slot 19   : EVP binary flag — 1.0 if emergency vehicle within 150 m, else 0.0
}


NETWORK = {
    "input_size": 20,                 # State size
    "hidden_layers": 4,               # Number of hidden layers
    "hidden_size": 400,               # Neurons per hidden layer
    "activation": "relu",
    "optimizer": "adam",
    "learning_rate": 0.001,
    # Output size depends on intersection type:
    # 4 for 3-legged, 5 for 4-legged
}

# ──────────────────────────────────────────────
# Q-LEARNING / DQN PARAMETERS 
# ──────────────────────────────────────────────
DQN = {
    "discount_factor": 0.75,          # γ — importance of future rewards
    "batch_size": 100,                # Samples per training step
    "replay_buffer_size": 50_000,     # Max experiences stored
    "learning_rate": 0.001,           # Adam optimizer lr
    "target_update_freq": 10,         # Steps between target network updates

    # Epsilon-greedy exploration
    "epsilon_start": 1.0,             # Start: 100% random actions
    "epsilon_end": 0.01,              # End: 1% random actions
    "epsilon_decay": 0.995,           # Decay per episode

    # Training
    "num_episodes": 200,              # Total training episodes
    "max_steps_per_episode": 100,     # Steps per episode
    "warmup_steps": 1000,             # Steps before training starts (fill buffer)
}

# ──────────────────────────────────────────────
# REWARD FUNCTION
# ──────────────────────────────────────────────
REWARD = {
    "smc_weight_query1": -1,          # x for Query 1 (fairness)
    "smc_weight_query2": +1,          # x for Query 2 (until operator)
}

# ──────────────────────────────────────────────
# EMERGENCY VEHICLE PRIORITY (EVP)
# ──────────────────────────────────────────────
EVP = {
    "detection_range_m": 150,         # metres — how close an EV must be to trigger priority
    "weight": 5.0,                    # EV waiting time multiplier in reward (vs 1.0 for car)
    # EV types must match vType ids in the .rou.xml files exactly
    "vehicle_types": {"ambulance", "firetruck", "police"},
}

# ──────────────────────────────────────────────
# SMC (Statistical Model Checking) PARAMETERS
# ──────────────────────────────────────────────
SMC = {
    "green_time_threshold": 30,       # seconds — Query 1 threshold
    "vehicle_diff_threshold": 5,      # vehicles — Query 2 threshold
    "num_simulations": 1000,          # runs for probability estimation
    "confidence_level": 0.95,
}

# ──────────────────────────────────────────────
# FILE PATHS
# ──────────────────────────────────────────────
PATHS = {
    "models_dir": "models/",
    "results_dir": "results/",
    "data_synthetic": "data/synthetic/",
    "sumo_configs": "sumo_configs/",

    # Saved model names
    "single_rl_low":         "models/single_rl_low.pth",
    "single_rl_high":        "models/single_rl_high.pth",
    "decentralized_rl_low":  "models/decentralized_rl_low.pth",
    "decentralized_rl_high": "models/decentralized_rl_high.pth",

    # SUMO (Phase 2)
    "sumo_binary":    "sumo",         # or full path e.g. C:/Program Files/Eclipse/Sumo/bin/sumo

    # Grid — TRAINING configs (use your verified files; NEVER auto-generate)
    "grid_config_low":  "sumo_configs/grid/grid_low.sumocfg",
    "grid_config_high": "sumo_configs/grid/grid_high.sumocfg",

    # TEST configs (different seed = different traffic pattern, same network)
    "grid_config_test_low":  "sumo_configs/grid/grid_low_test.sumocfg",
    "grid_config_test_high": "sumo_configs/grid/grid_high_test.sumocfg",

    
}
RANDOM_SEED_TEST = 99  # Different seed for test scenarios (to ensure different traffic patterns)

# ──────────────────────────────────────────────
# DISPLAY / LOGGING
# ──────────────────────────────────────────────
LOG = {
    "print_every_n_episodes": 10,     # Print training progress every N episodes
    "save_every_n_episodes": 50,      # Save model checkpoint every N episodes
    "use_tensorboard": False,         # Set True if you want TensorBoard graphs
}