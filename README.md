# Multi Agent Reinforcement Learning for Traffic Signal Optimization with Emergency Vehicle Priority in Smart CIties
A complete pipeline for adaptive traffic signal control using Deep Q-Network (DQN) and PPO agents, Safety-aware RL via Statistical Model Checking (SMC), Emergency Vehicle Priority (EVP), and microscopic simulation with SUMO.

Project Overview
This project implements advanced Reinforcement Learning algorithms for adaptive traffic signal control across a 2×3 grid of intersections. The codebase provides a complete pipeline — from a lightweight custom Gym environment for rapid prototyping, through to a full SUMO (Simulation of Urban MObility) microscopic simulation for realistic evaluation.
The system supports both single-agent and decentralized multi-agent RL, safety constraint checking via SMC, and Emergency Vehicle Priority override logic.

Key Contributions

Single-agent and multi-agent RL baselines — DQN and PPO controllers evaluated under low (500 veh/hr) and high (1000 veh/hr) traffic demand.
Decentralized architecture — Each intersection runs its own DQN agent; agents share neighbor phase information without centralized coordination.
Safety-aware RL via SMC — Statistical Model Checking (MultiVeStA-style) queries are used to evaluate fairness and liveness properties, and their outputs are fed back into the reward function.
Emergency Vehicle Priority (EVP) — Dedicated override mechanism ensures emergency vehicles (ambulances, firetrucks, police) receive immediate green phases, with weighted reward shaping to penalise EV waiting time 5× more than regular vehicles.
SUMO microscopic simulation — Phase 2 runs all controllers (Fixed-Time, Actuated, Single-RL, Decentralized-RL) inside SUMO for realistic vehicle dynamics, including Weibull-distributed inter-arrival times.
Full evaluation pipeline — Reproducible test-seed evaluation, EVP impact measurement, and paper figure generation.


Project Structure
traffic_rl_project/
├── README.md
├── config.py                        # Central configuration — all hyperparameters live here
├── requirements.txt
│
├── phase1_no_sumo/                  # Phase 1: Lightweight Gym-based simulation
│   ├── step1_environment.py         # Custom TrafficGrid Gym environment
│   ├── step2_dqn_agent.py           # DQN agent (replay buffer, target network, ε-greedy)
│   ├── step3_single_agent_train.py  # Single-agent DQN training loop
│   ├── step4_multi_agent_train.py   # Decentralized multi-agent training loop
│   ├── step5_smc_queries.py         # SMC safety queries + SMC-enhanced reward
│   ├── step6_analysis.py            # Comparative analysis and result tables
│   ├── ppo/
│   │   ├── gym_env_wrapper.py       # Gym wrapper for PPO compatibility
│   │   ├── train_ppo_agent.py       # PPO training script
│   │   └── evaluate_ppo.py          # PPO evaluation
│   └── results/                     # Saved figures and result JSONs
│
├── phase2_sumo/                     # Phase 2: SUMO microscopic simulation
│   ├── step7_sumo_env.py            # SumoTrafficEnv — TraCI wrapper with EVP logic
│   ├── step8_sumo_train_grid.py     # Train DQN agents on the SUMO 2×3 grid
│   ├── step9_evp_evaluation.py      # EVP impact evaluation (enabled vs disabled)
│   ├── step10_paper_figures.py      # Reproduce all paper figures
│   ├── demo_dashboard.py            # Live interactive dashboard
│   ├── demo_eval_gui.py             # Interactive evaluation GUI
│   ├── eval_table1_test_seed.py     # Table 1 evaluation (held-out test seed)
│   ├── generate_test_routes.py      # Generate test-seed SUMO route files
│   ├── sumo_configs/
│   │   └── grid/
│   │       ├── grid.net.xml
│   │       ├── grid_low.rou.xml / grid_high.rou.xml
│   │       ├── grid_low.sumocfg / grid_high.sumocfg
│   │       ├── grid_low_test.sumocfg / grid_high_test.sumocfg
│   │       └── gui-settings.xml
│   ├── models/                      # Trained SUMO models (.pth checkpoints)
│   └── results/                     # EVP results, paper figures, evaluation JSONs
│
└── models/                          # Phase 1 trained models
    ├── single_rl_low.pth
    ├── single_rl_high.pth
    ├── decentralized_rl_low.pth
    └── decentralized_rl_high.pth

Quick Start
1. Install dependencies
bashpython -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
2. (Phase 2 only) Install SUMO
Download and install SUMO from https://sumo.dlr.de/docs/Downloads.php, then set SUMO_HOME and update PATHS["sumo_binary"] in config.py if needed.

Phase 1 — Gym-Based Simulation
Phase 1 uses a custom lightweight Python environment (TrafficGrid) that simulates a 2×3 grid of intersections without SUMO. This is ideal for rapid algorithm development and hyperparameter tuning.
Grid layout
TL0 (3-leg) --- TL1 (3-leg) --- TL2 (3-leg)
     |                |                |
TL3 (4-leg) --- TL4 (4-leg) --- TL5 (4-leg)

Top row intersections (TL0–TL2): 3-legged, 4 signal phases
Bottom row intersections (TL3–TL5): 4-legged, 5 signal phases
TL1 and TL4 are non-bordered agents (connected to 2 neighbours on the arterial); the rest are bordered (1 neighbour only)

Run Phase 1
bash# Train single-agent DQN (low and high traffic modes)
python phase1_no_sumo/step3_single_agent_train.py

# Train decentralized multi-agent DQN
python phase1_no_sumo/step4_multi_agent_train.py

# Run SMC safety analysis + SMC-enhanced reward training
python phase1_no_sumo/step5_smc_queries.py

# Comparative analysis (Fixed-Time vs RL vs SMC-RL)
python phase1_no_sumo/step6_analysis.py

# Train PPO agent
python phase1_no_sumo/ppo/train_ppo_agent.py

# Evaluate PPO agent
python phase1_no_sumo/ppo/evaluate_ppo.py

Phase 2 — SUMO Integration
Phase 2 runs all controllers inside SUMO for full microscopic simulation. Traffic demand follows a Weibull distribution (shape k=1.5) at 500 veh/hr (low) and 1000 veh/hr (high). Training and evaluation use different random seeds to prevent overfitting to a specific traffic pattern.
Run Phase 2
bash# Step 1 — Verify SUMO installation and network files
python phase2_sumo/step7_sumo_env.py
# Expect: "STEP 7 COMPLETE — SUMO ready for step 8"

# Step 2 — Train DQN agents in the SUMO grid
python phase2_sumo/step8_sumo_train_grid.py

# Step 3 — Evaluate EVP impact (EVP enabled vs disabled)
python phase2_sumo/step9_evp_evaluation.py

# Step 4 — Reproduce paper figures
python phase2_sumo/step10_paper_figures.py

# Step 5 — Evaluate on held-out test seed (Table 1)
python phase2_sumo/eval_table1_test_seed.py

Emergency Vehicle Priority (EVP)
EVP is a dedicated override mechanism that ensures emergency vehicles — ambulances, firetrucks, and police vehicles — receive unconditional green phases when approaching an intersection.
How EVP works
ComponentDetailDetection range150 m — if an EV is within this radius, EVP activatesAction overrideThe RL agent's chosen action is replaced with the green phase that serves the EV's approach laneState flagstate[19] = 1.0 when an EV is within range; 0.0 otherwiseReward weightingEV waiting time is penalised 5× more than regular vehicle waiting time in the reward functionEVP disabled modeNo override, no flag, EV weight = 1.0 — used as a baseline in step9_evp_evaluation.py
EVP evaluation (step9_evp_evaluation.py)
This script runs every controller (Fixed-Time, Actuated, Single-RL, Decentralized-RL) under both EVP enabled and EVP disabled conditions and reports:

ev_avg_wt — average EV waiting time per step
ev_max_wt — worst-case EV waiting time observed
ev_cleared_fast — fraction of steps where the EVP override fired
reg_avg_wt — average regular vehicle waiting time (to check for side-effects)
total_wt — overall network waiting time (matches Table 1 metric)

Results are saved to results/evp_results_low.json and results/evp_results_high.json.
EVP configuration (config.py)
pythonEVP = {
    "detection_range_m": 150,          # metres — proximity trigger
    "weight": 5.0,                     # EV waiting time multiplier in reward
    "vehicle_types": {"ambulance", "firetruck", "police"},
}

Note: vehicle_types entries must match the vType IDs in your .rou.xml files exactly.


Safety via Statistical Model Checking (SMC)
SMC queries (inspired by MultiVeStA) run 1000 Monte Carlo simulations to estimate the probability that the trained policy satisfies two safety properties:
QueryPropertyMeaningQuery 1Fairness / LivenessProbability that a phase holds green for > 30 s while vehicles are waiting in other directionsQuery 2Grouping PotentialProbability that the current phase is prolonged when the vehicle difference across directions exceeds 5
The query outputs are fed back into the reward as:
reward = base_reward  +  (−1) × P(Query 1)  +  (+1) × P(Query 2)
This penalises unfair green-time hoarding and rewards smart phase extension.
SMC configuration
pythonSMC = {
    "green_time_threshold": 30,    # seconds — Query 1 threshold
    "vehicle_diff_threshold": 5,   # vehicles — Query 2 threshold
    "num_simulations": 1000,       # Monte Carlo runs
    "confidence_level": 0.95,
}

Network Architecture
Each DQN agent uses a fully-connected network:
ParameterValueInput size20 (state vector)Hidden layers4Neurons per layer400ActivationReLUOptimizerAdam (lr = 0.001)Output4 actions (3-legged) or 5 actions (4-legged)
State vector (20 elements)

Slots 0–18: vehicle counts across up to 5 controlled lanes — [waiting_100m, arriving_100m, waiting_400m, arriving_400m] per lane, plus one-hot current phase, neighbour phase, and elapsed time
Slot 19: EVP binary flag — 1.0 if an emergency vehicle is within 150 m, otherwise 0.0

DQN hyperparameters
pythonDQN = {
    "discount_factor": 0.75,
    "batch_size": 100,
    "replay_buffer_size": 50_000,
    "learning_rate": 0.001,
    "target_update_freq": 10,
    "epsilon_start": 1.0,
    "epsilon_end": 0.01,
    "epsilon_decay": 0.995,
    "num_episodes": 200,
    "max_steps_per_episode": 100,
    "warmup_steps": 1000,
}

Configuration
All parameters are centralised in config.py. Key sections:
SectionWhat it controlsTRAFFICWeibull arrival distribution (low: 500 veh/hr, high: 1000 veh/hr)GRID2×3 intersection layout, neighbour connections, agent typesSIGNALMin green/yellow times, observation radii (100 m near, 400 m far)STATEState vector size and slot descriptionsNETWORKDQN layer sizes and activationDQNAll Q-learning hyperparametersEVPDetection range, reward weight, vehicle type IDsSMCQuery thresholds, simulation count, confidence levelPATHSModel checkpoints, SUMO config files, results directoriesLOGPrint/save frequency, TensorBoard toggle
Training uses RANDOM_SEED = 42; held-out test evaluation uses RANDOM_SEED_TEST = 99.

Demos and Visualization
bash# Interactive evaluation GUI (select controller, run episode, view metrics)
python phase2_sumo/demo_eval_gui.py

# Live dashboard (real-time waiting time, queue length, EVP events)
python phase2_sumo/demo_dashboard.py

Results and Evaluation
ScriptOutputstep6_analysis.pyPhase 1 comparison table (Fixed-Time vs Single-RL vs Decentralized-RL vs SMC-RL)eval_table1_test_seed.pyTable 1 — waiting time and queue length on held-out test seedstep9_evp_evaluation.pyEVP impact table — EV avg/max waiting time, clearance ratestep10_paper_figures.pyAll paper figures (reward curves, waiting time bars, EVP comparison)
All results are saved under results/ as JSON files and PNG figures.