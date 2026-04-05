"""
====================================================================
step2_dqn_agent.py — DQN Agent
====================================================================
Implements the Deep Q-Network agent from the paper.


  - 4 hidden layers × 400 neurons each
  - ReLU activation
  - Adam optimizer, lr=0.001
  - Batch size=100, Replay buffer=50,000
  - Discount factor γ=0.75
====================================================================
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RANDOM_SEED, NETWORK, DQN

# Fix seeds for reproducibility
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# ──────────────────────────────────────────────
# NEURAL NETWORK
# ──────────────────────────────────────────────
class QNetwork(nn.Module):
    """
    Deep Q-Network: maps state → Q-values for each action.

    Architecture :
      Input(20) → Linear(400) → ReLU
               → Linear(400) → ReLU
               → Linear(400) → ReLU
               → Linear(400) → ReLU
               → Linear(num_actions)
    """

    def __init__(self, input_size, num_actions):
        super(QNetwork, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, NETWORK["hidden_size"]),
            nn.ReLU(),
            nn.Linear(NETWORK["hidden_size"], NETWORK["hidden_size"]),
            nn.ReLU(),
            nn.Linear(NETWORK["hidden_size"], NETWORK["hidden_size"]),
            nn.ReLU(),
            nn.Linear(NETWORK["hidden_size"], NETWORK["hidden_size"]),
            nn.ReLU(),
            nn.Linear(NETWORK["hidden_size"], num_actions),
        )

    def forward(self, x):
        return self.network(x)


# ──────────────────────────────────────────────
# REPLAY BUFFER
# ──────────────────────────────────────────────
class ReplayBuffer:
    """
    Experience Replay Buffer.
    Stores (state, action, reward, next_state, done) tuples.
    Randomly samples a batch for training → breaks correlation.
    replay buffer size = 50,000
    """

    def __init__(self, capacity=DQN["replay_buffer_size"]):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        """Add one experience to buffer."""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        """Randomly sample a batch of experiences."""
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.FloatTensor(np.array(states)),
            torch.LongTensor(actions),
            torch.FloatTensor(rewards),
            torch.FloatTensor(np.array(next_states)),
            torch.FloatTensor(dones),
        )

    def __len__(self):
        return len(self.buffer)

    def is_ready(self, batch_size):
        """True when buffer has enough samples to train."""
        return len(self.buffer) >= batch_size


# ──────────────────────────────────────────────
# DQN AGENT
# ──────────────────────────────────────────────
class DQNAgent:
    """
    Deep Q-Learning agent for one traffic intersection.

    Uses:
    - Online network: selects actions
    - Target network: stable Q-value targets (updated periodically)
    - Epsilon-greedy: balances exploration vs exploitation
    - Experience replay: learns from past experiences
      Q(s,a) ← Q(s,a) + α[r + γ·max Q(s',a') - Q(s,a)]
    """

    def __init__(self, intersection_id, num_actions,
                 state_size=NETWORK["input_size"]):
        self.id = intersection_id
        self.num_actions = num_actions
        self.state_size = state_size

        # Device
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Networks
        self.online_net = QNetwork(state_size, num_actions).to(self.device)
        self.target_net = QNetwork(state_size, num_actions).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()   # target net is never trained directly

        # Optimizer
        self.optimizer = optim.Adam(
            self.online_net.parameters(),
            lr=DQN["learning_rate"]
        )

        # Loss function
        self.loss_fn = nn.MSELoss()

        # Replay buffer
        self.replay_buffer = ReplayBuffer(DQN["replay_buffer_size"])

        # Epsilon-greedy
        self.epsilon = DQN["epsilon_start"]
        self.epsilon_min = DQN["epsilon_end"]
        self.epsilon_decay = DQN["epsilon_decay"]

        # Training counter
        self.train_step_count = 0
        self.episode_losses = []

    def select_action(self, state):
        """
        Epsilon-greedy action selection.
        - With probability ε: random action (exploration)
        - With probability 1-ε: best known action (exploitation)
        """
        if random.random() < self.epsilon:
            return random.randint(0, self.num_actions - 1)

        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.online_net(state_tensor)
            return q_values.argmax(dim=1).item()

    def store_experience(self, state, action, reward, next_state, done):
        """Save one (s, a, r, s', done) tuple to replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)

    def train(self):
        """
        Sample a batch from replay buffer and update Q-network.

        Q-learning update 
          Q(s,a) ← Q(s,a) + α[r + γ·max_a' Q(s',a') - Q(s,a)]

        In DQN this becomes minimizing:
          Loss = (r + γ·max_a' Q_target(s',a') - Q_online(s,a))²
        """
        if not self.replay_buffer.is_ready(DQN["batch_size"]):
            return None   # not enough data yet

        # Sample batch
        states, actions, rewards, next_states, dones = \
            self.replay_buffer.sample(DQN["batch_size"])

        states      = states.to(self.device)
        actions     = actions.to(self.device)
        rewards     = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones       = dones.to(self.device)

        # Current Q-values: Q(s, a) for the actions actually taken
        current_q = self.online_net(states).gather(
            1, actions.unsqueeze(1)
        ).squeeze(1)

        # Target Q-values: r + γ · max_a' Q_target(s', a')
        with torch.no_grad():
            next_q = self.target_net(next_states).max(dim=1)[0]
            target_q = rewards + DQN["discount_factor"] * next_q * (1 - dones)

        # Compute loss and backprop
        loss = self.loss_fn(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.train_step_count += 1
        loss_val = loss.item()
        self.episode_losses.append(loss_val)

        # Periodically update target network
        if self.train_step_count % DQN["target_update_freq"] == 0:
            self._update_target_network()

        return loss_val

    def _update_target_network(self):
        """Copy online network weights to target network."""
        self.target_net.load_state_dict(self.online_net.state_dict())

    def decay_epsilon(self):
        """Reduce exploration rate after each episode."""
        self.epsilon = max(self.epsilon_min,
                           self.epsilon * self.epsilon_decay)

    def get_avg_loss(self):
        """Average loss for this episode."""
        if not self.episode_losses:
            return 0.0
        avg = np.mean(self.episode_losses)
        self.episode_losses = []   # reset for next episode
        return avg

    def save(self, path):
        """Save model weights to file."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "online_net": self.online_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer":  self.optimizer.state_dict(),
            "epsilon":    self.epsilon,
            "train_step": self.train_step_count,
        }, path)
        print(f"  [Agent {self.id}] Model saved → {path}")

    def load(self, path):
        """Load model weights from file."""
        checkpoint = torch.load(path, map_location=self.device)
        self.online_net.load_state_dict(checkpoint["online_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.epsilon = checkpoint["epsilon"]
        self.train_step_count = checkpoint["train_step"]
        print(f"  [Agent {self.id}] Model loaded ← {path}")

    def summary(self):
        """Print network architecture summary."""
        total_params = sum(p.numel() for p in self.online_net.parameters())
        print(f"\n  DQN Agent [{self.id}]")
        print(f"  ├── State size   : {self.state_size}")
        print(f"  ├── Num actions  : {self.num_actions}")
        print(f"  ├── Hidden layers: {NETWORK['hidden_layers']} × "
              f"{NETWORK['hidden_size']} neurons")
        print(f"  ├── Total params : {total_params:,}")
        print(f"  ├── Device       : {self.device}")
        print(f"  └── Epsilon      : {self.epsilon:.4f}")


# ──────────────────────────────────────────────
# VERIFICATION TEST
# ──────────────────────────────────────────────
def run_verification_test():
    """
    Tests the DQN agent in isolation (no full environment needed).
    Checks: network creation, action selection, training step.
    """
    print("\n" + "=" * 60)
    print("  STEP 2 VERIFICATION — DQN Agent")
    print("=" * 60)

    # ── Test 1: Create agents for all 6 intersections ──────
    print("\n[TEST 1] Create one agent per intersection")
    from config import GRID
    agents = {}
    for inter_id, cfg in GRID["intersections"].items():
        agents[inter_id] = DQNAgent(
            intersection_id=inter_id,
            num_actions=cfg["num_phases"]
        )
        agents[inter_id].summary()

    # ── Test 2: Action selection ────────────────────────────
    print("\n[TEST 2] Action selection")
    dummy_state = np.zeros(20, dtype=np.float32)
    dummy_state[0] = 5.0   # 5 vehicles waiting in lane 0
    for inter_id, agent in agents.items():
        action = agent.select_action(dummy_state)
        valid = 0 <= action < GRID["intersections"][inter_id]["num_phases"]
        print(f"  Agent {inter_id}: action={action}  "
              f"(valid 0-{GRID['intersections'][inter_id]['num_phases']-1}): "
              f"{'✓' if valid else '✗'}")

    # ── Test 3: Store experiences and train ─────────────────
    print("\n[TEST 3] Replay buffer + training step")
    agent = agents[0]

    # Fill buffer with dummy data
    for _ in range(DQN["batch_size"] + 10):
        s  = np.random.rand(20).astype(np.float32)
        a  = random.randint(0, 3)
        r  = random.uniform(-5, 5)
        ns = np.random.rand(20).astype(np.float32)
        d  = 0
        agent.store_experience(s, a, r, ns, d)

    print(f"  Buffer size: {len(agent.replay_buffer)} "
          f"(need ≥ {DQN['batch_size']})")
    loss = agent.train()
    print(f"  Training loss: {loss:.6f}  {'✓ trained' if loss is not None else '✗ not trained'}")

    # ── Test 4: Epsilon decay ───────────────────────────────
    print("\n[TEST 4] Epsilon decay over 5 episodes")
    agent2 = DQNAgent(intersection_id=99, num_actions=4)
    print(f"  Start epsilon: {agent2.epsilon:.4f}")
    for _ in range(5):
        agent2.decay_epsilon()
    print(f"  After 5 decays: {agent2.epsilon:.4f}  "
          f"(should be < {DQN['epsilon_start']})")

    # ── Test 5: Save and Load ───────────────────────────────
    print("\n[TEST 5] Save and load model")
    save_path = "models/test_agent.pth"
    os.makedirs("models", exist_ok=True)
    agent.save(save_path)
    agent.load(save_path)
    print("  Save/load: ✓")

    print("\n" + "=" * 60)
    print("  ALL TESTS DONE — DQN Agent ready for Step 3 (Training)")
    print("=" * 60)


if __name__ == "__main__":
    run_verification_test()