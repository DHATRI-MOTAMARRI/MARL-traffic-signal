import gymnasium as gym
from gymnasium import spaces
import numpy as np
import sys, os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from phase1_no_sumo.step1_environment import TrafficGrid, FixedTimeController
from config import GRID


class TrafficSingleAgentEnv(gym.Env):

    def __init__(self, traffic_mode="low"):
        super().__init__()

        self.env = TrafficGrid(traffic_mode=traffic_mode)

        self.intersection_id = 0
        self.num_phases = GRID["intersections"][self.intersection_id]["num_phases"]

        self.fixed_controller = FixedTimeController()
        self.step_count = 0
        self.observation_space = spaces.Box(
            low=0,
            high=100,
            shape=(20,),
            dtype=np.float32
        )

        self.action_space = spaces.Discrete(self.num_phases)

    def reset(self, seed=None, options=None):
        states = self.env.reset()
        self.step_count = 0
        return np.array(states[self.intersection_id], dtype=np.float32), {}

    def step(self, action):

        actions = {}

        for i in range(6):

            num_phases = GRID["intersections"][i]["num_phases"]

            if i == self.intersection_id:
                actions[i] = int(action)

            else:
                state = self.env.intersections[i].get_state()

                actions[i] = self.fixed_controller.select_action(
                    i,
                    state,
                    self.step_count,
                    num_phases
                )

        next_states, rewards, done, info = self.env.step(actions)

        self.step_count += 1

        obs = np.array(next_states[self.intersection_id], dtype=np.float32)
        reward = rewards[self.intersection_id]

        terminated = done
        truncated = False

        return obs, reward, terminated, truncated, info