import gymnasium as gym
import numpy as np

from gymnasium import spaces
from gymnasium.spaces import Discrete


class GridEnv(gym.Env):
    def __init__(self, env, reward_machine):
        self.env = env
        self.N, self.M = self.env.map_height, self.env.map_width
        self.max_values = self.env.max_values
        self.min_values = [0.0, 0.0]
        self.action_space: Discrete = spaces.Discrete(4)  # up, right, down, left
        self.observation_space = spaces.Box(low=0, high=max([self.N, self.M]), shape=(2,), dtype=np.uint8)
        self.reward_machine = reward_machine
        self.needs_reset = True

    def step(self, action):
        assert self.needs_reset == False
        self.env.execute_action(action)
        obs = self.env.get_features()
        current_rm_state = self.reward_machine.current_state
        reward, done = self.reward_machine(obs)
        next_rm_state = self.reward_machine.current_state

        if current_rm_state != next_rm_state:
            print("Transitioning from state", current_rm_state, "to state", next_rm_state)
            self.show()

        if done:
            self.needs_reset = True
            print("Task completed!")

        info = {}
        return obs, reward, done, done, info

    def reset(self, **kwargs):
        self.needs_reset = False
        self.env.reset()
        self.reward_machine.reset()
        obs = self.env.get_features()
        return obs, {}

    def show(self):
        self.env.show()

    def __reward(self, obs):
        return self.reward_machine(obs)
