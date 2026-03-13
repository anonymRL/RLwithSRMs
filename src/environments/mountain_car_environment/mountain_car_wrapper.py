import gymnasium as gym
import numpy as np

from gymnasium import spaces
from gymnasium.spaces import Discrete


class MountainCarWrapper(gym.Env):
    def __init__(self, env, reward_machine):
        self.env = env
        self.M, self.N = np.abs(self.env.max_position) + np.abs(self.env.min_position), np.abs(2 * self.env.max_speed)
        self.max_values = [self.env.max_position-0.3, self.env.max_speed]
        self.min_values = [self.env.min_position+0.3, -self.env.max_speed]

        """
        - 0: Accelerate to the left
        - 1: Don't accelerate
        - 2: Accelerate to the right
        """
        self.action_space: Discrete = spaces.Discrete(3)
        self.observation_space = self.env.observation_space
        self.reward_machine = reward_machine
        self.needs_reset = True

    def step(self, action):
        assert self.needs_reset == False
        obs, _, _, _, _ = self.env.step(action)
        obs = obs.astype(float)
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
        obs, _ = self.env.reset()
        obs = obs.astype(float)
        self.reward_machine.reset()
        return obs, {}

    def show(self):
        self.env.render()

    def __reward(self, obs):
        return self.reward_machine(obs)
