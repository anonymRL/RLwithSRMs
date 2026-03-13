import gymnasium as gym
import numpy as np

from gymnasium import spaces


class GridEnvWithRmState(gym.Env):
    def __init__(self, env, reward_machine):
        self.env = env
        self.N, self.M = self.env.map_height, self.env.map_width
        self.max_values = self.env.max_values
        self.min_values = [0.0,0.0]
        self.action_space = spaces.Discrete(4)  # up, right, down, left
        self.observation_space = spaces.Box(low=0, high=max([self.N, self.M]), shape=(3,), dtype=np.uint8)
        self.reward_machine = reward_machine

    def step(self, action):
        self.env.execute_action(action)
        obs = self.env.get_features().astype(float)
        current_rm_state =self.reward_machine.current_state
        reward, done = self.reward_machine(obs)
        next_rm_state = self.reward_machine.current_state

        if current_rm_state != next_rm_state:
            self.show()
            print("Transitioning from state", current_rm_state, "to state", next_rm_state)

        if done:
            print("Task completed!")

        info = {}
        obs = np.append(obs, float(int(next_rm_state)))
        return obs, reward, done, done, info

    def reset(self, **kwargs):
        self.env.reset()
        self.reward_machine.reset()
        obs = self.env.get_features().astype(np.float64)
        obs = np.append(obs, float(int(self.reward_machine.current_state)))
        return obs, {}

    def show(self):
        self.env.show()

    def __reward(self,obs):
        return self.reward_machine(obs)