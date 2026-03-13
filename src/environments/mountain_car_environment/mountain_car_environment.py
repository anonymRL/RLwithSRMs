import os
import sys
import gymnasium as gym

from typing import Optional

directory_path = os.path.dirname(os.path.abspath(__file__))

while os.path.basename(directory_path) != "src":
    directory_path = os.path.dirname(directory_path)
if directory_path not in sys.path:
    sys.path.append(directory_path)

from environments.mountain_car_environment.mountain_car import MountainCarEnv


class Mountain_Car_Env(gym.Env):
    def __init__(self, with_visualizer=True):
        self.render_mode = "human" if with_visualizer else None

        self.env: MountainCarEnv = MountainCarEnv(self.render_mode)
        self.max_position = self.env.max_position
        self.min_position = self.env.min_position
        self.max_speed = self.env.max_speed
        self.observation_space = self.env.observation_space

    def render(self):
        return
        self.env.render_mode = "human"
        self.env.render()
        self.env.render_mode = self.render_mode

    def step(self, action):
        for _ in range(4):
            return_value = self.env.step(action)
        return return_value

    def close(self):
        self.env.close()

    def reset(self,
              *,
              seed: Optional[int] = None,
              options: Optional[dict] = None, ):
        obs = self.env.reset()
        return obs
