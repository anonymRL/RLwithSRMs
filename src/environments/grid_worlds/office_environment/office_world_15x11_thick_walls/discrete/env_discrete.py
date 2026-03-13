import numpy as np
import os
import random
import sys

directory_path = os.path.dirname(os.path.abspath(__file__))

while os.path.basename(directory_path) != "src":
    directory_path = os.path.dirname(directory_path)
if directory_path not in sys.path:
    sys.path.append(directory_path)

from environments.grid_worlds.actions_enum import Actions
from environments.grid_worlds.office_environment.office_world_15x11_thick_walls.discrete.env_discrete_visualizer import \
    GridWorld15x11DiscreteVisualizer


class OfficeWorld15x11ThickWallsDiscrete:

    def __init__(self, with_visualizer=True, with_slip_prob=True):
        self.agent = (0, 0)
        self._load_map()
        self.map_height, self.map_width = 11, 15
        self.max_values = [self.map_width - 1, self.map_height - 1]
        self._visualizer = GridWorld15x11DiscreteVisualizer() if with_visualizer else None
        self._with_slip_prob = with_slip_prob

    def reset(self):
        self.agent = (0, 0)
        self.show()

    def execute_action(self, action):
        x, y = self.agent
        self.agent = self._get_new_position(x, y, action)

    def _get_new_position(self, x, y, action):
        action = Actions(action)

        # calculate new position based on action
        if (x, y, action) not in self.forbidden_transitions:
            if action == Actions.up: y += 1
            if action == Actions.down: y -= 1
            if action == Actions.left: x -= 1
            if action == Actions.right: x += 1

        # additional GPS inaccuracy if desired
        if self._with_slip_prob and random.random() < 0.1:
            if random.random() < 0.5:
                action2 = Actions.up if action in [Actions.left, Actions.right] else Actions.left
            else:
                action2 = Actions.down if action in [Actions.left, Actions.right] else Actions.right

            if (x, y, action2) not in self.forbidden_transitions:
                if action2 == Actions.up: y += 1
                if action2 == Actions.down: y -= 1
                if action2 == Actions.left: x -= 1
                if action2 == Actions.right: x += 1

        return x, y

    def get_features(self):
        x, y = self.agent
        return np.array([x, y])

    def show(self):
        if self._visualizer is None:
            return
        self._visualizer.update(list(self.agent))

    def _load_map(self):
        # Adding walls
        self.forbidden_transitions = set()
        # general grid
        for x in range(15):
            for y in [0, 4, 8]:
                self.forbidden_transitions.add((x, y, Actions.down))
                self.forbidden_transitions.add((x, y + 2, Actions.up))
        for y in range(11):
            for x in [0, 4, 8, 12]:
                self.forbidden_transitions.add((x, y, Actions.left))
                self.forbidden_transitions.add((x + 2, y, Actions.right))
        # adding 'doors'
        for y in [1, 9]:
            for x in [2, 6, 10]:
                self.forbidden_transitions.remove((x, y, Actions.right))
                self.forbidden_transitions.remove((x + 2, y, Actions.left))
        for x in [1, 5, 9, 13]:
            self.forbidden_transitions.remove((x, 6, Actions.up))
            self.forbidden_transitions.remove((x, 8, Actions.down))
        for x in [1, 13]:
            self.forbidden_transitions.remove((x, 2, Actions.up))
            self.forbidden_transitions.remove((x, 4, Actions.down))
        # close corridor walls
        for x in [3, 7, 11]:
            for y in [1, 9]:
                self.forbidden_transitions.add((x, y, Actions.up))
                self.forbidden_transitions.add((x, y, Actions.down))
        for x in [1, 13]:
            for y in [3, 7]:
                self.forbidden_transitions.add((x, y, Actions.left))
                self.forbidden_transitions.add((x, y, Actions.right))
        for x in [5, 9]:
            self.forbidden_transitions.add((x, 7, Actions.left))
            self.forbidden_transitions.add((x, 7, Actions.right))

        # Adding the agent
        self.actions = [Actions.up.value, Actions.right.value, Actions.down.value, Actions.left.value]