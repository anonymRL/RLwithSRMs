import random
import numpy as np
import os
import sys

directory_path = os.path.dirname(os.path.abspath(__file__))

while os.path.basename(directory_path) != "src":
    directory_path = os.path.dirname(directory_path)
if directory_path not in sys.path:
    sys.path.append(directory_path)

from matplotlib import pyplot as plt
from environments.grid_worlds.office_environment.office_world_15x11_thick_walls.continuous.env_continuous import \
    OfficeWorld15x11ThickWallsVisualizer
from environments.grid_worlds.actions_enum import Actions
from math import floor


class OfficeWorld15x11ThickWallsContinuousWithLabelingFunction:

    def __init__(self, with_visualizer=True, with_slip_prob=True):
        self.agent = (0.5, 0.5)
        self._load_map()
        self.map_height, self.map_width = 11, 15
        self.max_values = [self.map_width - 0.01, self.map_height - 0.01]
        self._visualizer = OfficeWorld15x11ThickWallsVisualizer(15, 11, 3) if with_visualizer else None
        self.propositional_symbols = ["A", "B", "C", "D", "E", "F"]
        self._with_slip_prob = with_slip_prob

    def reset(self):
        self.agent = (0.5, 0.5)
        self.show()

    def execute_action(self, action):
        x, y = self.agent
        self.agent = self._get_new_position(x, y, action)

    def get_propositional_symbols(self, position: [int, int]):
        propositional_symbols = self.propositional_symbols
        propositional_symbols_mapping = dict()
        for symbol in propositional_symbols:
            if position in self.objects and symbol in self.objects[position]:
                propositional_symbols_mapping[symbol] = True
            else:
                propositional_symbols_mapping[symbol] = False

        return propositional_symbols_mapping

    def _get_new_position(self, x, y, action):
        action = Actions(action)
        # import: action_step_value must be in range [0,1), reason: in other case it could be problematic with cavity walls
        action_step_value = ((random.random() * 2) - 1) * 0.04 + 0.95
        assert action_step_value >= 0 and action_step_value < 1

        # calculate new position based on action
        if action == Actions.up: y = self.calculate_y_up(x, y, action, action_step_value)
        if action == Actions.down: y = self.calculate_y_down(x, y, action, action_step_value)
        if action == Actions.left: x = self.calculate_x_left(x, y, action, action_step_value)
        if action == Actions.right: x = self.calculate_x_right(x, y, action, action_step_value)

        # additional GPS inaccuracy if desired
        if self._with_slip_prob and random.random() < 0.1:
            if random.random() < 0.5:
                action2 = Actions.up if action in [Actions.left, Actions.right] else Actions.left
            else:
                action2 = Actions.down if action in [Actions.left, Actions.right] else Actions.right

            if action2 == Actions.up: y = self.calculate_y_up(x, y, action2, action_step_value)
            if action2 == Actions.down: y = self.calculate_y_down(x, y, action2, action_step_value)
            if action2 == Actions.left: x = self.calculate_x_left(x, y, action2, action_step_value)
            if action2 == Actions.right: x = self.calculate_x_right(x, y, action2, action_step_value)

        return x, y

    def calculate_y_up(self, x, y, a, action_step_value):
        if (floor(x), floor(y), a) in self.forbidden_transitions:
            if floor(y) == floor(y + action_step_value):
                return y + action_step_value
            return floor(y) + 0.99
        if action_step_value < 1:
            return y + action_step_value
        if (floor(x), floor(y + 1), a) in self.forbidden_transitions:
            if floor(y + 1) == floor(y + 1 + action_step_value):
                return y + action_step_value
            return floor(y + 1) + 0.99
        return y + action_step_value

    def calculate_y_down(self, x, y, a, action_step_value):
        if (floor(x), floor(y), a) in self.forbidden_transitions:
            if floor(y) == floor(y - action_step_value):
                return y - action_step_value
            return floor(y)
        if action_step_value < 1:
            return y - action_step_value
        if (floor(x), floor(y - 1), a) in self.forbidden_transitions:
            if floor(y - 1) == floor(y - 1 - action_step_value):
                return y - action_step_value
            return floor(y - 1)
        return y - action_step_value

    def calculate_x_left(self, x, y, a, action_step_value):
        if (floor(x), floor(y), a) in self.forbidden_transitions:
            if floor(x) == floor(x - action_step_value):
                return x - action_step_value
            return floor(x)
        if action_step_value < 1:
            return x - action_step_value
        if (floor(x - 1), floor(y), a) in self.forbidden_transitions:
            if floor(x - 1) == floor(x - 1 - action_step_value):
                return x - action_step_value
            return floor(x - 1)
        return x - action_step_value

    def calculate_x_right(self, x, y, a, action_step_value):
        if (floor(x), floor(y), a) in self.forbidden_transitions:
            if floor(x) == floor(x + action_step_value):
                return x + action_step_value
            return floor(x) + 0.99
        if action_step_value < 1:
            return x + action_step_value
        if (floor(x + 1), floor(y), a) in self.forbidden_transitions:
            if floor(x + 1) == floor(x + 1 + action_step_value):
                return x + action_step_value
            return floor(x + 1) + 0.99
        return x + action_step_value

    def get_features(self):
        x, y = self.agent
        propositional_symbols = self.get_propositional_symbols((int(x), int(y)))
        return np.array([x, y]), propositional_symbols

    def show(self):
        if self._visualizer is None:
            return
        self._visualizer.update(list(np.array(self.agent)))

    def _load_map(self):
        # Creating the map
        self.objects = {}
        self.objects[(0, 0)] = ["A"]
        self.objects[(14, 0)] = ["B"]
        self.objects[(14, 10)] = ["C"]
        self.objects[(0, 10)] = ["D"]
        self.objects[(5, 5)] = ["E"]
        self.objects[(9, 5)] = ["F"]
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
