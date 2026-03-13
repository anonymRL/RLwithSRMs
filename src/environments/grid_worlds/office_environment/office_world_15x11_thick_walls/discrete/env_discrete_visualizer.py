import os
import sys
import cv2
import matplotlib
import numpy as np

from matplotlib import pyplot as plt
from numpy import ndarray

directory_path = os.path.dirname(os.path.abspath(__file__))

while os.path.basename(directory_path) != "src":
    directory_path = os.path.dirname(directory_path)
if directory_path not in sys.path:
    sys.path.append(directory_path)

from environments.grid_worlds.colors import COLORS

#matplotlib.use('TkAgg')

GRID_FIELD_PIXEL_LENGTH = 100
AGENT_LENGTH = 60
AGENT_MARGIN = int((GRID_FIELD_PIXEL_LENGTH - AGENT_LENGTH) / 2)
SPACE_BETWEEN_FIELDS = 10

AGENT_COLOR = np.array(list(COLORS.PURPLE.value)) / 255
GRID_LINES_COLOR = np.array(list(COLORS.GRAY.value)) / 255

class GridWorld15x11DiscreteVisualizer:
    def __init__(self):
        self.width_number_of_grid_field: int = 15
        self.height_number_of_grid_field: int = 11
        self.room_size: int = 3
        self.door_size: int = 1
        self.picture: ndarray = self.initialize_picture()

        self.agent_position: [int, int] = [0, 0]

        self.old_values: ndarray = np.ones([AGENT_LENGTH, AGENT_LENGTH, 3]) * COLORS.WHITE.value

        start_x_position, end_x_position, start_y_position, end_y_position = self._current_agent_position_start_end_positions()
        self.picture[start_x_position: end_x_position, start_y_position: end_y_position, :] = AGENT_COLOR

        self.draw()

    def initialize_picture(self) -> ndarray:
        x_lines = self.height_number_of_grid_field + 1
        y_lines = self.width_number_of_grid_field + 1

        picture_pixel_width = self.width_number_of_grid_field * GRID_FIELD_PIXEL_LENGTH + y_lines * SPACE_BETWEEN_FIELDS
        picture_pixel_height = self.height_number_of_grid_field * GRID_FIELD_PIXEL_LENGTH + x_lines * SPACE_BETWEEN_FIELDS

        picture = np.ones([picture_pixel_width, picture_pixel_height, 3]) * COLORS.WHITE.value

        # gray grid
        # horizontal lines (x_lines)
        for line_number in range(x_lines):
            start_y_position = line_number * GRID_FIELD_PIXEL_LENGTH + line_number * SPACE_BETWEEN_FIELDS
            end_y_postion = start_y_position + SPACE_BETWEEN_FIELDS
            picture[:, start_y_position: end_y_postion, :] = GRID_LINES_COLOR

        # vertical lines (y_lines)
        for line_number in range(y_lines):
            start_x_position = line_number * GRID_FIELD_PIXEL_LENGTH + line_number * SPACE_BETWEEN_FIELDS
            end_x_position = start_x_position + SPACE_BETWEEN_FIELDS
            picture[start_x_position:end_x_position, :, :] = GRID_LINES_COLOR

        # black lines for room separation and game borders (without doors)
        # horizontal lines (x_lines)
        for line_number in range(x_lines):
            if line_number % self.room_size == 0:
                start_y_position = line_number * GRID_FIELD_PIXEL_LENGTH + line_number * SPACE_BETWEEN_FIELDS + (
                        line_number > 0) * (int(line_number / self.room_size) - 1) * (
                                           GRID_FIELD_PIXEL_LENGTH + SPACE_BETWEEN_FIELDS)
                end_y_postion = start_y_position + SPACE_BETWEEN_FIELDS
                picture[:, start_y_position: end_y_postion, :] = 0
                if line_number > 0:
                    start_y_position = line_number * GRID_FIELD_PIXEL_LENGTH + line_number * SPACE_BETWEEN_FIELDS + (
                            line_number > 0) * (int(line_number / self.room_size) - 1) * (
                                               GRID_FIELD_PIXEL_LENGTH + SPACE_BETWEEN_FIELDS) + GRID_FIELD_PIXEL_LENGTH + SPACE_BETWEEN_FIELDS
                    end_y_postion = start_y_position + SPACE_BETWEEN_FIELDS
                    picture[:, start_y_position: end_y_postion, :] = 0

        # vertical lines (y_lines)
        for line_number in range(y_lines):
            if line_number % self.room_size == 0:
                start_x_position = line_number * GRID_FIELD_PIXEL_LENGTH + line_number * SPACE_BETWEEN_FIELDS + (
                        line_number > 0) * (int(line_number / self.room_size) - 1) * (
                                           GRID_FIELD_PIXEL_LENGTH + SPACE_BETWEEN_FIELDS)
                end_x_position = start_x_position + SPACE_BETWEEN_FIELDS
                picture[start_x_position: end_x_position, :, :] = 0
                if line_number > 0:
                    if line_number % self.room_size == 0:
                        start_x_position = line_number * GRID_FIELD_PIXEL_LENGTH + line_number * SPACE_BETWEEN_FIELDS + (
                                line_number > 0) * (int(line_number / self.room_size) - 1) * (
                                                   GRID_FIELD_PIXEL_LENGTH + SPACE_BETWEEN_FIELDS) + GRID_FIELD_PIXEL_LENGTH + SPACE_BETWEEN_FIELDS
                        end_x_position = start_x_position + SPACE_BETWEEN_FIELDS
                        picture[start_x_position: end_x_position, :, :] = 0

        # 3 doors that connects top offices
        start_y_position = (2 * self.room_size + int(
            (self.room_size - self.door_size) / 2)) * GRID_FIELD_PIXEL_LENGTH + (2 * self.room_size + int(
            (self.room_size - self.door_size) / 2)) * SPACE_BETWEEN_FIELDS + SPACE_BETWEEN_FIELDS + 2 * (
                                   SPACE_BETWEEN_FIELDS + GRID_FIELD_PIXEL_LENGTH)
        end_y_postion = start_y_position + (
                self.door_size - 1) * SPACE_BETWEEN_FIELDS + self.door_size * GRID_FIELD_PIXEL_LENGTH

        start_x_position = 1 * self.room_size * GRID_FIELD_PIXEL_LENGTH + 1 * self.room_size * SPACE_BETWEEN_FIELDS
        end_x_position = start_x_position + SPACE_BETWEEN_FIELDS
        picture[start_x_position:end_x_position, start_y_position:end_y_postion, :] = GRID_LINES_COLOR

        start_x_position = 1 * self.room_size * GRID_FIELD_PIXEL_LENGTH + 1 * self.room_size * SPACE_BETWEEN_FIELDS + SPACE_BETWEEN_FIELDS + GRID_FIELD_PIXEL_LENGTH
        end_x_position = start_x_position + SPACE_BETWEEN_FIELDS
        picture[start_x_position:end_x_position, start_y_position:end_y_postion, :] = GRID_LINES_COLOR

        start_x_position = 2 * self.room_size * GRID_FIELD_PIXEL_LENGTH + 2 * self.room_size * SPACE_BETWEEN_FIELDS + SPACE_BETWEEN_FIELDS + GRID_FIELD_PIXEL_LENGTH
        end_x_position = start_x_position + SPACE_BETWEEN_FIELDS
        picture[start_x_position:end_x_position, start_y_position:end_y_postion, :] = GRID_LINES_COLOR

        start_x_position = 2 * self.room_size * GRID_FIELD_PIXEL_LENGTH + 2 * self.room_size * SPACE_BETWEEN_FIELDS + 2 * (
                SPACE_BETWEEN_FIELDS + GRID_FIELD_PIXEL_LENGTH)
        end_x_position = start_x_position + SPACE_BETWEEN_FIELDS
        picture[start_x_position:end_x_position, start_y_position:end_y_postion, :] = GRID_LINES_COLOR

        start_x_position = 3 * self.room_size * GRID_FIELD_PIXEL_LENGTH + 3 * self.room_size * SPACE_BETWEEN_FIELDS + 2 * (
                SPACE_BETWEEN_FIELDS + GRID_FIELD_PIXEL_LENGTH)
        end_x_position = start_x_position + SPACE_BETWEEN_FIELDS
        picture[start_x_position:end_x_position, start_y_position:end_y_postion, :] = GRID_LINES_COLOR

        start_x_position = 3 * self.room_size * GRID_FIELD_PIXEL_LENGTH + 3 * self.room_size * SPACE_BETWEEN_FIELDS + 3 * (
                SPACE_BETWEEN_FIELDS + GRID_FIELD_PIXEL_LENGTH)
        end_x_position = start_x_position + SPACE_BETWEEN_FIELDS
        picture[start_x_position:end_x_position, start_y_position:end_y_postion, :] = GRID_LINES_COLOR

        # 3 doors that connects bottom offices
        start_y_position = (0 * self.room_size + int(
            (self.room_size - self.door_size) / 2)) * GRID_FIELD_PIXEL_LENGTH + (0 * self.room_size + int(
            (self.room_size - self.door_size) / 2)) * SPACE_BETWEEN_FIELDS + SPACE_BETWEEN_FIELDS
        end_y_postion = start_y_position + (
                self.door_size - 1) * SPACE_BETWEEN_FIELDS + self.door_size * GRID_FIELD_PIXEL_LENGTH

        start_x_position = 1 * self.room_size * GRID_FIELD_PIXEL_LENGTH + 1 * self.room_size * SPACE_BETWEEN_FIELDS
        end_x_position = start_x_position + SPACE_BETWEEN_FIELDS
        picture[start_x_position: end_x_position, start_y_position:end_y_postion:] = GRID_LINES_COLOR

        start_x_position = 1 * self.room_size * GRID_FIELD_PIXEL_LENGTH + 1 * self.room_size * SPACE_BETWEEN_FIELDS + SPACE_BETWEEN_FIELDS + GRID_FIELD_PIXEL_LENGTH
        end_x_position = start_x_position + SPACE_BETWEEN_FIELDS
        picture[start_x_position: end_x_position, start_y_position:end_y_postion:] = GRID_LINES_COLOR

        start_x_position = 2 * self.room_size * GRID_FIELD_PIXEL_LENGTH + 2 * self.room_size * SPACE_BETWEEN_FIELDS + (
                SPACE_BETWEEN_FIELDS + GRID_FIELD_PIXEL_LENGTH)
        end_x_position = start_x_position + SPACE_BETWEEN_FIELDS
        picture[start_x_position:end_x_position, start_y_position:end_y_postion, :] = GRID_LINES_COLOR

        start_x_position = 2 * self.room_size * GRID_FIELD_PIXEL_LENGTH + 2 * self.room_size * SPACE_BETWEEN_FIELDS + 2 * (
                SPACE_BETWEEN_FIELDS + GRID_FIELD_PIXEL_LENGTH)
        end_x_position = start_x_position + SPACE_BETWEEN_FIELDS
        picture[start_x_position:end_x_position, start_y_position:end_y_postion, :] = GRID_LINES_COLOR

        start_x_position = 3 * self.room_size * GRID_FIELD_PIXEL_LENGTH + 3 * self.room_size * SPACE_BETWEEN_FIELDS + 2 * (
                SPACE_BETWEEN_FIELDS + GRID_FIELD_PIXEL_LENGTH)
        end_x_position = start_x_position + SPACE_BETWEEN_FIELDS
        picture[start_x_position:end_x_position, start_y_position:end_y_postion:] = GRID_LINES_COLOR

        start_x_position = 3 * self.room_size * GRID_FIELD_PIXEL_LENGTH + 3 * self.room_size * SPACE_BETWEEN_FIELDS + 3 * (
                SPACE_BETWEEN_FIELDS + GRID_FIELD_PIXEL_LENGTH)
        end_x_position = start_x_position + SPACE_BETWEEN_FIELDS
        picture[start_x_position:end_x_position, start_y_position:end_y_postion:] = GRID_LINES_COLOR

        # horizontal line between upper and middle offices
        start_y_position1 = 2 * self.room_size * GRID_FIELD_PIXEL_LENGTH + 2 * self.room_size * SPACE_BETWEEN_FIELDS + (
                GRID_FIELD_PIXEL_LENGTH + SPACE_BETWEEN_FIELDS)
        end_y_postion1 = start_y_position1 + SPACE_BETWEEN_FIELDS
        start_y_position2 = 2 * self.room_size * GRID_FIELD_PIXEL_LENGTH + 2 * self.room_size * SPACE_BETWEEN_FIELDS + 2 * (
                GRID_FIELD_PIXEL_LENGTH + SPACE_BETWEEN_FIELDS)
        end_y_postion2 = start_y_position2 + SPACE_BETWEEN_FIELDS

        start_x_position = (0 * self.room_size + int(
            (self.room_size - self.door_size) / 2)) * GRID_FIELD_PIXEL_LENGTH + (0 * self.room_size + int(
            (self.room_size - self.door_size) / 2)) * SPACE_BETWEEN_FIELDS + SPACE_BETWEEN_FIELDS
        end_x_position = start_x_position + self.door_size * GRID_FIELD_PIXEL_LENGTH + (
                self.door_size - 1) * SPACE_BETWEEN_FIELDS
        picture[start_x_position:end_x_position, start_y_position1:end_y_postion1, :] = GRID_LINES_COLOR
        picture[start_x_position:end_x_position, start_y_position2:end_y_postion2, :] = GRID_LINES_COLOR

        start_x_position = (1 * self.room_size + int(
            (self.room_size - self.door_size) / 2)) * GRID_FIELD_PIXEL_LENGTH + (1 * self.room_size + int(
            (self.room_size - self.door_size) / 2)) * SPACE_BETWEEN_FIELDS + SPACE_BETWEEN_FIELDS + (
                                   SPACE_BETWEEN_FIELDS + GRID_FIELD_PIXEL_LENGTH)
        end_x_position = start_x_position + self.door_size * GRID_FIELD_PIXEL_LENGTH + (
                self.door_size - 1) * SPACE_BETWEEN_FIELDS
        picture[start_x_position:end_x_position, start_y_position1:end_y_postion1, :] = GRID_LINES_COLOR
        picture[start_x_position:end_x_position, start_y_position2:end_y_postion2, :] = GRID_LINES_COLOR

        start_x_position = (2 * self.room_size + int(
            (self.room_size - self.door_size) / 2)) * GRID_FIELD_PIXEL_LENGTH + (2 * self.room_size + int(
            (self.room_size - self.door_size) / 2)) * SPACE_BETWEEN_FIELDS + SPACE_BETWEEN_FIELDS + 2 * (
                                   SPACE_BETWEEN_FIELDS + GRID_FIELD_PIXEL_LENGTH)
        end_x_position = start_x_position + self.door_size * GRID_FIELD_PIXEL_LENGTH + (
                self.door_size - 1) * SPACE_BETWEEN_FIELDS
        picture[start_x_position:end_x_position, start_y_position1:end_y_postion1, :] = GRID_LINES_COLOR
        picture[start_x_position:end_x_position, start_y_position2:end_y_postion2, :] = GRID_LINES_COLOR

        start_x_position = (3 * self.room_size + int(
            (self.room_size - self.door_size) / 2)) * GRID_FIELD_PIXEL_LENGTH + (3 * self.room_size + int(
            (self.room_size - self.door_size) / 2)) * SPACE_BETWEEN_FIELDS + SPACE_BETWEEN_FIELDS + 3 * (
                                   SPACE_BETWEEN_FIELDS + GRID_FIELD_PIXEL_LENGTH)
        end_x_position = start_x_position + self.door_size * GRID_FIELD_PIXEL_LENGTH + (
                self.door_size - 1) * SPACE_BETWEEN_FIELDS
        picture[start_x_position:end_x_position, start_y_position1:end_y_postion1, :] = GRID_LINES_COLOR
        picture[start_x_position:end_x_position, start_y_position2:end_y_postion2, :] = GRID_LINES_COLOR

        # horizontal lines between bottom and middle offices
        start_y_position1 = 1 * self.room_size * GRID_FIELD_PIXEL_LENGTH + 1 * self.room_size * SPACE_BETWEEN_FIELDS
        end_y_postion1 = start_y_position1 + SPACE_BETWEEN_FIELDS
        start_y_position2 = 1 * self.room_size * GRID_FIELD_PIXEL_LENGTH + 1 * self.room_size * SPACE_BETWEEN_FIELDS + SPACE_BETWEEN_FIELDS + GRID_FIELD_PIXEL_LENGTH
        end_y_postion2 = start_y_position2 + SPACE_BETWEEN_FIELDS

        start_x_position = (0 * self.room_size + int(
            (self.room_size - self.door_size) / 2)) * GRID_FIELD_PIXEL_LENGTH + (0 * self.room_size + int(
            (self.room_size - self.door_size) / 2)) * SPACE_BETWEEN_FIELDS + SPACE_BETWEEN_FIELDS
        end_x_position = start_x_position + self.door_size * GRID_FIELD_PIXEL_LENGTH + (
                self.door_size - 1) * SPACE_BETWEEN_FIELDS
        picture[start_x_position:end_x_position, start_y_position1:end_y_postion1, :] = GRID_LINES_COLOR
        picture[start_x_position:end_x_position, start_y_position2:end_y_postion2, :] = GRID_LINES_COLOR

        start_x_position = (3 * self.room_size + int(
            (self.room_size - self.door_size) / 2)) * GRID_FIELD_PIXEL_LENGTH + (3 * self.room_size + int(
            (self.room_size - self.door_size) / 2)) * SPACE_BETWEEN_FIELDS + SPACE_BETWEEN_FIELDS + 3 * (
                                   GRID_FIELD_PIXEL_LENGTH + SPACE_BETWEEN_FIELDS)
        end_x_position = start_x_position + self.door_size * GRID_FIELD_PIXEL_LENGTH + (
                self.door_size - 1) * SPACE_BETWEEN_FIELDS
        picture[start_x_position:end_x_position, start_y_position1:end_y_postion1, :] = GRID_LINES_COLOR
        picture[start_x_position:end_x_position, start_y_position2:end_y_postion2, :] = GRID_LINES_COLOR

        # close walls horizontal
        for x in [3, 7, 11]:
            for y in [1, 2, 9, 10]:
                pass
                start_x_position = x * (GRID_FIELD_PIXEL_LENGTH + SPACE_BETWEEN_FIELDS)
                end_x_position = start_x_position + GRID_FIELD_PIXEL_LENGTH + SPACE_BETWEEN_FIELDS
                start_y_position = y * (GRID_FIELD_PIXEL_LENGTH + SPACE_BETWEEN_FIELDS)
                end_y_postion = start_y_position + SPACE_BETWEEN_FIELDS
                picture[start_x_position:end_x_position, start_y_position:end_y_postion, :] = 0

        # close walls vertical
        for x in [1, 2, 5, 6, 9, 10, 13, 14]:
            for y in [3, 7]:
                pass
                start_x_position = x * (GRID_FIELD_PIXEL_LENGTH + SPACE_BETWEEN_FIELDS)
                end_x_position = start_x_position + SPACE_BETWEEN_FIELDS
                start_y_position = y * (GRID_FIELD_PIXEL_LENGTH + SPACE_BETWEEN_FIELDS)
                end_y_postion = start_y_position + SPACE_BETWEEN_FIELDS + GRID_FIELD_PIXEL_LENGTH
                picture[start_x_position:end_x_position, start_y_position:end_y_postion, :] = 0

        return picture

    def update(self, new_agent_position):

        start_x_position, end_x_position, start_y_position, end_y_position = self._current_agent_position_start_end_positions()

        self.picture[start_x_position:end_x_position, start_y_position:end_y_position] = self.old_values

        old_position = self.agent_position
        self.agent_position = new_agent_position

        start_x_position, end_x_position, start_y_position, end_y_position = self._current_agent_position_start_end_positions()

        if old_position != new_agent_position:
            self.old_values = self.picture[start_x_position:end_x_position, start_y_position:end_y_position, :].copy()

        self.picture[start_x_position:end_x_position, start_y_position:end_y_position, :] = AGENT_COLOR

        self.draw()

    def _current_agent_position_start_end_positions(self) -> (int, int, int, int):
        start_x_position = (self.agent_position[0] + 1) * SPACE_BETWEEN_FIELDS + self.agent_position[
            0] * GRID_FIELD_PIXEL_LENGTH + AGENT_MARGIN
        end_x_position = start_x_position + AGENT_LENGTH
        start_y_position = (self.agent_position[1] + 1) * SPACE_BETWEEN_FIELDS + self.agent_position[
            1] * GRID_FIELD_PIXEL_LENGTH + AGENT_MARGIN
        end_y_position = start_y_position + AGENT_LENGTH

        return start_x_position, end_x_position, start_y_position, end_y_position

    def draw(self):
        imS = cv2.resize(np.rot90(self.picture.copy()), (600, 450))
        cv2.imshow("image", imS)
        cv2.waitKey(1)