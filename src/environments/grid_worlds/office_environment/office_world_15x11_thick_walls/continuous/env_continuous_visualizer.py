import cv2
import matplotlib
import numpy as np

from matplotlib import pyplot as plt
from numpy import ndarray

#matplotlib.use('TkAgg')

GRID_FIELD_PIXEL_LENGTH = 100
AGENT_LENGTH = 20
AGENT_MARGIN = int((GRID_FIELD_PIXEL_LENGTH - AGENT_LENGTH) / 2)
SPACE_BETWEEN_FIELDS = 10

AGENT_COLOR = [0, 0, 1]
GRID_LINES_COLOR = 0.9


class OfficeWorld15x11ThickWallsVisualizer:
    def __init__(self, width_number_of_grid_field: int = 12, height_number_of_grid_field: int = 9, room_size: int = 3):
        self.width_number_of_grid_field: int = width_number_of_grid_field
        self.height_number_of_grid_field: int = height_number_of_grid_field
        self.room_size: int = room_size
        self.door_size: int = int(room_size / 3)
        self.picture: ndarray = self.initialize_picture()

        self.agent_position: [int, int] = np.array([0, 0])

        current_x_position, current_y_position = self.agent_position
        self.old_values = self.picture[current_x_position:current_x_position + AGENT_LENGTH,
                          current_y_position:current_y_position + AGENT_LENGTH].copy()

        self.update(self.agent_position)

    def initialize_picture(self) -> ndarray:
        x_lines = self.height_number_of_grid_field + 1
        y_lines = self.width_number_of_grid_field + 1

        picture_pixel_width = self.width_number_of_grid_field * GRID_FIELD_PIXEL_LENGTH + y_lines * SPACE_BETWEEN_FIELDS
        picture_pixel_height = self.height_number_of_grid_field * GRID_FIELD_PIXEL_LENGTH + x_lines * SPACE_BETWEEN_FIELDS

        picture = np.ones([picture_pixel_width, picture_pixel_height, 3])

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

        # bottom horizontal line between middle and bottom offices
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

        # close walls vertical
        for x in [3, 7, 11]:
            for y in [1, 2, 9, 10]:
                pass
                start_x_position = x * (GRID_FIELD_PIXEL_LENGTH + SPACE_BETWEEN_FIELDS)
                end_x_position = start_x_position + GRID_FIELD_PIXEL_LENGTH + SPACE_BETWEEN_FIELDS
                start_y_position = y * (GRID_FIELD_PIXEL_LENGTH + SPACE_BETWEEN_FIELDS)
                end_y_postion = start_y_position + SPACE_BETWEEN_FIELDS
                picture[start_x_position:end_x_position, start_y_position:end_y_postion, :] = 0

        # close wall horizontal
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
        new_agent_position = np.array(new_agent_position).astype(float)

        new_x_position = new_agent_position[0]
        new_y_position = new_agent_position[1]

        x_decimal = new_x_position - int(new_x_position)
        if x_decimal < 0.1:
            x_decimal = 0.1
        elif x_decimal > 0.8:
            x_decimal = 0.8

        y_decimal = new_y_position - int(new_y_position)
        if y_decimal < 0.1:
            y_decimal = 0.1
        elif y_decimal > 0.8:
            y_decimal = 0.8

        new_agent_position[0] = int(new_x_position) + x_decimal
        new_agent_position[1] = int(new_y_position) + y_decimal

        scaled_new_agent_position = (new_agent_position * (SPACE_BETWEEN_FIELDS + GRID_FIELD_PIXEL_LENGTH)).astype(int)

        current_x_position, current_y_position = self.agent_position

        self.picture[current_x_position:current_x_position + AGENT_LENGTH,
        current_y_position:current_y_position + AGENT_LENGTH] = self.old_values

        old_position = self.agent_position
        self.agent_position = scaled_new_agent_position

        current_x_position, current_y_position = self.agent_position

        if (old_position != scaled_new_agent_position).any():
            self.old_values = self.picture[current_x_position:current_x_position + AGENT_LENGTH,
                              current_y_position:current_y_position + AGENT_LENGTH].copy()

        self.picture[current_x_position:current_x_position + AGENT_LENGTH,
        current_y_position:current_y_position + AGENT_LENGTH] = AGENT_COLOR

        self.draw()

    def draw(self):
        imS = cv2.resize((np.rot90(self.picture.copy())), (600, 450))
        cv2.imshow("image", imS)
        cv2.waitKey(1)

    def _current_agent_position_start_end_positions(self) -> (int, int, int, int):
        start_x_position = (self.agent_position[0] + 1) * SPACE_BETWEEN_FIELDS + self.agent_position[
            0] * GRID_FIELD_PIXEL_LENGTH + AGENT_MARGIN
        end_x_position = start_x_position + AGENT_LENGTH
        start_y_position = (self.agent_position[1] + 1) * SPACE_BETWEEN_FIELDS + self.agent_position[
            1] * GRID_FIELD_PIXEL_LENGTH + AGENT_MARGIN
        end_y_position = start_y_position + AGENT_LENGTH

        return start_x_position, end_x_position, start_y_position, end_y_position
