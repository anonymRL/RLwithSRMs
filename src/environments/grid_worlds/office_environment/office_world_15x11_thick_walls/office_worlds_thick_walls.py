import os
import sys

directory_path = os.path.dirname(os.path.abspath(__file__))

while os.path.basename(directory_path) != "src":
    directory_path = os.path.dirname(directory_path)
if directory_path not in sys.path:
    sys.path.append(directory_path)

from module_utils import get_module_name_and_module_file_name_and_class_name
from environments.grid_worlds.office_environment.office_world_15x11_thick_walls.tasks.tasks import Tasks
from environments.grid_worlds.grid_environment import GridEnv
from environments.grid_worlds.grid_environment_with_labeling_function import GridEnvWithLabelingFunction
from environments.grid_worlds.office_environment.office_world_15x11_thick_walls.continuous.env_continuous import \
    OfficeWorld15x11ThickWallsContinuous
from environments.grid_worlds.office_environment.office_world_15x11_thick_walls.continuous.env_continuous_with_labeling_function import \
    OfficeWorld15x11ThickWallsContinuousWithLabelingFunction
from environments.grid_worlds.office_environment.office_world_15x11_thick_walls.discrete.env_discrete import \
    OfficeWorld15x11ThickWallsDiscrete
from environments.grid_worlds.office_environment.office_world_15x11_thick_walls.discrete.env_discrete_with_labeling_function import \
    OfficeWorld15x11ThickWallsDiscreteWithLabelingFunction

# register class of environment, wrapper class and tasks for environments
class OfficeWorldsThickWalls:
    continuous_labeling_function = get_module_name_and_module_file_name_and_class_name(OfficeWorld15x11ThickWallsContinuousWithLabelingFunction), get_module_name_and_module_file_name_and_class_name(GridEnvWithLabelingFunction)
    continuous = get_module_name_and_module_file_name_and_class_name(OfficeWorld15x11ThickWallsContinuous), get_module_name_and_module_file_name_and_class_name(GridEnv)
    discrete = get_module_name_and_module_file_name_and_class_name(OfficeWorld15x11ThickWallsDiscrete), get_module_name_and_module_file_name_and_class_name(GridEnv)
    discrete_labeling_function = get_module_name_and_module_file_name_and_class_name(OfficeWorld15x11ThickWallsDiscreteWithLabelingFunction), get_module_name_and_module_file_name_and_class_name(GridEnvWithLabelingFunction)
    tasks = Tasks