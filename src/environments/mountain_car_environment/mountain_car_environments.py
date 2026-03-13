import os
import sys

directory_path = os.path.dirname(os.path.abspath(__file__))

while os.path.basename(directory_path) != "src":
    directory_path = os.path.dirname(directory_path)
if directory_path not in sys.path:
    sys.path.append(directory_path)

from environments.mountain_car_environment.mountain_car_environment import Mountain_Car_Env
from environments.mountain_car_environment.mountain_car_wrapper import MountainCarWrapper
from environments.mountain_car_environment.tasks.tasks import Tasks
from module_utils import get_module_name_and_module_file_name_and_class_name


class Mountain_Car_Environments:
    MountainCarEnvironment = get_module_name_and_module_file_name_and_class_name(
        Mountain_Car_Env), get_module_name_and_module_file_name_and_class_name(MountainCarWrapper)
    tasks = Tasks
