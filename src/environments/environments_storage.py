import os
import sys

directory_path = os.path.dirname(os.path.abspath(__file__))

while os.path.basename(directory_path) != "src":
    directory_path = os.path.dirname(directory_path)
if directory_path not in sys.path:
    sys.path.append(directory_path)

from environments.grid_worlds.office_environment.office_world_environments import OfficeWorldEnvironments
from environments.mountain_car_environment.mountain_car_environments import Mountain_Car_Environments


class Environments:
    MountainCarEnvs = Mountain_Car_Environments
    OfficeWorldEnvironments = OfficeWorldEnvironments
