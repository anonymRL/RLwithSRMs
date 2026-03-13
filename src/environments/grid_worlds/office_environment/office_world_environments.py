import os
import sys

directory_path = os.path.dirname(os.path.abspath(__file__))

while os.path.basename(directory_path) != "src":
    directory_path = os.path.dirname(directory_path)
if directory_path not in sys.path:
    sys.path.append(directory_path)

from environments.grid_worlds.office_environment.office_world_15x11_thick_walls.office_worlds_thick_walls import \
    OfficeWorldsThickWalls


# register class of different environment types of office world
class OfficeWorldEnvironments:
    OfficeWorlds15x11ThickWalls = OfficeWorldsThickWalls
