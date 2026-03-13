from enum import Enum
from pathlib import Path

DIRECTORY_PATH = Path(__file__).parent

# enum to register tasks, mapping to path of task file
class Tasks(Enum):
    post_for_inner_offices = DIRECTORY_PATH / "post_for_inner_offices.srm"
    post_for_inner_offices_labeled = DIRECTORY_PATH / "post_for_inner_offices_labeled.rm"
    diagonal_run = DIRECTORY_PATH / "diagonal_run.srm"
    diagonal_run_labeled = DIRECTORY_PATH / "diagonal_run_labeled.rm"