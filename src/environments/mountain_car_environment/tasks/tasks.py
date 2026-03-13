from enum import Enum
from pathlib import Path

DIRECTORY_PATH = Path(__file__).parent

class Tasks(Enum):
    rml_task = DIRECTORY_PATH / "rml_task.srm"