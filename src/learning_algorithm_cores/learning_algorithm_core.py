import os
import sys

from abc import ABC, abstractmethod
from typing import Any

directory_path = os.path.dirname(os.path.abspath(__file__))

while os.path.basename(directory_path) != "src":
    directory_path = os.path.dirname(directory_path)
if directory_path not in sys.path:
    sys.path.append(directory_path)

class Learning_Algorithm_Core(ABC):
    number_of_init_calls: int = 0
    total_steps: int = 0

    @abstractmethod
    def _make_environment(self, with_visualizer=True):
        pass