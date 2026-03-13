import os
import sys

from abc import ABC, abstractmethod

directory_path = os.path.dirname(os.path.abspath(__file__))

while os.path.basename(directory_path) != "src":
    directory_path = os.path.dirname(directory_path)
if directory_path not in sys.path:
    sys.path.append(directory_path)

from learning_algorithm_cores.learning_algorithm_core import Learning_Algorithm_Core
from reward_machines.SymbolicRewardMachine.symbolic_reward_machine import SymbolicRewardMachine


class Learning_Algorithm_Srm_Core(Learning_Algorithm_Core, ABC):

    @abstractmethod
    def init_q_functions(self, srm: SymbolicRewardMachine):
        pass

    @abstractmethod
    def episode(self, hypothesis_srm: SymbolicRewardMachine):
        pass

    @abstractmethod
    def save_q_functions_and_srm_name(self, sub_directory_name: int | str, srm_name: str):
        pass