import ast
import base64
import json
import os
import sys

from pathlib import Path

directory_path = os.path.dirname(os.path.abspath(__file__))

while os.path.basename(directory_path) != "src":
    directory_path = os.path.dirname(directory_path)
if directory_path not in sys.path:
    sys.path.append(directory_path)

# constants
DIRECTORY_PATH = Path(__file__).parent

from learning_algorithm_cores.rms.Deep_QRM_Core import Deep_QRM_Learning_Core
from learning_algorithm_cores.rms.learning_algorithm_rm_core import Learning_Algorithm_Rm_Core
from learning_algorithms.rm.learning_algorithm_rm import Learning_Algorithm_Rm
from results_finished.copy_to_results_finished import Experiment_Type
from reward_machines.RewardMachine.reward_machine import RewardMachine
from learning_algorithms_config import DQRM_Learning_Config


class Deep_Qrm_Learning(Learning_Algorithm_Rm):
    learning_algorithm: Learning_Algorithm_Rm_Core
    number_of_epochs = DQRM_Learning_Config.NUMBER_OF_EPOCHS

    def __init__(self, experiment_run_path: str, run_seed: int, environment_infos: (str, str, str),
                 target_reward_machine_file_path: Path):

        super().__init__(
            experiment_run_path=experiment_run_path,
            experiment_type=Experiment_Type.PureLearning,
            algorithm_name="DQRM_Learning",
            algorithm_abbr="DQRM",
            environment_infos=environment_infos,
            learning_module=Deep_QRM_Learning_Core,
            directory_path=DIRECTORY_PATH,
            target_reward_machine_file_path=target_reward_machine_file_path,
            run_seed=run_seed
        )

        reward_machine = RewardMachine()
        reward_machine.load_reward_machine_from_file(target_reward_machine_file_path)
        self.reward_machine = reward_machine
        self.learning_algorithm.init_q_functions(reward_machine)

    def _learn_specific_algorithm(self):
        for _ in range(self.number_of_epochs):
            self.learning_algorithm.episode(self.reward_machine)

        self.learning_algorithm.save_q_functions("final")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        json_str = base64.b64decode(sys.argv[1]).decode()
        arguments = json.loads(json_str)

        experiment_run_path, run_seed, environment_info, target_reward_machine_file_path = arguments
        experiment_run_path = Path(experiment_run_path)
        run_seed = int(run_seed)
        environment_info = ast.literal_eval(environment_info)
        target_reward_machine_file_path = Path(target_reward_machine_file_path)

        deep_qrm_learning = Deep_Qrm_Learning(experiment_run_path, run_seed, environment_info,
                                                        target_reward_machine_file_path)
        deep_qrm_learning.learn()
