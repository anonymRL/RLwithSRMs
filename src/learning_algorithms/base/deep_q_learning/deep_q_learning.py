import ast
import base64
import json
import os
import shutil
import sys

from pathlib import Path

directory_path = os.path.dirname(os.path.abspath(__file__))

while os.path.basename(directory_path) != "src":
    directory_path = os.path.dirname(directory_path)
if directory_path not in sys.path:
    sys.path.append(directory_path)

from environments.environments_storage import Environments
from learning_algorithm_cores.base.Deep_Q_Core import Deep_Q_Core
from learning_algorithms.learning_algorithm import Learning_Algorithm
from results_finished.copy_to_results_finished import Experiment_Type
from learning_algorithms_config import DQN_Learning_Config

# constants
DIRECTORY_PATH = Path(__file__).parent


class Deep_Q_Learning(Learning_Algorithm):
    number_of_epochs =  DQN_Learning_Config.NUMBER_OF_EPOCHS

    def __init__(self, experiment_run_path: str, run_seed: int, environment_infos: (str, str, str),
                 target_reward_machine_file_path: Path):
        super().__init__(
            experiment_run_path=experiment_run_path,
            experiment_type=Experiment_Type.PureLearning,
            algorithm_name="Deep_Q_Learning",
            algorithm_abbr="DQN_Base",
            environment_infos=environment_infos,
            learning_module=Deep_Q_Core,
            directory_path=DIRECTORY_PATH,
            target_reward_machine_file_path=target_reward_machine_file_path,
            run_seed=run_seed
        )

        shutil.copyfile(target_reward_machine_file_path,
                        self.experiment_directory_path / "target_reward_function")

        self.learning_algorithm.init_q_function()

    def _learn_specific_algorithm(self):
        for _ in range(self.number_of_epochs):
            self.learning_algorithm.episode()

        self.learning_algorithm.save_q_function("final")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        json_str = base64.b64decode(sys.argv[1]).decode()
        arguments = json.loads(json_str)

        experiment_run_path, run_seed, environment_info, target_reward_machine_file_path = arguments
        experiment_run_path = Path(experiment_run_path)
        run_seed = int(run_seed)
        environment_info = ast.literal_eval(environment_info)
        target_reward_machine_file_path = Path(target_reward_machine_file_path)

        deep_q_learning = Deep_Q_Learning(experiment_run_path, run_seed, environment_info,
                                                        target_reward_machine_file_path)
        deep_q_learning.learn()
