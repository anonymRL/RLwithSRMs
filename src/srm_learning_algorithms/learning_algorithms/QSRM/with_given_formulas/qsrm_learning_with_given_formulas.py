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

# project imports
from learning_algorithms_config import LSRM_GF_Tabular_Learning_Config as config
from learning_algorithm_cores.srms.QSRM_Core import QSRM_Learning_Core
from learning_algorithms.learning_algorithm import Learning_Algorithm
from results_finished.copy_to_results_finished import Experiment_Type
from srm_learning_algorithms.srm_learning_with_given_formulas import Srm_Learning_With_Given_Formulas

DIRECTORY_PATH = Path(__file__).parent


class Qsrm_Learning_With_Given_Formulas(Learning_Algorithm):

    def __init__(self, experiment_run_path: str, run_seed: int, environment_infos: (str, str, str),
                 target_reward_machine_file_path: Path, given_formula_strings: [str]):
        super().__init__(
            experiment_run_path=experiment_run_path,
            experiment_type=Experiment_Type.WithSRMConstruction,
            algorithm_name="Learning_SRM_With_Given_Formulas_QSRM_Learning",
            algorithm_abbr="Learning_SRM_With_Given_Formulas_QSRM",
            environment_infos=environment_infos,
            learning_module=QSRM_Learning_Core,
            directory_path=DIRECTORY_PATH,
            target_reward_machine_file_path=target_reward_machine_file_path,
            run_seed=run_seed
        )

        number_of_epochs = config.NUMBER_OF_EPOCHS
        number_of_additional_epochs = config.NUMBER_OF_ADDITIONAL_EPOCHS
        episode_truncation_limit = config.EPISODE_TRUNCATION_LIMIT

        self.srm_learning_algorithm = Srm_Learning_With_Given_Formulas(self.experiment_directory_path, run_seed,
                                                                       self.learning_algorithm,
                                                                       given_formula_strings, number_of_epochs,
                                                                       number_of_additional_epochs,
                                                                       episode_truncation_limit)

    def _learn_specific_algorithm(self):
        self.srm_learning_algorithm.learning_srm()


if __name__ == "__main__":
    if len(sys.argv) == 2:
        json_str = base64.b64decode(sys.argv[1]).decode()
        arguments = json.loads(json_str)

        experiment_run_path, run_seed, environment_info, target_reward_machine_file_path, given_formula_strings = arguments
        experiment_run_path = Path(experiment_run_path)
        run_seed = int(run_seed)
        environment_info = ast.literal_eval(environment_info)
        target_reward_machine_file_path = Path(target_reward_machine_file_path)
        given_formula_strings = ast.literal_eval(given_formula_strings)

        qsrm_learning_with_given_formulas = Qsrm_Learning_With_Given_Formulas(experiment_run_path,
                                                                              run_seed, environment_info,
                                                                              target_reward_machine_file_path,
                                                                              given_formula_strings)
        qsrm_learning_with_given_formulas.learn()
