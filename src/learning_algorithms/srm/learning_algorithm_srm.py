from abc import ABC
import os
import shutil
import sys

from pathlib import Path

directory_path_for_sys_adding = os.path.dirname(os.path.abspath(__file__))

while os.path.basename(directory_path_for_sys_adding) != "src":
    directory_path_for_sys_adding = os.path.dirname(directory_path_for_sys_adding)
if directory_path_for_sys_adding not in sys.path:
    sys.path.append(directory_path_for_sys_adding)

from learning_algorithm_cores.learning_algorithm_core import Learning_Algorithm_Core
from learning_algorithms.learning_algorithm import Learning_Algorithm
from results_finished.copy_to_results_finished import Experiment_Type


class Learning_Algorithm_Srm(Learning_Algorithm, ABC):

    def __init__(self, experiment_run_path: str, experiment_type: Experiment_Type, algorithm_name: str,
                 algorithm_abbr: str, environment_infos, learning_module: Learning_Algorithm_Core.__module__,
                 directory_path: Path, target_reward_machine_file_path: Path, run_seed=1234):
        super().__init__(
            experiment_run_path=experiment_run_path,
            experiment_type=experiment_type,
            algorithm_name=algorithm_name,
            algorithm_abbr=algorithm_abbr,
            environment_infos=environment_infos,
            learning_module=learning_module,
            directory_path=directory_path,
            target_reward_machine_file_path=target_reward_machine_file_path,
            run_seed=run_seed
        )

        srm_directory_path = self.experiment_directory_path / "srms" / target_reward_machine_file_path.stem
        self.srm_directory_path = srm_directory_path
        os.makedirs(srm_directory_path)
        shutil.copyfile(target_reward_machine_file_path,
                        srm_directory_path / target_reward_machine_file_path.name)
