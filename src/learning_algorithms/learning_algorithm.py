import json
import os
import shutil
import sys
import time
from mylogger.logger import logger

from abc import abstractmethod, ABC
from pathlib import Path

directory_path_for_sys_adding = os.path.dirname(os.path.abspath(__file__))

while os.path.basename(directory_path_for_sys_adding) != "src":
    directory_path_for_sys_adding = os.path.dirname(directory_path_for_sys_adding)
if directory_path_for_sys_adding not in sys.path:
    sys.path.append(directory_path_for_sys_adding)

from learning_algorithm_cores.learning_algorithm_core import Learning_Algorithm_Core
from learning_algorithms.utils.set_seeds import setSeeds
from module_utils import get_class
from results_finished.copy_to_results_finished import copy_to_results_finished, copy_to_experiment_run, Experiment_Type


class Learning_Algorithm(ABC):
    """
        Base class of all learning algorithms. Uses to construct all common components and file system structure for saving purpose.
        Handle complete config management.
    """

    def __init__(self, experiment_run_path: str, experiment_type: Experiment_Type, algorithm_name: str,
                 algorithm_abbr: str, environment_infos, learning_module: Learning_Algorithm_Core.__module__,
                 directory_path: Path, target_reward_machine_file_path: Path, run_seed=1234):
        setSeeds(run_seed)

        # infer classes for environment creation: environment_class and wrapper_class
        env_class_infos, wrapper_class_infos = environment_infos

        environment_module_name, environment_file_path, environment_class_name = env_class_infos
        environment_class = get_class(environment_module_name, environment_class_name)

        wrapper_module_name, wrapper_file_path, wrapper_class_name = wrapper_class_infos
        wrapper_class = get_class(wrapper_module_name, wrapper_class_name)


        self.config = {
            "algorithm": algorithm_name,
            "target_reward_machine_file_name": target_reward_machine_file_path.name,
            "environment_class_name": environment_class_name,
            "wrapper_class_name": wrapper_class_name
        }

        # create all needed paths
        results_directory_path = directory_path / "results"

        experiment_name = f"{time.strftime('%Y%m%d-%H%M%S')}_{run_seed}_{algorithm_abbr}_{target_reward_machine_file_path.stem}"

        experiment_directory_path = results_directory_path / experiment_name

        models_directory_path = experiment_directory_path / "models"

        # create folder structure for current experiment
        os.makedirs(models_directory_path)

        # copy files that are needed to run learned models afterwards in experiment directory
        shutil.copyfile(sys.modules[learning_module.__module__].__file__,
                        experiment_directory_path / Path(sys.modules[learning_module.__module__].__file__).name)
        shutil.copyfile(environment_file_path,
                        experiment_directory_path / f"environment.py")
        shutil.copyfile(wrapper_file_path,
                        experiment_directory_path / f"wrapper.py")

        # save paths for later usage
        self.experiment_run_path = Path(experiment_run_path)
        self.experiment_name = experiment_name
        self.experiment_directory_path = experiment_directory_path

        # activate tensorboard logger
        logger.activate_tensorboard_logger(self.experiment_directory_path)

        # build core learning algorithm
        learning_algorithm: Learning_Algorithm_Core = learning_module(target_reward_machine_file_path,
                                                                      environment_class,
                                                                      wrapper_class,
                                                                      experiment_directory_path)

        self.learning_algorithm = learning_algorithm

        self.experiment_type = experiment_type

    def learn(self):
        start_time = time.time()

        # call to specific learning algorithm
        self._learn_specific_algorithm()

        time_needed = time.time() - start_time

        self.config["time_needed"] = time_needed

        self._save_config()

        self._copy_results()

    @abstractmethod
    def _learn_specific_algorithm(self):
        pass

    def _save_config(self):
        with open(self.experiment_directory_path / "config.json", "w") as config_file:
            config_file.write(json.dumps(self.config, indent=4))

    def _copy_results(self):
        copy_to_results_finished(self.experiment_directory_path, self.experiment_name)

        copy_to_experiment_run(self.experiment_run_path.name, self.experiment_directory_path, self.experiment_name,
                               self.experiment_type)
