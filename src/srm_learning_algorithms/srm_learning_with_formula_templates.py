# site-package imports
import os
import shutil
import sys

from pathlib import Path
from mylogger.logger import logger

directory_path = os.path.dirname(os.path.abspath(__file__))

while os.path.basename(directory_path) != "src":
    directory_path = os.path.dirname(directory_path)
if directory_path not in sys.path:
    sys.path.append(directory_path)

# project imports
from learning_algorithm_cores.srms.learning_algorithm_srm_core import Learning_Algorithm_Srm_Core
from reward_machines.SymbolicRewardMachine.symbolic_reward_machine import SymbolicRewardMachine
from srm_learning_algorithms.SolverWrapper import SolverWrapperMatrix

# constants
DIRECTORY_PATH = Path(__file__).parent

class Srm_Learning_With_Formula_Templates():

    def __init__(self, experiment_directory_path: Path, run_seed: int, learning_algorithm: Learning_Algorithm_Srm_Core,
                 number_of_epochs: int, number_of_additional_epochs: int, episode_truncation_limit: int):
        self.number_of_epochs = number_of_epochs
        self.number_of_additional_epochs = number_of_additional_epochs
        self.episode_truncation_limit = episode_truncation_limit

        self.experiment_directory_path = experiment_directory_path
        self.experiment_srm_directory_path = self.experiment_directory_path / "srms"

        self._file_name_saved_counter_examples = self.experiment_directory_path / "saved_counter_examples"

        os.makedirs(self.experiment_srm_directory_path / "simple_srm")
        shutil.copy(DIRECTORY_PATH / "simple_srm.srm",
                    self.experiment_srm_directory_path / "simple_srm" / "simple_srm.srm")

        self.learning_algorithm = learning_algorithm

        hypothesis_srm = SymbolicRewardMachine(self.experiment_srm_directory_path / "simple_srm")
        hypothesis_srm.load_symbolic_reward_machine_from_file(
            self.experiment_srm_directory_path / "simple_srm" / "simple_srm.srm")
        hypothesis_srm.show()
        self.hypothesis_srm = hypothesis_srm
        self.solver_wrapper = SolverWrapperMatrix(self.experiment_srm_directory_path, run_seed)

    def learning_srm(self):

        self.learning_algorithm.init_q_functions(self.hypothesis_srm)

        saved_counter_examples = []

        last_needed_states_for_inferring_srm = None
        for run_number in range(self.number_of_epochs):
            observations, rewards, rewards_hypothesis_srm = self.learning_algorithm.episode(self.hypothesis_srm)

            # check if SRM is consistent on trajectory -> if not: infer new one
            if rewards != rewards_hypothesis_srm:
                #print("Hypothesis_SRM is not correct")
                #print("Length of run: ", len(observations))

                # only check first steps until limit to avoid large counter examples and huge computational costs for solver
                observations_truncated = observations[:self.episode_truncation_limit]
                rewards_truncated = rewards[:self.episode_truncation_limit]
                rewards_hypothesis_srm_truncated = rewards_hypothesis_srm[:self.episode_truncation_limit]

                if rewards_truncated == rewards_hypothesis_srm_truncated:
                    #print(
                       # f"SRMs not consistent, but consistent in first {self.episode_truncation_limit} steps, so it is not used")
                    continue

                saved_counter_examples.append((observations_truncated, rewards_truncated))

                #print("Number of Counter Examples: ", len(saved_counter_examples))

                # log counter examples in file for debugging and intermediate results
                with open(self._file_name_saved_counter_examples, "w") as file:
                    for (observations, rewards) in saved_counter_examples:
                        file.write(str(observations) + "\n")
                        file.write(str(rewards) + "\n")

                self.hypothesis_srm, needed_time_for_inferring_srm = self.solver_wrapper.infer_with_new_counter_example(
                    saved_counter_examples[-1])

                self.learning_algorithm.init_q_functions(self.hypothesis_srm)

                logger.log("time_need_to_infer_srm",
                           needed_time_for_inferring_srm,
                           self.learning_algorithm.number_of_init_calls)

        # additional epochs are used to train a 'final' model with a fixed srm to avoid a srm generation at the end and thereby a model reset and poor end performance
        for _ in range(self.number_of_additional_epochs):
            self.learning_algorithm.episode(self.hypothesis_srm)

        self.learning_algorithm.save_q_functions_and_srm_name("final", self.hypothesis_srm.file_path.name)
