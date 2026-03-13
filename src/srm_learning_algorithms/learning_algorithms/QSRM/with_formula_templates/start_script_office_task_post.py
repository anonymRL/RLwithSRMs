import os
from pathlib import Path

import psutil
import sys
import time

directory_path = os.path.dirname(os.path.abspath(__file__))

while os.path.basename(directory_path) != "src":
    directory_path = os.path.dirname(directory_path)
if directory_path not in sys.path:
    sys.path.append(directory_path)

from script_utils import open_script_in_new_terminal
from environments.environments_storage import Environments

DIRECTORY_PATH = Path(__file__).parent

#NUMBER_OF_RUNS = psutil.cpu_count(logical=False)
NUMBER_OF_RUNS = 6
SEED_BASE = 1234


if __name__ == '__main__':
    script_name = 'qsrm_learning_with_formula_templates'
    script = f'{script_name}.py'
    script_path = DIRECTORY_PATH / script

    number_of_runs = NUMBER_OF_RUNS
    print("Number of runs: ", number_of_runs)

    environment_info = Environments.OfficeWorldEnvironments.OfficeWorlds15x11ThickWalls.discrete
    environment_info_str = str(environment_info)

    target_reward_machine_file_path = Environments.OfficeWorldEnvironments.OfficeWorlds15x11ThickWalls.tasks.post_for_inner_offices.value

    experiment_run_path = f"qsrm_formula_templates_post_{time.strftime('%Y%m%d-%H%M%S')}"

    for run_number in range(number_of_runs):
        print("Run number: ", run_number)
        run_seed = SEED_BASE * run_number

        arguments = [experiment_run_path, str(run_seed), environment_info_str, str(target_reward_machine_file_path)]
        open_script_in_new_terminal(script_path, arguments, run_seed)
