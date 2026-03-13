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
    script_name = 'deep_qsrm_learning_with_given_formulas'
    script = f'{script_name}.py'
    script_path = DIRECTORY_PATH / script

    number_of_runs = NUMBER_OF_RUNS
    print("Number of runs: ", number_of_runs)

    environment_info = Environments.OfficeWorldEnvironments.OfficeWorlds15x11ThickWalls.continuous
    environment_info_str = str(environment_info)
    given_formula_strings = [
        "!(&&(var(x)>=14,var(x)<15,var(y)>=0,var(y)<1))",
        "&&(var(x)>=14,var(x)<15,var(y)>=0,var(y)<1)",
        "!(&&(var(x)>=14,var(x)<15,var(y)>=10,var(y)<11))",
        "&&(var(x)>=14,var(x)<15,var(y)>=10,var(y)<11)",
        "!(&&(var(x)>=0,var(x)<1,var(y)>=10,var(y)<11))",
        "&&(var(x)>=0,var(x)<1,var(y)>=10,var(y)<11)"
    ]

    target_reward_machine_file_path = Environments.OfficeWorldEnvironments.OfficeWorlds15x11ThickWalls.tasks.diagonal_run.value

    experiment_run_path = f"dqsrm_given_formulas_diagonal_{time.strftime('%Y%m%d-%H%M%S')}"

    for run_number in range(number_of_runs):
        run_seed = SEED_BASE * run_number

        arguments = [experiment_run_path, str(run_seed), environment_info_str, str(target_reward_machine_file_path),
                     str(given_formula_strings)]
        open_script_in_new_terminal(script_path, arguments, run_seed)
