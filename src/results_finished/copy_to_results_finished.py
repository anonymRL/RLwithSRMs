import shutil

from enum import IntEnum
from pathlib import Path


class Experiment_Type(IntEnum):
    PureLearning = 1
    WithSRMConstruction = 2


def copy_to_results_finished(experiment_directory_path, experiment_name):
    # Currently: do not save it in separate "results finished" directory
    return
    directory_path = Path(__file__).parent.absolute()
    results_directory_path = directory_path / "results"
    shutil.copytree(experiment_directory_path, Path.joinpath(results_directory_path, experiment_name),
                    dirs_exist_ok=True)


def copy_to_experiment_run(experiment_run_name:str, experiment_directory_path, experiment_name,
                           experiment_type: Experiment_Type = Experiment_Type.PureLearning):
    directory_path = Path(__file__).parent.absolute()
    results_directory_path = directory_path / "experiments" / experiment_type.name / experiment_run_name
    shutil.copytree(experiment_directory_path, Path.joinpath(results_directory_path, experiment_name),
                    dirs_exist_ok=True)
