import json
import numbers
import os
from pathlib import Path
from typing import List
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import ScalarFormatter, MaxNLocator
from shutil import rmtree
from tensorboard.backend.event_processing import event_accumulator
from tensorboard.backend.event_processing.event_accumulator import ScalarEvent

PREFIX_TENSORFLOW_FILE = "events.out.tfevents."


def process_results(experiment_name: str, sub_directory: str, max_reward: float, task: str):
    directory_path_of_experiment = Path("experiments") / sub_directory / experiment_name

    if not Path.is_dir(directory_path_of_experiment):
        raise NotADirectoryError(f"{directory_path_of_experiment} does not exist")

    tensorflow_files = get_tensorflow_files(directory_path_of_experiment)

    extracted_tensorflow_data = extract_data_from_tensorflow_files(tensorflow_files, max_reward)

    restructured_data = restructure_extracted_tensorflow_data(extracted_tensorflow_data)

    result_data_file = directory_path_of_experiment / "result_data.json"
    if result_data_file.is_file():
        raise Exception(f"Result data file {result_data_file} already exists")

    with open(directory_path_of_experiment / "result_data.json", "w") as result_data_file:
        result_data_file.write(json.dumps(restructured_data))

    process_extracted_tensorflow_data(restructured_data, directory_path_of_experiment, task)


def process_extracted_tensorflow_data(data: dict[str, dict[str, list[tuple[int, numbers.Number]]]],
                                      directory_path_of_experiment: Path, task: str):
    graphic_directory = directory_path_of_experiment / "graphics"

    if graphic_directory.is_dir():
        raise Exception(f"Graphic directory {graphic_directory} already exists")

    graphic_directory.mkdir()

    for tag in data:
        print(f"Generate graphic for: {task}_{tag}")
        generate_graphics_for_tag(tag, data[tag], graphic_directory, task)


def generate_graphics_for_tag(tag: str, data: dict[str, list[tuple[int, numbers.Number]]], graphic_directory: Path,
                              task: str):
    data = convert_lists_of_step_values(data)

    data = list(sorted(list(data.items()), key=lambda x: x[0]))

    # Initialize lists to store the percentiles and mean for each saved training step
    training_steps = []
    percentile_25_values = []
    percentile_50_values = []
    percentile_75_values = []
    mean_values = []
    minimal_values = []
    maximal_values = []

    # Calculate percentiles and mean for each saved training step
    for x, values in data:
        training_steps.append(x)
        values = list(filter(lambda value: value is not None, values))
        percentile_25_values.append(np.percentile(values, 25))
        percentile_50_values.append(np.percentile(values, 50))
        percentile_75_values.append(np.percentile(values, 75))
        mean_values.append(np.mean(values))
        minimal_values.append(np.min(values))
        maximal_values.append(np.max(values))

    fig, ax = plt.subplots(figsize=(6, 4))

    # Fill the area between the 25th and 75th percentiles
    ax.fill_between(training_steps, minimal_values, maximal_values, color='grey', alpha=0.3)
    # plt.fill_between(training_steps, percentile_25_values, percentile_75_values, color='grey', alpha=0.3)

    # Plot the percentiles and mean
    ax.plot(training_steps, percentile_25_values, color='red', linestyle='--', label='25th percentile')
    ax.plot(training_steps, percentile_50_values, color='green', linestyle='--', label='50th percentile (Median)')
    ax.plot(training_steps, percentile_75_values, color='blue', linestyle='--', label='75th percentile')
    ax.plot(training_steps, mean_values, color='black', label='Mean', linestyle='-')

    fontsize = 18
    x = training_steps
    xmin, xmax = np.min(x), np.max(x)
    x_range = xmax - xmin
    ax.set_xlim(xmin, xmax)

    # reasonable distribution of ticks (max. 5)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, prune="both", min_n_ticks=4))

    # dynamic formatter: depending on data area
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_scientific(True)

    puffer = 1.1
    # cases for scale notation
    if x_range < 1e3 * puffer:
        formatter.set_scientific(False)  # normale Zahlen
    elif x_range < 1e6 * puffer:
        formatter.set_powerlimits((3, 3))  # 10e3
    else:
        formatter.set_powerlimits((6, 6))  # 10e6

    ax.xaxis.set_major_formatter(formatter)
    ax.xaxis.offsetText.set_size(fontsize)

    # set tick fontsize
    ax.tick_params(axis='x', labelsize=fontsize)
    ax.tick_params(axis='y', labelsize=fontsize)

    if tag in ["mean10_performance_value", "performance_value", "reward_greedy_strategy", "success_greedy_strategy"]:
        ax.set_ylim(-0.1, 1.1)
    else:
        ax.set_ylim(bottom=-0.1)

    tag_graphic_save_path = graphic_directory / f"{task}_{tag}.pdf"

    if tag_graphic_save_path.is_file():
        raise FileExistsError(f"{tag_graphic_save_path} already exists")

    #plt.tight_layout()
    fig.subplots_adjust(left=0.15, right=0.95, top=0.95, bottom=0.15)
    plt.savefig(tag_graphic_save_path)
    plt.close()


def convert_lists_of_step_values(data: dict[str, list[tuple[int, numbers.Number]]]) -> dict[int, list[numbers.Number]]:
    new_data = {}
    for _, data_points in data.items():
        steps = list(map(lambda step_value_pair: step_value_pair[0], data_points))
        for step in steps:
            if step not in new_data:
                new_data[step] = []

    for experiment_run_name in data:
        current_data = data[experiment_run_name]
        for step in new_data.keys():
            result_step_value_pair_list = list(filter(lambda step_value_pair: step_value_pair[0] <= step, current_data))

            if len(result_step_value_pair_list) == 0:
                new_data[step].append(None)
            else:
                data_value = list(sorted(result_step_value_pair_list, key=lambda step_value_pair: step_value_pair[0]))[
                    -1]

                new_data[step].append(data_value[1])

    return new_data


def restructure_extracted_tensorflow_data(data: dict[str, dict[str, list[tuple[int, numbers.Number]]]]) -> dict[
    str, dict[str, list[tuple[int, numbers.Number]]]]:
    result_dictionary = {}
    for experiment_run_name in data:
        for tag_name in data[experiment_run_name]:
            if not tag_name in result_dictionary:
                result_dictionary[tag_name] = {}
            result_dictionary[tag_name][experiment_run_name] = data[experiment_run_name][tag_name]

    return result_dictionary


def extract_data_from_tensorflow_files(tensorflow_files: List[Path], max_reward: float) -> dict[
    str, dict[str, list[tuple[int, numbers.Number]]]]:
    result = {}
    for tensorflow_file in tensorflow_files:
        result[tensorflow_file.name] = extract_scalar_values_from_tensorflow_event_file(tensorflow_file, max_reward)

    return result


def get_tensorflow_files(directory_path_of_experiment: Path) -> List[Path]:
    tensorflow_files = []
    for directory_item in directory_path_of_experiment.iterdir():

        if not directory_item.is_dir():
            continue

        experiment_run_directory = directory_item
        for run_directory_item in experiment_run_directory.iterdir():

            if run_directory_item.is_file() and run_directory_item.name.startswith(PREFIX_TENSORFLOW_FILE):
                tensorflow_files.append(run_directory_item)

    return tensorflow_files


def extract_scalar_values_from_tensorflow_event_file(event_file_path: Path, max_reward: float) -> dict[
    str, list[tuple[int, numbers.Number]]]:
    # Create an EventAccumulator object
    ea = event_accumulator.EventAccumulator(str(event_file_path),
                                            size_guidance={
                                                event_accumulator.SCALARS: 0,
                                                event_accumulator.IMAGES: 0,
                                                event_accumulator.HISTOGRAMS: 0
                                            })

    # Load the events from the file
    ea.Reload()

    # Get scalar tags
    scalar_tags = ea.Tags()['scalars']

    result: dict[str, list[tuple[int, numbers.Number]]] = {}
    # Extract data for each scalar tag
    for scalar_tag in scalar_tags:
        scalars: List[ScalarEvent] = ea.Scalars(scalar_tag)

        if scalar_tag in result:
            raise KeyError(f"Scalar {scalar_tag} already exists")

        if scalar_tag in ["mean10_performance_value", "performance_value", "reward_greedy_strategy"]:
            result[scalar_tag] = list(map(lambda scalar: (scalar.step, (scalar.value / max_reward)), scalars))
        else:
            result[scalar_tag] = list(map(lambda scalar: (scalar.step, scalar.value), scalars))

    return result


def calc_avg_time(directory_path_of_experiment, sub_directory):
    directory_path_of_experiment = Path("experiments").absolute() / sub_directory / experiment_name

    needed_times = []
    for directory_item in directory_path_of_experiment.iterdir():

        if not directory_item.is_dir():
            continue

        config_file_path = directory_item / "config.json"

        with open(config_file_path, "r") as config_file:
            config = json.load(config_file)

        needed_time_for_run = config["time_needed"]
        needed_times.append(float(needed_time_for_run))

    avg_time = np.mean(needed_times)

    avg_time_file_path = directory_path_of_experiment / "avg_time.txt"

    with open(avg_time_file_path, "w") as avg_time_file:
        avg_time_file.write(f"times: {needed_times}\n")
        avg_time_file.write(f"avg_time: {avg_time}")


if __name__ == "__main__":
    max_rewards = {
        "corners": 25,
        "diagonal": 13,
        "post": 13,
        "rml": 13
    }
    sub_directory = "WithSRMConstruction"
    all_experiments = True
    delete = False
    with_times = True
    with_results = True

    if all_experiments:
        if delete:
            for experiment_name in os.listdir(Path("experiments") / sub_directory):
                experiment_path = (Path("experiments") / sub_directory / Path(str(experiment_name))).absolute()
                try:
                    if with_results:
                        graphics_directory = (experiment_path / "graphics")
                        rmtree(graphics_directory)
                        results_data_path = experiment_path / "result_data.json"
                        os.remove(results_data_path)
                    if with_times:
                        avg_time_path = experiment_path / "avg_time.txt"
                        os.remove(avg_time_path)
                except:
                    pass

        else:
            for experiment_name in os.listdir(Path("experiments") / sub_directory):
                print("generate for: ", experiment_name)
                experiment_name = str(experiment_name)
                try:
                    if with_times:
                        calc_avg_time(experiment_name, sub_directory)
                    if with_results:
                        task = experiment_name.split('_')[-2]
                        max_reward = max_rewards[task]
                        process_results(experiment_name, sub_directory, max_reward, task)
                except:
                    pass
    else:
        experiment_name = "cornersNew_corners_25"
        if with_times:
            calc_avg_time(experiment_name, sub_directory)
        if with_results:
            task = experiment_name.split('_')[-2]
            max_reward = max_rewards[task]
            process_results(experiment_name, sub_directory, max_reward, task)
