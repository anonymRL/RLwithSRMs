# Reinforcement Learning with Symbolic Reward Machines

## Prerequisites

- Python 3.14
- Dependencies: `requirements.txt`

## Project Structure

```
src/
├── learning_algorithms/          # Learning algorithms (with given RM/SRM and baselines)
│   ├── base/                     # Baseline: Q-Learning, DQN
│   ├── rm/                       # QRM, DQRM
│   └── srm/                      # QSRM, DQSRM
├── srm_learning_algorithms/      # LSRM methods
│   └── learning_algorithms/
│       ├── QSRM/                 # LSRM based on QRM
│       │   ├── with_given_formulas/
│       │   └── with_formula_templates/
│       └── Deep_QSRM/           # LSRM based on DQRM
│           ├── with_given_formulas/
│           └── with_formula_templates/
├── learning_algorithm_cores/     # Core implementations of the algorithms
├── environments/                 # Environments (Office World, Mountain Car)
├── reward_machines/              # RM and SRM implementations
├── results_finished/             # Result processing and plot generation
├── mylogger/                     # TensorBoard and W&B logging
├── config.py                     # Global settings (W&B)
└── learning_algorithms_config.py # Hyperparameter configuration
```

## Running Experiments

Each experiment is launched via a dedicated **start script** located in the respective algorithm's directory.

### Learning Algorithms (with given RM/SRM)

Select the algorithm and environment, then run the corresponding start script:

```bash
# Example: QSRM on Office World (Task: post)
python learning_algorithms/srm/QSRM_Learning/start_script_office_task_post.py

# Example: Deep QSRM on Office World (Task: diagonal)
python learning_algorithms/srm/Deep_QSRM_Learning/start_script_office_task_diagonal.py

# Example: QRM on Office World (Task: post)
python learning_algorithms/rm/QRM_Learning/start_script_office_task_post.py

# Example: Baseline Q-Learning on Office World (Task: post)
python learning_algorithms/base/q_learning/start_script_office_task_post.py

# Example: Deep Q-Learning on Mountain Car (Task: rml)
python learning_algorithms/base/deep_q_learning/start_script_mountain_car_task_rml.py
```

### LSRM Methods

```bash
# Example: Deep QSRM with given formulas (Office, Task: post)
python srm_learning_algorithms/learning_algorithms/Deep_QSRM/with_given_formulas/start_script_office_task_post.py

# Example: QSRM with formula templates (Office, Task: diagonal)
python srm_learning_algorithms/learning_algorithms/QSRM/with_formula_templates/start_script_office_task_diagonal.py
```

Each start script launches **6 parallel runs** with different seeds by default. The number of runs can be adjusted via `NUMBER_OF_RUNS` in the respective script.

## Results

After experiments complete, the results are automatically copied to:

```
results_finished/experiments/{ExperimentType}/{experiment_run_name}/
```

where `ExperimentType` is either `PureLearning` (baselines, (D)QRM, (D)QSRM) or `WithSRMConstruction` (LSRM methods).

Each experiment run contains TensorBoard event files, saved models, learned (S)RMs, used environment, used core algorithm, and a `config.json`.

## Processing Results and Generating Plots

Results are processed using `process_results.py`:

1. In `results_finished/process_results.py`, set the `sub_directory` variable in the `__main__` section to the experiment type name (e.g. `"PureLearning"` or `"WithSRMConstruction"`)
2. Run the script:

```bash
cd results_finished
python process_results.py
```

The script will:
- Read TensorBoard event files from all runs of an experiment
- Compute percentiles (25th, 50th, 75th) of multiple metrics including mean10 performance values across runs
- Generate PDF plots in a `graphics/` folder within each experiment directory

## Configuration

### Hyperparameters

Hyperparameters are defined in `learning_algorithms_config.py` with separate config classes for:

- **Tabular methods**: `Tabular_Methods_Learning_Config` (Q-Learning, QRM, QSRM)
- **Deep methods**: `Deep_Methods_Learning_Config` (DQN, DQRM, DQSRM)
- **LSRM variants**: dedicated config classes with `NUMBER_OF_EPOCHS`, `NUMBER_OF_ADDITIONAL_EPOCHS` and `EPISODE_TRUNCATION_LIMIT`

### Logging

Weights & Biases logging can be enabled/disabled in `config.py`:

```python
class Setting():
    LOGGER_WITH_WANDB = False  # set to True to enable W&B
    LOGGER_WANDB_ENTITY_NAME = "..."
    LOGGER_WANDB_PROJECT_NAME = "..."
```
