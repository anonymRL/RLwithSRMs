import json
import keyboard
import numpy as np
import os
import sys
import time
import torch

from pathlib import Path
from mylogger.logger import logger

directory_path = os.path.dirname(os.path.abspath(__file__))

while os.path.basename(directory_path) != "src":
    directory_path = os.path.dirname(directory_path)
if directory_path not in sys.path:
    sys.path.append(directory_path)

# project imports
from learning_algorithms_config import Tabular_Methods_Learning_Config as config
from environments.grid_worlds.grid_environment_with_labeling_function import GridEnvWithLabelingFunction
from learning_algorithm_cores.rms.learning_algorithm_rm_core import Learning_Algorithm_Rm_Core
from module_utils import get_class
from reward_machines.RewardMachine.reward_machine import RewardMachine

DIRECTORY_PATH = Path(__file__).parent


class Actor:
    def __init__(self, reward_machine: RewardMachine, q_tables):
        self.reward_machine = reward_machine
        self.q_tables = q_tables

    def act(self, observation):
        q_values = self.q_tables[self.reward_machine.current_state][observation]
        highest_q_value = np.max(q_values)
        best_actions = list(filter(lambda action: q_values[action] == highest_q_value, range(len(q_values))))
        action = np.random.choice(best_actions)
        return action

    def reset(self):
        self.reward_machine.reset()

    def stepRewardMachine(self, propositional_symbols):
        _, _ = self.reward_machine(propositional_symbols)


class QRM_Learning_Core(Learning_Algorithm_Rm_Core):
    """
    Learning core for QRM.
    Implements the main logic for training and evaluating a QRM agent
    """
    def __init__(self, target_reward_machine_file_path: Path, environment_class, wrapper_class,
                 experiment_directory_path: Path = None):
        """
        :param target_reward_machine_file_path: Path to the reward machine that is used in the environment
        :type target_reward_machine_file_path: Path
        :param environment_class: Class of the environment. Here, the class itself is passed, not an instance of the class
        :param wrapper_class: Wrapper class for the environment. Here, the class itself is passed, not an instance of the class
        :param experiment_directory_path: Path to the directory where experiment data will be stored.
        :type experiment_directory_path: Path
        """
        # hyper_parameters
        self.epsilon_init = config.EPSILON
        self.epsilon = self.epsilon_init
        self.epsilon_decay = config.EPSILON_DECAY
        self.gamma = config.GAMMA
        self.learning_rate_init = config.LEARNING_RATE
        self.learning_rate = self.learning_rate_init
        self.learning_rate_decay = config.LEARNING_RATE_DECAY
        self.log_frequency = config.LOG_FREQUENCY
        self.max_epoch_steps = config.MAX_EPOCH_STEPS
        self.min_epoch_steps = config.MIN_EPOCH_STEPS
        self.q_init = config.Q_INIT
        self.target_reward_machine_file_path = target_reward_machine_file_path
        self.use_epoch_steps_degeneration = config.USE_EPOCH_STEPS_DEGENERATION

        # logging values and metrics
        self.experiment_directory_path = experiment_directory_path
        self.performance_value_history = []
        self.reward_history = []
        self.total_reward = 0
        self.total_reward_step = 0
        self.frequency_save_model_params = config.FREQUENCY_SAVE_MODEL_PARAMS

        # initialize components that are needed for learning algorithm
        self.environment_class = environment_class
        self.wrapper_class = wrapper_class
        self.with_visualizer = config.With_Visualizer
        self.environment, self.environment_name = self._make_environment(self.with_visualizer)
        self.number_of_actions = int(self.environment.action_space.n)
        self.actions = range(self.number_of_actions)
        self.q_tables = None
        self.total_steps = -1
        self.epoch_index = 0

    def save_q_functions(self, sub_directory_name: int | str):
        step_model_path = self.experiment_directory_path / "models" / f"models_{sub_directory_name}"
        os.makedirs(step_model_path, exist_ok=True)
        torch.save(self.q_tables, step_model_path / "q_tables.pt")
        for idx, q_table in self.q_tables.items():
            torch.save(q_table, step_model_path / f"q_table{idx}.pt")

    def _make_environment(self, with_visualizer=True) -> tuple[GridEnvWithLabelingFunction, str]:
        environment = self.environment_class(with_visualizer)
        environment_name = type(environment).__name__
        reward_machine = RewardMachine()
        reward_machine.load_reward_machine_from_file(self.target_reward_machine_file_path)
        environment = self.wrapper_class(environment, reward_machine)
        return environment, environment_name

    def init_q_functions(self, reward_machine: RewardMachine):
        self.number_of_init_calls += 1
        logger.log("number_of_init_calls", self.number_of_init_calls, self.total_steps)

        q_tables = {}
        for state in reward_machine.states:
            q_tables[str(state)] = {}

        self.q_tables = q_tables
        self.epsilon = self.epsilon_init
        self.learning_rate = self.learning_rate_init

    def episode(self, reward_machine: RewardMachine):

        self.epoch_index += 1
        epoch_index = self.epoch_index

        self.reward_history.append(0.0)

        # if activated, maximum steps for later epochs are lower than for earlier epochs, scaled by epsilon ** epoch_number
        if self.use_epoch_steps_degeneration:
            max_steps_for_epoch = self.max_epoch_steps * self.epsilon
            if max_steps_for_epoch < self.min_epoch_steps:
                max_steps_for_epoch = self.min_epoch_steps
        else:
            max_steps_for_epoch = self.max_epoch_steps

        print("max_steps_for_epoch: ", max_steps_for_epoch)

        observations = []
        rewards = []
        rm_rewards = []
        observation, _ = self.environment.reset()
        observation = tuple(observation.astype(int))
        self.environment.show()
        reward_machine.reset()

        epoch_reward = 0
        epoch_steps = 0
        while epoch_steps < max_steps_for_epoch:
            self.total_steps += 1
            epoch_steps += 1

            if observation not in self.q_tables[reward_machine.current_state]:
                self.q_tables[reward_machine.current_state][observation] = [self.q_init] * self.number_of_actions

            # epsilon-greedy policy
            if torch.rand(1).item() < self.epsilon:
                action = torch.randint(0, self.number_of_actions, [1]).item()
            else:
                q_values = self.q_tables[reward_machine.current_state][observation]
                highest_q_value = np.max(q_values)
                best_actions = list(filter(lambda action: q_values[action] == highest_q_value, self.actions))
                action = np.random.choice(best_actions)

            next_observation, reward, done, _, _, propositional_symbols = self.environment.step(action)
            next_observation = tuple(next_observation.astype(int))

            self.reward_history[-1] += reward

            if self.total_steps % 500 == 0:
                self.environment.show()

            rm_reward, _ = reward_machine(propositional_symbols)
            observations.append(next_observation)
            rewards.append(reward)
            rm_rewards.append(rm_reward)

            # QRM multi-update
            for rm_state in reward_machine.states:
                rm_reward, rm_next_state, rm_done = reward_machine.get_nextState_reward_done(rm_state,
                                                                                             propositional_symbols)

                # Initialize Q_table entries for current observation if they do not exist yet
                if observation not in self.q_tables[rm_state]:
                    self.q_tables[rm_state][observation] = [self.q_init] * self.number_of_actions

                # Initialize Q_table entries for next observation if they do not exist yet
                if next_observation not in self.q_tables[rm_next_state]:
                    self.q_tables[rm_next_state][next_observation] = [self.q_init] * self.number_of_actions

                # Calculate TD error
                if rm_done:
                    _delta = rm_reward - self.q_tables[rm_state][observation][action]
                else:
                    next_q_values = self.q_tables[rm_next_state][next_observation]
                    next_q_value = np.max(next_q_values)

                    _delta = rm_reward + self.gamma * next_q_value - self.q_tables[rm_state][observation][action]

                # Update Q-value
                self.q_tables[rm_state][observation][action] += self.learning_rate * _delta

            epoch_reward += reward
            self.total_reward_step += reward

            if self.total_steps % self.frequency_save_model_params == 0:
                self.save_q_functions(str(self.total_steps))

            observation = next_observation

            # log metrics
            if self.total_steps % self.log_frequency == 0:

                # mean 50 reward
                last_50_epoch_rewards = self.reward_history[-51:-1]
                mean_50_reward = np.mean(last_50_epoch_rewards) if len(last_50_epoch_rewards) > 0 else 0
                logger.log("mean50_reward", mean_50_reward, self.total_steps)

                # performance value
                performance_value, _ = self._generate_performance_value(self.q_tables, self.target_reward_machine_file_path, self.number_of_actions)
                self.performance_value_history.append(performance_value)
                logger.log("performance_value", performance_value, self.total_steps)

                # mean 10 performance value
                last_10_performance_values = self.performance_value_history[-10:]
                mean_10_performance_value = np.mean(last_10_performance_values) if len(last_10_performance_values) > 0 else 0
                logger.log("mean10_performance_value", mean_10_performance_value, self.total_steps)

                # greedy strategy
                reward_greedy_strategy, proportion_successful = self._generate_performance_value(self.q_tables,
                                                                           self.target_reward_machine_file_path,
                                                                           self.number_of_actions, number_of_runs=1,
                                                                           epsilon=0.0)
                logger.log("success_greedy_strategy", proportion_successful, self.total_steps)
                logger.log("reward_greedy_strategy", reward_greedy_strategy, self.total_steps)

                success_greedy_strategy = (proportion_successful == 1)

                if success_greedy_strategy > 0:
                    self.save_q_functions(f"success_greedy_strategy_{self.total_steps}")

                logger.log("total_reward_step", self.total_reward_step, self.total_steps)
                logger.log("total_reward", self.total_reward, self.total_steps)

                self.total_reward_step = 0

            if done:
                break

        self.total_reward += epoch_reward

        print("--------------------")
        print(f"Epoch {epoch_index} reward: {epoch_reward}")
        print(f"Needed steps for this epoch: {epoch_steps}")
        print(f"Total reward: {self.total_reward}")
        logger.log("epsilon", self.epsilon, epoch_index)
        logger.log("learning_rate", self.learning_rate, epoch_index)
        logger.log("needed_steps", epoch_steps, epoch_index)
        logger.log("epoch_number", epoch_index, self.total_steps)

        self.epsilon = self.epsilon * self.epsilon_decay
        self.learning_rate = self.learning_rate * self.learning_rate_decay

    def _generate_performance_value(self, q_tables, reward_machine_file_name: Path, number_of_actions: int, number_of_runs: int = config.PERFORMANCE_METRIC_NUMBER_OF_RUNS, epsilon: float = config.PERFORMANCE_METRIC_EPSILON) -> np.floating:

        result_rewards = []

        environment, _ = self._make_environment(False)
        reward_machine = RewardMachine()
        reward_machine.load_reward_machine_from_file(reward_machine_file_name)

        actions = range(number_of_actions)

        number_of_successful_runs = 0
        for run in range(number_of_runs):
            print("Run step: ", run)
            observation, _ = environment.reset()
            observation = tuple(observation.astype(int))
            reward_machine.reset()

            result_rewards.append(0.0)

            for run_step in range(config.PERFORMANCE_METRIC_MAX_STEPS):

                if observation not in q_tables[str(reward_machine.current_state)]:
                    q_tables[str(reward_machine.current_state)][observation] = [self.q_init] * number_of_actions

                if torch.rand(1).item() < epsilon:
                    action = torch.randint(0, number_of_actions, [1]).item()
                else:
                    q_values = q_tables[str(reward_machine.current_state)][observation]
                    highest_q_value = np.max(q_values)
                    best_actions = list(filter(lambda action: q_values[action] == highest_q_value, actions))
                    # action = np.random.choice(best_actions)
                    # take every time first action to avoid agent randomization by generating performance value
                    action = best_actions[0]

                next_observation, reward, terminated, truncated, _, propositional_symbols = environment.step(action)
                next_observation = tuple(next_observation.astype(int))

                done = terminated or truncated

                _, _ = reward_machine(propositional_symbols)

                result_rewards[-1] += reward

                if done:
                    number_of_successful_runs += 1
                    break

                observation = next_observation

        performance_value = np.mean(result_rewards)

        proportion_successful = number_of_successful_runs / number_of_runs

        return performance_value, proportion_successful

    def _load_q_functions_from_files(self, file_path: Path):
        q_tables = torch.load(file_path / "q_tables.pt", weights_only=False)

        return q_tables

    def testActor(self, learned_reward_machine_file_path: Path, models_path: Path):
        environment, _ = self._make_environment()

        reward_machine = RewardMachine()
        reward_machine.load_reward_machine_from_file(learned_reward_machine_file_path)

        q_tables = self._load_q_functions_from_files(models_path)

        actor = Actor(reward_machine, q_tables)

        observation, _ = environment.reset()
        actor.reset()
        environment.show()

        use_keyboard = True
        print("---------------------------------------------------------------------")
        print("use up, down, left, right key for own action")
        print("use key s to execute one action from policy")
        print("use key q to exit keyboard mode, policy automatic modus will be used")
        print("---------------------------------------------------------------------")
        while True:
            time.sleep(0.5)
            print("Observation: ", observation)
            print("Current SRM state: ", actor.reward_machine.current_state)

            observation = tuple(observation)
            action = actor.act(observation)

            while use_keyboard:
                if keyboard.is_pressed('up'):
                    print("Up arrow key pressed")
                    action = 0
                    break
                elif keyboard.is_pressed('right'):
                    print("Right arrow key pressed")
                    action = 1
                    break
                elif keyboard.is_pressed('down'):
                    action = 2
                    print("Down arrow key pressed")
                    break
                elif keyboard.is_pressed('left'):
                    action = 3
                    print("Left arrow key pressed")
                    break
                elif keyboard.is_pressed('s'):
                    print("Execute action from policy")
                    break
                elif keyboard.is_pressed('q'):
                    print("You pressed 'q'. Exiting keyboard modus")
                    use_keyboard = False
                    break

            print("Selected Action: ", action)

            next_observation, _, done, _, _, propositional_symbols = environment.step(action)
            actor.stepRewardMachine(propositional_symbols)

            environment.show()

            if done:
                break

            observation = next_observation


if __name__ == "__main__":
    # This part is used to directly test a trained agent from command line
    models_path = DIRECTORY_PATH / "models/models_final/"

    if not os.path.exists(DIRECTORY_PATH / "config.json"):
        raise FileNotFoundError("config.json")

    with open(DIRECTORY_PATH / "config.json", "r") as config_file:
        config = json.load(config_file)

    target_reward_machine_file_name = config["target_reward_machine_file_name"]

    if target_reward_machine_file_name is None or type(target_reward_machine_file_name) != str:
        raise TypeError

    target_reward_machine_file_name = Path(target_reward_machine_file_name)

    target_reward_machine_file_path = DIRECTORY_PATH / "rms" / target_reward_machine_file_name.stem / target_reward_machine_file_name.name

    if not os.path.exists(target_reward_machine_file_path):
        raise FileNotFoundError(target_reward_machine_file_path)

    if not os.path.exists(models_path):
        raise FileNotFoundError(models_path)

    environment_class_name = config["environment_class_name"]
    wrapper_class_name = config["wrapper_class_name"]

    environment_class = get_class("environment", environment_class_name)
    wrapper_class = get_class("wrapper", wrapper_class_name)

    qrm = QRM_Learning_Core(target_reward_machine_file_path, environment_class, wrapper_class)

    qrm.testActor(target_reward_machine_file_path, models_path)
