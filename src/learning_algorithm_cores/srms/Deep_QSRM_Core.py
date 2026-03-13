import json
import keyboard
import numpy as np
import os
import sys
import time
import torch

from pathlib import Path
from torch import Tensor
from torch.optim import Optimizer
from mylogger.logger import logger
from typing import List

directory_path = os.path.dirname(os.path.abspath(__file__))

while os.path.basename(directory_path) != "src":
    directory_path = os.path.dirname(directory_path)
if directory_path not in sys.path:
    sys.path.append(directory_path)

# project imports
from learning_algorithms_config import Deep_Methods_Learning_Config as config
from learning_algorithm_cores.srms.learning_algorithm_srm_core import Learning_Algorithm_Srm_Core
from learning_algorithms.utils.network import Network
from learning_algorithms.utils.replay_memory import ReplayMemory
from module_utils import get_class
from reward_machines.SymbolicRewardMachine.state import State
from reward_machines.SymbolicRewardMachine.symbolic_reward_machine import SymbolicRewardMachine

DIRECTORY_PATH = Path(__file__).parent


class Actor:
    def __init__(self, reward_machine: SymbolicRewardMachine, networks: dict[str, Network], device: str):
        self.reward_machine = reward_machine
        self.q_networks = networks
        self.device = device

    def act(self, observation) -> int:
        reward_machine_state = self.reward_machine.current_state.state_name
        q_values = self.q_networks[reward_machine_state](torch.tensor(observation).float().unsqueeze(0).to(self.device))
        action = q_values.argmax(dim=-1).item()
        return action

    def reset(self):
        self.reward_machine.reset()

    def stepRewardMachine(self, observation):
        _, _ = self.reward_machine(observation)


class Deep_QSRM_Learning_Core(Learning_Algorithm_Srm_Core):
    """
    Learning core for DQSRM.
    Implements the main logic for training and evaluating a DQSRM agent
    """

    def __init__(self, target_reward_machine_file_path: Path, environment_class, wrapper_class, experiment_directory_path: Path = None):
        """
        :param target_reward_machine_file_path: Path to the reward machine that is used in the environment
        :type target_reward_machine_file_path: Path
        :param environment_class: Class of the environment. Here, the class itself is passed, not an instance of the class
        :param wrapper_class: Wrapper class for the environment. Here, the class itself is passed, not an instance of the class
        :param experiment_directory_path: Path to the directory where experiment data will be stored.
        :type experiment_directory_path: Path
        """
        # hyper_parameters
        self.batch_size = config.BATCH_SIZE
        self.epsilon_init = config.EPSILON
        self.epsilon = self.epsilon_init
        self.epsilon_decay = config.EPSILON_DECAY
        self.frequency_update_target_network = config.FREQUENCY_UPDATE_TARGET_NETWORK
        self.gamma = config.GAMMA
        self.learning_rate = config.LEARNING_RATE
        self.loss_function = torch.nn.MSELoss()
        self.use_epoch_steps_degeneration = config.USE_EPOCH_STEPS_DEGENERATION
        self.max_epoch_steps = config.MAX_EPOCH_STEPS
        self.min_epoch_steps = config.MIN_EPOCH_STEPS
        self.replay_memory_size = config.REPLAY_MEMORY_SIZE
        self.samples_per_update = config.SAMPLES_PER_UPDATE
        self.target_reward_machine_file_path = target_reward_machine_file_path

        # logging values and metrics
        self.experiment_directory_path = experiment_directory_path
        self.models_directory_path = experiment_directory_path / "models" if experiment_directory_path is not None else None
        self.log_frequency = config.LOG_FREQUENCY
        self.performance_value_history = []
        self.frequency_save_model_params = config.FREQUENCY_SAVE_MODEL_PARAMS
        self.reward_history = []
        self.total_reward = 0
        self.total_reward_step = 0

        # initialize components that are needed for learning algorithm
        self.device = config.DEVICE
        self.environment_class = environment_class
        self.wrapper_class = wrapper_class
        self.with_visualizer = config.With_Visualizer
        self.environment, self.environment_name = self._make_environment(self.with_visualizer)
        self.observation_space_size = self.environment.observation_space.shape[0]
        self.max_values, self.min_values = self.environment.max_values, self.environment.min_values
        self.q_networks: dict[str, Network] = None
        self.q_target_networks: dict[str, Network] = None
        self.optimizers: dict[str, Optimizer] = None
        self.replay_buffer: ReplayMemory = None
        self.number_of_actions = int(self.environment.action_space.n)
        self.total_steps = 0
        self.epoch_index = 0

        print("Device: ", self.device)

    def _update_q_networks(self, srm: SymbolicRewardMachine):
        for update_index in range(self.samples_per_update):

            new_priorities = torch.zeros(self.batch_size).float().to(self.device)

            sample: List[Tensor] = self.replay_buffer.sample(self.batch_size)

            observations, actions, rewards, next_observations, dones, next_states, indices = sample

            next_q_values_for_each_state = torch.zeros(len(srm), self.batch_size).float().to(self.device)

            # "Caching" next_q_values from all networks. Update mechanism can then index this values
            for state in srm.states.get_learnable_states():
                with torch.no_grad():
                    next_q_values_for_each_state[int(state)] = self.q_target_networks[str(state)](
                        next_observations).amax(dim=-1)

            for state in srm.states.get_learnable_states():
                self.optimizers[str(state)].zero_grad()
                rm_rewards = rewards[int(state)]
                rm_dones = dones[int(state)]
                rm_next_states = next_states[int(state)]

                q_values = self.q_networks[str(state)](observations)

                with torch.no_grad():
                    q_target_values = next_q_values_for_each_state.gather(dim=0,
                                                                          index=rm_next_states.unsqueeze(0)).squeeze()

                    q_target_values = rm_rewards + (1 - rm_dones) * self.gamma * q_target_values

                    q_targets = q_values.clone().detach()
                    q_targets[torch.arange(self.batch_size), actions] = q_target_values

                assert q_values.shape == q_targets.shape, f"Q values shape: {q_values.shape} != Q targets shape: {q_targets.shape}"

                new_priorities = new_priorities + (
                        (q_targets.clone().detach() - q_values.clone().detach()) ** 2).detach().sum(-1)

                loss = self.loss_function(q_values, q_targets)
                loss.backward()

                torch.nn.utils.clip_grad_value_(self.q_networks[str(state)].parameters(), 1.0)
                self.optimizers[str(state)].step()

    def _update_q_target_networks(self, srm: SymbolicRewardMachine):
        for state in srm.states.get_learnable_states():
            self.q_target_networks[str(state)].load_state_dict(self.q_networks[str(state)].state_dict().copy())

    def save_q_functions_and_srm_name(self, sub_directory_name: int | str, srm_name: str):
        step_model_path = self.models_directory_path / f"models_{sub_directory_name}"
        os.makedirs(step_model_path, exist_ok=True)
        torch.save(self.q_networks, step_model_path / "q_networks.pt")
        for idx, network in self.q_networks.items():
            torch.save(network.state_dict(), step_model_path / f"q_network{idx}.pt")

        with open(step_model_path / "srm_name", "w") as file:
            file.write(srm_name)

    def episode(self, hypothesis_srm: SymbolicRewardMachine):

        self.epoch_index += 1
        epoch_index = self.epoch_index

        print("--------------------------------------------------------")
        print("Episode: ", epoch_index)
        print("episode_epsilon: ", self.epsilon)
        print("--------------------------------------------------------")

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
        rewards_hypothesis_srm = []
        observation, _ = self.environment.reset()
        self.environment.show()
        hypothesis_srm.reset()

        epoch_reward = 0
        epoch_steps = 0
        while epoch_steps < max_steps_for_epoch:
            self.total_steps += 1
            epoch_steps += 1

            # epsilon-greedy policy
            if torch.rand(1).item() < self.epsilon:
                action = torch.randint(0, self.number_of_actions, [1]).item()
            else:
                with torch.no_grad():
                    action = self.q_networks[str(hypothesis_srm.current_state)](
                        torch.tensor(observation).float().unsqueeze(0).to(self.device)).argmax(dim=-1).item()

            next_observation, reward, terminated, truncated, _ = self.environment.step(action)
            done = terminated or truncated

            if self.total_steps % 500 == 0:
                self.environment.show()

            hypothesis_reward, _ = hypothesis_srm(list(next_observation))
            self.reward_history[-1] += reward

            observations.append(next_observation)
            rewards.append(reward)
            rewards_hypothesis_srm.append(hypothesis_reward)

            # generate values for multi-update
            reward_machine_values: dict[str, tuple[int, float, int, bool]] = {}
            for rm_state in hypothesis_srm.states.get_learnable_states():
                rm_reward: float
                rm_next_state: State
                rm_done: bool
                rm_reward, rm_next_state, rm_done = hypothesis_srm.get_reward_next_state_done(rm_state,
                                                                                              list(next_observation))
                reward_machine_values[str(rm_state)] = (int(rm_state), rm_reward, int(rm_next_state), rm_done)

            self.replay_buffer.push(observation, action, next_observation, reward_machine_values)

            if self.replay_buffer.is_filled(self.batch_size * self.samples_per_update):
                self._update_q_networks(srm=hypothesis_srm)

            if self.total_steps % self.frequency_update_target_network == 0:
                self.environment.show()
                self._update_q_target_networks(srm=hypothesis_srm)

            if self.total_steps % self.frequency_save_model_params == 0:
                self.save_q_functions_and_srm_name(str(self.total_steps), hypothesis_srm.file_path.name)

            epoch_reward += reward
            self.total_reward_step += reward

            observation = next_observation

            # log metrics
            if self.total_steps % self.log_frequency == 0:

                # mean 50 reward
                last_50_epoch_rewards = self.reward_history[-51:-1]
                mean_50_reward = np.mean(last_50_epoch_rewards) if len(last_50_epoch_rewards) > 0 else 0
                logger.log("mean50_reward", mean_50_reward, self.total_steps)

                # performance value
                performance_value, _ = self._generate_performance_value(hypothesis_srm.file_path, self.number_of_actions)
                self.performance_value_history.append(performance_value)
                logger.log("performance_value", performance_value, self.total_steps)

                # mean 10 performance value
                last_10_performance_values = self.performance_value_history[-10:]
                mean_10_performance_value = np.mean(last_10_performance_values) if len(last_10_performance_values) > 0 else 0
                logger.log("mean10_performance_value", mean_10_performance_value, self.total_steps)

                # success greedy strategy
                reward_greedy_strategy, proportion_successful = self._generate_performance_value(hypothesis_srm.file_path,
                                                                          self.number_of_actions,
                                                                          number_of_runs=1, epsilon=0.0)
                logger.log("success_greedy_strategy", proportion_successful, self.total_steps)
                logger.log("reward_greedy_strategy", reward_greedy_strategy, self.total_steps)

                success_greedy_strategy = (proportion_successful == 1)

                if success_greedy_strategy:
                    self.save_q_functions_and_srm_name(f"success_greedy_strategy_{self.total_steps}",
                                                       hypothesis_srm.file_path.name)
                

                logger.log("total_reward_step", self.total_reward_step, self.total_steps)
                logger.log("total_reward", self.total_reward, self.total_steps)
                logger.log("number_of_srm_states", len(hypothesis_srm), self.total_steps)

                self.total_reward_step = 0

            if done:
                break

            # early return
            if rewards != rewards_hypothesis_srm:
                print("early return")
                self.total_reward += epoch_reward
                logger.log("epsilon", self.epsilon, epoch_index)
                logger.log("epoch_number", epoch_index, self.total_steps)
                logger.log("total_reward", self.total_reward, self.total_steps)
                logger.log("number_of_srm_states", len(hypothesis_srm), self.total_steps)

                # if early return, srm is false and thereby we say that needed steps is max_steps_for_epoch
                logger.log("needed_steps", max_steps_for_epoch, epoch_index)

                self.epsilon = self.epsilon * self.epsilon_decay

                return observations, rewards, rewards_hypothesis_srm

        self.total_reward += epoch_reward

        print("--------------------")
        print(f"Epoch {epoch_index} reward: {epoch_reward}")
        print(f"Needed steps for this epoch: {epoch_steps}")
        print(f"Total reward: {self.total_reward}")
        logger.log("epsilon", self.epsilon, epoch_index)
        logger.log("needed_steps", epoch_steps, epoch_index)
        logger.log("epoch_number", epoch_index, self.total_steps)
        logger.log("total_reward", self.total_reward, self.total_steps)
        logger.log("number_of_srm_states", len(hypothesis_srm), self.total_steps)

        self.epsilon = self.epsilon * self.epsilon_decay

        return observations, rewards, rewards_hypothesis_srm

    def init_q_functions(self, srm: SymbolicRewardMachine):
        self.number_of_init_calls += 1
        logger.log("number_of_init_calls", self.number_of_init_calls, self.total_steps)

        q_networks: dict[str, Network] = {}
        q_target_networks: dict[str, Network] = {}
        optimizers = {}
        for state in srm.states.get_learnable_states():
            q_networks[str(state)] = Network(self.observation_space_size, self.number_of_actions, self.max_values, self.min_values,
                                             self.device).to(self.device)
            q_target_networks[str(state)] = Network(self.observation_space_size, self.number_of_actions, self.max_values,
                                                    self.min_values,
                                                    self.device).to(
                self.device)
            q_target_networks[str(state)].load_state_dict(q_networks[str(state)].state_dict())

            optimizers[str(state)] = torch.optim.Adam(
                params=q_networks[str(state)].parameters(),
                lr=self.learning_rate
            )

        if self.replay_buffer is None:
            replay_buffer = ReplayMemory(self.replay_memory_size, self.observation_space_size,
                                         len(list(srm.states.get_learnable_states())), self.device)
        else:
            # reuse up to 10000 high quality samples (better policy than random policy sample it) of last run. Recalculate all values for new SRM
            old_replay_buffer: ReplayMemory = self.replay_buffer
            replay_buffer: ReplayMemory = ReplayMemory(self.replay_memory_size, self.observation_space_size,
                                                       len(list(srm.states.get_learnable_states())), self.device)

            indices = list(range(old_replay_buffer.position))
            if len(indices) > 10000:
                indices = indices[-10000:]
            else:
                if old_replay_buffer.is_filled():
                    pre_indices = list(
                        range(old_replay_buffer.memory_size - (10000 - len(indices)), old_replay_buffer.memory_size))
                    indices = pre_indices + indices

            for index in indices:
                observation, action, _, next_observation, _, _ = old_replay_buffer[index]

                reward_machine_values: dict[str, tuple[int, float, int, bool]] = {}
                for rm_state in srm.states.get_learnable_states():
                    rm_reward: float
                    rm_next_state: State
                    rm_done: bool
                    rm_reward, rm_next_state, rm_done = srm.get_reward_next_state_done(rm_state,
                                                                                       list(
                                                                                           next_observation.cpu().numpy()))
                    reward_machine_values[str(rm_state)] = (int(rm_state), rm_reward, int(rm_next_state), rm_done)

                replay_buffer.push(observation, action, next_observation, reward_machine_values)

            with torch.no_grad():
                observations, actions, rewards, next_observations, dones, next_states, indices = replay_buffer.get_all()

                new_priorities = torch.zeros(len(indices)).float().to(self.device)

                next_q_values_for_each_state = torch.zeros(len(srm), len(indices)).float().to(self.device)

                for state in srm.states.get_learnable_states():
                    next_q_values_for_each_state[int(state)] = q_target_networks[str(state)](
                        next_observations).amax(
                        dim=-1)

                for state in srm.states.get_learnable_states():
                    rm_rewards = rewards[int(state)]
                    rm_dones = dones[int(state)]
                    rm_next_states = next_states[int(state)]

                    q_values = q_networks[str(state)](observations)
                    q_target_values = next_q_values_for_each_state.gather(dim=0,
                                                                          index=rm_next_states.unsqueeze(0)).squeeze()

                    q_target_values = rm_rewards + (1 - rm_dones) * self.gamma * q_target_values

                    q_targets = q_values.clone().detach()
                    q_targets[torch.arange(len(indices)), actions] = q_target_values

                    assert q_values.shape == q_targets.shape, f"Q values shape: {q_values.shape} != Q targets shape: {q_targets.shape}"

                    new_priorities = new_priorities + (
                            (q_targets - q_values) ** 2).sum(-1)

                replay_buffer.update_priorities(indices, new_priorities)

        self.replay_buffer = replay_buffer
        self.q_networks = q_networks
        self.q_target_networks = q_target_networks
        self.optimizers = optimizers
        self.epsilon = self.epsilon_init

    def _generate_performance_value(self, hypothesis_srm_file_name: Path, number_of_actions: int, number_of_runs: int = config.PERFORMANCE_METRIC_NUMBER_OF_RUNS, epsilon: float = config.PERFORMANCE_METRIC_EPSILON) -> np.floating:

        for network in self.q_networks.values():
            network.eval()

        result_rewards = []

        environment, _ = self._make_environment(False)
        reward_machine = SymbolicRewardMachine()
        reward_machine.load_symbolic_reward_machine_from_file(hypothesis_srm_file_name)

        number_of_successful_runs = 0
        for run in range(number_of_runs):
            observation, _ = environment.reset()
            reward_machine.reset()

            result_rewards.append(0.0)

            for run_step in range(config.PERFORMANCE_METRIC_MAX_STEPS):

                if torch.rand(1).item() < epsilon:
                    action = torch.randint(0, number_of_actions, [1]).item()
                else:
                    with torch.no_grad():
                        action = self.q_networks[str(reward_machine.current_state)](
                            torch.tensor(observation).float().unsqueeze(0).to(self.device)).argmax(dim=-1).item()

                next_observation, reward, done, _, _ = environment.step(action)

                _, _ = reward_machine(next_observation)

                result_rewards[-1] += reward

                if done:
                    number_of_successful_runs += 1
                    break

                observation = next_observation

        for network in self.q_networks.values():
            network.train()

        performance_value = np.mean(result_rewards)

        proportion_successful = number_of_successful_runs / number_of_runs

        return performance_value, proportion_successful

    def _make_environment(self, with_visualizer=True):
        environment = self.environment_class(with_visualizer)
        environment_name = type(environment).__name__
        reward_machine = SymbolicRewardMachine(self.experiment_directory_path)
        reward_machine.load_symbolic_reward_machine_from_file(self.target_reward_machine_file_path)
        environment = self.wrapper_class(environment, reward_machine)
        return environment, environment_name

    def load_q_functions_from_files(self, file_path: Path) -> dict[str, Network]:
        q_networks = torch.load(file_path / "q_networks.pt", map_location=self.device, weights_only=False)

        return q_networks

    def testActor(self, learned_reward_machine_file_path: Path, models_path: Path):
        environment, _ = self._make_environment()

        reward_machine = SymbolicRewardMachine()
        reward_machine.load_symbolic_reward_machine_from_file(learned_reward_machine_file_path)

        q_networks: dict[str, Network] = self.load_q_functions_from_files(models_path)

        for network in q_networks.values():
            network.eval()

        actor = Actor(reward_machine, q_networks, self.device)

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

            next_observation, _, done, _, _ = environment.step(action)
            actor.stepRewardMachine(next_observation)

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

    target_reward_machine_file_path = DIRECTORY_PATH / "srms" / target_reward_machine_file_name.stem / target_reward_machine_file_name.name

    if not os.path.exists(target_reward_machine_file_path):
        raise FileNotFoundError(target_reward_machine_file_path)

    if not os.path.exists(models_path):
        raise FileNotFoundError(models_path)

    environment_class_name = config["environment_class_name"]
    wrapper_class_name = config["wrapper_class_name"]

    environment_class = get_class("environment", environment_class_name)
    wrapper_class = get_class("wrapper", wrapper_class_name)

    deep_qsrm = Deep_QSRM_Learning_Core(target_reward_machine_file_path, environment_class, wrapper_class)

    srm_name_file_path = models_path / "srm_name"

    if not os.path.exists(srm_name_file_path):
        raise FileNotFoundError(srm_name_file_path)

    with open(srm_name_file_path, "r") as srm_name_file:
        learned_reward_machine_file_name = Path(srm_name_file.readline())

    learned_reward_machine_file_path = DIRECTORY_PATH / "srms" / learned_reward_machine_file_name.stem / learned_reward_machine_file_name.name

    deep_qsrm.testActor(learned_reward_machine_file_path, models_path)
