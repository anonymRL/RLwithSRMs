import json
import keyboard
import numpy as np
import os
import sys
import time
import torch

from pathlib import Path
from torch import nn, float32, int64
from torch.optim import Optimizer
from mylogger.logger import logger

directory_path = os.path.dirname(os.path.abspath(__file__))

while os.path.basename(directory_path) != "src":
    directory_path = os.path.dirname(directory_path)
if directory_path not in sys.path:
    sys.path.append(directory_path)

# project imports
from learning_algorithms_config import Deep_Methods_Learning_Config as config
from environments.grid_worlds.grid_environment import GridEnv
from module_utils import get_class
from reward_machines.SymbolicRewardMachine.symbolic_reward_machine import SymbolicRewardMachine
from learning_algorithm_cores.base.learning_algorithm_base_core import Learning_Algorithm_Base_Core

DIRECTORY_PATH = Path(__file__).parent

class ReplayMemory:
    def __init__(self, memory_size: int, stack_frame_size: int, observation_space_size: int, device: str):
        self.memory_size = memory_size
        self.observations = torch.zeros((memory_size, stack_frame_size, observation_space_size), dtype=float32).to(device)
        self.actions = torch.zeros(memory_size, dtype=int64).to(device)
        self.rewards = torch.zeros([memory_size], dtype=float32).to(device)
        self.next_observations = torch.zeros((memory_size, stack_frame_size, observation_space_size), dtype=float32).to(device)
        self.dones = torch.zeros([memory_size], dtype=float32).to(device)
        self.position = 0
        self._is_filled = False

    def push(self, observation, action, reward, next_observation, done):
        position = self.position
        self.observations[position] = observation
        self.actions[position] = action
        self.next_observations[position] = next_observation
        self.rewards[position] = reward
        self.dones[position] = done

        self._is_filled = self._is_filled or self.position == self.memory_size - 1
        self.position = (position + 1) % self.memory_size

    def sample(self, batch_size):
        if not self.is_filled(batch_size):
            raise Exception("Memory has not enough examples")

        indices = torch.randint(0, len(self), [batch_size])
        return (
            self.observations[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_observations[indices],
            self.dones[indices],
            indices
        )

    def is_filled(self, request_number: int = -1):
        if request_number >= 0:
            return self._is_filled or self.position >= request_number
        else:
            return self._is_filled

    def __len__(self):
        if self.is_filled():
            return self.memory_size
        else:
            return self.position

    def __getitem__(self, index: int):
        if index < 0 or index >= self.memory_size:
            raise IndexError()

        if not self.is_filled() and index >= self.position:
            raise IndexError("Index is not filled")

        return (
            self.observations[index],
            self.actions[index],
            self.rewards[index],
            self.next_observations[index],
            self.dones[index],
        )

    def get_all(self):
        if self.is_filled():
            indices = range(self.memory_size)
        else:
            indices = range(self.position)

        return (
            self.observations[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_observations[indices],
            self.dones[indices],
            indices
        )



class Network(nn.Module):
    """Neural Network for Deep Q-Learning Baseline."""
    def __init__(self, input_size, output_size, max_values, min_values, device):
        super().__init__()

        self.input_size = input_size
        self.output_size = output_size

        self.linear_layer_1 = nn.Linear(input_size, 256)
        self.linear_layer_2 = nn.Linear(256, 256)
        self.linear_layer_3 = nn.Linear(256, 256)
        self.linear_layer_4 = nn.Linear(256, 64)
        self.linear_layer_5 = nn.Linear(64, output_size)

        self.activation_function = nn.Tanh()
        self.max_values = torch.tensor(max_values).float().unsqueeze(0).unsqueeze(0).to(device)
        self.min_values = torch.tensor(min_values).float().unsqueeze(0).unsqueeze(0).to(device)


    def forward(self, x):
        # Min-Max normalisation
        x = 2 * (x - self.min_values) / (self.max_values-self.min_values) - 1
        x = torch.flatten(x, start_dim=1)
        x = self.activation_function(self.linear_layer_1(x))
        x = self.activation_function(self.linear_layer_2(x))
        x = self.activation_function(self.linear_layer_3(x))
        x = self.activation_function(self.linear_layer_4(x))
        x = self.linear_layer_5(x)
        return x


class Actor:
    """ Actor that is only used for testing-"""
    def __init__(self, network: Network):
        self.q_network = network

    def act(self, observation):
        q_values = self.q_network(torch.tensor(observation).float().unsqueeze(0))
        action = q_values.argmax(dim=-1).item()
        return action


class Deep_Q_Core(Learning_Algorithm_Base_Core):
    """
    Learning core for Deep Q-Learning Baseline algorithm.
    Implements the main logic for training and evaluating a Deep Q-Network (DQN) agent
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
        self.batch_size = config.BATCH_SIZE
        self.epsilon_init = config.EPSILON
        self.epsilon = self.epsilon_init
        self.epsilon_decay = config.EPSILON_DECAY
        self.gamma = config.GAMMA
        self.learning_rate = config.LEARNING_RATE
        self.use_epoch_steps_degeneration = config.USE_EPOCH_STEPS_DEGENERATION
        self.max_epoch_steps = config.MAX_EPOCH_STEPS
        self.min_epoch_steps = config.MIN_EPOCH_STEPS
        self.replay_memory_size = config.REPLAY_MEMORY_SIZE
        self.samples_per_update = config.SAMPLES_PER_UPDATE

        self.loss_function = torch.nn.MSELoss()
        self.target_reward_machine_file_path = target_reward_machine_file_path
        self.device = config.DEVICE

        # logging values and metrics
        self.experiment_directory_path = experiment_directory_path
        self.models_directory_path = experiment_directory_path / "models" if experiment_directory_path is not None else None
        self.performance_value_history = []
        self.reward_history = []
        self.total_reward = 0
        self.total_reward_step = 0
        self.log_frequency = config.LOG_FREQUENCY
        self.frequency_update_target_network = config.FREQUENCY_UPDATE_TARGET_NETWORK
        self.frequency_save_model_params = config.FREQUENCY_SAVE_MODEL_PARAMS

        # initialize components that are needed for learning algorithm
        self.stack_frame_size = 100
        self.environment_class = environment_class
        self.wrapper_class = wrapper_class
        self.with_visualizer = config.With_Visualizer
        self.environment, self.environment_name = self._make_environment(self.with_visualizer)
        self.env_observation_space_size = self.environment.observation_space.shape[0]
        self.observation_space_size = self.environment.observation_space.shape[0] * self.stack_frame_size
        self.max_values, self.min_values = self.environment.max_values, self.environment.min_values
        self.q_network: Network = None
        self.q_target_network: Network = None
        self.optimizer: Optimizer = None
        self.number_of_actions = int(self.environment.action_space.n)
        self.total_steps = 0
        self.epoch_index = 0

        # Replay buffer for experience replay
        self.replay_buffer = ReplayMemory(self.replay_memory_size, self.stack_frame_size, self.env_observation_space_size, self.device)

    def _update_q_network(self):
        """
        Updates the Q-Network based on a batch of samples from the replay buffer.
        """
        if not self.replay_buffer.is_filled(self.batch_size):
            return

        self.optimizer.zero_grad()

        observations, actions, rewards, next_observations, dones, _ = self.replay_buffer.sample(self.batch_size)

        # Compute current estimation of the Q-value for the taken action
        q_values = self.q_network(observations).gather(1, actions.unsqueeze(1)).squeeze()

        # Compute target Q-value using one step TD Learning
        with torch.no_grad():
            q_target_values = rewards.squeeze() + (1 - dones.squeeze()) * self.gamma * self.q_target_network(
                next_observations).amax(dim=-1)

        loss = self.loss_function(q_values, q_target_values)
        loss.backward()

        torch.nn.utils.clip_grad_value_(self.q_network.parameters(), 1.0)

        self.optimizer.step()

    def _update_q_target_network(self):
        self.q_target_network.load_state_dict(self.q_network.state_dict().copy())

    def save_q_function(self, sub_directory_name: int | str):
        step_model_path = self.models_directory_path / f"models_{sub_directory_name}"
        os.mkdir(step_model_path)
        torch.save(self.q_network, step_model_path / "q_network.pt")

    def episode(self):

        self.epoch_index += 1
        epoch_index = self.epoch_index

        print("--------------------------------------------------------")
        print("Episode: ", epoch_index)
        print("episode_epsilon: ", self.epsilon)
        print("--------------------------------------------------------")

        self.reward_history.append(0.0)

        # if activated, maximum steps for later epochs are lower than for earlier epochs, scaled by epsilon ** epoch_number
        if config.USE_EPOCH_STEPS_DEGENERATION:
            max_steps_for_epoch = config.MAX_EPOCH_STEPS * self.epsilon
            if max_steps_for_epoch < config.MIN_EPOCH_STEPS:
                max_steps_for_epoch = config.MIN_EPOCH_STEPS
        else:
            max_steps_for_epoch = config.MAX_EPOCH_STEPS

        print("max_steps_for_epoch: ", max_steps_for_epoch)

        env_observation, _ = self.environment.reset()
        observation = torch.zeros(self.stack_frame_size, self.env_observation_space_size, device=self.device, dtype=float32)
        observation[-1,:] = torch.as_tensor(env_observation, dtype=float32, device=self.device)
        self.environment.show()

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
                    input_tensor = observation.unsqueeze(0)
                    
                    action = self.q_network(input_tensor
                        ).argmax(dim=-1).item()

            env_next_observation, reward, terminated, truncated, _ = self.environment.step(action)
            next_observation = observation.clone()
            next_observation = next_observation.roll(shifts=-1, dims=0)
            next_observation[-1, :] = torch.as_tensor(env_next_observation, dtype=float32, device=self.device)

            done = terminated or truncated

            # update visualization. Do not update every step.
            if self.total_steps % 500 == 0:
                self.environment.show()

            self.reward_history[-1] += reward


            self.replay_buffer.push(observation, action, reward, next_observation, done)

            if self.replay_buffer.is_filled(self.batch_size):
                for _ in range(self.samples_per_update):
                    self._update_q_network()

            if self.total_steps % config.FREQUENCY_UPDATE_TARGET_NETWORK == 0:
                print(f"Total steps: {self.total_steps}")
                self.environment.show()
                self._update_q_target_network()

            if self.total_steps % config.FREQUENCY_SAVE_MODEL_PARAMS == 0:
                print("saving model")
                self.save_q_function(str(self.total_steps))

            epoch_reward += reward
            self.total_reward_step += reward

            observation = next_observation

            # log metrics
            if self.total_steps % self.log_frequency == 0:

                # mean 50 reward
                last_50_epoch_rewards = self.reward_history[-51:-1]
                mean50_reward = np.mean(last_50_epoch_rewards) if len(last_50_epoch_rewards) > 0 else 0
                logger.log("mean50_reward", mean50_reward, self.total_steps)

                # performance value
                performance_value, _ = self._generate_performance_value(self.number_of_actions)
                self.performance_value_history.append(performance_value)
                logger.log("performance_value", performance_value, self.total_steps)

                # mean 10 performance value
                last_10_performance_values = self.performance_value_history[-10:]
                logger.log("mean10_performance_value",
                                       np.mean(last_10_performance_values) if len(
                                           last_10_performance_values) > 0 else 0,
                                       self.total_steps)

                # one run of greedy strategy with epsilon = 0
                reward_greedy_strategy, proportion_successful = self._generate_performance_value(self.number_of_actions, number_of_runs=1, epsilon=0.0)
                logger.log("success_greedy_strategy", proportion_successful, self.total_steps)
                logger.log("reward_greedy_strategy", reward_greedy_strategy, self.total_steps)

                success_greedy_strategy = (proportion_successful == 1)

                if success_greedy_strategy:
                    self.save_q_function(f"success_greedy_strategy_{self.total_steps}")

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
        logger.log("needed_steps", epoch_steps, epoch_index)
        logger.log("epoch_number", epoch_index, self.total_steps)
        logger.log("total_reward", self.total_reward, self.total_steps)

        # decrease epsilon after each epoch: epsilon greedy policy -> greedy policy
        self.epsilon = self.epsilon * self.epsilon_decay

    def init_q_function(self):
        self.number_of_init_calls += 1
        logger.log("number_of_init_calls", self.number_of_init_calls, self.total_steps)

        q_network = Network(self.observation_space_size, self.number_of_actions, self.max_values, self.min_values,
                            self.device).to(self.device)
        q_target_network = Network(self.observation_space_size, self.number_of_actions, self.max_values,
                                   self.min_values,
                                   self.device).to(
            self.device)
        q_target_network.load_state_dict(q_network.state_dict())

        optimizer = torch.optim.Adam(
            params=q_network.parameters(),
            lr=self.learning_rate
        )

        self.q_network = q_network
        self.q_target_network = q_target_network
        self.optimizer = optimizer
        self.epsilon = self.epsilon_init

    def _generate_performance_value(self, number_of_actions: int, number_of_runs: int = config.PERFORMANCE_METRIC_NUMBER_OF_RUNS, epsilon: float = config.PERFORMANCE_METRIC_EPSILON) -> np.floating:

        # set the network to evaluation mode
        self.q_network.eval()

        result_rewards = []

        environment, _ = self._make_environment(False)
        number_of_successful_runs = 0
        for _ in range(number_of_runs):
            env_observation, _ = environment.reset()
            observation = torch.zeros(self.stack_frame_size, self.env_observation_space_size, dtype=float32, device=self.device)
            observation[-1,:] = torch.as_tensor(env_observation, dtype=float32, device=self.device)

            result_rewards.append(0.0)

            for _ in range(config.PERFORMANCE_METRIC_MAX_STEPS):

                if torch.rand(1).item() < epsilon:
                    action = torch.randint(0, number_of_actions, [1]).item()
                else:
                    with torch.no_grad():
                        action = self.q_network(observation.unsqueeze(0)).argmax(dim=-1).item()

                env_next_observation, reward, terminated, truncated, _ = environment.step(action)
                observation = observation.roll(shifts=-1, dims=0)
                observation[-1, :] = torch.as_tensor(env_next_observation,dtype=float32, device=self.device)
                done = terminated or truncated

                result_rewards[-1] += reward

                if done:
                    number_of_successful_runs += 1
                    break


        # set the network back to training mode for further training
        self.q_network.train()

        performance_value = np.mean(result_rewards)

        proportion_successful = number_of_successful_runs/number_of_runs

        return performance_value, proportion_successful

    def _make_environment(self, with_visualizer=True) -> tuple[GridEnv, str]:
        environment = self.environment_class(with_visualizer)
        environment_name = type(environment).__name__
        reward_machine = SymbolicRewardMachine(self.experiment_directory_path)
        reward_machine.load_symbolic_reward_machine_from_file(self.target_reward_machine_file_path)
        environment = self.wrapper_class(environment, reward_machine)
        return environment, environment_name

    def load_q_function_from_file(self, file_path: Path) -> Network:
        q_network = torch.load(file_path / "q_network.pt", map_location=self.device, weights_only=False)

        return q_network

    def testActor(self, models_path: Path, memory_size: int,
                  observation_space_size):
        """
        Test an actor with a learned Q-Network. The actor also can be controlled via keyboard input.
         
        :param models_path: Path to the saved model parameters
        :type models_path: Path
        :param memory_size: Size of the memory that the network observation has
        :type memory_size: int
        :param observation_space_size: Size of the observation space
        """
        environment, _ = self._make_environment()

        q_network: Network = self.load_q_function_from_file(models_path)

        q_network.eval()

        actor = Actor(q_network)

        env_observation, _ = environment.reset()
        observation = torch.zeros(self.stack_frame_size, self.env_observation_space_size)
        observation[-1,:] = torch.tensor(env_observation)
        environment.show()

        use_keyboard = True
        print("---------------------------------------------------------------------")
        print("use up, down, left, right key for own action")
        print("use key s to execute one action from policy")
        print("use key q to exit keyboard mode, policy automatic modus will be used")
        print("---------------------------------------------------------------------")
        while True:
            time.sleep(0.5)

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

            env_next_observation, _, done, _, _ = environment.step(action)
            next_observation = torch.zeros_like(observation)
            next_observation[:-1, :] = observation[1:, :]
            next_observation[-1, :] = torch.tensor(env_next_observation)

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

    memory_size = int(config["memory_size"])
    observation_space_size = eval(config["observation_space_size"])

    if target_reward_machine_file_name is None or type(target_reward_machine_file_name) != str:
        raise TypeError

    target_reward_machine_file_name = Path(target_reward_machine_file_name)

    target_reward_machine_file_path = DIRECTORY_PATH / "target_reward_function"

    if not os.path.exists(target_reward_machine_file_path):
        raise FileNotFoundError(target_reward_machine_file_path)

    if not os.path.exists(models_path):
        raise FileNotFoundError(models_path)

    environment_class_name = config["environment_class_name"]
    wrapper_class_name = config["wrapper_class_name"]

    environment_class = get_class("environment", environment_class_name)
    wrapper_class = get_class("wrapper", wrapper_class_name)

    dqn = Deep_Q_Core(target_reward_machine_file_path, environment_class, wrapper_class)

    dqn.testActor(models_path, memory_size, observation_space_size)
