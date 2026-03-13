import torch

from torch import float32, int64


class ReplayMemory:
    def __init__(self, memory_size: int, observation_space_size: int, reward_machine_memory_length: int, device: str):
        self.memory_size = memory_size
        self.observations = torch.zeros((memory_size, observation_space_size), dtype=float32).to(device)
        self.actions = torch.zeros(memory_size, dtype=int64).to(device)
        self.rewards = torch.zeros([reward_machine_memory_length, memory_size], dtype=float32).to(device)
        self.next_observations = torch.zeros((memory_size, observation_space_size), dtype=float32).to(device)
        self.dones = torch.zeros([reward_machine_memory_length, memory_size], dtype=float32).to(device)
        self.next_states = torch.zeros([reward_machine_memory_length, memory_size], dtype=int64).to(device)
        self.priorities = torch.zeros(memory_size, dtype=float32).to(device)
        self.position = 0
        self._is_filled = False

    def push(self, observation, action, next_observation, reward_machine_values):
        position = self.position
        self.observations[position] = torch.tensor(observation)
        self.actions[position] = action
        self.next_observations[position] = torch.tensor(next_observation)
        self.priorities[position] = 1.0

        for state in reward_machine_values:
            rm_state, rm_reward, rm_next_state, rm_done = reward_machine_values[state]
            rm_state = int(rm_state)
            rm_next_state = int(rm_next_state)
            rm_done = int(rm_done)
            self.rewards[rm_state, position] = rm_reward
            self.dones[rm_state, position] = rm_done
            self.next_states[rm_state, position] = rm_next_state

        self._is_filled = self._is_filled or self.position == self.memory_size - 1
        self.position = (position + 1) % self.memory_size

    def sample(self, batch_size):
        if not self.is_filled(batch_size):
            raise Exception("Memory has not enough examples")

        sample_priorities = self.priorities if self._is_filled else self.priorities[:self.position]
        indices = torch.multinomial((sample_priorities / sample_priorities.sum()), batch_size, replacement=False)
        return (
            self.observations[indices],
            self.actions[indices],
            self.rewards[:, indices],
            self.next_observations[indices],
            self.dones[:, indices],
            self.next_states[:, indices],
            indices
        )

    def update_priorities(self, indices, priorities):
        self.priorities[indices] = priorities.clone().detach()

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
            self.rewards[:, index],
            self.next_observations[index],
            self.dones[:, index],
            self.next_states[:, index],
        )

    def get_all(self):
        if self.is_filled():
            indices = range(self.memory_size)
        else:
            indices = range(self.position)

        return (
            self.observations[indices],
            self.actions[indices],
            self.rewards[:, indices],
            self.next_observations[indices],
            self.dones[:, indices],
            self.next_states[:, indices],
            indices
        )
