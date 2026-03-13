from functools import total_ordering
from typing import Iterator

@total_ordering
class State:
    def __init__(self, state_name: str, state_guid: int, is_final_state: bool, is_learnable_state: bool):
        self.state_name: str = state_name
        self.state_guid: int = state_guid
        self._is_final_state: bool = is_final_state
        self._is_learnable_state: bool = is_learnable_state

    def __int__(self) -> int:
        return self.state_guid

    def __str__(self) -> str:
        return self.state_name

    def is_final_state(self) -> bool:
        return self._is_final_state

    def is_learnable_state(self) -> bool:
        return self._is_learnable_state
    
    def __lt__(self, other) -> bool:
        if type(other) != State:
            raise ValueError("only comparable with other states")

        return self.state_guid < other.state_guid

    def __repr__(self) -> str:
        final_state_word: str = "" if self.is_final_state() else "not "
        learnable_state_word: str = "" if self.is_learnable_state() else "not "
        return f"state guid: {self.state_guid}, state name: {self.state_name}, is {final_state_word}final state, is {learnable_state_word}learnable state"


class States:
    def __init__(self):
        # list instead of set to enable sorting because need for same results in comparison to RM methods
        self.states: list[State] = []

    def add_state(self, state: State) -> None:
        # list instead of set to enable sorting because need for same results in comparison to RM methods
        self.states.append(state)

    # sort method because need for same results in comparison to RM methods
    def sort_states(self) -> None:
        self.states = sorted(self.states)

    def __len__(self) -> int:
        return len(self.states)

    def __iter__(self) -> Iterator[State]:
        return iter(self.states)

    def iterator_state_name(self) -> Iterator[str]:
        return iter(map(lambda state: state.state_name, self.states))

    def iterator_state_guid(self) -> Iterator[int]:
        return iter(map(lambda state: state.state_guid, self.states))

    def get_new_state_guid(self) -> int:
        if len(self.states) == 0:
            return 0

        return max(map(lambda state: state.state_guid, self.states)) + 1

    def get_state_by_name(self, state_name: str) -> State:
        states = list(filter(lambda state: state.state_name == state_name, self.states))

        if len(states) == 0:
            raise Exception(f"State with state_name {state_name} not found")
        if len(states) > 1:
            raise Exception(f"Multiple states with state_name {state_name} found")

        return states[0]

    def get_state_by_guid(self, state_guid: int) -> State:
        states = list(filter(lambda state: state.state_guid == state_guid, self.states))

        if len(states) == 0:
            raise Exception(f"State with state_guid {state_guid} not found")
        if len(states) > 1:
            raise Exception(f"Multiple states with state_guid {state_guid} found")

        return states[0]

    def get_learnable_states(self) -> Iterator[State]:
        states = list(filter(lambda state: state.is_learnable_state(), self.states))

        return iter(states)

    def get_final_states(self) -> Iterator[State]:
        states = list(filter(lambda state: state.is_final_state(), self.states))

        return iter(states)
