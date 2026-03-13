import os
import sys

directory_path = os.path.dirname(os.path.abspath(__file__))

while os.path.basename(directory_path) != "src":
    directory_path = os.path.dirname(directory_path)
if directory_path not in sys.path:
    sys.path.append(directory_path)

from reward_machines.RewardMachine.formula import Formula


class RewardMachine:
    def __init__(self):
        self.states = None
        self.final_states = None
        self.initial_state = None
        self.transition_relation = None
        self.output_function = None
        self.current_state = self.initial_state

    def __call__(self, propositional_symbols: dict[str, bool]) -> (float, bool):
        reward, done = self.step(propositional_symbols)
        return reward, done

    def __len__(self) -> int:
        return len(self.states)

    def reset(self):
        self.current_state = self.initial_state

    def step(self, propositional_symbols: dict[str, bool]) -> (float, bool):
        current_state = self.current_state
        reward, next_state, done = self.get_nextState_reward_done(current_state, propositional_symbols)
        self.current_state = next_state
        return reward, done

    def get_nextState_reward_done(self, symbolic_reward_machine_state: str, propositional_symbols: dict[str, bool]) -> (
            float, str, bool):
        transitions_for_symbolic_reward_machine_state = self.transition_relation[symbolic_reward_machine_state]
        for transition in transitions_for_symbolic_reward_machine_state:
            formula, next_state = transition
            if formula(propositional_symbols):
                reward = self.output_function[symbolic_reward_machine_state, next_state]
                done = self.is_final_state(next_state)
                return reward, next_state, done

        raise Exception(
            f"No transition found for current state {symbolic_reward_machine_state} and propositional symbols {propositional_symbols}")

    def is_final_state(self, state: str) -> bool:
        return state in self.final_states

    def load_reward_machine_from_file(self, file_path: str):
        with open(file_path, "r") as file:
            lines = file.readlines()

        formula_propositional_symbols = lines[0].strip().split(",")
        states = set()
        output_function = {}
        transition_relation = {}

        for line in lines[3:]:
            state, next_state, formula_string, reward = eval(line)
            state, next_state = str(state), str(next_state)
            states.add(state)
            states.add(next_state)
            if transition_relation.get(state) is None:
                transition_relation[state] = []
            transition_relation[state].append((Formula(formula_propositional_symbols, formula_string), next_state))
            output_function[(state, next_state)] = reward

        self.initial_state = lines[1].strip()
        self.final_states = lines[2].strip().split(",")
        self.current_state = self.initial_state
        # sort states because need for same results in comparison to SRM methods
        self.states = sorted(list(states))
        self.transition_relation = transition_relation
        self.output_function = output_function
        self.print_reward_machine()

    def print_reward_machine(self):
        print("States: ", self.states)
        print("Initial state: ", self.initial_state)
        print("Transition relation: ", self.transition_relation)
        print("Output function: ", self.output_function)
        print("Current state: ", self.current_state)


if __name__ == '__main__':
    rm = RewardMachine()
    rm.load_reward_machine_from_file("example")

    rm.print_reward_machine()

    symbol_dict = dict()
    symbol_dict["A"] = True

    print(rm.get_nextState_reward_done("0", symbol_dict))

    symbol_dict = dict()
    symbol_dict["A"] = False

    print(rm.get_nextState_reward_done("0", symbol_dict))
