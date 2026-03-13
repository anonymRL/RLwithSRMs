import numbers
import os
import sys

#from graphviz import Digraph
from pathlib import Path
from typing import List, Dict

directory_path = os.path.dirname(os.path.abspath(__file__))

while os.path.basename(directory_path) != "src":
    directory_path = os.path.dirname(directory_path)
if directory_path not in sys.path:
    sys.path.append(directory_path)

# Project imports
from reward_machines.SymbolicRewardMachine.Formula import Formula
from reward_machines.SymbolicRewardMachine.state import State, States


class FormulasForStateNotDeterministicError(Exception):
    def __init__(self, state, formula_1, formula_2):
        self.state = state
        self.formula_1 = formula_1
        self.formula_2 = formula_2
        super().__init__(
            f"State {str(state)} is not deterministic. Transitions that violates determinism property are formula_1 '{str(formula_1)}' and formula_2 '{str(formula_2)}'")


class SymbolicRewardMachine:
    def __init__(self, srm_directory_path: Path = None):
        self.states: States = None
        self.initial_state: State = None
        self.transition_relation: Dict[State, List[tuple[Formula, State]]] = None
        self.output_function: Dict[tuple[State, str], numbers.Number] = None
        self.current_state: State = None
        # comment out dot and graph visualization due to problems on server execution
        #self.dot = Digraph(comment="Automaton")
        self.srm_directory_path = srm_directory_path

    def __call__(self, environment_state) -> (float, bool):
        reward, done = self.step(environment_state)
        return reward, done

    def __len__(self) -> int:
        return len(self.states)

    def get_states(self) -> States:
        return self.states

    def reset(self):
        self.current_state = self.initial_state

    def _logic(self, formula: Formula, environment_state: List[numbers.Number]) -> bool:
        return formula(environment_state)

    def step(self, environment_state) -> (float, bool):
        current_state = self.current_state
        reward, next_state, done = self.get_reward_next_state_done(current_state, environment_state)
        self.current_state = next_state
        return reward, done

    def get_reward_next_state_done(self, symbolic_reward_machine_state: State | str | int,
                                   environment_state: List[numbers.Number]) -> (float, State, bool):

        if type(symbolic_reward_machine_state) == int:
            symbolic_reward_machine_state = self.states.get_state_by_guid(symbolic_reward_machine_state)
        elif type(symbolic_reward_machine_state) == str:
            symbolic_reward_machine_state = self.states.get_state_by_name(symbolic_reward_machine_state)

        if type(symbolic_reward_machine_state) != State:
            raise TypeError(f'symbolic_reward_machine_state must be of type {State}')

        transitions_for_symbolic_reward_machine_state = self.transition_relation[symbolic_reward_machine_state]
        for transition in transitions_for_symbolic_reward_machine_state:
            formula, next_state = transition
            if self._logic(formula, environment_state):
                reward = self.output_function[symbolic_reward_machine_state, str(formula)]
                done = self.is_final_state(next_state)
                return reward, next_state, done

        raise Exception(
            f"No transition found for current state {symbolic_reward_machine_state} and environment state {environment_state}")

    def is_final_state(self, state: State | int | str) -> bool:
        if type(state) == int:
            state = self.states.get_state_by_guid(state)
        elif type(state) == str:
            state = self.states.get_state_by_name(state)

        if type(state) != State:
            raise TypeError(f'state must be of type {State}')

        return state in self.states.get_final_states()

    def load_symbolic_reward_machine_from_file(self, file_path: Path):
        self.file_path = file_path

        with open(self.file_path, "r") as file:
            lines = file.readlines()

        formula_variables = lines[0].strip()
        states = States()
        final_state_names = lines[2].strip().split(",")
        output_function = {}
        transition_relation = {}

        for line in lines[3:]:
            state_name, next_state_name, formula_string, reward = eval(line)
            state_name, next_state_name = str(state_name), str(next_state_name)

            if state_name not in states.iterator_state_name():
                new_state_guid: int = states.get_new_state_guid()
                is_final_state = state_name in final_state_names
                # every state is learnable due to comparison of QSRM to QRM, QSRM should not have advantage
                is_learnable_state = True  # not is_final_state

                new_state = State(state_name, new_state_guid, is_final_state, is_learnable_state)
                states.add_state(new_state)

            if next_state_name not in states.iterator_state_name():
                new_state_guid: int = states.get_new_state_guid()
                is_final_state = next_state_name in final_state_names
                # every state is learnable due to comparison of QSRM to QRM, QSRM should not have advantage
                is_learnable_state = True  # not is_final_state

                new_state = State(next_state_name, new_state_guid, is_final_state, is_learnable_state)
                states.add_state(new_state)

            source_state = states.get_state_by_name(state_name)
            target_state = states.get_state_by_name(next_state_name)
            formula = Formula(formula_variables, formula_string)

            if transition_relation.get(source_state) is None:
                transition_relation[source_state] = []

            transition_relation[source_state].append((formula, target_state))

            output_function[(source_state, str(formula))] = reward

        initial_state_name = lines[1].strip()
        self.initial_state = states.get_state_by_name(initial_state_name)

        self.current_state = self.initial_state
        # sort states: required for same results in comparison to RM methods
        states.sort_states()
        self.states = states
        self.transition_relation = transition_relation
        self.output_function = output_function
        self.print_symbolic_reward_machine()

        # check for determinism and transition guarantee to rule out problems in srm files and during srm generation
        self._check_srm_determinism()
        self._check_transition_guarantee()

    def print_symbolic_reward_machine(self):
        print("States: ", self.states)
        print("Initial state: ", self.initial_state)
        print("Transition relation: ", self.transition_relation)
        print("Output function: ", self.output_function)
        print("Current state: ", self.current_state)

    def _check_transition_guarantee(self):
        for state in self.states:
            self._check_state_transition_guarantee(state)

    def _check_state_transition_guarantee(self, state):
        transitions = self.transition_relation[state]

        formulas = list(map(lambda transition: transition[0], transitions))
        disjunction_formula: Formula = formulas[0]

        for formula in formulas[1:]:
            disjunction_formula = disjunction_formula | formula

        negated_formula: Formula = -disjunction_formula

        if negated_formula.is_satisfiable():
            model = negated_formula.get_example_model()
            raise Exception(
                f"State {str(state)} has for instances no transition that is satisfiable. Example instance {str(model)}.")

    def _check_srm_determinism(self):
        for state in self.states:
            self._check_state_determinism(state)

    def _check_state_determinism(self, state: State):
        transitions = self.transition_relation[state]
        formulas = list(map(lambda transition: transition[0], transitions))
        for index, formula_1 in enumerate(formulas):
            if index == len(formulas) - 1:
                return True
            rest_formulas = formulas[index + 1:]
            for formula_2 in rest_formulas:
                if self._formulas_same_time_satisfiable(formula_1, formula_2):
                    raise FormulasForStateNotDeterministicError(state, formula_1, formula_2)

    def _formulas_same_time_satisfiable(self, formula1: Formula, formula2: Formula) -> bool:
        formula_conjunction = formula1 & formula2
        formula_conjunction_is_satisfiable = formula_conjunction.is_satisfiable()
        return formula_conjunction_is_satisfiable

    def show(self):
        # directly return due to problems on server with dot and graph visualization
        return
        dot = self.dot

        dot.node('Start', '', shape='point')

        for state in self.states:
            dot.node(str(state), str(state))

        for src_state in self.transition_relation:
            src_label = str(src_state)

            transitions = self.transition_relation[src_state]

            for transition in transitions:
                formula, dst_state = transition
                formula_label = str(formula.formula)
                dst_label = str(dst_state)

                output_value = self.output_function[src_state, str(formula)]

                dot.edge(src_label, dst_label, label=f"{formula_label} / {output_value}")
        dot.edge("Start", str(self.initial_state))

        file_directory = self.srm_directory_path
        file_name = "visualization"
        if self.file_path is not None:
            path = self.file_path
            file_name = Path(path).stem

        dot.render(filename=file_name, directory=file_directory, view=False)


if __name__ == '__main__':
    srm = SymbolicRewardMachine()
    srm.load_symbolic_reward_machine_from_file("example_transition_guarantee_failed")

    srm.print_symbolic_reward_machine()

    print(srm.get_reward_next_state_done(0, [-5.5, 7.5]))

    print(srm.get_reward_next_state_done(0, [9.3, 9.5]))
