# site-package imports
import os
import shutil
import sys
import time

from pathlib import Path
from typing import Callable, List
from z3 import Implies, And, Bool, Not, unsat, Or, BoolVal, z3, ExprRef, ModelRef, Real

directory_path = os.path.dirname(os.path.abspath(__file__))

while os.path.basename(directory_path) != "src":
    directory_path = os.path.dirname(directory_path)
if directory_path not in sys.path:
    sys.path.append(directory_path)

# project imports
from mylogger.logger import logger
from learning_algorithm_cores.srms.learning_algorithm_srm_core import Learning_Algorithm_Srm_Core
from reward_machines.SymbolicRewardMachine.Formula import Formula
from reward_machines.SymbolicRewardMachine.symbolic_reward_machine import SymbolicRewardMachine
from srm_learning_algorithms.unsat_exception import UnsatException

# constants
DIRECTORY_PATH = Path(__file__).parent
INITIAL_STATE = 0
MAXIMUM_NUMBER_OF_SRM_STATES = 10


class Srm_Learning_With_Given_Formulas():
    _srm_counter = 1
    _solver = z3.SolverFor("QF_LRA")
    _generated_formulas: List[Formula] = None
    _variables: dict[str, ExprRef] = None
    _variables_for_formulas: dict[str, ExprRef] = None
    _variable_string = "x,y"

    def __init__(self, experiment_directory_path: Path, run_seed: int, learning_algorithm: Learning_Algorithm_Srm_Core,
                 given_formula_strings: List[str], number_of_epochs: int, number_of_additional_epochs: int,
                 episode_truncation_limit: int):

        self.experiment_directory_path = experiment_directory_path
        self.learning_algorithm = learning_algorithm
        self.given_formula_strings = given_formula_strings
        self.number_of_epochs = number_of_epochs
        self.number_of_additional_epochs = number_of_additional_epochs
        self.episode_truncation_limit = episode_truncation_limit

        self._solver.set("random_seed", run_seed)

        self.experiment_srm_directory_path = self.experiment_directory_path / "srms"

        self._file_name_saved_counter_examples = self.experiment_directory_path / "saved_counter_examples"

        # import start srm
        os.makedirs(self.experiment_srm_directory_path / "simple_srm")
        shutil.copy(DIRECTORY_PATH / "simple_srm.srm",
                    self.experiment_srm_directory_path / "simple_srm" / "simple_srm.srm")

        hypothesis_srm = SymbolicRewardMachine(self.experiment_srm_directory_path / "simple_srm")
        hypothesis_srm.load_symbolic_reward_machine_from_file(
            self.experiment_srm_directory_path / "simple_srm" / "simple_srm.srm")
        hypothesis_srm.show()
        self.hypothesis_srm = hypothesis_srm

        

    def learning_srm(self):

        self.learning_algorithm.init_q_functions(self.hypothesis_srm)

        saved_counter_examples = []

        last_needed_states_for_inferring_srm = None
        for _ in range(self.number_of_epochs):
            observations, rewards, rewards_hypothesis_srm = self.learning_algorithm.episode(self.hypothesis_srm)

            # check if SRM is consistent on trajectory -> if not: infer new one
            if rewards != rewards_hypothesis_srm:
                print("Hypothesis_SRM is not correct")
                print("Length of run: ", len(observations))

                # only check first steps until limit to avoid large counter examples and huge computational costs for solver
                observations_truncated = observations[:self.episode_truncation_limit]
                rewards_truncated = rewards[:self.episode_truncation_limit]
                rewards_hypothesis_srm_truncated = rewards_hypothesis_srm[:self.episode_truncation_limit]

                if rewards_truncated == rewards_hypothesis_srm_truncated:
                    print(f"SRMs not consistent, but consistent in first {self.episode_truncation_limit} steps, so it is not used")
                    continue

                saved_counter_examples.append((observations_truncated, rewards_truncated))

                print("Number of Counter Examples: ", len(saved_counter_examples))

                # log counter examples in file for debugging and intermediate results
                with open(self._file_name_saved_counter_examples, "w") as file:
                    for (observations, rewards) in saved_counter_examples:
                        file.write(str(observations) + "\n")
                        file.write(str(rewards) + "\n")

                # infer consistent SRM from examples and initialize learning algorithm with it
                self.hypothesis_srm, last_needed_states_for_inferring_srm, needed_time_for_inferring_srm = self._infer_srm_from_examples(
                    saved_counter_examples, last_needed_states_for_inferring_srm)

                self.learning_algorithm.init_q_functions(self.hypothesis_srm)

                logger.log("time_need_to_infer_srm", needed_time_for_inferring_srm, self.learning_algorithm.number_of_init_calls)

        # additional epochs are used to train a 'final' model with a fixed SRM to avoid a SRM generation at the end because this would lead to a model reset and a poor end performance, otherwise.
        for _ in range(self.number_of_additional_epochs):
            self.learning_algorithm.episode(self.hypothesis_srm)

        self.learning_algorithm.save_q_functions_and_srm_name("final", self.hypothesis_srm.file_path.name)

    def _infer_srm_from_examples(self, examples, last_needed_states_for_inferring_srm: int) -> tuple[SymbolicRewardMachine, int]:
        time_inferring_srm_start = time.time()

        number_of_states_start = 1 if last_needed_states_for_inferring_srm is None else last_needed_states_for_inferring_srm

        for number_of_states in range(number_of_states_start, MAXIMUM_NUMBER_OF_SRM_STATES + 1):
            print("Try inferring with ", number_of_states, " states.")

            # rebuild all constraints if SRM-inferring increases number of SRM states
            if number_of_states != last_needed_states_for_inferring_srm:
                print("Reset solver and build new result")
                self._reset()
                self._add_variables_and_formulas_for_srm_structure(number_of_states=number_of_states)
                # add all counterexamples
                for example_idx, example in enumerate(examples):
                    self._add_variables_and_formulas_for_example(example, example_idx, number_of_states)
            else:
                # add only current counterexample
                self._add_variables_and_formulas_for_example(examples[-1], len(examples) - 1, number_of_states)

            try:
                # check if constraints are satisfiable
                print("Number of variables: ", len(self._variables))
                print("Number of formulas: ", len(self._solver.assertions()))
                new_srm = self._try_to_solve_formulas_and_generate_new_srm()

                needed_time_for_inferring_srm = time.time() - time_inferring_srm_start

                return new_srm, number_of_states, needed_time_for_inferring_srm
            except UnsatException:
                # SRM with current number of states not possible, so increase the number of states and try it again
                pass

        raise Exception(f"Found no srm with maximal {MAXIMUM_NUMBER_OF_SRM_STATES} states.")

    def _reset(self):
        self._solver.reset()
        self._variables = {}
        self._variables_for_formulas = {}

    def _try_to_solve_formulas_and_generate_new_srm(self) -> SymbolicRewardMachine:
        print("Checking...")
        time_checking_start = time.time()
        solver_result = self._solver.check()
        print("Checking Result: ", solver_result)
        print(f"Checking finished in {time.time() - time_checking_start} s.")

        if solver_result == unsat:
            raise UnsatException()

        print("Generate model...")
        model = self._solver.model()
        print("Generate model is finished")

        new_srm = self._generate_srm_from_model(model)

        return new_srm

    def _generate_srm_from_model(self, model: ModelRef):
        variable_string = self._variable_string
        initial_state_string = str(INITIAL_STATE)

        # no final state for SRM generation, thus use -
        final_state_string = "-"

        srm_directory = self.experiment_srm_directory_path / ("srm-" + str(self._srm_counter))
        os.mkdir(srm_directory)

        file_path = srm_directory / ("srm-" + str(self._srm_counter) + ".srm")
        self._srm_counter += 1

        # fill SRM file with variable list, initial and final state
        f = open(file_path, "w")
        f.write(variable_string + "\n")
        f.write(initial_state_string + "\n")
        f.write(final_state_string)

        variables = self._variables

        # get all transition variables that are True: for transition that are used
        transition_decls = list(
            filter(lambda decl: str(decl)[0] == "d" and model.get_interp(decl) == True, model.decls()))

        # sort transition variables because we want to process each SRM state separate
        transition_decls.sort(key=(lambda decl: str(decl)[2]))

        used_formulas = []
        for idx, transition_decl in enumerate(transition_decls):
            f.write("\n")

            # transition variables d_p_phiIdx_q -> transition src=p, formula_index=phiIdx, dst=q
            transition_string = str(transition_decl)
            transition_parts = transition_string.split("_")

            source_state = transition_parts[1]
            dst_state = transition_parts[3]

            used_formula_idx = transition_parts[2]

            # fetch formula for formula index from given formulas
            used_formula = self._generated_formulas[int(used_formula_idx)]

            # remember which outgoing formulas are used to check transition guarantee
            used_formulas.append(used_formula)
            used_formula_string = used_formula.formula_string

            # inferred reward (output of SRM) for transition
            o_id = f"o_{source_state}_{used_formula_idx}"
            o_var = variables[o_id]
            reward = model.get_interp(o_var)

            # if no real variable is generated -> bug because transition should be used
            assert reward is not None

            # write transition to SRM file
            f.write(f'({source_state}, {dst_state}, "{used_formula_string}", {reward})')

            # transition guarantee: start if no decls are left (last state to check) or next state is another state
            if idx == len(transition_decls) - 1 or str(transition_decls[idx + 1])[2] != source_state:
                if len(used_formulas) > 0:
                    disjunction = None
                    for formula in used_formulas:
                        disjunction = formula | disjunction if disjunction is not None else formula

                    formula = - disjunction
                    if formula.is_satisfiable():
                        f.write("\n")
                        f.write(f'({source_state}, {source_state}, "{formula.formula_string}", 0)')
                else:
                    # if no formula is used, we need a self loop that always is true
                    f.write("\n")
                    f.write(f'({source_state}, {source_state}, "True", 0)')

                used_formulas = []

        f.close()

        # create new SRM from new SRM file and return it
        srm = SymbolicRewardMachine(self.experiment_directory_path)
        srm.load_symbolic_reward_machine_from_file(file_path)
        srm.show()

        return srm

    def _add_variable(self, new_variable_name: str, new_variable_type: Callable):
        if new_variable_name not in self._variables:
            self._variables[new_variable_name] = new_variable_type(new_variable_name)
        else:
            raise Exception(f"Variable '{new_variable_name}' is in _variables, this is not expected behavior.")

    def _generate_variables_for_srm_structure(self, number_of_states: int):
        number_of_formulas = len(self._generated_formulas)

        for p in range(number_of_states):
            for q in range(number_of_states):
                for idx_phi in range(number_of_formulas):
                    self._add_variable(f"d_{p}_{idx_phi}_{q}", Bool)
            for idx_phi in range(number_of_formulas):
                self._add_variable(f"o_{p}_{idx_phi}", Real)
        

    def _add_variables_and_formulas_for_srm_structure(self, number_of_states: int):
        # hard coded variables x,y -> to support different number of MDP components, make it dynamically
        x = Real("var(x)")
        y = Real("var(y)")
        self._variables_for_formulas = dict()
        self._variables_for_formulas["var(x)"] = x
        self._variables_for_formulas["var(y)"] = y

        generated_formulas = []

        for formula_string in self.given_formula_strings:
            formula = Formula(variables_string=self._variable_string, formula_string=formula_string)
            generated_formulas.append(formula)

        self._generated_formulas = generated_formulas

        self._generate_variables_for_srm_structure(number_of_states=number_of_states)
        variables = self._variables

        # determinism constraint
        for p in range(number_of_states):
            for q_1 in range(number_of_states):
                for q_2 in range(number_of_states):
                    for idx_phi_1, phi_1 in enumerate(generated_formulas):
                        for idx_phi_2, phi_2 in enumerate(generated_formulas):

                            id_d_1 = f"d_{p}_{idx_phi_1}_{q_1}"
                            id_d_2 = f"d_{p}_{idx_phi_2}_{q_2}"

                            if id_d_1 == id_d_2:
                                continue

                            var_d_1 = variables[id_d_1]
                            var_d_2 = variables[id_d_2]

                            is_satisfiable = (phi_1 & phi_2).is_satisfiable()
                            is_unsatifiable = not is_satisfiable

                            if is_unsatifiable:
                                continue

                            formula = Not(And(var_d_1, var_d_2))
                            self._solver.add(formula)

    def _add_variables_for_example(self, example, example_idx: int, number_of_states: int):
        observations, rewards = example
        assert len(observations) == len(rewards)

        number_of_time_steps = len(observations)

        for time_step in range(number_of_time_steps):
            for p in range(number_of_states):
                # variable if the SRM is for example 'example_idx' and timestep 'time_step' in state 'p'
                self._add_variable(f"x_{example_idx}_{time_step}_{p}", Bool)

        for p in range(number_of_states):
            # variable for end time step of example, need it to check the output function and returned reward of last step
            self._add_variable(f"x_{example_idx}_{number_of_time_steps}_{p}", Bool)

    def _add_variables_and_formulas_for_example(self, example, example_idx: int, number_of_states: int):
        self._add_variables_for_example(example, example_idx, number_of_states)
        variables = self._variables
        solver = self._solver

        observations, rewards = example
        assert len(observations) == len(rewards)
        timesteps = len(observations)

        # Constraint \varphi trans
        for t in range(timesteps):
            observation, reward = observations[t], rewards[t]
            for p in range(number_of_states):
                x_id = f"x_{example_idx}_{t}_{p}"
                x_var = variables[x_id]

                for idx_phi, phi in enumerate(self._generated_formulas):
                    formula_is_fulfilled = phi(observation)

                    if not formula_is_fulfilled:
                        # do not need constraint because premise is always wrong and thus implication is always true
                        continue

                    o_id = f"o_{p}_{idx_phi}"
                    o_var = variables[o_id]

                    for q in range(number_of_states):
                        
                        d_id = f"d_{p}_{idx_phi}_{q}"
                        d_var = variables[d_id]

                        x_next_id = f"x_{example_idx}_{t + 1}_{q}"
                        x_next_var = variables[x_next_id]
                        
                        # do not need variable formula_var for formula_is_fulfilled in premise because it is always true here
                        formula = Implies(And(x_var, d_var), And(x_next_var, o_var == reward))

                        solver.add(formula)


        # constraint \varphi used
        for t in range(timesteps):
            observation, reward = observations[t], rewards[t]

            formula_parts_or = []
            for p in range(number_of_states):
                x_id = f"x_{example_idx}_{t}_{p}"
                x_var = variables[x_id]

                for idx_phi, phi in enumerate(self._generated_formulas):
                    formula_is_fulfilled = phi(observation)

                    # if formula is not fulfilled, we can skip to add the part because it would be wrong (only one has to be correct)
                    if not formula_is_fulfilled:
                        continue

                    #formula_var = BoolVal(formula_is_fulfilled)

                    for q in range(number_of_states):
                        d_id = f"d_{p}_{idx_phi}_{q}"
                        d_var = variables[d_id]

                        # do not need variable formula_var for formula_is_fulfilled because it is always true here
                        formula_part = And(x_var, d_var)
                        formula_parts_or.append(formula_part)

                
            if len(formula_parts_or) == 0:
                # length == 0 means that all possibilites for big or is not satisfiable -> raise UnsatException
                raise UnsatException

            solver.add(Or(formula_parts_or))


        # constraint \varphi used
        # initial state must be used
        x_id_start = f"x_{example_idx}_{0}_{INITIAL_STATE}"
        x_var_start = variables[x_id_start]
        solver.add(x_var_start)

        # all other states must not be used
        for p in range(number_of_states):
            if p == INITIAL_STATE:
                continue
            x_id_start = f"x_{example_idx}_{0}_{p}"
            x_var_start = variables[x_id_start]
            solver.add(Not(x_var_start))

        for t in range(1, timesteps + 1):
            # maximal one has to be true for each timestep
            for p in range(number_of_states):
                x_id_1 = f"x_{example_idx}_{t}_{p}"
                x_var_1 = variables[x_id_1]
                for q in range(number_of_states):
                    x_id_2 = f"x_{example_idx}_{t}_{q}"
                    x_var_2 = variables[x_id_2]

                    if p == q:
                        continue

                    formula = Not(And(x_var_1, x_var_2))
                    solver.add(formula)

            # minimal one has to be true for each timestep
            formula_parts = []
            for p in range(number_of_states):
                x_id = f"x_{example_idx}_{t}_{p}"
                x_var = variables[x_id]
                formula_parts.append(x_var)
            formula = Or(formula_parts)
            solver.add(formula)
