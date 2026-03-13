from typing import Callable, List

from z3 import *
import time
import os
import sys
import multiprocessing
import queue
import copy
import shutil
from pathlib import Path


directory_path = os.path.dirname(os.path.abspath(__file__))

while os.path.basename(directory_path) != "src":
    directory_path = os.path.dirname(directory_path)
if directory_path not in sys.path:
    sys.path.append(directory_path)

from mylogger.logger import logger
from reward_machines.SymbolicRewardMachine.Formula import Formula
from reward_machines.SymbolicRewardMachine.symbolic_reward_machine import SymbolicRewardMachine
from srm_learning_algorithms.unsat_exception import UnsatException

INITIAL_STATE = 0
MAX_NUMBER_OF_STATES = 6
NUMBER_OF_FORMULAS_PER_STATE = 2

class SolverWrapperMatrix():
    """
        SolverWrapperMatrix for LSRM with formula templates. Support list of solvers for fixed number of formulas per state. Need changes to support dynamic number of formulas.
    """
    def __init__(self, experiment_srm_directory_path, run_seed:int, counter_examples=[], number_of_processes=5,
                 number_of_states_to_start=1):
        self.experiment_srm_directory_path = experiment_srm_directory_path
        self.tmp_srm_directory_path = Path(experiment_srm_directory_path).parent / "tmpSRMs"

        self.run_seed: int = run_seed
        self.counter_examples = counter_examples
        self.number_of_state_to_start = number_of_states_to_start
        self.number_of_processes = number_of_processes

        self.solvers: list[None | SRMSolverWrapper] = [None] * number_of_states_to_start
        self.solvers_position_start_active = number_of_states_to_start
        # initialize {number_of_processes} many solvers
        for solver_number in range(number_of_states_to_start, number_of_states_to_start + self.number_of_processes):
            if solver_number > MAX_NUMBER_OF_STATES:
                break
            solver = SRMSolverWrapper(NUMBER_OF_FORMULAS_PER_STATE, solver_number, copy.deepcopy(self.counter_examples), self.run_seed, self.tmp_srm_directory_path)
            self.solvers.append(solver)

        # srm counter is used to generate unique name for an SRM
        self.srm_counter = 1

    def infer_with_new_counter_example(self, counter_example):
        # deepcopy of counter_examples, otherwise problems that counter_examples are added not only one time due to call by reference
        self.counter_examples.append(copy.deepcopy(counter_example))

        start_time = time.time()

        # add new counter example to each active solver
        for solver in self.solvers[self.solvers_position_start_active:]:
            solver.add_counter_example(copy.deepcopy(counter_example))

        # try to infer a model
        tmp_new_srm_file_path = None
        while tmp_new_srm_file_path is None:
            current_solver = self.solvers[self.solvers_position_start_active]
            try:
                print("Try to get model hard for {} states and {} counterexamples".format(current_solver.number_of_states, len(self.counter_examples)))
                tmp_new_srm_file_path = current_solver.get_new_srm_file_path(len(self.counter_examples))
            except UnsatException:
                # it is not possible to find a solution with the number of SRM states of the solver -> deactivate the solver and add a new one with more SRM states
                self.solvers[self.solvers_position_start_active] = None
                self.solvers_position_start_active += 1
                print("solvers_position: ", self.solvers_position_start_active)
                if self.solvers_position_start_active > MAX_NUMBER_OF_STATES:
                    exit(f"Cannot infer SRM with maximal {MAX_NUMBER_OF_STATES} states and {NUMBER_OF_FORMULAS_PER_STATE} formulas per state. Program exit.")

                if len(self.solvers) <= MAX_NUMBER_OF_STATES:
                    # deepcopy of counter_examples, otherwise problems that counter_examples are added not only one time due to call by reference
                    solver = SRMSolverWrapper(NUMBER_OF_FORMULAS_PER_STATE, len(self.solvers), copy.deepcopy(self.counter_examples), self.run_seed, self.tmp_srm_directory_path)
                    self.solvers.append(solver)
        
        new_srm_file_path = self.experiment_srm_directory_path / Path(tmp_new_srm_file_path).name
        shutil.copy(tmp_new_srm_file_path, new_srm_file_path)
        # generate new SRM from model and return it
        self.srm_counter += 1
        # The model is now an SRM object returned directly from the process
        new_srm = SymbolicRewardMachine()
        new_srm.load_symbolic_reward_machine_from_file(new_srm_file_path)


        needed_time_for_inferring_srm = time.time() - start_time
        return new_srm, needed_time_for_inferring_srm

class SRMSolverWrapper():
    def __init__(self, number_of_formulas:int, number_of_states:int, counter_examples, run_seed:int, experiment_srm_directory_path):
        self.run_seed = run_seed
        self.number_of_formulas = number_of_formulas
        self.number_of_states = number_of_states
        self.experiment_srm_directory_path = experiment_srm_directory_path

        # Multiprocessing communication
        self.input_queue = multiprocessing.Queue()
        self.result_queue = multiprocessing.Queue()

        self.process = multiprocessing.Process(
            target=SRMSolverWrapper._worker_process,
            args=(self.input_queue, self.result_queue, number_of_formulas, number_of_states, 
                  counter_examples, run_seed, experiment_srm_directory_path),
            daemon=True
        )
        self.process.start()

        
        
        self.is_unsatisfiable = False


    def get_new_srm_file_path(self, number_of_counter_examples : int):
        if self.is_unsatisfiable:
            raise UnsatException

        
        while True:
            # Wait for at least one result if we don't have one yet?
            # The logic in SolverWrapperMatrix is to poll.
            # Here we block for a short time to see if a result is ready.
            result = self.result_queue.get()
            
            if result["status"] != "sat":
                self.is_unsatisfiable = True
                raise UnsatException
            
            if result["number_of_examples"] == number_of_counter_examples:
                return result["srm_file_path"]

    def add_counter_example(self, example):
        self.input_queue.put(example)

    @staticmethod
    def _worker_process(input_queue, result_queue, number_of_formulas, number_of_states, 
                        counter_examples, run_seed, experiment_srm_directory_path):
        """
        Static method that runs in a separate process.
        It owns the Z3 context and solver.
        """
        # Initialize Z3 context and solver inside the process
        number_of_counter_examples = len(counter_examples)
        srm_solver = SRMSolver(number_of_formulas, number_of_states, counter_examples, run_seed, experiment_srm_directory_path)
        
        # Initial check
        check_result = srm_solver.check(len(counter_examples))
        result_queue.put(check_result)
        
        while True:
            try:
                # Check for new examples
                # If we have pending examples, process them all before checking again
                example = input_queue.get()
                number_of_counter_examples += 1
                
                # Add the new example
                time_start = time.time()
                srm_solver._add_variables_and_formulas_for_example(example, number_of_counter_examples -1, number_of_states, number_of_formulas)
                time_end = time.time()
                logger.log(f"solver_add_formulas_time_states_{number_of_states}", time_end - time_start, number_of_counter_examples)
                
                # Check if there are more examples immediately available
                while not input_queue.empty():
                    example = input_queue.get()
                    number_of_counter_examples += 1
                    time_start = time.time()
                    srm_solver._add_variables_and_formulas_for_example(example, number_of_counter_examples -1, number_of_states, number_of_formulas)
                    time_end = time.time()
                    logger.log(f"solver_add_formulas_time_states_{number_of_states}", time_end - time_start, number_of_counter_examples)
                
                # After adding all pending examples, solve
                check_result = srm_solver.check(number_of_counter_examples)
                result_queue.put(check_result)
                
            except Exception as e:
                exit(f"Error in worker process: {e}")
                break


class SRMSolver():
    def __init__(self, number_of_formulas:int, number_of_states:int, counter_examples, run_seed:int, experiment_srm_directory_path):
        self.run_seed = run_seed
        self.number_of_formulas = number_of_formulas
        self.number_of_states = number_of_states
        self.experiment_srm_directory_path = experiment_srm_directory_path

        self._variables = {}
        self._variables_for_formulas = {}
        self._variable_string = "x,y"
        
        ctx = Context()
        solver = SolverFor("QF_LRA", ctx)
        solver.reset()
        solver.set("random_seed", run_seed)
        self.ctx = ctx
        self.solver = solver

        time_start = time.time()
        # Initialize structure
        self._add_variables_and_formulas_for_srm_structure(number_of_states, number_of_formulas)
        
        current_examples = []
        for idx, example in enumerate(counter_examples):
            self._add_variables_and_formulas_for_example(example, idx, number_of_states, number_of_formulas)
            current_examples.append(example)
        time_end = time.time()
        logger.log(f"solver_add_formulas_time_states_{number_of_states}", time_end - time_start, len(current_examples))


    def check(self, number_of_examples):
        time_start = time.time()
        result = self.solver.check()
        time_end = time.time()
        logger.log(f"solver_check_time_states_{self.number_of_states}", time_end - time_start, number_of_examples)
        
        if result == unsat:
            return {"status": "unsat", "number_of_examples": number_of_examples}
        elif result == sat:
            model = self.solver.model()
            # Generate SRM file and load it back to send a pickleable object (or just the path)
            # We use a unique counter based on time/random to avoid collision in this simple static method
            srm_counter = int(time.time() * 1000) + self.number_of_states
            srm_file_path = self.generate_srm_from_model(model, srm_counter, self.experiment_srm_directory_path)
            return {"status": "sat", "srm_file_path": srm_file_path, "number_of_examples": number_of_examples}


    def generate_srm_from_model(self, model: ModelRef, srm_counter: int, experiment_srm_directory_path) -> Path:
        """
        Docstring for generate_srm_from_model
        
        :param self: Description
        :param model: Description
        :type model: ModelRef
        :param srm_counter: Description
        :type srm_counter: int
        :param experiment_srm_directory_path: Description
        :return: FilePath to generated SRM
        :rtype: Path
        """
        variable_string = self._variable_string
        initial_state_string = str(INITIAL_STATE)

        # no final state for SRM generation, thus use -
        final_state_string = "-"

        srm_directory = experiment_srm_directory_path / ("srm-" + str(srm_counter))
        os.makedirs(srm_directory, exist_ok = True)

        file_path = srm_directory / ("srm-" + str(srm_counter) + ".srm")

        # fill SRM file with variable list, initial and final state
        f = open(file_path, "w")
        f.write(variable_string + "\n")
        f.write(initial_state_string + "\n")
        f.write(final_state_string)

        variables = self._variables

        # create dictionary of var ids to values, if no value is inferred by solver, use a default value
        mapping_id_to_value = {}
        for state_idx in range(self.number_of_states):
            for formula_idx in range(self.number_of_formulas):
                p_id = f"p_{state_idx}_{formula_idx}"
                b_id_0 = f"b_{state_idx}_{formula_idx}_0"
                b_id_1 = f"b_{state_idx}_{formula_idx}_1"
                b_id_2 = f"b_{state_idx}_{formula_idx}_2"
                b_id_3 = f"b_{state_idx}_{formula_idx}_3"

                p_var = variables[p_id]
                b_var_0 = variables[b_id_0]
                b_var_1 = variables[b_id_1]
                b_var_2 = variables[b_id_2]
                b_var_3 = variables[b_id_3]

                p_value = model.get_interp(p_var)
                b_value_0 = model.get_interp(b_var_0)
                b_value_1 = model.get_interp(b_var_1)
                b_value_2 = model.get_interp(b_var_2)
                b_value_3 = model.get_interp(b_var_3)

                p_value = p_value if p_value is not None else BoolVal(True, self.ctx)
                b_value_0 = b_value_0 if b_value_0 is not None else 0
                b_value_1 = b_value_1 if b_value_1 is not None else 0
                b_value_2 = b_value_2 if b_value_2 is not None else 0
                b_value_3 = b_value_3 if b_value_3 is not None else 0

                mapping_id_to_value[p_id] = p_value
                mapping_id_to_value[b_id_0] = b_value_0
                mapping_id_to_value[b_id_1] = b_value_1
                mapping_id_to_value[b_id_2] = b_value_2
                mapping_id_to_value[b_id_3] = b_value_3

                for q in range(self.number_of_states):
                    d_id = f"d_{state_idx}_{formula_idx}_{q}"
                    d_var = variables[d_id]

                    d_value = model.get_interp(d_var)
                    d_value = d_value if d_value is not None else False

                    mapping_id_to_value[d_id] = d_value

        # get all transition variables that are True: for transition that are used
        transition_decls = list(
            filter(lambda decl: str(decl)[0] == "d" and model.get_interp(decl) == True, model.decls()))

        # sort transition variables because we want to process each SRM state separate
        transition_decls.sort(key=(lambda decl: str(decl)[2]))

        used_formulas_strings = []
        for idx, transition_decl in enumerate(transition_decls):
            f.write("\n")

            # transition variables d_p_phiIdx_q -> transition src=p, formula_index=phiIdx, dst=q
            transition_string = str(transition_decl)
            transition_parts = transition_string.split("_")

            source_state = transition_parts[1]
            used_formula_idx = transition_parts[2]
            dst_state = transition_parts[3]

            # fetch values for formula components
            p_id = f"p_{source_state}_{used_formula_idx}"
            b_id_0 = f"b_{source_state}_{used_formula_idx}_0"
            b_id_1 = f"b_{source_state}_{used_formula_idx}_1"
            b_id_2 = f"b_{source_state}_{used_formula_idx}_2"
            b_id_3 = f"b_{source_state}_{used_formula_idx}_3"

            p_value = mapping_id_to_value[p_id]
            b_value_0 = mapping_id_to_value[b_id_0]
            b_value_1 = mapping_id_to_value[b_id_1]
            b_value_2 = mapping_id_to_value[b_id_2]
            b_value_3 = mapping_id_to_value[b_id_3]

            # create core formula formed by formula template and formula components
            formula_string = "" if is_true(p_value) else "!("

            formula_string += f"&&(var(x) >= {b_value_0}, var(x) < {b_value_1}, var(y) >= {b_value_2}, var(y) < {b_value_3})"

            formula_string += "" if is_true(p_value) else ")"

            # create transition formula
            other_formula_is_used = False
            for formula_id in range(self.number_of_formulas):
                if formula_id == int(used_formula_idx):
                    continue

                """ formula_id_used = False
                for state_idx in range(self.number_of_states):
                    d_id = f"d_{source_state}_{formula_id}_{state_idx}"
                    if is_true(mapping_id_to_value[d_id]):
                        formula_id_used = True
                        break

                if formula_id_used:"""
                other_formula_is_used = True
                formula_id_p_id = f"p_{source_state}_{formula_id}"
                formula_id_b_id_0 = f"b_{source_state}_{formula_id}_0"
                formula_id_b_id_1 = f"b_{source_state}_{formula_id}_1"
                formula_id_b_id_2 = f"b_{source_state}_{formula_id}_2"
                formula_id_b_id_3 = f"b_{source_state}_{formula_id}_3"

                formula_id_p_value = mapping_id_to_value[formula_id_p_id]
                formula_id_b_value_0 = mapping_id_to_value[formula_id_b_id_0]
                formula_id_b_value_1 = mapping_id_to_value[formula_id_b_id_1]
                formula_id_b_value_2 = mapping_id_to_value[formula_id_b_id_2]
                formula_id_b_value_3 = mapping_id_to_value[formula_id_b_id_3]

                formula_string += ","
                # !( for formula determinism property
                formula_string += "!("
                # !( for: core formula positive or negated form
                formula_string += "" if is_true(formula_id_p_value) else "!("
                formula_string += f"&&(var(x) >= {formula_id_b_value_0}, var(x) < {formula_id_b_value_1}, var(y) >= {formula_id_b_value_2}, var(y) < {formula_id_b_value_3})"

                formula_string += "" if is_true(formula_id_p_value) else ")"
                formula_string += ")"


            if other_formula_is_used:
                formula_string = f"&&({formula_string})"

            used_formulas_strings.append(formula_string)

            # inferred reward (output of SRM) for transition
            o_id = f"o_{source_state}_{used_formula_idx}"
            o_var = variables[o_id]
            reward = model.get_interp(o_var)

            # if no real variable is generated -> bug because transition should be used
            assert reward is not None

            # write transition to SRM file
            f.write(f'({source_state}, {dst_state}, "{formula_string}", {reward})')

            # transition guarantee: start if no decls are left (last state to check) or next state is another state
            if idx == len(transition_decls) - 1 or str(transition_decls[idx + 1])[2] != source_state:
                if len(used_formulas_strings) > 0:

                    formula_string = "!(||(" + ",".join(used_formulas_strings) + "))"
                    formula = Formula(variable_string, formula_string)

                    if formula.is_satisfiable():
                        f.write("\n")
                        f.write(f'({source_state}, {source_state}, "{formula_string}", 0)')

                else:
                    # if no formula is used, we need a self loop that always is true
                    f.write("\n")
                    f.write(f'({source_state}, {source_state}, "True", 0)')

                used_formulas_strings = []

        f.close()

        # create new SRM from new SRM file and return it

        return file_path

    def _add_variable(self, new_variable_name: str, new_variable_type: Callable):
        if new_variable_name not in self._variables:
            self._variables[new_variable_name] = new_variable_type(new_variable_name, self.ctx)
        else:
            raise Exception(f"Variable '{new_variable_name}' is in _variables, this is not expected behavior.")

    def _generate_variables_for_srm_structure(self, number_of_states: int, number_of_formulas: int):

        for state_idx in range(number_of_states):
            for formula_idx in range(number_of_formulas):
                self._add_variable(f"p_{state_idx}_{formula_idx}", Bool)
                for i in range(4):
                    self._add_variable(f"b_{state_idx}_{formula_idx}_{i}", Real)

        for p in range(number_of_states):
            for q in range(number_of_states):
                for idx_phi in range(number_of_formulas):
                    self._add_variable(f"d_{p}_{idx_phi}_{q}", Bool)
            for idx_phi in range(number_of_formulas):
                self._add_variable(f"o_{p}_{idx_phi}", Real)

    def _add_variables_and_formulas_for_srm_structure(self, number_of_states: int,
                                                      number_of_formulas_per_state):
        # hard coded variables x,y -> to support different number of MDP components, make it dynamically
        x = Real("var(x)", self.ctx)
        y = Real("var(y)", self.ctx)
        self._variables_for_formulas = dict()
        self._variables_for_formulas["var(x)"] = x
        self._variables_for_formulas["var(y)"] = y

        self._generate_variables_for_srm_structure(number_of_states=number_of_states,
                                                   number_of_formulas=number_of_formulas_per_state)
        variables = self._variables
        basic_formulas = []
        for state_idx in range(number_of_states):
            basic_formulas.append([])
            for phi_idx in range(number_of_formulas_per_state):
                p_id = f"p_{state_idx}_{phi_idx}"
                b_id_0 = f"b_{state_idx}_{phi_idx}_0"
                b_id_1 = f"b_{state_idx}_{phi_idx}_1"
                b_id_2 = f"b_{state_idx}_{phi_idx}_2"
                b_id_3 = f"b_{state_idx}_{phi_idx}_3"

                p_var = variables[p_id]
                b_var_0 = variables[b_id_0]
                b_var_1 = variables[b_id_1]
                b_var_2 = variables[b_id_2]
                b_var_3 = variables[b_id_3]

                core_formula = And(x >= b_var_0, x < b_var_1, y >= b_var_2, y < b_var_3)

                formula = And(Implies(p_var, core_formula), Implies(core_formula, p_var))

                basic_formulas[state_idx].append(formula)

        generated_formulas = []
        for state_idx in range(number_of_states):
            generated_formulas.append([])
            basic_formulas_for_state = basic_formulas[state_idx]
            for formula_1_idx, formula_1 in enumerate(basic_formulas_for_state):
                formula_parts = [formula_1]
                for formula_2_idx, formula_2 in enumerate(basic_formulas_for_state):
                    if formula_1_idx == formula_2_idx:
                        continue

                    formula_parts.append(Not(formula_2))

                formula = And(formula_parts)
                generated_formulas[state_idx].append(formula)

        self._generated_formulas = generated_formulas

        # determinism constraint
        for p in range(number_of_states):
            for q_1 in range(number_of_states):
                for q_2 in range(number_of_states):
                    for idx_phi_1, phi_1 in enumerate(generated_formulas[p]):
                        id_d_1 = f"d_{p}_{idx_phi_1}_{q_1}"
                        id_d_2 = f"d_{p}_{idx_phi_1}_{q_2}"

                        if id_d_1 == id_d_2:
                            continue

                        var_d_1 = variables[id_d_1]
                        var_d_2 = variables[id_d_2]


                        formula = Not(And(var_d_1, var_d_2))
                        self.solver.add(formula)


    def _add_variables_for_example(self, example, example_idx: int, number_of_states: int, number_of_formulas: int):
        observations, rewards = example
        assert len(observations) == len(rewards)

        number_of_time_steps = len(observations)

        for time_step in range(number_of_time_steps):
            for p in range(number_of_states):
                # variable if the SRM is for example 'example_idx' and timestep 'time_step' in state 'p'
                self._add_variable(f"x_{example_idx}_{time_step}_{p}", Bool)

                for phi_idx in range(number_of_formulas):
                    for q in range(number_of_states):
                        self._add_variable(f"m_{example_idx}_{time_step}_{p}_{phi_idx}_{q}", Bool)

        for p in range(number_of_states):
            # variable if the SRM is for example 'example_idx' and timestep 'time_step' in state 'p'
            self._add_variable(f"x_{example_idx}_{number_of_time_steps}_{p}", Bool)


    def _add_variables_and_formulas_for_example(self, example, example_idx: int, number_of_states: int,
                                                number_of_formulas_per_state: int):

        x_id = f"var(x)"
        x = self._variables_for_formulas[x_id]
        y_id = f"var(y)"
        y = self._variables_for_formulas[y_id]
        self._add_variables_for_example(example, example_idx, number_of_states, number_of_formulas_per_state)
        variables = self._variables
        solver = self.solver

       # constraint \varphi state
       # initial state has to be used at timestep 0
        x_id_start = f"x_{example_idx}_{0}_{INITIAL_STATE}"
        x_var_start = variables[x_id_start]
        solver.add(x_var_start)
        # all other states are not used at timestep 0
        for q in range(number_of_states):
            if q == INITIAL_STATE:
                continue
            x_id = f"x_{example_idx}_{0}_{q}"
            x_var = variables[x_id]

            solver.add(Not(x_var))

        observations, rewards = example
        assert len(observations) == len(rewards)
        timesteps = len(observations)
        for t in range(1, timesteps + 1):
            # maximal one state can be used at each timestep
            for p in range(number_of_states):
                x_id_1 = f"x_{example_idx}_{t}_{p}"
                x_var_1 = variables[x_id_1]
                for q in range((p + 1), number_of_states):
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

            if len(formula_parts) > 0:
                formula = Or(formula_parts)
                solver.add(formula)


        
        # constraint \varphi tran
        observations, rewards = example
        assert len(observations) == len(rewards)
        timesteps = len(observations)
        for t in range(timesteps):
            observation, reward = observations[t], rewards[t]

            for p in range(number_of_states):
                x_id = f"x_{example_idx}_{t}_{p}"
                x_var = variables[x_id]

                for idx_phi in range(number_of_formulas_per_state):
                    o_id = f"o_{p}_{idx_phi}"
                    o_var = variables[o_id]

                    transition_formula = self._generated_formulas[p][idx_phi]
                    x_obs, y_obs = observation

                    substituted_formula = substitute(transition_formula, [(x, RealVal(x_obs, self.ctx)), (y, RealVal(y_obs,self.ctx))])

                    for q in range(number_of_states):
                        d_id = f"d_{p}_{idx_phi}_{q}"
                        d_var = variables[d_id]

                        x_next_id = f"x_{example_idx}_{t + 1}_{q}"
                        x_next_var = variables[x_next_id]

                        m_id = f"m_{example_idx}_{t}_{p}_{idx_phi}_{q}"
                        m_var = variables[m_id]

                        formula = Implies(And(x_var, d_var, substituted_formula), And(x_next_var, o_var == reward))

                        solver.add(formula)
        
        # constraint \varphi used
        for t in range(timesteps):
            observation, reward = observations[t], rewards[t]
            x_obs, y_obs = observation

            formulas = []

            for p in range(number_of_states):
                x_id = f"x_{example_idx}_{t}_{p}"
                x_var = variables[x_id]

                for idx_phi, phi in enumerate(self._generated_formulas[p]):
                    substituted_formula = substitute(phi, [(x, RealVal(x_obs, self.ctx)), (y, RealVal(y_obs,self.ctx))])

                    for q in range(number_of_states):
                        d_id = f"d_{p}_{idx_phi}_{q}"
                        d_var = variables[d_id]

                        formulas.append(And(x_var, d_var, substituted_formula))

            solver.add(Or(formulas))