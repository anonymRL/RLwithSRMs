import numbers
import re
from typing import List
from z3 import *

class Formula:
    def __init__(self, variables_string: str, formula_string: str, use_variables = None):
        self.formula_string: str = formula_string
        self.variables: dict[str, Real] = self.parse_variables(variables_string) if use_variables is None else use_variables
        self.formula: ExprRef = self.parse_formula(formula_string)

    def __call__(self, values: List[numbers.Number]) -> bool:
        return self.__evaluate(values)

    def __evaluate(self, values: List[numbers.Number]) -> bool:
        assert len(self.variables) == len(values)

        values = [RealVal(value) for value in values]
        mapping_variables_to_values: List[tuple[Real, numbers.Number]] = list(zip(self.variables.values(), values))

        substituted_formula = substitute(self.formula, mapping_variables_to_values)

        return is_true(simplify(substituted_formula))

    def parse_formula(self, formula_string: str) -> ExprRef:
        formula_string = formula_string.replace("&&", "And").replace("||", "Or").replace("!", "Not").replace("True",
                                                                                                             "BoolVal(True)").replace(
            "False", "BoolVal(False)")
        formula_string = re.sub(r'var\((\w+)\)', r'var["\1"]', formula_string)

        # var is needed because in eval(formula_string) the variables are used
        var = self.variables
        formula = eval(formula_string)

        return formula

    def parse_variables(self, variables_string: str) -> dict[str, Real]:
        variables = variables_string.split(",")
        variables_dictionary = {}
        for variable in variables:
            variables_dictionary[variable] = Real(variable)

        return variables_dictionary

    def __and__(self, other):
        if type(other) != type(self):
            raise TypeError(f"unsupported operand type(s) for &: 'Formula' and '{type(other)}'")

        other: Formula
        new_formula_string = f"&&({self.formula_string}, {other.formula_string})"
        new_variable_string = ','.join(list(set(list(self.variables.keys()) + list(other.variables.keys()))))

        new_formula = Formula(new_variable_string, new_formula_string)

        return new_formula

    def __or__(self, other):
        if type(other) != type(self):
            raise TypeError(f"unsupported operand type(s) for &: 'Formula' and '{type(other)}'")

        other: Formula
        new_formula_string = f"||({self.formula_string}, {other.formula_string})"
        new_variable_string = ','.join(list(set(list(self.variables.keys()) + list(other.variables.keys()))))

        new_formula = Formula(new_variable_string, new_formula_string)

        return new_formula

    def is_satisfiable(self) -> bool:
        solver = Solver()
        solver.add(self.formula)
        is_satisfiable = solver.check() == sat
        return is_satisfiable

    def __neg__(self):
        new_formula_string = f"!({self.formula_string})"
        new_variable_string = ','.join(list(self.variables.keys()))

        new_formula = Formula(new_variable_string, new_formula_string)

        return new_formula

    def __eq__(self, other):
        if type(other) != type(self):
            raise TypeError(f"unsupported operand type(s) for &: 'Formula' and '{type(other)}'")

        return self.formula_string == other.formula_string

    def get_example_model(self) -> bool:
        solver = Solver()
        solver.add(self.formula)
        solver.check()
        example_model = solver.model()
        return example_model

    def __str__(self):
        return self.formula_string
