from typing import List


class Formula:
    def __init__(self, formula_propositional_symbols: List[str], formula_string: str):
        self.propositional_symbols = formula_propositional_symbols

        true_propositional_symbols, false_propositional_symbols = self._parse_formula_string(
            formula_propositional_symbols, formula_string)

        self.true_propositional_symbols: List[str] = true_propositional_symbols
        self.false_propositional_symbols: List[str] = false_propositional_symbols

    def __call__(self, propositional_symbols: dict[str, bool]) -> bool:
        return self.__evaluate(propositional_symbols)

    def __evaluate(self, propositional_symbols: dict[str, bool]) -> bool:

        for symbol in self.true_propositional_symbols:
            if (not symbol in propositional_symbols) or propositional_symbols[symbol] == False:
                return False

        for symbol in self.false_propositional_symbols:
            if (not symbol in propositional_symbols) or propositional_symbols[symbol] == True:
                return False

        return True

    def _parse_formula_string(self, formula_propositional_symbols: List[str], formula_string: str) -> (
    List[str], List[str]):
        true_propositional_symbols = []
        false_propositional_symbols = []

        if len(formula_string) == 0:
            print("always true transition")
            return true_propositional_symbols, false_propositional_symbols

        for symbol in formula_string.split(","):
            symbol = symbol.strip()
            if len(symbol) == 0:
                raise Exception(f"Invalid formula string: {formula_string}")

            if symbol[0] == "!":
                if len(symbol) < 2:
                    raise Exception("Invalid formula string. Not enough characters for not symbol")
                if symbol[1:] not in formula_propositional_symbols:
                    raise Exception("Invalid formula string. Symbol not found in propositional symbols")

                false_propositional_symbols.append(symbol[1:])
            else:
                if symbol not in formula_propositional_symbols:
                    raise Exception("Invalid formula string. Symbol not found in propositional symbols")

                true_propositional_symbols.append(symbol)

        return true_propositional_symbols, false_propositional_symbols
