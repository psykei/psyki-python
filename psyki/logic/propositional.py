"""A small propositional syntax that produces the same AST as output rules."""

import re
from collections.abc import Mapping

from psyki.logic import (
    Argument,
    Clause,
    DefinitionClause,
    DefinitionFormula,
    Expression,
    Nary,
    Negation,
    Variable,
)
from psyki.logic.operators import Conjunction, Disjunction

_TOKEN = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|->|\S")
_PRECEDENCE = {"->": 1, "|": 2, "&": 3}


def _rule(line: str, labels: Mapping[str, int]) -> DefinitionFormula:
    tokens = _TOKEN.findall(line)
    if len(tokens) > 256:
        raise ValueError("Split long constraints into lines of at most 256 tokens")
    tokens.reverse()

    def expression(minimum: int) -> Clause:
        if not tokens:
            raise ValueError("Missing expression")
        token = tokens.pop()
        if token == "!":
            left = Negation(expression(4))
        elif token == "(":
            left = expression(1)
            if not tokens or tokens.pop() != ")":
                raise ValueError("Missing closing parenthesis")
        elif token.isidentifier() and token in labels:
            left = Nary(token, Argument(Variable("X")))
        else:
            raise ValueError(f"Unknown output label or invalid token {token!r}")

        while tokens and _PRECEDENCE.get(tokens[-1], 0) >= minimum:
            op = tokens.pop()
            # Implication associates to the right. Encode it as !premise | conclusion.
            right = expression(_PRECEDENCE[op] + (op != "->"))
            if op == "->":
                left = Negation(left)
            left = Expression(
                left, right, Conjunction() if op == "&" else Disjunction()
            )
        return left

    clause = expression(1)
    if tokens:
        raise ValueError(f"Unexpected token {tokens[-1]!r}")
    # Recover A -> B after parsing, including redundant parentheses.
    if (
        isinstance(clause, Expression)
        and isinstance(clause.op, Disjunction)
        and isinstance(clause.lhs, Negation)
        and isinstance(clause.rhs, Nary)
    ):
        head = DefinitionClause(clause.rhs.predicate, clause.rhs.args)
        return DefinitionFormula(head, clause.lhs.predicate)
    return DefinitionFormula(DefinitionClause("false", None), Negation(clause))


def parse(text: str, labels: Mapping[str, int]) -> list[DefinitionFormula]:
    result = []
    for number, line in enumerate(text.splitlines(), start=1):
        if line.strip():
            try:
                result.append(_rule(line, labels))
            except ValueError as exc:
                raise ValueError(f"Line {number}: {exc}") from exc
    if not result:
        raise ValueError("Expected at least one propositional constraint")
    return result
