"""Check distinct DP cost levels against exhaustive enumeration."""

from itertools import product

import numpy as np
import pytest

from qudo_solver.auxiliar_functions import qudo_value
from qudo_solver.solvers.dynamic_programming.vectorized_dynamic_programin import (
    solver_dynamic_programming_two_best_costs,
    solver_dynamic_programming_vectorized,
)


@pytest.mark.parametrize("n_variables,n_neighbors", [(1, 0), (1, 3), (5, 0), (5, 1), (5, 2), (3, 5)])
@pytest.mark.parametrize("dits", [2, 3])
def test_two_best_costs_match_exhaustive_enumeration(n_variables, n_neighbors, dits):
    rng = np.random.default_rng(42)
    for _ in range(5):
        # Shortened rows exercise alignment to the most recent variables.
        matrix = [
            rng.integers(-3, 4, size=int(rng.integers(1, min(i, n_neighbors) + 2))).tolist()
            for i in range(n_variables)
        ]
        linear = rng.integers(-3, 4, size=n_variables).tolist()
        costs = sorted({
            qudo_value(list(assignment), matrix, linear)
            for assignment in product(range(dits), repeat=n_variables)
        })

        best, second = solver_dynamic_programming_two_best_costs(
            matrix, linear, dits, n_neighbors
        )

        assert best == costs[0]
        assert second == (costs[1] if len(costs) > 1 else None)
        assert best == solver_dynamic_programming_vectorized(
            matrix, linear, dits, n_neighbors
        ).cost


def test_second_cost_can_come_from_a_discarded_path_to_the_same_boundary():
    # Every final boundary has minimum -1; the next cost (0) comes from
    # retaining a second path per boundary rather than a second final state.
    assert solver_dynamic_programming_two_best_costs(
        [[-1], [0, 0]], [0, 0], 2, 1
    ) == (-1.0, 0.0)


def test_multiple_optimal_assignments_do_not_count_as_second_cost():
    assert solver_dynamic_programming_two_best_costs(
        [[0], [0, 0], [0, 0]], [1, 0, 0], 2, 1
    ) == (0.0, 1.0)


@pytest.mark.parametrize("n_neighbors", [0, 1, 5])
def test_all_tied_costs_have_no_second_level(n_neighbors):
    assert solver_dynamic_programming_two_best_costs(
        [[0], [0]], [0, 0], 3, n_neighbors
    ) == (0.0, None)


def test_nearby_distinct_costs_are_not_merged_by_tolerance():
    assert solver_dynamic_programming_two_best_costs(
        [[0]], [1e-12], 3, 1
    ) == (0.0, 1e-12)


@pytest.mark.parametrize(
    "matrix,linear,dits,n_neighbors",
    [([], [], 2, 1), ([[1]], [], 2, 1), ([[1]], [0], 1, 1),
     ([[1]], [0], 2, -1), ([[]], [0], 2, 1), ([[1, 1]], [0], 2, 1)],
)
def test_two_best_costs_validate_inputs(matrix, linear, dits, n_neighbors):
    with pytest.raises(ValueError):
        solver_dynamic_programming_two_best_costs(matrix, linear, dits, n_neighbors)
