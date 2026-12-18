import itertools

import pytest

from qudo_solver.auxiliar_functions import qudo_value
from qudo_solver.data_generator.qudo_problem_generator import qudo_problem_generation
from qudo_solver.solvers.smvc.smvc import solver_smvc
from qudo_solver.solvers.smvc_2.solver2 import solver2


@pytest.mark.parametrize("tau", [None, 0.1, 1.0])
def test_solver2_matches_original_on_same_instances(tau):
    for n_variables in (1, 2, 4, 7):
        for dits in (2, 3):
            for n_neighbors in sorted({1, min(2, n_variables), max(1, n_variables - 1)}):
                for seed in (0, 1, 9):
                    instance = qudo_problem_generation(
                        n_variables,
                        n_neighbors,
                        1,
                        0,
                        random_seeds=[seed],
                    )[0]
                    original = solver_smvc(
                        instance["q_matrix"], instance["q_row"],
                        dits, n_neighbors, tau,
                    )
                    optimized = solver2(
                        instance["q_matrix"], instance["q_row"],
                        dits, n_neighbors, tau,
                    )

                    assert optimized.solution_list == original.solution_list
                    assert optimized.cost == pytest.approx(original.cost, abs=1e-10)


def test_solver2_handles_independent_variables_k_zero():
    q_matrix = [[-2.0], [0.0, 1.0], [0.0, 0.0, 2.0]]
    q_row = [-1.0, 0.5, -2.0]
    result = solver2(q_matrix, q_row, dits=3, n_neighbors=0, tau=0.5)

    candidates = itertools.product(range(3), repeat=3)
    expected = min(candidates, key=lambda x: qudo_value(list(x), q_matrix, q_row))
    assert result.solution_list == list(expected)
    assert result.cost == pytest.approx(qudo_value(list(expected), q_matrix, q_row))


def test_solver2_preserves_tie_breaking():
    # The original normalization rejects an all-zero instance, so use a
    # nonzero coefficient whose optimum is tied at values 0 and 1.
    q_matrix = [[0.0], [0.0, 1.0], [0.0, 0.0, 0.0]]
    q_row = [0.0, 0.0, 0.0]
    original = solver_smvc(q_matrix, q_row, dits=2, n_neighbors=2, tau=0.5)
    optimized = solver2(q_matrix, q_row, dits=2, n_neighbors=2, tau=0.5)
    assert optimized.solution_list == original.solution_list
    assert optimized.cost == pytest.approx(original.cost)
