"""Optimized, independent implementation of the SMVC solver.

The original implementation in :mod:`qudo_solver.solvers.smvc` is deliberately
left untouched and remains the reference implementation.  This module keeps
the same tensor-network recurrence while avoiding dense grow matrices,
recomputing state indices, and repeated ``pop(0)`` operations.
"""

from __future__ import annotations

from functools import lru_cache
from time import time

import numpy as np
from scipy.sparse import csr_array, diags

from qudo_solver.auxiliar_functions import estimate_tau_max, qudo_value
from qudo_solver.data_generator.qudo_problem_generator import normalize_problem
from qudo_solver.qudo_solver_core.solution import SolutionClass


@lru_cache(maxsize=None)
def _intermediate_layout(dits: int, n_neighbors: int):
    """Return state digits and sparse structural indices for one ``(d, k)``."""
    size = dits**n_neighbors
    n_blocks = dits ** (n_neighbors - 1)
    digits = np.array(
        np.unravel_index(np.arange(size), (dits,) * n_neighbors),
        dtype=np.float64,
    ).T
    rows = np.repeat(np.arange(size, dtype=np.intp), dits)
    new_values = np.tile(np.arange(dits, dtype=np.intp), size)
    bases = np.repeat(np.arange(size, dtype=np.intp) // dits, dits)
    cols = bases + new_values * n_blocks
    return digits, rows, cols


@lru_cache(maxsize=None)
def _last_digits(dits: int, n_neighbors: int) -> np.ndarray:
    """Digits indexed in the same least-significant-first order as the original."""
    size = dits**n_neighbors
    powers = dits ** np.arange(n_neighbors, dtype=np.intp)
    return (np.arange(size, dtype=np.intp)[:, None] // powers) % dits


def _node_0(diagonal: float, linear: float, dits: int, tau: float) -> csr_array:
    values = np.arange(dits, dtype=np.float64)
    diagonal_values = np.exp(-tau * (diagonal * values**2 + linear * values))
    return diags(diagonal_values, offsets=0, format="csr")


def _node_grow(
    q_row: list[float],
    linear: float,
    dits: int,
    n_neighbors: int,
    tau: float,
) -> csr_array:
    """Build the grow node directly as sparse CSR.

    The original dense matrix has exactly ``d**(r+1)`` nonzeros in a
    ``d**r x d**(r+1)`` shape.  Its row/column pattern is generated directly.
    """
    rows_count = dits**n_neighbors
    row_indices = np.repeat(np.arange(rows_count, dtype=np.intp), dits)
    new_values = np.tile(np.arange(dits, dtype=np.intp), rows_count)
    columns = np.repeat(np.arange(rows_count, dtype=np.intp), dits)
    columns = columns + new_values * rows_count

    if n_neighbors:
        powers = dits ** np.arange(n_neighbors, dtype=np.intp)
        previous_digits = (np.arange(rows_count, dtype=np.intp)[:, None] // powers) % dits
        previous_digits = np.repeat(previous_digits, dits, axis=0)
        values = np.tile(np.arange(dits, dtype=np.float64), rows_count)
        exponent = linear * values
        exponent += q_row[-1] * values**2
        exponent += values * (previous_digits @ np.asarray(q_row[:-1], dtype=np.float64))
    else:
        values = np.tile(np.arange(dits, dtype=np.float64), rows_count)
        exponent = linear * values + q_row[-1] * values**2

    data = np.exp(-tau * exponent)
    return csr_array((data, (row_indices, columns)), shape=(rows_count, rows_count * dits))


def _node_intermediate(
    q_row: list[float],
    linear: float,
    dits: int,
    n_neighbors: int,
    tau: float,
) -> csr_array:
    digits, rows, cols = _intermediate_layout(dits, n_neighbors)
    new_values = np.tile(np.arange(dits, dtype=np.float64), dits**n_neighbors)
    interaction_field = digits @ np.asarray(q_row[:-1][::-1], dtype=np.float64)
    exponents = (
        np.repeat(interaction_field, dits) * new_values
        + q_row[-1] * new_values**2
        + linear * new_values
    )
    size = dits**n_neighbors
    return csr_array((np.exp(-tau * exponents), (rows, cols)), shape=(size, size))


def _last_tensor(
    q_row: list[float],
    linear: float,
    dits: int,
    tau: float,
) -> np.ndarray:
    n_neighbors = len(q_row) - 1
    digits = _last_digits(dits, n_neighbors)
    values = np.arange(dits, dtype=np.float64)
    interaction = digits @ np.asarray(q_row[:-1], dtype=np.float64)
    diagonal = float(q_row[-1])
    exponents = (
        interaction[:, None] * values[None, :]
        + diagonal * values[None, :] ** 2
        + linear * values[None, :]
    )
    return np.exp(-tau * exponents).sum(axis=1)


def _generate_and_contract(
    q_matrix: list[list[float]],
    q_row: list[float],
    dits: int,
    n_neighbors: int,
    tau: float,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Contract from the right while retaining only contraction results."""
    n_variables = len(q_matrix)
    tensor = _last_tensor(q_matrix[-1], q_row[-1], dits, tau)
    contracted = [tensor]

    for variable in range(n_variables - 2, -1, -1):
        if variable == 0:
            left = _node_0(q_matrix[0][0], q_row[0], dits, tau)
        elif variable < n_neighbors:
            left = _node_grow(
                q_matrix[variable], q_row[variable], dits, variable, tau
            )
        else:
            left = _node_intermediate(
                q_matrix[variable], q_row[variable], dits, n_neighbors, tau
            )

        tensor = left @ tensor
        tensor /= np.linalg.norm(tensor)
        contracted.append(tensor)

    contracted.reverse()
    return tensor, contracted


def _new_initial_tensor(
    q_matrix_row: list[float],
    q_row: float,
    dits: int,
    size_2: int,
    solution: list[int],
    n_neighbors: int,
    tau: float,
    last_solution: int,
) -> np.ndarray:
    """Vectorized equivalent of the original extraction tensor."""
    del n_neighbors  # The original API carries this value but indexing uses the row.
    n = len(solution) + 1
    tensor = np.zeros((dits, size_2), dtype=np.float64)
    index_down = sum(dits**aux * value for aux, value in enumerate(solution))
    candidates = np.arange(dits, dtype=np.intp)
    columns = index_down + dits ** (n - 1) * candidates

    if len(q_matrix_row) == 2 + len(solution):
        exponents = (
            q_matrix_row[0] * last_solution * candidates
            + q_row * candidates
        )
        for offset, coefficient in enumerate(q_matrix_row[1:]):
            previous = (
                solution[offset] if offset < len(solution) else candidates
            )
            exponents += coefficient * previous * candidates
    else:
        exponents = q_row * candidates
        for offset, coefficient in enumerate(q_matrix_row):
            previous = (
                solution[offset] if offset < len(solution) else candidates
            )
            exponents += coefficient * previous * candidates

    tensor[candidates, columns] = np.exp(-tau * exponents)
    return tensor


def solver2(
    Q_list: list[list[float]],
    Q_row: list[float],
    dits: int,
    n_neighbors: int,
    tau: float | None = None,
) -> SolutionClass:
    """Solve QUDO using the optimized SMVC implementation."""
    initial_time = time()
    Q_matrix, Q_row_normalized = normalize_problem(Q_list, Q_row)
    n_variables = len(Q_matrix)
    solution = np.zeros(n_variables, dtype=int)

    if n_variables == 1:
        solution[0] = min(
            range(dits),
            key=lambda value: Q_matrix[0][0] * value**2
            + Q_row_normalized[0] * value,
        )
        return SolutionClass.from_solution_list(
            Q_list, Q_row, list(solution), dits, time() - initial_time
        )

    if n_neighbors == 0:
        # With no interactions the objective separates into one independent
        # minimization per variable.  This also handles the mathematically
        # valid k=0 edge case, which the legacy tensor construction cannot.
        values = range(dits)
        for position, row in enumerate(Q_matrix):
            solution[position] = min(
                values,
                key=lambda value, row=row, position=position: (
                    row[-1] * value**2 + Q_row_normalized[position] * value
                ),
            )
        return SolutionClass.from_solution_list(
            Q_list, Q_row, list(solution), dits, time() - initial_time
        )

    if tau is None:
        tau = estimate_tau_max(n_variables, dits, n_neighbors)

    result_contraction, intermediate_tensors = _generate_and_contract(
        Q_matrix, Q_row_normalized, dits, n_neighbors, tau
    )
    solution[0] = np.argmax(abs(result_contraction))

    # The cursor has the same effect as the reference implementation's pop(0),
    # without shifting the remaining O(n) list elements at every iteration.
    cursor = 0
    for node in range(1, n_variables - 1):
        if node < n_neighbors:
            sol_aux = solution[max(0, node - n_neighbors - 1) : node]
        else:
            sol_aux = solution[node - n_neighbors + 1 : node]

        new_tensor = _new_initial_tensor(
            Q_matrix[node],
            Q_row_normalized[node],
            dits,
            intermediate_tensors[cursor + 2].shape[0],
            list(sol_aux),
            n_neighbors,
            tau,
            solution[node - n_neighbors],
        )
        solution[node] = np.argmax(abs(new_tensor @ intermediate_tensors[cursor + 2]))
        cursor += 1

    cost = qudo_value(list(solution), Q_matrix, Q_row_normalized)
    solution2 = solution.copy()
    for dit in range(1, dits):
        solution2[-1] = dit
        cost2 = qudo_value(list(solution2), Q_matrix, Q_row_normalized)
        if cost2 < cost:
            solution[-1] = dit
            cost = cost2

    return SolutionClass.from_solution_list(
        Q_list, Q_row, list(solution), dits, time() - initial_time
    )


__all__ = ["solver2"]
