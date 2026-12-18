"""Experiment 1: SMVC accuracy relative to exact dynamic programming."""

import json
import math
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experimentation.experiment_config import experiment_path, load_experiment
from qudo_solver.data_generator.qudo_problem_generator import qudo_problem_generation
from qudo_solver.solvers.dynamic_programming.vectorized_dynamic_programin import (
    solver_dynamic_programming_two_best_costs,
    solver_dynamic_programming_vectorized,
)
from qudo_solver.solvers.smvc.smvc import solver_smvc

CONFIG = load_experiment("experiment_9")
print(CONFIG)

def run_configuration(n_variables: int, dits: int, n_neighbors: int) -> list[dict]:
    results = []
    instances = qudo_problem_generation(
        n_variables=n_variables,
        n_neighbors=n_neighbors,
        n_random_instances=len(CONFIG["seeds"]),
        random_seeds=CONFIG["seeds"],
        n_fixed_instances=0,
    )

    for instance in instances:
        q_matrix = instance["q_matrix"]
        q_row = instance["q_row"]
        
        exact_dp = solver_dynamic_programming_vectorized(q_matrix, q_row, dits, n_neighbors)
        second_best_start = perf_counter()
        _, second_best_cost = solver_dynamic_programming_two_best_costs(
            q_matrix, q_row, dits, n_neighbors
        )
        print("difff", second_best_cost - exact_dp.cost)
        diff = second_best_cost - exact_dp.cost
        guarantee_tau = ((n_variables -1)*math.log(dits)/diff)
        tau_list = np.linspace(1, guarantee_tau, 50)
        second_best_time = perf_counter() - second_best_start
        print("second best cost", second_best_cost)
        for tau in tau_list:
            smvc = solver_smvc(q_matrix, q_row, dits, n_neighbors, tau=tau)
            print("tau", tau)
            print("tau con garantías", guarantee_tau)
            print("exact_dp execution time", exact_dp.execution_time, "cost", exact_dp.cost)
            print("second execution time", second_best_time, "cost", second_best_cost)

            print("smvc execution time", smvc.execution_time, "smvc cost", smvc.cost)


            if exact_dp.cost == smvc.cost:
                results.append(
                    {
                    "n_variables": n_variables,
                    "dits": dits,
                    "n_neighbors": n_neighbors,
                    "tau": tau,
                    "tau_guarantee": guarantee_tau,
                    "seed": instance["seed"],
                    "exact_dp": {
                        "cost": exact_dp.cost,
                        "execution_time": exact_dp.execution_time,
                    },
                    "exact_dp_second_best": {
                        "cost": second_best_cost,
                        "execution_time": second_best_time,
                    },
                    "smvc": {
                        "cost": smvc.cost,
                        "execution_time": smvc.execution_time,
                    },
                    }
                )
                break
  
        else:
            results.append(
            {
            "n_variables": n_variables,
            "dits": dits,
            "n_neighbors": n_neighbors,
            "seed": instance["seed"],
            "exact_dp": {
                "cost": exact_dp.cost,
                "execution_time": exact_dp.execution_time,
            },
            "exact_dp_second_best": {
                "cost": second_best_cost,
                "execution_time": second_best_time,
            },
            "smvc": {
                "not_solution_found": True,
            },
            }
        )
        print(f"n={n_variables}, d={dits}, k={n_neighbors}, seed={instance['seed']}")
    return results


def main() -> None:
    results = []
    for dits, n_neighbors in CONFIG["configurations"]:
        for n_variables in CONFIG["n_variables"]:
            results.extend(run_configuration(n_variables, dits, n_neighbors))

    payload = {
        "parameters": {
            "n_variables": CONFIG["n_variables"],
            "configurations": CONFIG["configurations"],
            "n_random_instances": len(CONFIG["seeds"]),
            "seeds": CONFIG["seeds"],
            "linear_coefficients": "random",
        },
        "results": results,
    }
    results_dir = experiment_path(CONFIG["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    output_path = results_dir / CONFIG["output_file"]
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
