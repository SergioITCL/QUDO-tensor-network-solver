"""Summarize the tau needed to reach the optimum and the SMVC success rate."""

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experimentation.experiment_config import experiment_path, load_experiment

INSTANCE_COLUMNS = (
    "n", "d", "k", "seed", "optimal_found", "tau_optimal", "tau_guarantee", "tau_ratio"
)
METRIC_COLUMNS = (
    "instances", "optimal_instances", "optimal_pct",
    "tau_ratio_instances", "mean_tau_ratio",
)
SUMMARY_COLUMNS = ("n", "d", "k", *METRIC_COLUMNS)


def summarize_instances(instances: list[dict]) -> dict:
    """Measure success and average the valid ratios of individual instances."""
    optimal_instances = sum(row["optimal_found"] for row in instances)
    ratios = [row["tau_ratio"] for row in instances if row["tau_ratio"] is not None]
    return {
        "instances": len(instances),
        "optimal_instances": optimal_instances,
        "optimal_pct": 100 * optimal_instances / len(instances) if instances else None,
        "tau_ratio_instances": len(ratios),
        "mean_tau_ratio": fmean(ratios) if ratios else None,
    }


def process_results(results: list[dict]) -> tuple[list[dict], list[dict]]:
    """Return summary rows by (n, d, k) and one detail row per seed."""
    groups = defaultdict(list)
    for result in results:
        n, d, k = result["n_variables"], result["dits"], result["n_neighbors"]
        exact_cost = result["exact_dp"]["cost"]
        optimal_found = result["smvc"].get("cost") == exact_cost
        tau_optimal = result.get("tau") if optimal_found else None

        tau_guarantee = result.get("tau_guarantee")
        if tau_guarantee is None:
            gap = result["exact_dp_second_best"]["cost"] - exact_cost
            if math.isfinite(gap) and gap > 0:
                tau_guarantee = (n - 1) * math.log(d) / gap

        tau_ratio = None
        if (
            tau_optimal is not None
            and math.isfinite(tau_optimal)
            and tau_guarantee is not None
            and math.isfinite(tau_guarantee)
            and tau_guarantee > 0
        ):
            tau_ratio = tau_optimal / tau_guarantee

        groups[n, d, k].append({
            "n": n,
            "d": d,
            "k": k,
            "seed": result["seed"],
            "optimal_found": optimal_found,
            "tau_optimal": tau_optimal,
            "tau_guarantee": tau_guarantee,
            "tau_ratio": tau_ratio,
        })

    summary_rows = []
    instance_rows = []
    for (n, d, k), instances in sorted(groups.items()):
        instance_rows.extend(sorted(instances, key=lambda row: row["seed"]))
        summary_rows.append({
            "n": n,
            "d": d,
            "k": k,
            **summarize_instances(instances),
        })

    return summary_rows, instance_rows


def main() -> None:
    config = load_experiment("experiment_9")
    results_path = experiment_path(config["results_dir"]) / config["output_file"]
    results = json.loads(results_path.read_text(encoding="utf-8"))["results"]
    summary_rows, instance_rows = process_results(results)
    overall_summary = summarize_instances(instance_rows)

    output_dir = experiment_path(config["processed_results_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, columns, rows in (
        ("configuration_summary.csv", SUMMARY_COLUMNS, summary_rows),
        ("instance_results.csv", INSTANCE_COLUMNS, instance_rows),
        ("overall_summary.csv", METRIC_COLUMNS, [overall_summary]),
    ):
        with (output_dir / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    print(f"Resultados procesados guardados en {output_dir}")


if __name__ == "__main__":
    main()
