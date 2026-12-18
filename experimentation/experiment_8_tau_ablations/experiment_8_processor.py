"""Plot raw SMVC costs against tau alongside the exact DP optimum."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experimentation.experiment_config import experiment_path, load_experiment


def plot_tau_accuracy(
    results: list[dict],
    output_path: str | Path | None = None,
) -> tuple[Figure, Axes]:
    """Plot the experiment's ``results`` list and optionally save the figure.

    Plot ``smvc.cost`` and ``exact_dp.cost`` directly, without normalization
    or conversion to percentages. Seeds are averaged for each (n, d, k, tau),
    with one SMVC curve and a dashed optimum reference per (n, d, k).

    Return the figure and axes so callers can customize or display the plot.
    The caller is responsible for closing the figure when finished.
    """
    if not results:
        raise ValueError("results must contain at least one experiment result")

    groups = defaultdict(lambda: defaultdict(list))
    for result in results:
        optimum = result["exact_dp"]["cost"]
        cost = result["smvc"]["cost"]
        configuration = (
            result["n_variables"], result["dits"], result["n_neighbors"]
        )
        groups[configuration][result["tau"]].append((cost, optimum))

    figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for (n_variables, dits, n_neighbors), by_tau in sorted(groups.items()):
        taus = sorted(by_tau)
        label = f"n={n_variables}, d={dits}, k={n_neighbors}"
        (curve,) = axis.plot(
            taus,
            [fmean(cost for cost, _ in by_tau[tau]) for tau in taus],
            marker="o",
            label=f"SMVC: {label}",
        )
        axis.plot(
            taus,
            [fmean(optimum for _, optimum in by_tau[tau]) for tau in taus],
            color=curve.get_color(),
            linestyle="--",
            label=f"Óptimo: {label}",
        )

    axis.set(
        xlabel=r"$\tau$",
        ylabel="Valor de la función objetivo",
        title="SMVC frente al óptimo según tau",
    )
    axis.ticklabel_format(axis="y", style="plain", useOffset=False)
    axis.grid(True, alpha=0.3)
    axis.legend()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=300, bbox_inches="tight")

    return figure, axis


def main() -> None:
    config = load_experiment("experiment_8")
    results_path = experiment_path(config["results_dir"]) / config["output_file"]
    results = json.loads(results_path.read_text(encoding="utf-8"))["results"]
    output_path = (
        experiment_path(config["processed_results_dir"]) / "accuracy_vs_tau.png"
    )
    figure, _ = plot_tau_accuracy(results, output_path)
    plt.close(figure)
    print(f"Gráfica guardada en: {output_path}")


if __name__ == "__main__":
    main()
