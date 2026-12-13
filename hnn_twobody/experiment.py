import argparse
import json
import platform
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .config import Integration, OrbitDesign, Training, Units
from .evaluate import field_metrics, sampled_trajectory, trajectory_metrics
from .kepler import FloatArray, Orbit, make_orbits, sample_orbit
from .model import fit, hamiltonian_field

matplotlib.use("Agg")

METHODS = {"time": "Равномерно по времени", "angle": "Равномерно по углу"}
COLORS = {"time": "#245585", "angle": "#b34c21"}
METRICS = (
    "field_peri",
    "field_else",
    "field_all",
    "pos_one",
    "pos_full",
    "pos_end",
    "energy",
    "angular",
    "step_difference",
)


def _plot_sampling(figure_dir: Path, points: int) -> None:
    example = Orbit("example", 2, 1.0, 0.65, 0.0, 0.0)
    curve = sample_orbit(example, 720, "angle")
    curve = np.concatenate((curve, curve[:1]))
    figure, axes = plt.subplots(
        1, 2, figsize=(7.1, 2.85), layout="constrained"
    )
    for axis, (method, label) in zip(axes, METHODS.items()):
        samples = sample_orbit(example, points, method)
        axis.plot(*curve[:, :2].T, color="0.60", linewidth=1)
        axis.scatter(*samples[:, :2].T, s=12, color=COLORS[method], zorder=3)
        axis.plot(0, 0, marker="+", color="0.2")
        axis.set(xlabel="$q_x$", ylabel="$q_y$", title=label, aspect="equal")
    figure.savefig(
        figure_dir / "sampling.pdf", metadata={"CreationDate": None}
    )
    plt.close(figure)


def _plot_errors(
    figure_dir: Path, curves: list[FloatArray], integration: Integration
) -> None:
    array = np.stack(curves)
    phase = np.arange(array.shape[-1]) / integration.steps_per_period
    figure, axis = plt.subplots(figsize=(6.55, 3.25), layout="constrained")
    for values, (method, label) in zip(array, METHODS.items()):
        lower, median, upper = np.quantile(values, [0.25, 0.5, 0.75], axis=0)
        axis.plot(phase, median, label=label, color=COLORS[method])
        axis.fill_between(
            phase, lower, upper, color=COLORS[method], alpha=0.17
        )
    axis.set(
        xlabel="Время, $t/T$",
        ylabel="Ошибка положения, $\\|q-q_\\mathrm{ref}\\|/a$",
        xlim=(0, integration.periods),
        ylim=(0, None),
    )
    axis.legend(frameon=False, loc="upper left")
    axis.grid(alpha=0.25)
    figure.savefig(
        figure_dir / "trajectory_error.pdf", metadata={"CreationDate": None}
    )
    plt.close(figure)


def summarise(data: pd.DataFrame) -> pd.DataFrame:
    """Summarise test orbits within each seed, then compare the seeds."""

    by_seed = data.groupby(["points", "sampling", "band", "seed"])[
        list(METRICS)
    ]
    summary = by_seed.median().groupby(level=[0, 1, 2]).agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary.reset_index()


def run(output: Path, figures: Path, pilot: bool) -> None:
    torch.set_num_threads(1)
    units = Units()
    design = OrbitDesign()
    training = Training()
    integration = Integration()
    if pilot:
        design = replace(
            design,
            train_count=12,
            validation_count=6,
            test_count=6,
            training_sizes=(64,),
        )
        training = replace(training, updates=320, seeds=(training.seeds[0],))

    output.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    settings = {
        "units_si": asdict(units),
        "time_scale_s": units.time_s,
        "velocity_scale_m_s": units.velocity_m_s,
        "orbits": asdict(design),
        "training": asdict(training),
        "integration": asdict(integration),
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "torch": torch.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    (output / "settings.json").write_text(
        json.dumps(settings, indent=2) + "\n", encoding="utf-8"
    )
    orbits = make_orbits(design)
    pd.DataFrame(
        [
            asdict(orbit) | {"split": split}
            for split, group in orbits.items()
            for orbit in group
        ]
    ).to_csv(output / "orbits.csv", index=False)
    validation = np.concatenate(
        [
            sample_orbit(orbit, design.validation_points, "angle")
            for orbit in orbits["validation"]
        ]
    )
    highest_band = len(design.eccentricity_edges) - 2
    near_top_e = np.array(
        [orbit.band == highest_band for orbit in orbits["test"]]
    )
    band_center = sum(design.eccentricity_edges[-2:]) / 2
    example = min(
        (orbit for orbit in orbits["test"] if orbit.band == highest_band),
        key=lambda orbit: abs(orbit.eccentricity - band_center),
    )
    plot_curves: dict[str, list[FloatArray]] = {
        sampling: [] for sampling in METHODS
    }
    all_metrics, all_history, examples = [], [], []
    for points in design.training_sizes:
        for sampling in METHODS:
            states = np.concatenate(
                [
                    sample_orbit(orbit, points, sampling)
                    for orbit in orbits["train"]
                ]
            )
            for seed in training.seeds:
                print(
                    f"Training: N={points}, sampling={sampling}, seed={seed}",
                    flush=True,
                )
                model, history = fit(states, validation, training, seed)
                keys = {"points": points, "sampling": sampling, "seed": seed}
                all_history.extend(keys | entry for entry in history)

                def field(state: torch.Tensor) -> torch.Tensor:
                    return hamiltonian_field(model, state)

                local = field_metrics(field, orbits["test"], design)
                metrics, errors = trajectory_metrics(
                    field, orbits["test"], integration
                )
                for orbit, local_metrics, trajectory in zip(
                    orbits["test"], local, metrics
                ):
                    row = keys | {
                        "orbit": orbit.identifier,
                        "band": orbit.band,
                        "eccentricity": orbit.eccentricity,
                    }
                    all_metrics.append(row | local_metrics | trajectory)
                if points == design.training_sizes[0]:
                    plot_curves[sampling].append(errors[near_top_e])
                    if seed == training.seeds[0]:
                        time, exact, predicted = sampled_trajectory(
                            field, example, integration
                        )
                        examples.append(
                            pd.DataFrame(
                                {
                                    "orbit": example.identifier,
                                    "eccentricity": example.eccentricity,
                                    "seed": seed,
                                    "sampling": sampling,
                                    "t_over_period": time,
                                    "ref_q_x": exact[:, 0],
                                    "ref_q_y": exact[:, 1],
                                    "q_x": predicted[:, 0],
                                    "q_y": predicted[:, 1],
                                }
                            )
                        )

    data = pd.DataFrame(all_metrics)
    if not np.isfinite(data[list(METRICS)].to_numpy()).all():
        raise ValueError("A rollout or error metric was not finite.")
    data.to_csv(output / "metrics.csv", index=False)
    summarise(data).to_csv(output / "summary.csv", index=False)
    pd.DataFrame(all_history).to_csv(output / "training.csv", index=False)
    pd.concat(examples, ignore_index=True).to_csv(
        output / "example_trajectory.csv", index=False
    )
    _plot_sampling(figures, design.training_sizes[0])
    _plot_errors(
        figures,
        [np.concatenate(plots) for plots in plot_curves.values()],
        integration,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pilot", action="store_true", help="Run a short pilot."
    )
    parser.add_argument(
        "--output", type=Path, help="Output directory for CSVs."
    )
    parser.add_argument(
        "--figures", type=Path, help="Output directory for figures."
    )
    args = parser.parse_args()
    default_output = Path("pilot") if args.pilot else Path("results")
    output = args.output or default_output
    default_figures = (
        output / "figures" if args.pilot else Path("report/figures")
    )
    run(
        args.output or default_output,
        args.figures or default_figures,
        args.pilot,
    )


if __name__ == "__main__":
    main()
