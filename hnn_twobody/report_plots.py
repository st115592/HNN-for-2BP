"""Subject-specific illustrations for the Kepler sampling comparison."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import OrbitDesign
from .experiment import COLORS, METHODS


def plot_field_comparison(
    metrics: pd.DataFrame, design: OrbitDesign, figures: Path
) -> None:
    points = design.training_sizes[0]
    by_seed = (
        metrics.loc[metrics["points"] == points]
        .groupby(["sampling", "band", "seed"])[["field_peri", "field_else"]]
        .median()
    )
    figure, axes = plt.subplots(
        1, 2, sharey=True, figsize=(7.1, 3.0), layout="constrained"
    )
    bands = np.arange(len(design.eccentricity_edges) - 1)
    labels = [
        f"{left:.2f}–{right:.2f}".replace(".", ",")
        for left, right in zip(
            design.eccentricity_edges, design.eccentricity_edges[1:]
        )
    ]
    for axis, measure, title in zip(
        axes,
        ("field_peri", "field_else"),
        ("Около перицентра", "На остальной орбите"),
    ):
        for offset, (method, label) in zip((-0.15, 0.15), METHODS.items()):
            for band in bands:
                values = by_seed.loc[(method, band), measure].to_numpy() * 100
                x = band + offset
                axis.scatter(
                    np.full(len(values), x),
                    values,
                    color=COLORS[method],
                    alpha=0.46,
                    s=18,
                    edgecolors="none",
                )
                axis.plot(
                    [x - 0.075, x + 0.075],
                    [values.mean()] * 2,
                    color=COLORS[method],
                    linewidth=2.2,
                    label=label if band == 0 else None,
                )
        axis.set_title(title)
        axis.set_xlabel("Эксцентриситет")
        axis.set_xticks(bands, labels)
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Ошибка ускорения, %")
    axes[1].legend(frameon=False, loc="lower left", fontsize=8)
    figure.savefig(
        figures / "field_comparison.pdf", metadata={"CreationDate": None}
    )
    plt.close(figure)


def plot_training(training: pd.DataFrame, figures: Path) -> None:
    figure, axis = plt.subplots(figsize=(6.55, 3.1), layout="constrained")
    points = training["points"].max()
    for method, label in METHODS.items():
        subset = training.loc[
            (training["points"] == points) & (training["sampling"] == method)
        ]
        curves = subset.pivot(
            index="update", columns="seed", values="validation_mse"
        )
        axis.plot(
            curves.index,
            curves.median(axis=1),
            color=COLORS[method],
            label=label,
        )
        axis.fill_between(
            curves.index,
            curves.min(axis=1),
            curves.max(axis=1),
            color=COLORS[method],
            alpha=0.17,
        )
    axis.set(
        xlabel="Число обновлений весов",
        ylabel="Проверочная ошибка поля",
        yscale="log",
        xlim=(0, None),
    )
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    figure.savefig(figures / "training.pdf", metadata={"CreationDate": None})
    plt.close(figure)


def plot_trajectory_example(data: pd.DataFrame, figures: Path) -> None:
    figure, axes = plt.subplots(
        1,
        2,
        sharex=True,
        sharey=True,
        figsize=(7.1, 3.45),
        layout="constrained",
    )
    reference = data.loc[data["sampling"] == "time"]
    for axis, first in zip(axes, (0, 4)):
        end = first + 1
        exact = reference.loc[reference["t_over_period"].between(first, end)]
        axis.plot(
            exact["ref_q_x"],
            exact["ref_q_y"],
            color="0.22",
            linewidth=1.2,
            label="Эталон",
        )
        axis.scatter(
            *exact[["ref_q_x", "ref_q_y"]].iloc[-1], color="0.22", s=25
        )
        for method, label in METHODS.items():
            segment = data.loc[
                (data["sampling"] == method)
                & data["t_over_period"].between(first, end)
            ]
            axis.plot(
                segment["q_x"],
                segment["q_y"],
                color=COLORS[method],
                linestyle="--" if method == "time" else "-.",
                label=label,
            )
            axis.scatter(
                *segment[["q_x", "q_y"]].iloc[-1], color=COLORS[method], s=25
            )
        axis.set(
            title="Первый оборот" if first == 0 else "Пятый оборот",
            xlabel="$q_x$",
            aspect="equal",
        )
        axis.grid(alpha=0.22)
    axes[0].set_ylabel("$q_y$")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        frameon=False,
        loc="outside lower center",
        ncol=3,
        fontsize=8,
    )
    figure.savefig(
        figures / "trajectory_example.pdf", metadata={"CreationDate": None}
    )
    plt.close(figure)
