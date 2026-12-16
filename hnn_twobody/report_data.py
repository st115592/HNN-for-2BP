"""Prepare reported values and table rows from the experiment output."""

from pathlib import Path

import pandas as pd

from .config import OrbitDesign

METHODS = ("time", "angle")


def _number(value: float) -> str:
    return f"{value:.1f}".replace(".", "{,}")


def _percent(value: float) -> str:
    return _number(100 * value)


def _rows(
    summary: pd.DataFrame, design: OrbitDesign, metrics: tuple[str, str]
) -> str:
    rows = []
    edges = design.eccentricity_edges
    for points in design.training_sizes:
        if rows:
            rows.append(r"\hline")
        for band, (left, right) in enumerate(zip(edges, edges[1:])):
            low = f"{left:.2f}".replace(".", "{,}")
            high = f"{right:.2f}".replace(".", "{,}")
            values = [
                _percent(summary.at[(points, mode, band), f"{metric}_mean"])
                for metric in metrics
                for mode in METHODS
            ]
            rows.append(
                " & ".join([str(points), f"${low}$--${high}$"] + values)
                + r" \\"
            )
    return "\n".join(rows) + "\n"


def _comparison(
    metrics: pd.DataFrame, metric: str, points: int, band: int
) -> tuple[int, int, int]:
    selection = metrics.loc[
        (metrics["points"] == points) & (metrics["band"] == band)
    ]
    paired = selection.pivot(
        index=["seed", "orbit"], columns="sampling", values=metric
    )
    if set(paired.columns) != set(METHODS) or paired.isna().any().any():
        raise ValueError("Incomplete pairs in experiment.")
    medians = paired.groupby(level="seed").median()
    return (
        int((paired["angle"] < paired["time"]).sum()),
        len(paired),
        int((medians["angle"] < medians["time"]).sum()),
    )


def write_report_data(results: Path, generated: Path) -> None:
    design = OrbitDesign()
    metrics = pd.read_csv(results / "metrics.csv")
    summary = pd.read_csv(results / "summary.csv").set_index(
        ["points", "sampling", "band"]
    )
    generated.mkdir(parents=True, exist_ok=True)
    band = len(design.eccentricity_edges) - 2
    macros = {}
    for points, size in zip(design.training_sizes, ("Main", "Small")):
        before = summary.at[(points, "time", band), "field_peri_mean"]
        after = summary.at[(points, "angle", band), "field_peri_mean"]
        wins, pairs, seed_wins = _comparison(
            metrics, "field_peri", points, band
        )
        macros |= {
            f"PeriTime{size}": _percent(before),
            f"PeriAngle{size}": _percent(after),
            f"PeriGain{size}": _percent(1 - after / before),
            f"PeriWins{size}": str(wins),
            f"PeriSeeds{size}": str(seed_wins),
            "HighPairs": str(pairs),
        }
        wins, _, seed_wins = _comparison(metrics, "pos_full", points, band)
        macros[f"ForecastWins{size}"] = str(wins)
        macros[f"ForecastSeeds{size}"] = str(seed_wins)
    for mode, name in zip(METHODS, ("Time", "Angle")):
        row = summary.loc[(design.training_sizes[0], mode, band)]
        for metric, prefix in (
            ("pos_full", "Forecast"),
            ("energy", "Energy"),
            ("angular", "Momentum"),
        ):
            macros[prefix + name] = _percent(row[f"{metric}_mean"])
            if metric == "pos_full":
                macros[prefix + name + "Spread"] = _percent(
                    row[f"{metric}_std"]
                )
    macros["StepAxis"] = _percent(metrics["step_difference"].max())
    example = pd.read_csv(results / "example_trajectory.csv")
    macros["ExampleEccentricity"] = (
        f'{example["eccentricity"].iat[0]:.2f}'.replace(".", "{,}")
    )
    commands = [
        rf"\newcommand{{\{name}}}{{{value}}}" for name, value in macros.items()
    ]
    (generated / "values.tex").write_text(
        "\n".join(commands) + "\n", encoding="utf-8"
    )
    for name, measures in (
        ("field_rows", ("field_peri", "field_else")),
        ("position_rows", ("pos_one", "pos_full")),
    ):
        (generated / f"{name}.tex").write_text(
            _rows(summary, design, measures), encoding="utf-8"
        )
