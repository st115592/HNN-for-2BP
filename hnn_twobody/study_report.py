"""Typeset the frozen numerical study and its physical diagnostics."""

from pathlib import Path
import matplotlib
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from .study import Study
from .statistics import analyze

matplotlib.use("Agg")

BLUE = "#1D527D"
RED = "#B74723"
TEAL = "#147568"
BANDS = ("0,10–0,28", "0,28–0,47", "0,47–0,65")


def number(x: float, digits: int = 1) -> str:
    if not np.isfinite(x):
        raise ValueError("Undefined value in the report.")
    return "$" + f"{x:.{digits}f}".replace(".", "{,}") + "$"


def percentage(x: float) -> str:
    return number(x * 100)


def table(folder: Path, name: str, rows: list[list[str]]) -> None:
    lines = [" & ".join(r) + r" \\" if r else r"\hline" for r in rows]
    (folder / f"{name}.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def tables(results: Path, folder: Path) -> None:
    summary = pd.read_csv(results / "summary.csv")
    test = summary.query("split=='final' and validation=='angle'")
    high = test.query("band==2").set_index(["points", "alpha"])
    ci = pd.read_csv(results / "comparisons.csv")
    rows = []
    for n in (64, 32):
        if rows:
            rows.append([])
        for a, row in high.loc[n].sort_index().iterrows():
            rows.append(
                [str(n), number(a)]
                + [
                    percentage(row[k])
                    for k in (
                        "pdot_peri",
                        "acc_peri",
                        "acc_else",
                        "pos_one",
                        "pos_full",
                        "shape",
                        "timing",
                    )
                ]
            )
    table(folder, "grids", rows)
    rows = []
    for n in (64, 32):
        for a in (0, 2):
            row = high.loc[n, a]
            rows.append(
                [
                    str(n),
                    str(a),
                    percentage(row.period),
                    number(row.phase_deg),
                    percentage(row.axis),
                    number(row.ecc, 3),
                    number(row.turn_deg),
                    str(int(row.unbound)),
                    str(int(row.no_turn)),
                ]
            )
    table(folder, "elements", rows)
    rows = []
    for n in (64, 32):
        for a in (0, 2):
            row = high.loc[n, a]
            rows.append(
                [
                    str(n),
                    str(a),
                    percentage(row.velocity_peri),
                    percentage(row.energy_error),
                    percentage(row.momentum_error),
                    str(int(row.big_energy)),
                    str(int(row.over_axis)),
                ]
            )
    table(folder, "extremes", rows)
    rows = []
    labels = {"acc_peri": "Ускорение", "pos_full": "Положение"}
    for mode in ("angle", "time"):
        for n in (64, 32):
            for m in labels:
                group = ci.loc[
                    (ci.contrast == "chosen-time")
                    & (ci.validation == mode)
                    & (ci.points == n)
                    & (ci.metric == m)
                    & (ci.band == 2)
                ]
                row = group.iloc[0]
                rows.append(
                    [
                        "Угол" if mode == "angle" else "Время",
                        str(n),
                        labels[m],
                        number(row.alpha),
                        percentage(row.selection_error),
                        percentage(row.test_error),
                        percentage(row.delta),
                        interval(row),
                    ]
                )
    table(folder, "selected", rows)
    rows = []
    labels = {
        "pdot_peri": r"$\dot p$ у перицентра",
        "acc_peri": "Ускорение у перицентра",
        "pos_one": "Положение за один период",
        "pos_full": "Положение за пять периодов",
        "shape": "Отклонение от контура",
        "timing": "Смещение по фазе",
    }
    for n in (64, 32):
        if rows:
            rows.append([])
        for key, label in labels.items():
            row = ci.loc[
                (ci.contrast == "angle-time")
                & (ci.points == n)
                & (ci.band == 2)
                & (ci.metric == key)
            ].iloc[0]
            rows.append(
                [
                    str(n),
                    label,
                    percentage(row.delta),
                    interval(row),
                    str(int(row.wins)),
                    str(int(row.seed_wins)),
                ]
            )
    table(folder, "pairs", rows)
    rows = []
    for n in (64, 32):
        for a in (0, 2):
            for contrast in ("large-small", "angleVal-timeVal"):
                if n == 32 and contrast == "large-small":
                    continue
                row = ci.loc[
                    (ci.contrast == contrast)
                    & (ci.points == n)
                    & (ci.band == 2)
                    & (ci.alpha == a)
                    & (ci.metric == "pos_full")
                ].iloc[0]
                rows.append(
                    [
                        (
                            "64 против 32"
                            if contrast == "large-small"
                            else f"Угол против времени, {n}"
                        ),
                        str(a),
                        percentage(row.delta),
                        interval(row),
                    ]
                )
    table(folder, "sensitivity", rows)
    raw = pd.read_csv(results / "metrics.csv")
    final = raw[raw.split == "final"]
    index = ["points", "alpha", "seed"]
    updates = final.drop_duplicates(index + ["validation"]).pivot(
        index=index, columns="validation", values="update"
    )
    events = (
        pd.read_csv(results / "joint.csv")
        .query("band==2 and local=='acc_peri'")
        .set_index("points")
    )
    values = {
        "Changed": str(int((updates.angle != updates.time).sum())),
        "RefineMax": f"{100*final.step_difference.max():.2f}".replace(
            ".", "{,}"
        ),
        "RefineCount": str(int(final.step_difference.count())),
    }
    for n, size in ((64, "Large"), (32, "Small")):
        values["Better" + size] = str(int(events.loc[n, "improved"]))
        values["Opposite" + size] = str(int(events.loc[n, "opposite"]))
        values["PhaseMore" + size] = str(int(events.loc[n, "phase_larger"]))
        for a, mode in ((0, "Time"), (2, "Angle")):
            for k, title in (
                ("acc_peri", "Acc"),
                ("pos_full", "Pos"),
                ("timing", "Timing"),
                ("shape", "Shape"),
                ("period", "Period"),
                ("pdot_peri", "Pdot"),
            ):
                values[title + size + mode] = percentage(high.at[(n, a), k])[
                    1:-1
                ]
    commands = [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in values.items()]
    (folder / "study_values.tex").write_text(
        "\n".join(commands) + "\n", encoding="utf-8"
    )


def interval(row: pd.Series) -> str:
    return "[" + percentage(row.low) + "; " + percentage(row.high) + "]"


def curves(results: Path, figures: Path) -> None:
    frame = pd.read_csv(results / "summary.csv").query("split=='final'")
    main = frame.query("validation=='angle'")
    fmt = FuncFormatter(lambda x, pos: f"{x:g}".replace(".", ","))
    for name, metrics in (
        (
            "profiles",
            (
                ("acc_peri", "Ошибка ускорения, %"),
                ("pos_full", "Ошибка положения, %"),
            ),
        ),
        (
            "geometry",
            (
                ("shape", "Отклонение от контура, %"),
                ("timing", "Смещение по фазе, %"),
            ),
        ),
    ):
        fig, axes = plt.subplots(2, 2, figsize=(7.35, 6.35))
        for i, n in enumerate((64, 32)):
            for ax, (key, title) in zip(axes[i], metrics):
                for b, color, marker in zip(
                    range(3), (BLUE, TEAL, RED), ("o", "s", "^")
                ):
                    s = main.loc[
                        (main.points == n) & (main.band == b)
                    ].sort_values("alpha")
                    ax.plot(
                        s.alpha,
                        100 * s[key],
                        marker=marker,
                        color=color,
                        ms=4,
                        lw=1.6,
                        label=BANDS[b],
                    )
                ax.set_title(f"{n} точки на орбиту", fontsize=10)
                ax.set_xlabel(r"Показатель $\alpha$", fontsize=9)
                ax.set_ylabel(title, fontsize=9)
                ax.yaxis.set_major_formatter(fmt)
                ax.set_xlim(-0.15, 3.15)
                ax.set_ylim(0, 120 * main[key].max())
                ax.grid(axis="y", alpha=0.22)
                ax.set_xticks(s.alpha)
                ax.xaxis.set_major_formatter(fmt)
                ax.tick_params(labelsize=8)

        fig.legend(
            *axes[0, 0].get_legend_handles_labels(),
            loc="lower center",
            frameon=False,
            ncol=3,
            fontsize=9,
            title="Эксцентриситет",
            title_fontsize=9,
        )
        fig.tight_layout(rect=(0, 0.10, 1, 1), h_pad=1.6)
        fig.savefig(figures / f"{name}.pdf", metadata={"CreationDate": None})
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(7.35, 3.6))
    for ax, n in zip(axes, (64, 32)):
        for mode, label, color, marker in (
            ("angle", "По углу", RED, "o"),
            ("time", "По времени", BLUE, "s"),
        ):
            s = frame.loc[
                (frame.points == n)
                & (frame.band == 2)
                & (frame.validation == mode)
            ].sort_values("alpha")
            ax.plot(
                s.alpha,
                100 * s.pos_full,
                color=color,
                label=label,
                marker=marker,
                ms=4,
            )
        ax.set_xticks(s.alpha)
        ax.xaxis.set_major_formatter(fmt)
        ax.set_xlim(-0.15, 3.15)
        ax.set_ylim(0, 120 * frame.loc[frame.band == 2, "pos_full"].max())
        ax.grid(axis="y", alpha=0.22)
        ax.set_title(f"{n} точки на орбиту", fontsize=10)
        ax.set_ylabel("Ошибка положения, %", fontsize=9)
        ax.set_xlabel(r"Показатель $\alpha$")
        ax.tick_params(labelsize=8)

    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=9,
        title="Валидация",
        title_fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(figures / "validation.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def decomposition(figures: Path) -> None:
    """Draw a dimensionless example with the attracting focus at zero."""
    e = 0.5
    angles = np.deg2rad([133.0, 64.0])
    rays = np.column_stack((np.cos(angles), np.sin(angles)))
    radii = (1 - e**2) / (1 + e * rays[:, 0])
    q, star = radii[:, None] * rays
    pred = star + 0.46 * rays[1]
    fig, ax = plt.subplots(figsize=(6.3, 2.85))
    t = np.linspace(0, np.pi, 401)
    ax.plot(np.cos(t) - e, np.sqrt(1 - e**2) * np.sin(t), color="#798891")
    ax.plot([0, pred[0]], [0, pred[1]], ":", color="#798891")
    ax.plot(*np.stack([q, pred]).T, "--", color="#343E46", lw=1.5)
    ax.plot(*np.stack([q, star]).T, color=BLUE, lw=2.6)
    ax.plot(*np.stack([star, pred]).T, color=RED, lw=2.6)
    for point, label, offset in (
        (q, r"$q$", (-12, 8)),
        (star, r"$q^*$", (10, 0)),
        (pred, r"$\hat q$", (8, -2)),
        ((0, 0), "Фокус", (-48, 0)),
    ):
        ax.plot(*point, "o", ms=5, color="#15242F")
        ax.annotate(
            label, point, offset, textcoords="offset points", fontsize=13
        )
    ax.set_aspect("equal")
    ax.set_xlim(-1.55, 0.75)
    ax.set_ylim(-0.06, 1.12)
    ax.axis("off")
    fig.savefig(
        figures / "decomposition.pdf",
        bbox_inches="tight",
        pad_inches=0.02,
        metadata={"CreationDate": None},
    )
    plt.close(fig)


def update_report(root: Path) -> None:
    results = root / "results/extended"
    analyze(results, Study())
    tables(results, root / "report/generated")
    curves(results, root / "report/figures")
    decomposition(root / "report/figures")
