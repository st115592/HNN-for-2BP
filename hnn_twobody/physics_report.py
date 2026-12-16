"""Independent comparisons, polar errors and field plots."""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd

from .physics import Trial
from .physics_stats import analyze_physics
from .study_report import BLUE, RED, table, percentage, interval

MODELS = (
    ("full", "Полная HNN", BLUE, "o"),
    ("potential", "Известная кинетическая энергия", RED, "s"),
)
FMT = FuncFormatter(lambda x, pos: f"{x:g}".replace(".", ","))


def safe_limits(ax: Axes, x: np.ndarray, y: np.ndarray) -> None:
    """Set bounds from all plotted series with room for end markers."""
    if (
        not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or not x.size
        or not y.size
    ):
        raise ValueError("Invalid graph range.")
    dx = max(np.ptp(x) * 0.065, 0.05)
    ax.set_xlim(x.min() - dx, x.max() + dx)
    ax.set_ylim(0, 1.18 * max(y.max(), 0.01))
    ax.xaxis.set_major_formatter(FMT)
    ax.yaxis.set_major_formatter(FMT)
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(labelsize=9)
    ax.set_axisbelow(True)


def save(fig: Figure, path: Path) -> None:
    fig.savefig(
        path,
        metadata={"CreationDate": None},
        bbox_inches="tight",
        pad_inches=0.08,
    )
    plt.close(fig)


def charts(summary: pd.DataFrame, folder: Path) -> None:
    data = summary.loc[summary.band == 2]
    base = data.loc[~data.weighted]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.55))
    for ax, metric, title in zip(
        axes, ("acc_peri", "pos_full"), ("У перицентра", "За пять периодов")
    ):
        for kind, name, color, mark in MODELS:
            s = base.loc[base.kind == kind].sort_values("alpha")
            ax.plot(
                s.alpha,
                100 * s[metric],
                marker=mark,
                color=color,
                label=name,
                ms=5,
            )
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(r"Показатель $\alpha$")
        ax.set_ylabel(
            "Ошибка ускорения, %"
            if metric == "acc_peri"
            else "Ошибка положения, %"
        )
        ax.set_xticks(sorted(base.alpha.unique()))
        safe_limits(ax, base.alpha.to_numpy(), 100 * base[metric].to_numpy())
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, folder / "architecture.pdf")

    fig, axes = plt.subplots(1, 2, figsize=(7.45, 3.9))
    left, right = axes
    for kind, name, color, mark in MODELS:
        s = base.loc[(base.kind == kind) & (base.alpha == 2)].iloc[0]
        t = np.arange(6)
        left.plot(
            t,
            [0] + [s[f"phase_{j}"] for j in t[1:]],
            marker=mark,
            color=color,
            label=name,
            ms=5,
        )
        for a, w, m in (
            (0, False, "o"),
            (2, False, "^"),
            (3, False, "s"),
            (0, True, "X"),
        ):
            row = data.loc[
                (data.kind == kind) & (data.alpha == a) & (data.weighted == w)
            ].iloc[0]
            right.scatter(
                100 * row.acc_peri,
                100 * row.pos_full,
                c=color,
                marker=m,
                s=64,
                edgecolors="white",
                linewidths=0.6,
            )
    safe_limits(left, t, np.array([line.get_ydata() for line in left.lines]))
    left.set_ylim(bottom=-0.05 * left.get_ylim()[1])
    left.set_xticks(t)
    left.set_xlabel("Длительность прогноза, периодов", fontsize=9)
    left.set_ylabel("Ошибка фазы, градусы")
    left.set_title("Угловая сетка", fontsize=11)
    right.set_xlabel("Ошибка ускорения у перицентра, %", fontsize=9)
    right.set_ylabel("Ошибка положения, %")
    right.set_title("Два критерия точности", fontsize=11)
    safe_limits(
        right, np.r_[0, 100 * data.acc_peri], 100 * data.pos_full.to_numpy()
    )
    handles = [
        plt.Line2D([], [], marker=m, linestyle="", color="#414956", label=n)
        for m, n in zip(
            ("o", "^", "s", "X"),
            ("По времени", "По углу", r"$\alpha=3$", "С весами"),
        )
    ]
    fig.legend(
        *left.get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0, 0.07, 1, 0.1),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    fig.legend(
        handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9
    )
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    save(fig, folder / "joint.pdf")


def field_map(df: pd.DataFrame, folder: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(8.0, 3.3), layout="constrained")
    vmax = np.ceil(10 * df[["radial", "transverse"]].abs().max().max()) * 10
    for ax, col, title in zip(
        axes,
        ("potential", "radial", "transverse"),
        ("Потенциал", "Радиальная ошибка, %", "Поперечная ошибка, %"),
    ):
        grid = df.pivot(index="y", columns="x", values=col)
        u = grid.index.to_numpy()
        if col == "potential":
            im = ax.pcolormesh(
                u,
                u,
                grid.to_numpy(),
                cmap="viridis",
                shading="nearest",
                rasterized=True,
            )
        else:
            im = ax.pcolormesh(
                u,
                u,
                100 * grid.to_numpy(),
                cmap="RdBu_r",
                vmin=-vmax,
                vmax=vmax,
                shading="nearest",
                rasterized=True,
            )
        ax.set_aspect("equal")
        ax.xaxis.set_major_formatter(FMT)
        ax.yaxis.set_major_formatter(FMT)
        ax.set_xlim(-2, 2)
        ax.set_ylim(-2, 2)
        ax.set_xlabel(r"$q_x$", labelpad=1)
        ax.set_ylabel(r"$q_y$", labelpad=1)
        ax.set_title(title, fontsize=9.5)
        ax.tick_params(labelsize=8)
        ax.scatter(0, 0, color="#222222", s=12, marker="+")
        bar = fig.colorbar(
            im,
            ax=ax,
            orientation="horizontal",
            pad=0.04,
            aspect=18,
            format=FMT,
        )
        bar.locator = MaxNLocator(nbins=4)
        bar.update_ticks()
        bar.ax.tick_params(labelsize=8)
    save(fig, folder / "force_map.pdf")


def report_physics(root: Path) -> None:
    out = root / "results/physics"
    folder = root / "report/figures"
    dest = root / "report/generated"
    analyze_physics(out, Trial())
    s = pd.read_csv(out / "summary.csv")
    charts(s, folder)
    field_map(pd.read_csv(out / "map.csv"), folder)
    pairs = pd.read_csv(out / "comparisons.csv")
    high = s.query("band==2").set_index(["kind", "alpha", "weighted"])
    rows = []
    for kind, label in (("full", "Полная"), ("potential", "Потенциал")):
        for a, w, name in (
            (0, False, "Время"),
            (2, False, "Угол"),
            (0, True, "Веса"),
        ):
            r = high.loc[(kind, a, w)]
            rows.append(
                [
                    label,
                    name,
                    percentage(r.acc_peri),
                    percentage(r.pos_full),
                    percentage(r["shape"]),
                    percentage(r.timing),
                    percentage(r.period),
                    str(int(r.fail)),
                ]
            )
    table(dest, "control", rows)
    rows = []
    for k, label in (("full", "Полная"), ("potential", "Потенциал")):
        for a in (0, 2, 3):
            r = high.loc[(k, a, False)]
            rows.append(
                [label, str(a)]
                + [
                    percentage(r[m])
                    for m in (
                        "radial_peri",
                        "transverse_peri",
                        "radial_apo",
                        "transverse_apo",
                        "momentum_error",
                    )
                ]
            )
    table(dest, "projection", rows)
    rows = []
    for i, band in enumerate(("Малый", "Средний", "Большой")):
        p = pairs.loc[
            (pairs.band == i)
            & (pairs.contrast == "architecture")
            & (pairs.alpha == 2)
        ].set_index("metric")
        rows.append(
            [band]
            + [
                v
                for m in ("acc_peri", "pos_full")
                for v in (percentage(p.at[m, "delta"]), interval(p.loc[m]))
            ]
            + [str(int(p.at["acc_peri", "both"]))]
        )
    table(dest, "transfer", rows)
    p = pairs.loc[(pairs.band == 2) & (pairs.alpha == 2)].set_index(
        ["contrast", "metric"]
    )
    rows = []
    for label, name in (
        ("full_angle-time", "Угол и время, полная"),
        ("potential_angle-time", "Угол и время, потенциал"),
        ("interaction", "Разность эффектов"),
        ("full_weight-angle", "Веса и угол, полная"),
        ("potential_weight-angle", "Веса и угол, потенциал"),
    ):
        rows.append(
            [name]
            + [
                v
                for m in ("acc_peri", "pos_full")
                for v in (
                    percentage(p.at[(label, m), "delta"]),
                    interval(p.loc[(label, m)]),
                )
            ]
        )
    table(dest, "effects", rows)
