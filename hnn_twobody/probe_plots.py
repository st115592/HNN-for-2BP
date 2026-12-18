"""Coursework figures from the archived measurements."""

from pathlib import Path
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from .study import sample_power, Study  # noqa: E402
from .kepler import Orbit  # noqa: E402

COLORS = ("#17527B", "#008476", "#BD4925", "#7253A1")
LABELS = ("Малая", "Средняя", "Большая")


def panels(
    names: list[str], height: float = 3.45
) -> tuple[plt.Figure, np.ndarray]:
    fig, axes = plt.subplots(
        1, len(names), figsize=(8.5, height), layout="constrained"
    )
    for ax, title in zip(axes, names):
        ax.set_title(title, fontsize=12, loc="left", weight="bold", pad=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dce3e6")
        ax.set_axisbelow(True)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(
                FuncFormatter(lambda x, pos: f"{x:g}".replace(".", ","))
            )
    return fig, axes


def draw(root: Path) -> None:
    out = root / "report/figures"
    src = root / "results"
    cfg = Study()

    def save(fig: plt.Figure, name: str) -> None:
        fig.savefig(
            out / f"{name}.pdf",
            bbox_inches="tight",
            metadata={"CreationDate": None},
        )
        plt.close(fig)

    fig, axes = panels(
        ["По времени", "Умеренное сгущение", "Сильное сгущение"], 2.65
    )
    orbit = Orbit("illustration", 2, 1.0, 0.6, 0.0, 0.0)
    for ax, a in zip(axes, [0, 1.5, 3]):
        q = sample_power(orbit, 64, a, cfg.quadrature)
        t = np.linspace(0, 2 * np.pi, 400)
        ax.plot(np.cos(t) - 0.6, 0.8 * np.sin(t), color="#89a2b3", lw=1)
        ax.scatter(q[:, 0], q[:, 1], s=11, c=COLORS[0])
        ax.scatter(0, 0, marker="*", s=85, c=COLORS[2])
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.text(
            0.5,
            -0.06,
            "α = " + f"{a:g}".replace(".", ","),
            ha="center",
            transform=ax.transAxes,
        )
    save(fig, "density")
    data = pd.read_csv(src / "physics/summary.csv").query(
        "kind=='potential' and not weighted"
    )
    fig, axes = panels(
        ["Ошибка ускорения, %", "Ошибка положения,\n% большой полуоси"]
    )
    for ax, key in zip(axes, ["acc_peri", "pos_full"]):
        for i, d in data.groupby("band"):
            ax.plot(
                d.alpha,
                d[key] * 100,
                ["o-", "s--", "^-"][i],
                color=COLORS[i],
                label=LABELS[i],
            )
        ax.set_xticks(cfg.alphas)
        ax.set_xlabel("Показатель α")
    axes[1].legend(frameon=False, title="Вытянутость", loc="upper left")
    save(fig, "bands")
    fig, axes = panels(["Радиальный импульс", "Поперечный импульс"])
    impulses = pd.read_csv(src / "probes/impulses.csv").query(
        "dv==1e-5 and steps==256"
    )
    for ax, (_, d) in zip(axes, impulses.groupby("direction")):
        for i, (e, s) in enumerate(d.groupby("e")):
            ax.plot(
                np.r_[s.angle, 360],
                np.r_[s.rms_5, s.rms_5.iloc[0]],
                ["--", "-.", ":", "-"][i],
                lw=2,
                color=COLORS[i],
                label=f"e = {e:g}".replace(".", ","),
            )
        ax.set_xticks([0, 90, 180, 270, 360])
        ax.set_xlabel("Истинная аномалия, градусы")
        ax.set_ylim(bottom=0)
        ax.set_ylabel(r"Безразмерная чувствительность $S_b(5)$")
    axes[0].legend(frameon=False, ncol=2, loc="upper center", fontsize=9)
    axes[0].set_ylim(top=10)
    save(fig, "impulse")
    fig, axes = panels(["Радиальная ошибка, %", "Поперечная ошибка, %"])
    d = data.query("band==2")
    for ax, key in zip(axes, ["radial", "transverse"]):
        for i, (side, label) in enumerate(
            [("peri", "У перицентра"), ("apo", "У апоцентра")]
        ):
            ax.plot(
                d.alpha,
                100 * d[key + "_" + side],
                ["o-", "s--"][i],
                label=label,
                color=COLORS[2 * i],
            )
        ax.set_xticks(cfg.alphas)
        ax.set_ylim(0, 4.7)
        ax.set_xlabel("Показатель α")
    axes[0].legend(frameon=False)
    save(fig, "components")
    fig, axes = panels(
        ["Угловая ошибка, градусы", "Ошибка положения,\n% большой полуоси"]
    )
    raw = pd.read_csv(src / "physics/by_seed.csv").query(
        "band==2 and kind=='potential' and not weighted"
    )
    for i, a in enumerate((0, 1.5, 3)):
        y = d[d.alpha == a].iloc[0]
        axes[0].plot(
            range(1, 6),
            [y[f"phase_{j}"] for j in range(1, 6)],
            ["o-", "s--", "^-"][i],
            color=COLORS[i],
            label=f"α = {a:g}".replace(".", ","),
        )
    axes[0].set_xlabel("Длительность прогноза в периодах")
    axes[0].legend(frameon=False)
    for _, g in raw.groupby("seed"):
        g = g[g.alpha.isin([0, 3])].sort_values("alpha")
        axes[1].plot(
            [0, 1], 100 * g.pos_full, "o-", color=COLORS[0], alpha=0.72
        )
    axes[1].set_xticks([0, 1], ["α = 0", "α = 3"])
    axes[1].set_xlim(-0.25, 1.25)
    axes[1].set_xlabel("Одна линия соответствует одному запуску")
    save(fig, "growth")
    response = pd.read_csv(src / "probes/response.csv")
    fig, axes = panels(
        ["Радиальный вклад у апоцентра", "Проверка на вытянутых орбитах"], 3.7
    )
    for i, d in response.groupby("band"):
        axes[0].plot(
            d.alpha,
            100 * d.apo_r,
            ["o-", "s--", "^-"][i],
            color=COLORS[i],
            label=LABELS[i],
        )
    axes[0].set_xticks(cfg.alphas)
    axes[0].set_xlabel("Показатель α")
    axes[0].set_ylabel("Вклад, % периода")
    axes[0].legend(frameon=False, title="Вытянутость")
    initial = data.query("band==2 and alpha in [0,3]").sort_values("alpha")
    final = (
        pd.read_csv(src / "probes/check.csv")
        .query("band==2")
        .sort_values("alpha")
    )
    for i, (frame, label) in enumerate(
        [(initial, "Исходное поле"), (final, "После замены")]
    ):
        bars = axes[1].bar(
            np.arange(2) + 0.36 * (i - 0.5),
            frame.pos_full * 100,
            0.34,
            color=COLORS[2 * i],
            label=label,
        )
        axes[1].bar_label(
            bars,
            labels=[f"{x*100:.1f}".replace(".", ",") for x in frame.pos_full],
            padding=3,
        )
    axes[1].set_xticks([0, 1], ["α = 0", "α = 3"])
    axes[1].set_ylim(0, 55)
    axes[1].legend(frameon=False, loc="upper left")
    axes[1].set_ylabel("Ошибка положения, % большой полуоси")
    save(fig, "diagnosis")


if __name__ == "__main__":
    draw(Path("."))
