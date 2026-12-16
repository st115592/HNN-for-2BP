"""Tables and paired intervals for the short-arc experiment."""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

from .study_report import BLUE, RED, number, percentage, table
from .window_eval import summarize_arcs
from .windows import ArcStudy


def plot_effects(pairs: pd.DataFrame, path: Path) -> None:
    score = pairs.loc[pairs.metric == "pos_full"]
    fig, axes = plt.subplots(1, 2, figsize=(7.35, 3.8))
    groups = ("0,10–0,28", "0,28–0,47", "0,47–0,65")
    for ax, key, title in zip(
        axes,
        ("field-initial", "mixed-field"),
        ("Обычное дообучение", "Добавление ошибки траектории"),
    ):
        subset = score.loc[score.contrast == key]
        ax.axvline(0, color="#565e62", lw=1, ls="--")
        for a, label, color, marker, shift in (
            (0, "По времени", BLUE, "o", 0.125),
            (2, "По углу", RED, "s", -0.125),
        ):
            s = subset.loc[subset.alpha == a].sort_values("band")
            if list(s.band) != list(range(len(groups))):
                raise ValueError("Incomplete interval chart.")
            ax.errorbar(
                100 * s.delta,
                2 - s.band + shift,
                xerr=[100 * (s.delta - s.low), 100 * (s.high - s.delta)],
                fmt=marker,
                color=color,
                ms=5,
                capsize=3,
                lw=1.5,
                label=label,
            )
        low = min(0, 100 * subset.low.min())
        high = max(0, 100 * subset.high.max())
        dx = max(0.13 * (high - low), 0.01)
        ax.set_xlim(low - dx, high + dx)
        ax.set_ylim(-0.45, 2.45)
        ax.set_yticks([2, 1, 0], groups)
        ax.set_xlabel("Разность ошибок, п. п.", fontsize=9)
        ax.set_ylabel("Эксцентриситет", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", alpha=0.2)
        ax.tick_params(labelsize=8)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=9
    )
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def report_arcs(root: Path) -> None:
    folder = root / "results/windows"
    summarize_arcs(folder, ArcStudy())
    summary = pd.read_csv(folder / "summary.csv")
    high = summary.query("band==2").set_index(["alpha", "loss"])
    pairs = pd.read_csv(folder / "comparisons.csv")
    rows = []
    for a, label in ((0, "Время"), (2, "Угол")):
        for mode, desc in (
            ("initial", "До"),
            ("field", "Поле"),
            ("mixed", "Поле и дуга"),
        ):
            r = high.loc[(a, mode)]
            rows.append(
                [
                    label,
                    desc,
                    percentage(r.acc_peri),
                    number(1e4 * r.pos_short),
                    percentage(r.pos_one),
                    percentage(r.pos_full),
                    number(r.phase_deg),
                    percentage(r.period),
                ]
            )
    table(root / "report/generated", "arcs", rows)
    plot_effects(pairs, root / "report/figures/arc_effects.pdf")
