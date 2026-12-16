"""Orbit-wise summaries and paired bootstrap for crossed seeds and orbits."""

from pathlib import Path
import numpy as np
import pandas as pd
from .study import Study, split_orbits

KEYS = ["split", "points", "validation", "band", "alpha"]
FOCUS = ("acc_peri", "pos_full")
PAIRED = (
    "pdot_peri",
    "acc_peri",
    "pos_one",
    "pos_full",
    "shape",
    "timing",
    "phase_deg",
)
METRICS = (
    *PAIRED,
    "acc_else",
    "velocity_peri",
    "pdot_else",
    "pdot_all",
    "velocity_all",
    "velocity_else",
    "acc_all",
    "period",
    "period_signed",
    "axis",
    "ecc",
    "turn_deg",
    "energy_error",
    "momentum_error",
)


def verify_grid(data: pd.DataFrame, cfg: Study) -> None:
    sets = split_orbits(cfg)
    fields = ["points", "alpha", "seed", "validation", "orbit"]
    ids = {
        o.identifier: (split, o.band)
        for split in ("selection", "final")
        for o in sets[split]
    }
    expected = pd.MultiIndex.from_product(
        [
            cfg.design.training_sizes,
            cfg.alphas,
            cfg.training.seeds,
            ("angle", "time"),
            list(ids),
        ],
        names=fields,
    )
    actual = pd.MultiIndex.from_frame(data[fields])
    if (
        not actual.is_unique
        or len(expected) != len(data)
        or not actual.isin(expected).all()
    ):
        raise ValueError("Missing or repeated experimental cells.")
    if any(
        ids[k] != (s, b)
        for k, s, b in data[["orbit", "split", "band"]].itertuples(
            index=False, name=None
        )
    ):
        raise ValueError("Orbit metadata mismatch.")
    required = [
        m
        for m in METRICS
        if m not in ("axis", "period", "period_signed", "turn_deg")
    ]
    if not np.isfinite(data[required]).all().all():
        raise ValueError("Missing mandatory diagnostics.")
    for metric, flag in (
        ("axis", "unbound"),
        ("period", "no_turn"),
        ("period_signed", "no_turn"),
    ):
        if not (data[metric].isna() == data[flag]).all():
            raise ValueError("Missing reason for undefined element or period.")


def choose(summary: pd.DataFrame) -> pd.DataFrame:
    """Choose on the selection set. Break ties in favor of smaller alpha."""
    rows = []
    for keys, part in summary.loc[summary.split == "selection"].groupby(
        ["points", "validation", "band"]
    ):
        for metric in FOCUS:
            row = part.sort_values([metric, "alpha"]).iloc[0]
            rows.append(
                dict(
                    points=keys[0],
                    validation=keys[1],
                    band=keys[2],
                    metric=metric,
                    alpha=row.alpha,
                    selection_error=row[metric],
                )
            )
    return pd.DataFrame(rows)


def paired(
    left: pd.DataFrame, right: pd.DataFrame, metric: str, cfg: Study
) -> dict[str, float]:
    """Left minus right. Resample the same rows and columns for both."""
    x, y = [
        f.pivot(index="seed", columns="orbit", values=metric)
        .sort_index()
        .sort_index(axis=1)
        for f in (left, right)
    ]
    if (
        not x.index.equals(y.index)
        or not x.columns.equals(y.columns)
        or x.empty
    ):
        raise ValueError("Unpaired conditions.")
    a, b = x.to_numpy(), y.to_numpy()
    if not np.isfinite([a, b]).all():
        raise ValueError("Missing paired data.")
    # Pigeonhole resampling of crossed factors (Owen 2007). Percentile
    # intervals for this nonlinear statistic are descriptive approximations.
    rng = np.random.default_rng(cfg.random_seed)
    n, m = a.shape
    seeds = rng.integers(n, size=(cfg.bootstrap, n, 1))
    ids = rng.integers(m, size=(cfg.bootstrap, 1, m))
    boot = (
        np.median(a[seeds, ids], axis=2) - np.median(b[seeds, ids], axis=2)
    ).mean(1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    diff = np.median(a, axis=1) - np.median(b, axis=1)
    return dict(
        delta=diff.mean(),
        low=float(lo),
        high=float(hi),
        wins=int((a < b).sum()),
        ties=int((a == b).sum()),
        seed_wins=int((diff < 0).sum()),
        pairs=a.size,
    )


def analyze(root: Path, cfg: Study) -> None:
    data = pd.read_csv(root / "metrics.csv")
    verify_grid(data, cfg)
    by_seed = data.groupby(KEYS + ["seed"])[list(METRICS)].median()
    summary = by_seed.groupby(level=KEYS).mean()
    extra = data.groupby(KEYS).agg(
        no_turn=("no_turn", "sum"),
        unbound=("unbound", "sum"),
        axis_count=("axis", "count"),
        apsis_count=("turn_deg", "count"),
        over_axis=("pos_full", lambda x: (x > 1).sum()),
        big_energy=("energy_error", lambda x: (x > 1).sum()),
        count=("orbit", "count"),
        max_position=("pos_full", "max"),
    )
    summary = summary.join(extra).reset_index()
    selected = choose(summary)
    test = data.loc[data.split == "final"]
    parts = dict(list(test.groupby(["points", "validation", "band", "alpha"])))
    rows = []
    events = []
    high = len(cfg.design.eccentricity_edges) - 2
    for pick in selected.itertuples():
        n, mode, band, alpha = (
            pick.points,
            pick.validation,
            pick.band,
            pick.alpha,
        )
        baseline = parts[n, mode, band, 0.0]
        chosen = parts[n, mode, band, alpha]
        row = dict(
            points=n,
            validation=mode,
            band=band,
            alpha=alpha,
            metric=pick.metric,
            contrast="chosen-time",
        )
        row["selection_error"] = pick.selection_error
        row["test_error"] = chosen.groupby("seed")[pick.metric].median().mean()
        rows.append(row | paired(chosen, baseline, pick.metric, cfg))
    for (n, mode, band, a), part in parts.items():
        if mode != "angle":
            continue

        def compare(
            other: pd.DataFrame, label: str, metrics: tuple[str, ...]
        ) -> None:
            for metric in metrics:
                rows.append(
                    dict(
                        points=n,
                        validation=mode,
                        band=band,
                        alpha=a,
                        metric=metric,
                        contrast=label,
                    )
                    | paired(part, other, metric, cfg)
                )

        if a == 2:
            other = parts[n, mode, band, 0.0]
            compare(other, "angle-time", PAIRED if band == high else FOCUS)
            keys = ["seed", "orbit"]
            diff = (
                part.set_index(keys)[list(PAIRED)]
                - other.set_index(keys)[list(PAIRED)]
            )
            for local in ("pdot_peri", "acc_peri"):
                improved = diff[local] < 0
                events.append(
                    dict(
                        points=n,
                        band=band,
                        local=local,
                        pairs=len(diff),
                        improved=int(improved.sum()),
                        both=int((improved & (diff.pos_full < 0)).sum()),
                        opposite=int((improved & (diff.pos_full > 0)).sum()),
                        phase_larger=int((part.timing > part["shape"]).sum()),
                    )
                )
        if band == high:
            compare(parts[n, "time", band, a], "angleVal-timeVal", FOCUS)
            if n == cfg.design.training_sizes[0]:
                compare(
                    parts[cfg.design.training_sizes[1], mode, band, a],
                    "large-small",
                    FOCUS,
                )
    by_seed.reset_index().to_csv(root / "by_seed.csv", index=False)
    summary.to_csv(root / "summary.csv", index=False)
    pd.DataFrame(rows).to_csv(root / "comparisons.csv", index=False)
    pd.DataFrame(events).to_csv(root / "joint.csv", index=False)
