"""Matched tests on an independent set. All errors are fractions or degrees."""

from pathlib import Path
import numpy as np
import pandas as pd

from .physics import Trial, designs
from .physics_eval import fresh
from .statistics import METRICS, FOCUS, paired

KEYS = ["band", "kind", "alpha", "weighted"]


def verify(data: pd.DataFrame, cfg: Trial) -> None:
    orbits = {o.identifier: o.band for o in fresh(cfg)}
    keys = ["kind", "alpha", "weighted", "seed", "orbit"]
    expected = {
        (r.kind, r.alpha, r.weighted, r.seed, o)
        for r in designs(cfg)
        for o in orbits
    }
    if (
        len(data) != len(expected)
        or set(data[keys].itertuples(index=False, name=None)) != expected
    ):
        raise ValueError("Unexpected or duplicate observations.")
    if not data.orbit.map(orbits).equals(data.band):
        raise ValueError("Wrong eccentricity group.")
    if (
        not np.isfinite(
            data[[*FOCUS, "radial_peri", "transverse_peri", "phase_deg"]]
        )
        .all()
        .all()
    ):
        raise ValueError("Incomplete results.")
    if not np.allclose(
        data.acc_peri, np.hypot(data.radial_peri, data.transverse_peri)
    ):
        raise ValueError("Polar components do not recover acceleration error.")
    pot = data.loc[data.kind == "potential"]
    if not np.allclose(pot.acc_peri, pot.pdot_peri) or not np.allclose(
        pot.velocity_all, 0
    ):
        raise ValueError("Kinematic identity failed.")


def interaction(
    parts: list[pd.DataFrame], metric: str, cfg: Trial
) -> tuple[float, float, float]:
    """Difference of grid effects. Common seed and orbit resampling (Owen)."""
    frames = [
        p.pivot(index="seed", columns="orbit", values=metric)
        .sort_index()
        .sort_index(axis=1)
        for p in parts
    ]
    if len(frames) != 4 or any(
        not f.index.equals(frames[0].index)
        or not f.columns.equals(frames[0].columns)
        for f in frames
    ):
        raise ValueError("Expected four aligned conditions.")
    n, m = frames[0].shape
    rng = np.random.default_rng(cfg.study.random_seed)
    seeds = rng.integers(n, size=(cfg.study.bootstrap, n, 1))
    ids = rng.integers(m, size=(cfg.study.bootstrap, 1, m))
    estimate = 0.0
    boot = np.zeros(cfg.study.bootstrap)
    for sign, f in zip((1, -1, -1, 1), frames):
        x = f.to_numpy()
        estimate += sign * np.median(x, axis=1).mean()
        boot += sign * np.median(x[seeds, ids], axis=2).mean(1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return float(estimate), float(lo), float(hi)


def analyze_physics(root: Path, cfg: Trial) -> None:
    data = pd.read_csv(root / "metrics.csv")
    verify(data, cfg)
    metrics = [*METRICS, "torque_residual", "step_difference"]
    metrics.extend(
        k
        for k in data
        if k.startswith(("radial_", "transverse_"))
        or k.startswith("phase_")
        and k != "phase_deg"
    )
    seeds = data.groupby(KEYS + ["seed"])[metrics].median()
    seeds.reset_index().to_csv(root / "by_seed.csv", index=False)
    summary = seeds.groupby(level=KEYS).mean()
    extra = data.groupby(KEYS).agg(
        count=("orbit", "size"),
        fail=("pos_full", lambda x: (x > 1).sum()),
        unbound=("unbound", "sum"),
        no_turn=("no_turn", "sum"),
    )
    summary.join(extra).reset_index().to_csv(root / "summary.csv", index=False)
    rows = []
    for band, group in data.groupby("band"):
        parts = dict(list(group.groupby(["kind", "alpha", "weighted"])))
        comparisons = []
        for a in cfg.study.alphas:
            comparisons.append(
                (
                    "architecture",
                    a,
                    parts["potential", a, False],
                    parts["full", a, False],
                )
            )
        for kind in ("full", "potential"):
            t = parts[kind, 0, False]
            g = parts[kind, 2, False]
            w = parts[kind, 0, True]
            comparisons.extend(
                [
                    (kind + "_angle-time", 2, g, t),
                    (kind + "_weight-time", 0, w, t),
                    (kind + "_weight-angle", 2, w, g),
                ]
            )
        for label, a, left, right in comparisons:
            lhs = left.set_index(["seed", "orbit"])
            r = right.set_index(["seed", "orbit"]).reindex(lhs.index)
            both = int(
                (
                    (lhs.acc_peri < r.acc_peri) & (lhs.pos_full < r.pos_full)
                ).sum()
            )
            for metric in FOCUS:
                rows.append(
                    dict(
                        band=band,
                        contrast=label,
                        alpha=a,
                        metric=metric,
                        both=both,
                        **paired(left, right, metric, cfg.study)
                    )
                )
        four = [
            parts[k, a, False] for k in ("potential", "full") for a in (2, 0)
        ]
        for metric in FOCUS:
            d, lo, hi = interaction(four, metric, cfg)
            rows.append(
                dict(
                    band=band,
                    contrast="interaction",
                    alpha=2,
                    metric=metric,
                    delta=d,
                    low=lo,
                    high=hi,
                )
            )
    pd.DataFrame(rows).to_csv(root / "comparisons.csv", index=False)
