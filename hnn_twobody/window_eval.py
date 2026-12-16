"""Check long forecasts on new orbits after short-arc training."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from .kepler import Orbit, FloatArray, make_orbits
from .measure import diagnose, FrozenField, reference_inputs
from .model import HamiltonianNetwork, integrate_rk4
from .physics import Run
from .statistics import paired
from .windows import ArcStudy, result_path, runs, windows

MODES = ("initial", "field", "mixed")
CHECKS = ("acc_peri", "pos_one", "pos_full", "phase_deg", "pos_short")
GROUP = ["band", "alpha", "loss"]


def test_orbits(cfg: ArcStudy) -> list[Orbit]:
    t = cfg.trial
    c = t.study
    start = c.design.test_count + c.selection + c.final + t.independent
    design = replace(c.design, test_count=start + cfg.test_count)
    return make_orbits(design)["test"][start:]


@lru_cache(maxsize=1)
def inputs(cfg: ArcStudy) -> tuple[list[Orbit], FloatArray, torch.Tensor]:
    return reference_inputs(test_orbits(cfg), cfg.trial.study)


def evaluate_pair(job: tuple[Path, ArcStudy, Run]) -> None:
    root, cfg, r = job
    torch.set_num_threads(1)
    c = cfg.trial.study
    ref = inputs(cfg)
    file = result_path(root, r, cfg)
    models = torch.load(file, map_location="cpu", weights_only=True)
    records = []
    for mode in MODES:
        net = HamiltonianNetwork(c.training.width, True)
        net.load_state_dict(models[mode])
        field = FrozenField(net.eval())
        metrics = diagnose(field, c, r.seed == c.training.seeds[0], ref)
        frame = pd.DataFrame(metrics)
        frame["orbit"] = [o.identifier for o in ref[0]]
        frame["band"] = [o.band for o in ref[0]]
        records.append(frame.assign(loss=mode, seed=r.seed, alpha=r.alpha))
    tmp = file.with_suffix(".part")
    pd.concat(records, ignore_index=True).to_csv(tmp, index=False)
    tmp.replace(file.with_suffix(".csv"))
    print(file.name, "evaluated", flush=True)


def short_check(
    root: Path, cfg: ArcStudy, metrics: pd.DataFrame
) -> pd.DataFrame:
    """The same physical duration for both samplings, starting at t=0."""
    orbits, reference, step = inputs(cfg)
    count = cfg.trial.study.integration.steps_per_period * cfg.length
    if count % cfg.trial.points:
        raise ValueError(
            "Short check needs an integer integration step count."
        )
    steps = count // cfg.trial.points
    truth = reference[:, : steps + 1, :2]
    a = np.array([o.semimajor_axis for o in orbits])
    initial = torch.from_numpy(reference[:, 0].copy())
    rows = []
    for run in runs(cfg):
        weights = torch.load(
            result_path(root, run, cfg), map_location="cpu", weights_only=True
        )
        for mode in MODES:
            net = HamiltonianNetwork(cfg.trial.study.training.width, True)
            net.load_state_dict(weights[mode])
            q = integrate_rk4(
                FrozenField(net.eval()), initial, step, steps
            ).numpy()[..., :2]
            err = (
                np.sqrt(np.mean(np.sum((q - truth) ** 2, axis=2), axis=1)) / a
            )
            rows.extend(
                dict(
                    seed=run.seed,
                    alpha=run.alpha,
                    loss=mode,
                    orbit=o.identifier,
                    pos_short=e,
                )
                for o, e in zip(orbits, err)
            )
    return metrics.merge(
        pd.DataFrame(rows),
        on=["seed", "alpha", "loss", "orbit"],
        how="left",
        validate="one_to_one",
    )


def collect_arcs(
    root: Path, out: Path, cfg: ArcStudy, workers: int, follow: bool = False
) -> None:
    spec = root / "windows/settings.json"
    if json.loads(spec.read_text()) != json.loads(json.dumps(asdict(cfg))):
        raise ValueError("Incompatible arc checkpoints.")
    pending = [
        r
        for r in runs(cfg)
        if not result_path(root, r, cfg).with_suffix(".csv").exists()
    ]
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            while pending:
                jobs = [
                    (root, cfg, r)
                    for r in pending
                    if result_path(root, r, cfg).exists()
                ]
                if jobs:
                    list(pool.map(evaluate_pair, jobs))
                    pending = [
                        r
                        for r in pending
                        if not result_path(root, r, cfg)
                        .with_suffix(".csv")
                        .exists()
                    ]
                elif follow:
                    time.sleep(3)
                else:
                    raise FileNotFoundError("Run windows training first.")
    out.mkdir(exist_ok=True, parents=True)
    metrics = []
    train = []
    for r in runs(cfg):
        file = result_path(root, r, cfg)
        metrics.append(pd.read_csv(file.with_suffix(".csv")))
        history = torch.load(file, map_location="cpu", weights_only=True)[
            "history"
        ]
        train.extend(
            dict(seed=r.seed, alpha=r.alpha, **row) for row in history
        )
    short_check(root, cfg, pd.concat(metrics, ignore_index=True)).to_csv(
        out / "metrics.csv", index=False
    )
    durations(cfg).to_csv(out / "durations.csv", index=False)
    pd.DataFrame(train).to_csv(out / "training.csv", index=False)
    pd.DataFrame([asdict(o) for o in test_orbits(cfg)]).to_csv(
        out / "orbits.csv", index=False
    )
    (out / "settings.json").write_text(spec.read_text() + "\n")


def verify(data: pd.DataFrame, cfg: ArcStudy) -> None:
    orbits = {o.identifier: o.band for o in test_orbits(cfg)}
    keys = ["orbit", "band", "alpha", "seed", "loss"]
    expected = {
        (o, b, r.alpha, r.seed, k)
        for o, b in orbits.items()
        for r in runs(cfg)
        for k in MODES
    }
    if (
        len(data) != len(expected)
        or set(data[keys].itertuples(index=False, name=None)) != expected
    ):
        raise ValueError("Incomplete, duplicate or unpaired forecasts.")
    if not np.isfinite(data[list(CHECKS)]).all().all():
        raise ValueError("Incomplete diagnostics.")


def summarize_arcs(out: Path, cfg: ArcStudy) -> None:
    if json.loads((out / "settings.json").read_text()) != json.loads(
        json.dumps(asdict(cfg))
    ):
        raise ValueError("Incompatible arc results.")
    data = pd.read_csv(out / "metrics.csv")
    verify(data, cfg)
    metrics = [
        *CHECKS,
        "period",
        "timing",
        "shape",
        "acc_all",
        "momentum_error",
        "energy_error",
        "axis",
        "ecc",
        "turn_deg",
    ]
    seeds = data.groupby(GROUP + ["seed"])[metrics].median()
    seeds.reset_index().to_csv(out / "by_seed.csv", index=False)
    summary = seeds.groupby(level=GROUP).mean()
    extra = data.groupby(GROUP).agg(
        count=("orbit", "size"),
        fail=("pos_full", lambda x: (x > 1).sum()),
        unbound=("unbound", "sum"),
        no_turn=("no_turn", "sum"),
    )
    summary.join(extra).reset_index().to_csv(out / "summary.csv", index=False)
    rows = []
    for (band, alpha), d in data.groupby(["band", "alpha"]):
        parts = {
            key: df.sort_values(["seed", "orbit"]).reset_index(drop=True)
            for key, df in d.groupby("loss")
        }
        for a, b in (
            ("mixed", "field"),
            ("mixed", "initial"),
            ("field", "initial"),
        ):
            x, y = parts[a], parts[b]
            both = int(
                ((x.acc_peri < y.acc_peri) & (x.pos_full < y.pos_full)).sum()
            )
            for metric in CHECKS:
                rows.append(
                    dict(
                        band=band,
                        alpha=alpha,
                        contrast=a + "-" + b,
                        metric=metric,
                        both=both,
                        **paired(x, y, metric, cfg.trial.study)
                    )
                )
    pd.DataFrame(rows).to_csv(out / "comparisons.csv", index=False)
    grid_rows = []
    for (band, loss), d in data.groupby(["band", "loss"]):
        angle = d.loc[d.alpha == 2]
        uniform = d.loc[d.alpha == 0]
        for metric in CHECKS:
            grid_rows.append(
                dict(
                    band=band,
                    loss=loss,
                    metric=metric,
                    **paired(angle, uniform, metric, cfg.trial.study)
                )
            )
    pd.DataFrame(grid_rows).to_csv(out / "grid_effects.csv", index=False)


def durations(cfg: ArcStudy) -> pd.DataFrame:
    from .study import split_orbits

    rows = []
    for o in split_orbits(cfg.trial.study)["train"]:
        for alpha in (0.0, 2.0):
            _, dt = windows(o, cfg.trial.points, cfg.length, alpha)
            fractions = dt.sum(axis=1) / o.period
            rows.append(
                dict(
                    orbit=o.identifier,
                    alpha=alpha,
                    minimum=fractions.min(),
                    maximum=fractions.max(),
                    mean=fractions.mean(),
                )
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path(".study-cache"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    output = Path("results/windows")
    cfg = ArcStudy()
    collect_arcs(args.cache, output, cfg, args.workers, args.follow)
    summarize_arcs(output, cfg)
