"""Matched Kepler sampling study. All scales are defined in config.Units."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace, asdict
from pathlib import Path
from math import tau
import argparse
import json
import time
import numpy as np
import torch

from .config import OrbitDesign, Training, Integration, Units
from .kepler import (
    Orbit,
    FloatArray,
    make_orbits,
    sample_orbit,
    eccentric_from_true,
    state_at_eccentric_anomaly,
)
from .model import fit_paired


@dataclass(frozen=True)
class Study:
    design: OrbitDesign = OrbitDesign()
    training: Training = Training(seeds=(12, 73, 113, 151, 197, 241, 283, 337))
    integration: Integration = Integration()
    units: Units = Units()
    alphas: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
    selection: int = 48
    final: int = 96
    quadrature: int = 8192
    bootstrap: int = 5000
    random_seed: int = 47112

    def __post_init__(self) -> None:
        bands = len(self.design.eccentricity_edges) - 1
        if bands < 1 or any(
            n < bands or n % bands for n in (self.selection, self.final)
        ):
            raise ValueError("Both new sets must contain complete bands.")
        if self.quadrature < 32 or self.bootstrap < 1:
            raise ValueError("Invalid quadrature or bootstrap size.")


def split_orbits(cfg: Study) -> dict[str, list[Orbit]]:
    """Keep the original IDs and reserve new orbits for selection and test."""
    start = cfg.design.test_count
    stop = start + cfg.selection
    d = make_orbits(replace(cfg.design, test_count=stop + cfg.final))
    test = d.pop("test")
    return dict(
        d, original=test[:start], selection=test[start:stop], final=test[stop:]
    )


def sample_power(o: Orbit, n: int, alpha: float, nodes: int) -> FloatArray:
    """Equal increments of ds = r**(-alpha) dt starting at the same state."""
    if n < 1 or nodes < 2 or not np.isfinite(alpha) or not 0 <= alpha <= 3:
        raise ValueError("Invalid grid parameters.")
    if alpha == 0:
        return sample_orbit(o, n, "time")
    if alpha == 2 or o.eccentricity == 0:
        return sample_orbit(o, n, "angle")
    # Tatum, Celestial Mechanics 9.5: M=E-e sin E, r=a(1-e cos E).
    # Thus ds/dE is proportional to (1-e cos E)**(1-alpha).
    start = float(eccentric_from_true(o.phase, o.eccentricity))
    fraction = np.arange(n) / n
    if alpha == 1:
        return state_at_eccentric_anomaly(o, start + tau * fraction)
    grid = np.linspace(start, start + tau, nodes + 1)
    w = (1 - o.eccentricity * np.cos(grid)) ** (1 - alpha)
    integral = np.r_[0.0, np.cumsum(w[1:] + w[:-1])]
    angles = np.interp(fraction * integral[-1], integral, grid)
    return state_at_eccentric_anomaly(o, angles)


def tasks(cfg: Study) -> list[tuple[int, float, int]]:
    return [
        (n, a, s)
        for s in cfg.training.seeds
        for n in cfg.design.training_sizes
        for a in cfg.alphas
    ]


def checkpoint(root: Path, n: int, alpha: float, seed: int) -> Path:
    return root / f"n{n}-alpha{alpha:g}-s{seed}.pt"


def train_one(job: tuple[Path, Study, int, float, int]) -> None:
    root, cfg, n, alpha, seed = job
    torch.set_num_threads(1)
    path = checkpoint(root, n, alpha, seed)
    if path.exists():
        return
    t = time.monotonic()
    sets = split_orbits(cfg)
    x = np.concatenate(
        [sample_power(o, n, alpha, cfg.quadrature) for o in sets["train"]]
    )
    val = {
        key: np.concatenate(
            [
                sample_orbit(o, cfg.design.validation_points, key)
                for o in sets["validation"]
            ]
        )
        for key in ("angle", "time")
    }
    models, history = fit_paired(x, val, cfg.training, seed)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {"history": history, **{k: m.state_dict() for k, m in models.items()}},
        tmp,
    )
    tmp.replace(path)
    print(path.name, round(time.monotonic() - t, 1), "s", flush=True)


def train(root: Path, cfg: Study, workers: int) -> None:
    root.mkdir(exist_ok=True, parents=True)
    spec = root / "settings.json"
    settings = json.dumps(asdict(cfg), indent=2)
    if spec.exists() and spec.read_text() != settings:
        raise ValueError(
            "Select an empty checkpoint directory for changed settings."
        )
    spec.write_text(settings)
    jobs = [
        (root, cfg, *key)
        for key in tasks(cfg)
        if not checkpoint(root, *key).exists()
    ]
    if jobs:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(train_one, jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path(".study-cache"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    train(args.cache, Study(), args.workers)
