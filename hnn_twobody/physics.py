"""Fixed sample budget, Cartesian potential, and matched weighting control."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import numpy as np
import torch

from .study import Study, checkpoint, sample_power, split_orbits
from .kepler import FloatArray, sample_orbit
from .model import fit_paired


@dataclass(frozen=True)
class Trial:
    study: Study = Study()
    points: int = 64
    independent: int = 96
    map_nodes: int = 181
    map_radii: tuple[float, float] = (0.4, 1.8)

    def __post_init__(self) -> None:
        if (
            self.points not in self.study.design.training_sizes
            or self.independent <= 0
            or self.independent
            % (len(self.study.design.eccentricity_edges) - 1)
        ):
            raise ValueError("Use existing budgets and balanced test groups.")
        if self.map_nodes < 3 or not 0 < self.map_radii[0] < self.map_radii[1]:
            raise ValueError("Invalid dimensionless annulus.")


@dataclass(frozen=True)
class Run:
    kind: str
    alpha: float
    weighted: bool
    seed: int

    def path(self, root: Path, cfg: Trial) -> Path:
        if self.kind == "full" and not self.weighted:
            return checkpoint(root, cfg.points, self.alpha, self.seed)
        tag = "weight" if self.weighted else f"a{self.alpha:g}"
        return root / "physics" / f"{self.kind}-{tag}-{self.seed}.pt"


def designs(cfg: Trial) -> list[Run]:
    return [
        Run(kind, a, w, seed)
        for seed in cfg.study.training.seeds
        for kind in ("potential", "full")
        for a, w in ([(k, False) for k in cfg.study.alphas] + [(0.0, True)])
    ]


def angle_weights(x: FloatArray) -> FloatArray:
    """Orbit-wise importance weights for uniform angle on a time grid."""
    if x.ndim != 2 or x.shape[-1] != 4 or not len(x):
        raise ValueError("Expected one nonempty orbit (n,4).")
    # Kepler's second law (Tatum, ch. 9): dnu/dt = L / r^2.
    r2 = np.sum(x[:, :2] ** 2, axis=1)
    if not np.all(np.isfinite(r2) & (r2 > 0)):
        raise ValueError("Undefined radius.")
    inv = 1 / r2
    return inv / inv.mean()


def fit_one(job: tuple[Path, Trial, Run]) -> None:
    root, cfg, run = job
    torch.set_num_threads(1)
    path = run.path(root, cfg)
    start = time.monotonic()
    c = cfg.study
    sets = split_orbits(c)
    grids = [
        sample_power(o, cfg.points, run.alpha, c.quadrature)
        for o in sets["train"]
    ]
    weights = (
        np.concatenate([angle_weights(x) for x in grids])
        if run.weighted
        else None
    )
    val = {
        "angle": np.concatenate(
            [
                sample_orbit(o, c.design.validation_points, "angle")
                for o in sets["validation"]
            ]
        )
    }
    models, history = fit_paired(
        np.concatenate(grids),
        val,
        c.training,
        run.seed,
        known_kinetic=run.kind == "potential",
        weights=weights,
    )
    tmp = path.with_suffix(".tmp")
    torch.save(
        {"history": history, "angle": models["angle"].state_dict()}, tmp
    )
    tmp.replace(path)
    print(path.name, round(time.monotonic() - start, 1), flush=True)


def train_physics(root: Path, cfg: Trial, workers: int) -> None:
    if json.loads((root / "settings.json").read_text()) != json.loads(
        json.dumps(asdict(cfg.study))
    ):
        raise ValueError("Baseline setup mismatch.")
    directory = root / "physics"
    directory.mkdir(exist_ok=True)
    spec = directory / "settings.json"
    settings = json.dumps(asdict(cfg), indent=2)
    if spec.exists() and spec.read_text() != settings:
        raise ValueError("Incompatible physics cache.")
    spec.write_text(settings)
    jobs = [
        (root, cfg, r) for r in designs(cfg) if not r.path(root, cfg).exists()
    ]
    if any(not r.weighted and r.kind == "full" for _, _, r in jobs):
        raise FileNotFoundError("Run the original study first.")
    if jobs:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(fit_one, jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path(".study-cache"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    train_physics(args.cache, Trial(), args.workers)
