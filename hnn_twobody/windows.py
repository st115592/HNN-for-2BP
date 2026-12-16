"""Matched fine-tuning on short arcs using only the original observations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from math import tau
from pathlib import Path
import time

import numpy as np
import torch
from torch import Tensor

from .kepler import (
    Orbit,
    FloatArray,
    eccentric_from_true,
    exact_field,
    sample_orbit,
)
from .measure import NetworkField
from .model import HamiltonianNetwork, TensorField
from .physics import Run, Trial
from .study import split_orbits


@dataclass(frozen=True)
class ArcStudy:
    trial: Trial = Trial()
    length: int = 4
    substeps: int = 2
    updates: int = 320
    rate: float = 0.00005
    coefficient: float = 1.0
    test_count: int = 96

    def __post_init__(self) -> None:
        if (
            not 0 < self.length < self.trial.points
            or min(self.substeps, self.updates) < 1
        ):
            raise ValueError("Invalid training horizon or duration.")
        if not 0 < self.rate < 1 or not 0 < self.coefficient < float("inf"):
            raise ValueError("Invalid training coefficients.")
        if self.test_count < 1 or self.test_count % (
            len(self.trial.study.design.eccentricity_edges) - 1
        ):
            raise ValueError("Expected balanced test groups.")


def runs(cfg: ArcStudy) -> list[Run]:
    return [
        Run("potential", a, False, s)
        for s in cfg.trial.study.training.seeds
        for a in (0.0, 2.0)
    ]


def windows(
    o: Orbit, n: int, k: int, alpha: float
) -> tuple[FloatArray, FloatArray]:
    """Reuse the n samples cyclically. Times in units of T0."""
    if n < 3 or not 0 < k < n or alpha not in (0, 2):
        raise ValueError("Expected time or true anomaly grid and short arc.")
    z = sample_orbit(o, n, "time" if alpha == 0 else "angle")
    if alpha == 0:
        dt = np.full(n, o.period / n)
    else:
        # Kepler's equation, Tatum ch. 9.5 (also across the angle cut).
        e = o.eccentricity
        E = eccentric_from_true(o.phase + tau * np.arange(n) / n, e)
        mean = E - e * np.sin(E)
        dt = np.remainder(np.roll(mean, -1) - mean, tau) * o.period / tau
    if not np.isclose(dt.sum(), o.period) or (dt <= 0).any():
        raise ValueError("Time increments must form a full orbit.")
    ids = (np.arange(n)[:, None] + np.arange(k + 1)) % n
    return z[ids], dt[ids[:, :-1]]


@lru_cache(maxsize=2)
def batches(cfg: ArcStudy, alpha: float) -> tuple[Tensor, Tensor, Tensor]:
    sets = split_orbits(cfg.trial.study)
    parts = [
        windows(o, cfg.trial.points, cfg.length, alpha) for o in sets["train"]
    ]
    state, dt = [np.concatenate(group) for group in zip(*parts)]
    return tuple(
        torch.from_numpy(x) for x in (state, dt, exact_field(state[:, 0]))
    )


def arc_loss(
    field: TensorField, states: Tensor, dt: Tensor, substeps: int
) -> Tensor:
    """Backpropagate through the entire arc (Chen et al., ICLR 2020)."""
    if (
        states.ndim != 3
        or states.shape[-1] != 4
        or dt.ndim != 2
        or dt.shape != (states.shape[0], states.shape[1] - 1)
        or dt.numel() == 0
        or substeps < 1
        or not torch.isfinite(dt).all()
        or torch.any(dt <= 0)
    ):
        raise ValueError(
            "Expected (batch,k+1,4) and positive (batch,k) steps."
        )
    z = states[:, 0]
    elapsed = dt.cumsum(1)
    loss = z.new_zeros(())
    for j in range(dt.shape[1]):
        h = dt[:, j, None] / substeps
        # Hairer, Norsett & Wanner, Solving ODE I, section II.1.
        for _ in range(substeps):
            a = field(z)
            b = field(z + h * a / 2)
            c = field(z + h * b / 2)
            d = field(z + h * c)
            z = z + h * (a + 2 * b + 2 * c + d) / 6
        # Known velocity at start: dq_error = da * t^2/2 + O(t^3).
        err = (
            2
            * (z[:, :2] - states[:, j + 1, :2])
            / elapsed[:, j, None].square()
        )
        loss = loss + err.square().sum(-1).mean() / 4
    return loss / dt.shape[1]


def result_path(root: Path, run: Run, cfg: ArcStudy) -> Path:
    return root / "windows" / run.path(root, cfg.trial).name


def finetune(job: tuple[Path, ArcStudy, Run]) -> None:
    root, cfg, r = job
    torch.set_num_threads(1)
    path = result_path(root, r, cfg)
    start = time.monotonic()
    t = cfg.trial.study.training
    state, dt, target = batches(cfg, r.alpha)
    base = torch.load(
        r.path(root, cfg.trial), map_location="cpu", weights_only=True
    )
    history = []
    saved = {"initial": base["angle"]}
    for mode in ("field", "mixed"):
        net = HamiltonianNetwork(t.width, True)
        net.load_state_dict(saved["initial"])
        f = NetworkField(net)
        opt = torch.optim.Adam(net.parameters(), lr=cfg.rate)
        gen = torch.Generator().manual_seed(r.seed)
        i = 0
        while i < cfg.updates:
            for ids in torch.randperm(len(dt), generator=gen).split(
                t.batch_size
            ):
                opt.zero_grad(set_to_none=True)
                x = state[ids]
                local = (f(x[:, 0]) - target[ids]).square().mean()
                loss = local
                row = dict(mode=mode, update=i + 1, local=local.item())
                if mode == "mixed":
                    arc = arc_loss(f, x, dt[ids], cfg.substeps)
                    row["arc"] = arc.item()
                    loss = local + cfg.coefficient * arc
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss.")
                loss.backward()
                opt.step()
                history.append(row)
                i += 1
                if i == cfg.updates:
                    break
        saved[mode] = net.state_dict()
    tmp = path.with_suffix(".tmp")
    torch.save(dict(history=history, **saved), tmp)
    tmp.replace(path)
    print(path.name, round(time.monotonic() - start, 1), flush=True)


def train_arcs(root: Path, cfg: ArcStudy, workers: int) -> None:
    if json.loads((root / "physics/settings.json").read_text()) != json.loads(
        json.dumps(asdict(cfg.trial))
    ):
        raise ValueError("Incompatible base models.")
    folder = root / "windows"
    folder.mkdir(exist_ok=True)
    spec = folder / "settings.json"
    settings = json.dumps(asdict(cfg), indent=2)
    if spec.exists() and spec.read_text() != settings:
        raise ValueError("Use a fresh cache for the new configuration.")
    spec.write_text(settings)
    jobs = [
        (root, cfg, r)
        for r in runs(cfg)
        if not result_path(root, r, cfg).exists()
    ]
    if jobs:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(finetune, jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path(".study-cache"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    train_arcs(args.cache, ArcStudy(), args.workers)
