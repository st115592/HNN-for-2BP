"""Evaluate the frozen checkpoints, keeping all per-orbit records."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
import csv
import json
from pathlib import Path
from typing import Protocol
import platform
import time
import os

import numpy as np
import torch
from torch import Tensor

from .study import Study, checkpoint, split_orbits, tasks
from .model import HamiltonianNetwork, integrate_rk4
from .kepler import Orbit, state_at_time, FloatArray
from .diagnostics import orbital_errors, local_errors, norm, rms


class NetworkField:
    """Explicit chain rule for the two tanh layers in HamiltonianNetwork."""

    def __init__(self, model: HamiltonianNetwork) -> None:
        self.known_kinetic = model.known_kinetic
        self.first, self.second, self.last = model.layers[::2]

    def __call__(self, x: Tensor) -> Tensor:
        # Chain rule for dH/dx (Greydanus et al. 2019, eq. 1-2).
        # Tested against the training implementation based on autograd.
        if x.ndim == 0 or x.shape[-1] != 4:
            raise ValueError("Expected (qx, qy, px, py).")
        y = self.first(x[..., :2] if self.known_kinetic else x).tanh()
        z = self.second(y).tanh()
        back = (1 - z * z) * self.last.weight[0]
        grad = ((back @ self.second.weight) * (1 - y * y)) @ self.first.weight
        if self.known_kinetic:
            return torch.cat((x[..., 2:], -grad), dim=-1)
        return torch.cat((grad[..., 2:], -grad[..., :2]), dim=-1)


class FrozenField(NetworkField):
    """Same field for inference, without gradients for the parameters."""

    def __init__(self, model: HamiltonianNetwork) -> None:
        super().__init__(model)
        model.requires_grad_(False)


class PhaseField(Protocol):
    """A phase-space vector field indicating whether dq/dt=p is enforced."""

    known_kinetic: bool

    def __call__(self, x: Tensor) -> Tensor: ...


@lru_cache(maxsize=1)
def inputs(cfg: Study) -> tuple[list[Orbit], FloatArray, Tensor]:
    sets = split_orbits(cfg)
    return reference_inputs(sets["selection"] + sets["final"], cfg)


def reference_inputs(
    orbits: list[Orbit], cfg: Study
) -> tuple[list[Orbit], FloatArray, Tensor]:
    if not orbits:
        raise ValueError("Empty trajectory set.")
    c = cfg.integration
    steps = c.periods * c.steps_per_period
    dt = np.array([o.period / c.steps_per_period for o in orbits])
    ref = np.stack(
        [
            state_at_time(o, t * np.arange(steps + 1))
            for o, t in zip(orbits, dt)
        ]
    )
    return orbits, ref, torch.from_numpy(dt)


def diagnose(
    field: PhaseField,
    cfg: Study,
    refine: bool,
    extra: tuple[list[Orbit], FloatArray, Tensor] | None = None,
) -> dict[str, FloatArray]:
    orbits, ref, dt = inputs(cfg) if extra is None else extra
    c = cfg.integration
    count = ref.shape[1] - 1
    initial = torch.from_numpy(ref[:, 0].copy())
    path = integrate_rk4(field, initial, dt, count)
    q = path.numpy()[..., :2]
    v = torch.cat([field(z)[..., :2] for z in path.flatten(0, 1).split(2048)])
    velocity = v.numpy().reshape(q.shape)
    out = orbital_errors(orbits, q, velocity, ref[..., :2], c.steps_per_period)
    out.update(
        local_errors(field, orbits, cfg.design, components=extra is not None)
    )
    if extra is not None:
        # RMS of continuous polar phase up to each completed reference orbit.
        delta = np.unwrap(
            np.arctan2(q[..., 1], q[..., 0]), axis=1
        ) - np.unwrap(np.arctan2(ref[..., 1], ref[..., 0]), axis=1)
        delta -= delta[:, :1].copy()
        for j in range(1, c.periods + 1):
            out[f"phase_{j}"] = np.rad2deg(
                rms(delta[:, : j * c.steps_per_period + 1])
            )
        if field.known_kinetic:
            # dL/dt=q_x a_y-q_y a_x. Compare accumulated torque with
            # the observed momentum change (trapezoidal quadrature).
            force = (
                torch.cat(
                    [field(z)[..., 2:] for z in path.flatten(0, 1).split(2048)]
                )
                .numpy()
                .reshape(q.shape)
            )
            torque = q[..., 0] * force[..., 1] - q[..., 1] * force[..., 0]
            impulse = (
                np.cumsum(0.5 * (torque[:, 1:] + torque[:, :-1]), axis=1)
                * dt.numpy()[:, None]
            )
            ell = q[..., 0] * velocity[..., 1] - q[..., 1] * velocity[..., 0]
            out["torque_residual"] = np.max(
                abs((ell[:, 1:] - ell[:, :1] - impulse) / ell[:, :1]), axis=1
            )
    if refine:
        factor = c.refinement_factor
        fine = integrate_rk4(field, initial, dt / factor, count * factor)
        axes = np.array([o.semimajor_axis for o in orbits])
        out["step_difference"] = (
            rms(norm(q - fine.numpy()[:, ::factor, :2])) / axes
        )
    for name, value in out.items():
        if (
            name not in ("axis", "period", "period_signed", "turn_deg")
            and not np.isfinite(value).all()
        ):
            raise ValueError(f"Nonfinite {name} in evaluation")
    return out


def evaluate_one(job: tuple[Path, Study, int, float, int]) -> None:
    root, cfg, n, alpha, seed = job
    path = checkpoint(root, n, alpha, seed)
    target = path.with_suffix(".csv")
    if target.exists():
        return
    torch.set_num_threads(1)
    start = time.monotonic()
    weights = torch.load(path, map_location="cpu", weights_only=True)
    net = HamiltonianNetwork(cfg.training.width).eval()
    previous = None
    rows = []
    orbits = inputs(cfg)[0]
    for mode, key in (("angle", "validation_mse"), ("time", "time_mse")):
        best = min(weights["history"], key=lambda row: row[key])["update"]
        if previous != best:
            net.load_state_dict(weights[mode])
            out = diagnose(
                FrozenField(net),
                cfg,
                seed == cfg.training.seeds[0] and mode == "angle",
            )
        previous = best
        for i, o in enumerate(orbits):
            row = dict(
                points=n,
                alpha=alpha,
                seed=seed,
                validation=mode,
                update=best,
                split="selection" if i < cfg.selection else "final",
                orbit=o.identifier,
                band=o.band,
            )
            row.update({name: float(val[i]) for name, val in out.items()})
            if mode == "time":
                row.pop("step_difference", None)
            rows.append(row)
    temporary = target.with_suffix(f".{os.getpid()}.part")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(target)
    print(
        path.name, "evaluated", round(time.monotonic() - start, 1), flush=True
    )


def evaluate(
    root: Path, cfg: Study, workers: int, follow: bool = False
) -> None:
    if json.loads((root / "settings.json").read_text()) != json.loads(
        json.dumps(asdict(cfg))
    ):
        raise ValueError("Checkpoints do not match the study.")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while True:
            pending = [
                k
                for k in tasks(cfg)
                if not checkpoint(root, *k).with_suffix(".csv").exists()
            ]
            if not pending:
                return
            ready = [
                (root, cfg, *k)
                for k in pending
                if checkpoint(root, *k).exists()
            ]
            if ready:
                list(pool.map(evaluate_one, ready))
            elif follow:
                time.sleep(3)
            else:
                raise FileNotFoundError("Training is not complete.")


def collect(root: Path, output: Path, cfg: Study) -> None:
    import pandas as pd

    output.mkdir(exist_ok=True, parents=True)
    frames = []
    training = []
    for n, a, s in tasks(cfg):
        p = checkpoint(root, n, a, s)
        history = torch.load(p, map_location="cpu", weights_only=True)[
            "history"
        ]
        training.extend(dict(points=n, alpha=a, seed=s, **x) for x in history)
        frame = pd.read_csv(p.with_suffix(".csv"))
        if len(frame) != 2 * (cfg.selection + cfg.final):
            raise ValueError("Incomplete checkpoint evaluation.")
        frames.append(frame)
    pd.concat(frames, ignore_index=True).to_csv(
        output / "metrics.csv", index=False
    )
    pd.DataFrame(training).to_csv(output / "training.csv", index=False)
    pd.DataFrame(
        [
            dict(split=k, **asdict(o))
            for k, group in split_orbits(cfg).items()
            for o in group
        ]
    ).to_csv(output / "orbits.csv", index=False)
    settings = dict(
        asdict(cfg),
        python=platform.python_version(),
        torch=torch.__version__,
        numpy=np.__version__,
        pandas=pd.__version__,
    )
    (output / "settings.json").write_text(
        json.dumps(settings, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path(".study-cache"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    evaluate(args.cache, Study(), args.workers, args.follow)
    collect(args.cache, Path("results/extended"), Study())
