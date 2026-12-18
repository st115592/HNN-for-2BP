"""Signed impulse response and work on the reference ellipse."""

import argparse
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
import torch

from .attribution import Probe, gravity
from .diagnostics import norm, rms
from .kepler import Orbit, sample_orbit, exact_field
from .measure import FrozenField
from .model import HamiltonianNetwork, integrate_rk4
from .physics import designs
from .physics_eval import fresh


def response(
    cfg: Probe, step_factor: int = 1, scale: float = 1.0
) -> pd.DataFrame:
    """Central velocity difference divided by T, at equal elapsed times."""
    if step_factor < 1 or scale <= 0:
        raise ValueError("Positive refinement and impulse required")
    c = cfg.trial.study.integration
    steps = c.steps_per_period * step_factor
    dv = cfg.impulse * scale
    frames = []
    for e in cfg.eccentricities:
        o = Orbit("probe", 0, cfg.axis, e, 0.0, 0.0)
        x = sample_orbit(o, cfg.nodes, "angle")
        ray = x[:, :2] / norm(x[:, :2])[:, None]
        tangent = ray[:, ::-1] * [-1, 1]
        z = np.tile(x, (5, 1))
        start = cfg.nodes
        z[start:, 2:] += dv * np.vstack([ray, -ray, tangent, -tangent])
        dt = torch.full((len(z),), o.period / steps, dtype=torch.float64)
        path = integrate_rk4(
            gravity, torch.from_numpy(z), dt, c.periods * steps
        )
        q = path.numpy()[:, ::step_factor, :2].reshape(5, cfg.nodes, -1, 2)
        for i, name in [(1, "radial"), (3, "transverse")]:
            s = norm(q[i] - q[i + 1]) / (2 * dv * o.period)
            df = pd.DataFrame(
                dict(
                    e=e,
                    angle=np.arange(cfg.nodes) * 360 / cfg.nodes,
                    direction=name,
                    dv=dv,
                    steps=steps,
                    return_error=norm(q[0, :, -1] - x[:, :2]) / cfg.axis,
                )
            )
            for j in range(1, c.periods + 1):
                m = c.steps_per_period * j
                df[f"end_{j}"] = s[:, m]
                df[f"rms_{j}"] = rms(s[:, : m + 1])
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


def work(root: Path, cfg: Probe) -> pd.DataFrame:
    """Integral of signed power over a closed orbit in units of |H|."""
    orbits = fresh(cfg.trial)
    n = cfg.trial.study.design.field_test_points
    x = np.stack(
        [sample_orbit(replace(o, phase=0.0), n, "angle") for o in orbits]
    )
    r = norm(x[:, :, :2])
    ray = x[:, :, :2] / r[:, :, None]
    basis = np.stack([ray, ray[:, :, ::-1] * [-1, 1]], axis=2)
    a = np.array([o.semimajor_axis for o in orbits])
    e = np.array([o.eccentricity for o in orbits])
    # Tatum 9.5, area law: dt = r^2 dnu / sqrt(a(1-e^2)).
    dt = r**2 * (2 * np.pi / n) / np.sqrt(a * (1 - e**2))[:, None]
    # Arnold, Mathematical Methods of Classical Mechanics: dH/dt=v.delta_a.
    v = np.einsum("ijk,ijlk->ijl", x[:, :, 2:], basis)
    truth = exact_field(x)[:, :, 2:]
    flat = torch.from_numpy(x.reshape(-1, 4))
    frames = []
    for run in designs(cfg.trial):
        if run.kind != "potential" or run.weighted:
            continue
        model = HamiltonianNetwork(cfg.trial.study.training.width, True)
        state = torch.load(
            run.path(root, cfg.trial), map_location="cpu", weights_only=True
        )
        model.load_state_dict(state["angle"])
        error = (
            FrozenField(model)(flat).numpy().reshape(x.shape)[:, :, 2:] - truth
        )
        parts = np.einsum("ijk,ijlk->ijl", error, basis)
        np.testing.assert_allclose(norm(parts), norm(error), atol=1e-14)
        signed = (parts * v * dt[:, :, None]).sum(1) * (2 * a[:, None])
        frames.append(
            pd.DataFrame(
                dict(
                    alpha=run.alpha,
                    seed=run.seed,
                    orbit=[o.identifier for o in orbits],
                    band=[o.band for o in orbits],
                    radial=signed[:, 0],
                    transverse=signed[:, 1],
                    total=signed.sum(1),
                )
            )
        )
    return pd.concat(frames, ignore_index=True)


def generate(root: Path, output: Path, cfg: Probe = Probe()) -> None:
    torch.set_num_threads(1)
    output.mkdir(exist_ok=True)
    data = pd.concat(
        [
            response(cfg),
            response(cfg, scale=0.5),
            response(cfg, scale=2),
            response(cfg, cfg.trial.study.integration.refinement_factor),
        ]
    )
    data.to_csv(output / "impulses.csv", index=False, float_format="%.11g")
    work(root, cfg).to_csv(
        output / "work.csv", index=False, float_format="%.11g"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path(".study-cache"))
    generate(parser.parse_args().cache, Path("results/probes"))
