"""Interventions in normalized Kepler units (Study.units), mu=1."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, asdict
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from .diagnostics import orbital_errors, rms
from .measure import FrozenField, reference_inputs
from .kepler import Orbit, FloatArray
from .model import HamiltonianNetwork, integrate_rk4, TensorField
from .physics import Run, Trial, designs
from .physics_eval import fresh

MODES = ("peri", "apo", "rest", "radial", "transverse", "full")


@dataclass(frozen=True)
class Probe:
    trial: Trial = Trial()
    taper_deg: float = 5.0
    impulse: float = 1e-5
    eccentricities: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6)
    axis: float = 1.0
    nodes: int = 72

    def __post_init__(self) -> None:
        half = self.trial.study.design.periapsis_half_angle_deg
        if not 0 < self.taper_deg < min(half, 90 - half):
            raise ValueError("Overlapping angular windows")
        if self.axis <= 0 or self.nodes < 4 or self.impulse <= 0:
            raise ValueError("Invalid probe")


def gravity(x: Tensor) -> Tensor:
    # Tatum, Celestial Mechanics ch. 9; q in L, time in sqrt(L^3/mu).
    if x.ndim != 2 or x.shape[1] != 4:
        raise ValueError("Expected planar states")
    q = x[:, :2]
    return torch.cat((x[:, 2:], -q / q.norm(dim=1, keepdim=True) ** 3), 1)


def projected(field: TensorField, axes: Tensor, cfg: Probe) -> TensorField:
    """Fixed reference apsidal axes. Cosine ramps avoid RK stage jumps."""
    half = np.deg2rad(cfg.trial.study.design.periapsis_half_angle_deg)
    width = np.deg2rad(cfg.taper_deg)
    if axes.ndim != 2 or axes.shape[1] != 2:
        raise ValueError("One unit ray per orbit")

    def window(angle: Tensor) -> Tensor:
        u = ((angle - half + width) / (2 * width)).clamp(0, 1)
        return (1 + torch.cos(torch.pi * u)) / 2

    def evaluate(x: Tensor) -> Tensor:
        if x.shape != (len(MODES) * len(axes), 4):
            raise ValueError("Mismatch between modes and orbits")
        exact = gravity(x)
        delta = (field(x)[:, 2:] - exact[:, 2:]).view(len(MODES), -1, 2)
        q = x[:, :2].view_as(delta)
        ray = q / q.norm(dim=2, keepdim=True)
        theta = (ray[:3] * axes).sum(2, keepdim=True).clamp(-1, 1).acos()
        masks = torch.cat(
            (
                window(theta[:1]),
                window(torch.pi - theta[1:2]),
                1 - window(theta[2:]) - window(torch.pi - theta[2:]),
            )
        )
        # Orthogonal projection in the polar basis (Weber, orbital elements).
        radial = ray[3:5] * (ray[3:5] * delta[3:5]).sum(2, keepdim=True)
        force = torch.cat(
            (masks * delta[:3], radial[:1], delta[4:5] - radial[1:], delta[5:])
        )
        exact[:, 2:] += force.reshape(-1, 2)
        return exact

    return evaluate


def trajectory_metrics(
    orbits: list[Orbit], path: FloatArray, reference: FloatArray, n: int
) -> pd.DataFrame:
    """Common diagnostics at the original uniform time samples."""
    if path.shape != reference.shape or n < 1:
        raise ValueError("Unmatched orbit rollouts")
    q = path[:, :, :2]
    stats = orbital_errors(orbits, q, path[:, :, 2:], reference[:, :, :2], n)
    df = pd.DataFrame(stats)[
        ["pos_full", "period_signed", "period", "phase_deg", "shape", "timing"]
    ]
    angle = np.unwrap(np.arctan2(q[:, :, 1], q[:, :, 0]), axis=1)
    angle -= np.unwrap(
        np.arctan2(reference[:, :, 1], reference[:, :, 0]), axis=1
    )
    angle -= angle[:, :1].copy()
    for j in range(1, (path.shape[1] - 1) // n + 1):
        df[f"phase_{j}"] = np.rad2deg(rms(angle[:, : j * n + 1]))
    df["end_deg"] = np.rad2deg(angle[:, -1])
    return df


def simulate(job: tuple[Path, Probe, Run]) -> pd.DataFrame:
    root, cfg, run = job
    torch.set_num_threads(1)
    trial = cfg.trial
    c = trial.study
    net = HamiltonianNetwork(c.training.width, True)
    state = torch.load(
        run.path(root, trial), map_location="cpu", weights_only=True
    )
    net.load_state_dict(state["angle"])
    field = FrozenField(net.eval())
    orbits, ref, dt = reference_inputs(fresh(trial), c)
    omega = torch.tensor([o.orientation for o in orbits], dtype=dt.dtype)
    f = projected(field, torch.stack((omega.cos(), omega.sin()), 1), cfg)
    init = torch.from_numpy(ref[:, 0].copy())
    n = c.integration.steps_per_period
    steps = ref.shape[1] - 1
    k = len(MODES)

    def rollout(factor: int) -> np.ndarray:
        path = integrate_rk4(
            f, init.repeat(k, 1), dt.repeat(k) / factor, steps * factor
        )
        return path.numpy()[:, ::factor].reshape(k, *ref.shape)

    paths = rollout(1)
    axes = np.array([o.semimajor_axis for o in orbits])
    check = run.seed == c.training.seeds[0] and run.alpha in (0, 3)
    if check:
        fine = rollout(c.integration.refinement_factor)
        direct = integrate_rk4(field, init, dt, steps)
        np.testing.assert_allclose(
            paths[-1], direct.numpy(), atol=1e-8, rtol=0
        )
    frames = []
    for i, mode in enumerate(MODES):
        q = paths[i, :, :, :2]
        df = trajectory_metrics(orbits, paths[i], ref, n)
        df["step_difference"] = (
            rms(np.linalg.norm(q - fine[i, :, :, :2], axis=2)) / axes
            if check
            else np.nan
        )
        frames.append(
            df.assign(
                mode=mode,
                seed=run.seed,
                alpha=run.alpha,
                orbit=[o.identifier for o in orbits],
                band=[o.band for o in orbits],
            )
        )
    print(run, flush=True)
    return pd.concat(frames)


def run_probes(
    root: Path, output: Path, workers: int, cfg: Probe = Probe()
) -> None:
    spec = json.loads((root / "physics/settings.json").read_text())
    if spec != json.loads(json.dumps(asdict(cfg.trial))):
        raise ValueError("Incompatible model settings")
    runs = [
        r
        for r in designs(cfg.trial)
        if r.kind == "potential" and not r.weighted
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        data = pd.concat(pool.map(simulate, [(root, cfg, r) for r in runs]))
    original = pd.read_csv(output.parent / "physics/metrics.csv")
    keys = ["alpha", "seed", "orbit", "band"]
    old = (
        original.query("kind=='potential' and not weighted")
        .set_index(keys)
        .sort_index()
    )
    new = data.query("mode=='full'").set_index(keys).sort_index()
    pd.testing.assert_index_equal(old.index, new.index)
    for col in ["pos_full", "period_signed", "phase_deg", "timing", "shape"]:
        np.testing.assert_allclose(new[col], old[col], atol=1e-7, rtol=0)
    output.mkdir(exist_ok=True)
    data.to_csv(output / "masks.csv", index=False, float_format="%.11g")
    (output / "settings.json").write_text(
        json.dumps(asdict(cfg), indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path(".study-cache"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run_probes(args.cache, Path("results/probes"), args.workers)
