"""Direct check of the first-return diagnosis on the two endpoint grids."""

from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import torch
from torch import Tensor
from .attribution import Probe, gravity
from .measure import FrozenField, reference_inputs
from .model import HamiltonianNetwork, integrate_rk4
from .diagnostics import orbital_errors, rms, norm
from .physics import designs, Run
from .physics_eval import fresh
from .kepler import Orbit
from .study import split_orbits


def corrected(
    state: Tensor, prediction: Tensor, axes: Tensor, cfg: Probe
) -> Tensor:
    """Remove only the apocentre radial error relative to exact gravity."""
    if state.shape != prediction.shape or axes.shape != (len(state), 2):
        raise ValueError("Unmatched predictions and directions")
    ray = state[:, :2] / state[:, :2].norm(dim=1, keepdim=True)
    angle = torch.rad2deg(
        (-(axes * ray).sum(1, keepdim=True)).clamp(-1, 1).acos()
    )
    half = cfg.trial.study.design.periapsis_half_angle_deg
    u = ((angle - half + cfg.taper_deg) / (2 * cfg.taper_deg)).clamp(0, 1)
    w = (1 + torch.cos(torch.pi * u)) / 2
    delta = prediction[:, 2:] - gravity(state)[:, 2:]
    result = prediction.clone()
    result[:, 2:] -= w * ray * (ray * delta).sum(1, keepdim=True)
    return result


def check(job: tuple[Path, Run, Probe]) -> pd.DataFrame:
    root, run, cfg = job
    return check_orbits(root, run, cfg, fresh(cfg.trial))


def check_orbits(
    root: Path,
    run: Run,
    cfg: Probe,
    orbits: list[Orbit],
    include_original: bool = False,
) -> pd.DataFrame:
    torch.set_num_threads(1)
    c = cfg.trial.study
    net = HamiltonianNetwork(c.training.width, True)
    net.load_state_dict(
        torch.load(
            run.path(root, cfg.trial), map_location="cpu", weights_only=True
        )["angle"]
    )
    field = FrozenField(net)
    orbits, ref, dt = reference_inputs(orbits, c)
    omega = torch.tensor([o.orientation for o in orbits], dtype=dt.dtype)
    axes = torch.stack((omega.cos(), omega.sin()), 1)

    def f(x: Tensor) -> Tensor:
        return corrected(x, field(x), axes, cfg)

    x = torch.from_numpy(ref[:, 0].copy())
    n = c.integration.steps_per_period
    steps = ref.shape[1] - 1
    modes = [("corrected", f)]
    if include_original:
        modes.insert(0, ("full", field))
    frames = []
    for mode, rhs in modes:
        z = integrate_rk4(rhs, x, dt, steps).numpy()
        stats = orbital_errors(
            orbits, z[:, :, :2], z[:, :, 2:], ref[:, :, :2], n
        )
        df = pd.DataFrame(stats)[["pos_full", "period", "phase_deg"]]
        if run.seed == c.training.seeds[0]:
            k = c.integration.refinement_factor
            fine = integrate_rk4(rhs, x, dt / k, steps * k).numpy()
            df["step_difference"] = rms(
                norm(z[:, :, :2] - fine[:, ::k, :2])
            ) / [o.semimajor_axis for o in orbits]
        df = df.assign(
            seed=run.seed,
            alpha=run.alpha,
            orbit=[o.identifier for o in orbits],
            band=[o.band for o in orbits],
        )
        if include_original:
            df["mode"] = mode
        frames.append(df)
    return pd.concat(frames)


def generate_check(
    root: Path, out: Path, workers: int, cfg: Probe = Probe()
) -> None:
    runs = [
        (root, r, cfg)
        for r in designs(cfg.trial)
        if r.kind == "potential" and not r.weighted and r.alpha in (0, 3)
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        data = pd.concat(pool.map(check, runs))
    data.to_csv(out / "corrected.csv", index=False, float_format="%.11g")


def additional_orbits(cfg: Probe) -> list[Orbit]:
    """The reserved final test orbits from the earlier extended study."""
    c = cfg.trial.study
    band = len(c.design.eccentricity_edges) - 2
    return [o for o in split_orbits(c)["final"] if o.band == band]


def check_additional(job: tuple[Path, Run, Probe]) -> pd.DataFrame:
    root, run, cfg = job
    return check_orbits(root, run, cfg, additional_orbits(cfg), True)


def generate_additional(
    root: Path, out: Path, workers: int, cfg: Probe = Probe()
) -> None:
    runs = [
        (root, r, cfg)
        for r in designs(cfg.trial)
        if r.kind == "potential" and not r.weighted and r.alpha in (0, 3)
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        data = pd.concat(pool.map(check_additional, runs))
    data.to_csv(out / "additional.csv", index=False, float_format="%.11g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path(".study-cache"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--additional-only", action="store_true")
    args = parser.parse_args()
    out = Path("results/probes")
    if not args.additional_only:
        generate_check(args.cache, out, args.workers)
    generate_additional(args.cache, out, args.workers)
