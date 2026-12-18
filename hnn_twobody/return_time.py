"""First variation of return time on a fixed ray, in Kepler units."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from .attribution import Probe, projected, trajectory_metrics
from .diagnostics import norm
from .kepler import Orbit, state_at_time, exact_field, FloatArray
from .measure import FrozenField
from .model import HamiltonianNetwork, integrate_rk4
from .physics import designs, Run
from .physics_eval import fresh


def kernel(orbits: list[Orbit], n: int) -> tuple[FloatArray, FloatArray]:
    """Adjoint for delta T/T. Returns exact states and dt-weighted vectors."""
    if not orbits or n < 2 or n % 2:
        raise ValueError("Even quadrature size required")
    t = np.array([o.period for o in orbits])[:, None]
    x = np.stack(
        [state_at_time(o, np.linspace(0, o.period, 2 * n + 1)) for o in orbits]
    )
    q = x[:, :, :2]
    r = norm(q)
    ray = q / r[:, :, None]
    u = ray[:, 0, ::-1] * [-1, 1]
    # Differentiate u.q(T)=0 and propagate by the transposed Jacobian.
    # Arnold ch. 8 (Hamilton equations), derivation in the coursework.
    a = -u / (t * (x[:, 0, 2:] * u).sum(1, keepdims=True))
    b = np.zeros_like(a)
    out = np.zeros((len(orbits), n + 1, 2))
    h = t / n

    def jac(j: int, w: FloatArray) -> FloatArray:
        v = ray[:, j]
        return (3 * v * (v * w).sum(1, keepdims=True) - w) / r[:, j, None] ** 3

    # RK4 backwards in time (Hairer et al., II.1) for the adjoint.
    for i in range(n, 0, -1):
        j = 2 * i
        k1, l1 = jac(j, b), a
        k2, l2 = jac(j - 1, b + h * l1 / 2), a + h * k1 / 2
        k3, l3 = jac(j - 1, b + h * l2 / 2), a + h * k2 / 2
        k4, l4 = jac(j - 2, b + h * l3), a + h * k3
        a = a + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        b = b + h * (l1 + 2 * l2 + 2 * l3 + l4) / 6
        out[:, i - 1] = b
    weights = np.ones(n + 1)
    weights[1:-1:2] = 4
    weights[2:-1:2] = 2
    return x[:, ::2], out * h[:, None, :] * weights[None, :, None] / 3


def terms(
    x: FloatArray,
    k: FloatArray,
    error: FloatArray,
    omega: FloatArray,
    cfg: Probe,
) -> dict[str, FloatArray]:
    """Signed Simpson integrals by direction and reference sector."""
    if (
        x.ndim != 3
        or x.shape[2] != 4
        or k.shape != x[:, :, :2].shape
        or error.shape != k.shape
        or omega.shape != (len(x),)
    ):
        raise ValueError("Expect matched states and planar perturbations")
    ray = x[:, :, :2] / norm(x[:, :, :2])[:, :, None]
    radial = ray * (ray * error).sum(2, keepdims=True)
    angle = np.arccos(
        np.clip(
            ray[:, :, 0] * np.cos(omega[:, None])
            + ray[:, :, 1] * np.sin(omega[:, None]),
            -1,
            1,
        )
    )
    half = cfg.trial.study.design.periapsis_half_angle_deg

    def window(theta: FloatArray) -> FloatArray:
        return (
            1
            + np.cos(
                np.pi
                * np.clip(
                    (np.rad2deg(theta) - half + cfg.taper_deg)
                    / (2 * cfg.taper_deg),
                    0,
                    1,
                )
            )
        ) / 2

    p = window(angle)
    a = window(np.pi - angle)
    result = {}
    for name, w in [("peri", p), ("apo", a), ("rest", 1 - p - a)]:
        for component, v in [("r", radial), ("t", error - radial)]:
            result[name + "_" + component] = ((k * v).sum(2) * w).sum(1)
    result["linear"] = (k * error).sum((1, 2))
    return result


def generate_return(root: Path, out: Path, cfg: Probe = Probe()) -> None:
    torch.set_num_threads(1)
    orbits = fresh(cfg.trial)
    study = cfg.trial.study
    n = study.integration.steps_per_period
    omega = np.array([o.orientation for o in orbits])
    frames = []
    for size in (n, n * study.integration.refinement_factor):
        x, k = kernel(orbits, size)
        flat = torch.from_numpy(x.reshape(-1, 4))
        for run in designs(cfg.trial):
            if run.kind != "potential" or run.weighted:
                continue
            net = HamiltonianNetwork(study.training.width, True)
            state = torch.load(
                run.path(root, cfg.trial),
                map_location="cpu",
                weights_only=True,
            )
            net.load_state_dict(state["angle"])
            field = FrozenField(net)
            pred = (
                torch.cat([field(z) for z in flat.split(2048)])
                .numpy()
                .reshape(x.shape)
            )
            err = pred[:, :, 2:] - exact_field(x)[:, :, 2:]
            df = pd.DataFrame(terms(x, k, err, omega, cfg))
            frames.append(
                df.assign(
                    alpha=run.alpha,
                    seed=run.seed,
                    steps=size,
                    orbit=[o.identifier for o in orbits],
                    band=[o.band for o in orbits],
                )
            )
    pd.concat(frames).to_csv(
        out / "linear.csv", index=False, float_format="%.11g"
    )


def refine_case(
    root: Path, out: Path, cfg: Probe = Probe(), identifier: str = "test-218"
) -> None:
    """Follow up on the largest masked refinement discrepancy."""
    torch.set_num_threads(1)
    o = next(o for o in fresh(cfg.trial) if o.identifier == identifier)
    c = cfg.trial.study
    run = Run("potential", max(c.alphas), False, c.training.seeds[0])
    net = HamiltonianNetwork(c.training.width, True)
    net.load_state_dict(
        torch.load(
            run.path(root, cfg.trial), map_location="cpu", weights_only=True
        )["angle"]
    )
    f = projected(
        FrozenField(net),
        torch.tensor([[np.cos(o.orientation), np.sin(o.orientation)]]),
        cfg,
    )
    x = torch.from_numpy(state_at_time(o, 0.0)).repeat(6, 1)
    rows = []
    for factor in (1, 2, 4, 8):
        n = c.integration.steps_per_period * factor
        m = c.integration.periods * n
        dt = torch.full((len(x),), o.period / n, dtype=x.dtype)
        q = integrate_rk4(f, x, dt, m)[1, :, :2].numpy()
        ref = state_at_time(o, np.arange(m + 1) * o.period / n)[:, :2]
        rows.append(
            dict(
                orbit=identifier,
                alpha=run.alpha,
                seed=run.seed,
                steps=n,
                min_radius=norm(q).min(),
                max_radius=norm(q).max(),
                pos_full=np.sqrt(np.mean(norm(q - ref) ** 2))
                / o.semimajor_axis,
            )
        )
    from scipy.integrate import solve_ivp

    def rhs(time: float, z: FloatArray) -> FloatArray:
        return f(torch.from_numpy(z.copy()).repeat(6, 1))[1].numpy()

    times = np.linspace(
        0,
        c.integration.periods * o.period,
        c.integration.periods * c.integration.steps_per_period + 1,
    )
    for tol in (1e-9, 1e-11):
        sol = solve_ivp(
            rhs,
            (0, times[-1]),
            x[0].numpy(),
            method="DOP853",
            rtol=tol,
            atol=tol / 100,
            t_eval=times,
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        q = sol.y[:2].T
        ref = state_at_time(o, times)[:, :2]
        rows.append(
            dict(
                orbit=identifier,
                alpha=run.alpha,
                seed=run.seed,
                rtol=tol,
                min_radius=norm(q).min(),
                max_radius=norm(q).max(),
                pos_full=np.sqrt(np.mean(norm(q - ref) ** 2))
                / o.semimajor_axis,
            )
        )
    pd.DataFrame(rows).to_csv(out / "refinement.csv", index=False)
    reference = state_at_time(o, times)[None, :, :]
    metrics = trajectory_metrics(
        [o], sol.y.T[None, :, :], reference, c.integration.steps_per_period
    )
    # Preserve the fixed-step convergence check; use the converged trajectory
    # for all reported position, phase, contour and return-time metrics.
    target = out / "masks.csv"
    data = pd.read_csv(target)
    replace_refined_row(data, identifier, run.alpha, run.seed, metrics)
    data.to_csv(target, index=False, float_format="%.11g")


def replace_refined_row(
    data: pd.DataFrame,
    identifier: str,
    alpha: float,
    seed: int,
    metrics: pd.DataFrame,
) -> None:
    match = (
        (data.orbit == identifier)
        & (data.alpha == alpha)
        & (data.seed == seed)
        & (data["mode"] == "apo")
    )
    if match.sum() != 1 or len(metrics) != 1:
        raise ValueError("Expected one matching masked trajectory")
    if not set(metrics.columns).issubset(data.columns):
        raise ValueError("Unexpected trajectory metrics")
    data.loc[match, metrics.columns] = metrics.to_numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path(".study-cache"))
    root = parser.parse_args().cache
    out = Path("results/probes")
    generate_return(root, out)
    refine_case(root, out)
