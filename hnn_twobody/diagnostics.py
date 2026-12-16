"""Local and orbital errors in dimensionless relative coordinates."""

from dataclasses import replace
from math import tau
import numpy as np
import torch
from torch import Tensor
from .config import OrbitDesign
from .kepler import (
    Orbit,
    FloatArray,
    exact_field,
    sample_orbit,
    physical_energy,
    angular_momentum,
)
from .model import TensorField


def native_acceleration(field: TensorField, state: Tensor) -> Tensor:
    """D(f_q) f by the chain rule, with an independent input per state."""
    if state.ndim == 0 or state.shape[-1] != 4:
        raise ValueError("A phase state has four components.")
    with torch.enable_grad():
        x = state.detach().requires_grad_(True)
        y = field(x)
        if y.shape != x.shape:
            raise ValueError("Field and state shapes must agree.")
        # Chain rule for the autonomous flow (Arnold, ch. 8).
        rows = []
        for i in range(2):
            row = torch.autograd.grad(y[..., i].sum(), x, retain_graph=i == 0)[
                0
            ]
            rows.append((row * y.detach()).sum(-1))
        return torch.stack(rows, -1)


def sector_mask(design: OrbitDesign) -> np.ndarray:
    n = design.field_test_points
    i = np.arange(n)
    # Index arithmetic includes both endpoints on the test grid.
    inside = 360 * np.minimum(i, n - i) <= n * design.periapsis_half_angle_deg
    if not inside.any() or inside.all():
        raise ValueError("Both test sectors must be nonempty.")
    return inside


def local_errors(
    field: TensorField,
    orbits: list[Orbit],
    design: OrbitDesign,
    components: bool = False,
) -> dict[str, FloatArray]:
    mask = sector_mask(design)
    x = np.stack(
        [
            sample_orbit(
                replace(o, phase=0.0), design.field_test_points, "angle"
            )
            for o in orbits
        ]
    )
    true = exact_field(x)
    flat = torch.from_numpy(x.reshape(-1, 4))
    with torch.no_grad():
        y = field(flat).numpy().reshape(x.shape)
    acc = torch.cat([native_acceleration(field, z) for z in flat.split(2048)])
    acc = acc.numpy().reshape(x.shape[:-1] + (2,))
    out = {}
    for name, pred, target in (
        ("pdot", y[..., 2:], true[..., 2:]),
        ("velocity", y[..., :2], true[..., :2]),
        ("acc", acc, true[..., 2:]),
    ):
        for part, idx in (
            ("peri", mask),
            ("else", ~mask),
            ("all", slice(None)),
        ):
            err = pred[:, idx] - target[:, idx]
            out[f"{name}_{part}"] = np.sqrt(
                np.sum(err**2, axis=(1, 2))
                / np.sum(target[:, idx] ** 2, axis=(1, 2))
            )
    if components:
        out.update(project_errors(x[..., :2], acc - true[..., 2:], mask))
    return out


def project_errors(
    q: FloatArray, error: FloatArray, mask: np.ndarray
) -> dict[str, FloatArray]:
    """Project acceleration error onto the polar basis on exact states."""
    if (
        q.ndim != 3
        or q.shape[-1] != 2
        or error.shape != q.shape
        or mask.shape != (q.shape[1],)
        or len(mask) % 2
        or not mask.any()
    ):
        raise ValueError("Expected matched planar data on an even grid.")
    r = norm(q)
    if np.any(r <= 0):
        raise ValueError("Undefined polar basis.")
    ray = q / r[..., None]
    radial = np.sum(error * ray, axis=-1)
    transverse = ray[..., 0] * error[..., 1] - ray[..., 1] * error[..., 0]
    out = {}
    for area, idx in (
        ("peri", mask),
        ("apo", np.roll(mask, len(mask) // 2)),
        ("all", slice(None)),
    ):
        scale = rms(r[:, idx] ** -2)
        out["radial_" + area] = rms(radial[:, idx]) / scale
        out["transverse_" + area] = rms(transverse[:, idx]) / scale
    return out


def norm(x: FloatArray) -> FloatArray:
    return np.linalg.norm(x, axis=-1)


def rms(x: FloatArray) -> FloatArray:
    return np.sqrt(np.mean(x * x, axis=-1))


def first_period(angle: FloatArray, steps: int) -> FloatArray:
    """Signed first revolution time error in units of the true period."""
    if angle.ndim != 2 or steps < 1 or angle.shape[1] < 2:
        raise ValueError("Expected orbit by time matrix and positive steps.")
    distance = np.unwrap(angle, axis=1) - angle[:, 0, None]
    hit = distance >= tau - 1.0e-12
    first = hit.argmax(axis=1)
    ids = np.flatnonzero(hit.any(axis=1))
    out = np.full(len(angle), np.nan)
    j = first[ids]
    left = distance[ids, j - 1]
    right = distance[ids, j]
    out[ids] = (j - 1 + (tau - left) / (right - left)) / steps - 1
    return out


def orbital_errors(
    orbits: list[Orbit],
    q: FloatArray,
    v: FloatArray,
    reference: FloatArray,
    steps: int,
) -> dict[str, FloatArray]:
    """Compare contours, timing and osculating elements."""
    if (
        q.ndim != 3
        or q.shape[-1] != 2
        or v.shape != q.shape
        or reference.shape != q.shape
        or len(orbits) != len(q)
        or q.shape[1] <= steps
    ):
        raise ValueError("Expected matching (orbits, times, 2) arrays.")
    radius = norm(q)
    if np.any(radius <= 0) or not np.isfinite([q, v, reference]).all():
        raise ValueError("Undefined direction or non-finite rollout.")
    a = np.array([o.semimajor_axis for o in orbits])[:, None]
    e = np.array([o.eccentricity for o in orbits])[:, None]
    omega = np.array([o.orientation for o in orbits])[:, None]
    theta = np.arctan2(q[..., 1], q[..., 0])
    truth = np.arctan2(reference[..., 1], reference[..., 0])
    # Tatum, Celestial Mechanics 9.5. Intersection of the predicted ray
    # with the true ellipse, not nearest Euclidean projection.
    r_star = a * (1 - e**2) / (1 + e * np.cos(theta - omega))
    star = q * (r_star / radius)[..., None]
    pos = norm(q - reference) / a
    phase = np.unwrap(theta, axis=1) - np.unwrap(truth, axis=1)
    phase -= phase[:, 0, None].copy()
    period = first_period(theta, steps)
    # Weber, Orbital Mechanics & Astrodynamics, 'Classical Orbital Elements
    # and the State Vector'. mu_gravity=1; v is dq/dt, not canonical p.
    state = np.concatenate([q, v], axis=-1)
    energy = physical_energy(state)
    momentum = angular_momentum(state)
    bound = (energy < 0).all(axis=1)
    a_err = np.full(len(q), np.nan)
    a_err[bound] = np.max(abs(-0.5 / energy[bound] / a[bound] - 1), axis=1)
    evec = (np.sum(v * v, -1) - 1 / radius)[..., None] * q - np.sum(q * v, -1)[
        ..., None
    ] * v
    ecc = norm(evec)
    apsis = np.arctan2(evec[..., 1], evec[..., 0]) - omega
    turn = np.max(abs(np.arctan2(np.sin(apsis), np.cos(apsis))), axis=1)
    turn[(e[:, 0] <= 1.0e-10) | (ecc.min(axis=1) <= 1.0e-10)] = np.nan
    return {
        "pos_one": rms(pos[:, : steps + 1]),
        "pos_full": rms(pos),
        "shape": rms((radius - r_star) / a),
        "timing": rms(norm(star - reference) / a),
        "phase_deg": np.rad2deg(rms(phase)),
        "period_signed": period,
        "period": abs(period),
        "axis": a_err,
        "ecc": np.max(abs(ecc - e), axis=1),
        "turn_deg": np.rad2deg(turn),
        "unbound": (~bound).astype(float),
        "no_turn": np.isnan(period).astype(float),
        "energy_error": np.max(abs(2 * a * energy + 1), axis=1),
        "momentum_error": np.max(
            abs(momentum / np.sqrt(a * (1 - e**2)) - 1), axis=1
        ),
    }
