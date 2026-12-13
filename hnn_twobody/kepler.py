from dataclasses import dataclass
from math import cos, sin, sqrt, tau
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .config import OrbitDesign, Units

FloatArray = NDArray[np.float64]
Sampling = Literal["time", "angle"]


@dataclass(frozen=True)
class Orbit:
    """Dimensionless semi-major axis and angles measured in radians."""

    identifier: str
    band: int
    semimajor_axis: float
    eccentricity: float
    orientation: float
    phase: float

    def __post_init__(self) -> None:
        if not (self.semimajor_axis > 0 and 0 <= self.eccentricity < 1):
            raise ValueError("Expected a positive axis and a bound ellipse.")

    @property
    def period(self) -> float:
        return tau * self.semimajor_axis**1.5


def make_orbits(design: OrbitDesign) -> dict[str, list[Orbit]]:
    rng = np.random.default_rng(design.orbit_seed)
    splits = {
        "train": design.train_count,
        "validation": design.validation_count,
        "test": design.test_count,
    }
    bands = list(zip(design.eccentricity_edges, design.eccentricity_edges[1:]))
    if not bands or not all(0 <= low < high < 1 for low, high in bands):
        raise ValueError("Expected ordered eccentricity edges in [0, 1).")
    result = {}
    for split, count in splits.items():
        orbits = []
        for index in range(count):
            band = index % len(bands)
            orbits.append(
                Orbit(
                    identifier=f"{split}-{index:03d}",
                    band=band,
                    semimajor_axis=rng.uniform(*design.semimajor_axis),
                    eccentricity=rng.uniform(*bands[band]),
                    orientation=rng.uniform(0, tau),
                    phase=rng.uniform(0, tau),
                )
            )
        result[split] = orbits
    return result


def dimensional_state(state: ArrayLike, units: Units) -> FloatArray:
    """Map (q, p) to relative position in m and velocity in m/s."""

    state = _phase_states(state)
    scale = np.array([units.length_m] * 2 + [units.velocity_m_s] * 2)
    return state * scale


def _phase_states(state: ArrayLike) -> FloatArray:
    state = np.asarray(state, dtype=np.float64)
    if state.ndim == 0 or state.shape[-1] != 4:
        raise ValueError("The last axis must contain qx, qy, px, py.")
    return state


def state_at_eccentric_anomaly(orbit: Orbit, anomaly: ArrayLike) -> FloatArray:
    # Planar elliptic state in perifocal coordinates, followed by a rotation.
    # Tatum, Celestial Mechanics, 9.5 (also cited in the report).
    anomaly = np.asarray(anomaly, dtype=np.float64)
    a, e = orbit.semimajor_axis, orbit.eccentricity
    cos_e, sin_e = np.cos(anomaly), np.sin(anomaly)
    minor_ratio = sqrt(1 - e**2)
    position = a * np.stack((cos_e - e, minor_ratio * sin_e), axis=-1)
    velocity = np.stack((-sin_e, minor_ratio * cos_e), axis=-1)
    velocity /= (sqrt(a) * (1 - e * cos_e))[..., None]
    c, s = cos(orbit.orientation), sin(orbit.orientation)
    rotation = np.array([[c, -s], [s, c]])
    return np.concatenate(
        (position @ rotation.T, velocity @ rotation.T), axis=-1
    )


def eccentric_from_true(true_anomaly: ArrayLike, e: float) -> FloatArray:
    if not 0 <= e < 1:
        raise ValueError("Expected an elliptic eccentricity.")
    # Quadrant-aware conversion of true to eccentric anomaly (Tatum, 9.5).
    anomaly = np.asarray(true_anomaly, dtype=np.float64)
    return np.arctan2(sqrt(1 - e**2) * np.sin(anomaly), e + np.cos(anomaly))


def eccentric_from_mean(mean_anomaly: ArrayLike, e: float) -> FloatArray:
    if not 0 <= e < 1:
        raise ValueError("Expected an elliptic eccentricity.")
    # E - e sin(E) = M is monotone and has its root in [M - e, M + e].
    mean = np.remainder(np.asarray(mean_anomaly, dtype=np.float64), tau)
    lower, upper = mean - e, mean + e
    for _ in range(52):
        middle = (lower + upper) / 2
        below_root = middle - e * np.sin(middle) < mean
        lower = np.where(below_root, middle, lower)
        upper = np.where(below_root, upper, middle)
    return np.where(mean == 0, 0.0, (lower + upper) / 2)


def state_at_time(orbit: Orbit, time: ArrayLike) -> FloatArray:
    """Kepler state at dimensionless times measured from the initial phase."""

    e = orbit.eccentricity
    eccentric_start = eccentric_from_true(orbit.phase, e)
    mean_start = eccentric_start - e * np.sin(eccentric_start)
    mean = mean_start + tau * np.asarray(time, dtype=np.float64) / orbit.period
    return state_at_eccentric_anomaly(orbit, eccentric_from_mean(mean, e))


def sample_orbit(orbit: Orbit, points: int, sampling: Sampling) -> FloatArray:
    if points < 1:
        raise ValueError("At least one sample is required.")
    fraction = np.arange(points, dtype=np.float64) / points
    if sampling == "time":
        return state_at_time(orbit, fraction * orbit.period)
    if sampling == "angle":
        anomaly = eccentric_from_true(
            orbit.phase + tau * fraction, orbit.eccentricity
        )
        return state_at_eccentric_anomaly(orbit, anomaly)
    raise ValueError(f"Unknown sampling method {sampling!r}.")


def exact_field(state: ArrayLike) -> FloatArray:
    state = _phase_states(state)
    q, p = state[..., :2], state[..., 2:]
    radius = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(radius == 0):
        raise ValueError("The Kepler field is singular at zero separation.")
    return np.concatenate((p, -q / radius**3), axis=-1)


def physical_energy(state: ArrayLike) -> FloatArray:
    """True energy in units of reduced mass times squared velocity scale."""

    state = _phase_states(state)
    radius = np.linalg.norm(state[..., :2], axis=-1)
    if np.any(radius == 0):
        raise ValueError(
            "The Kepler potential is singular at zero separation."
        )
    return 0.5 * np.sum(state[..., 2:] ** 2, axis=-1) - 1 / radius


def angular_momentum(state: ArrayLike) -> FloatArray:
    state = _phase_states(state)
    return state[..., 0] * state[..., 3] - state[..., 1] * state[..., 2]
