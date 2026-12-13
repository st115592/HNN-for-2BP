from dataclasses import replace
from math import tau

import numpy as np
import pytest

from hnn_twobody.config import OrbitDesign, Units
from hnn_twobody.kepler import (
    Orbit,
    angular_momentum,
    dimensional_state,
    eccentric_from_mean,
    eccentric_from_true,
    exact_field,
    make_orbits,
    physical_energy,
    sample_orbit,
    state_at_time,
)


def test_circular_sampling_and_si_units() -> None:
    orbit = Orbit("circle", 0, 1.0, 0.0, 0.3, 0.7)
    temporal = sample_orbit(orbit, 64, "time")
    angular = sample_orbit(orbit, 64, "angle")
    np.testing.assert_allclose(temporal, angular, atol=3e-15)
    np.testing.assert_allclose(
        temporal[0], [np.cos(1), np.sin(1), -np.sin(1), np.cos(1)]
    )
    units = Units()
    physical = dimensional_state(temporal, units)
    np.testing.assert_allclose(
        np.linalg.norm(physical[:, :2], axis=1), units.length_m
    )
    np.testing.assert_allclose(
        np.linalg.norm(physical[:, 2:], axis=1), units.velocity_m_s
    )


@pytest.mark.parametrize("eccentricity", [0.0, 0.10, 0.65, 0.99])
def test_kepler_equation_and_apsides(eccentricity: float) -> None:
    mean = np.linspace(0, tau, 100, endpoint=False)
    eccentric = eccentric_from_mean(mean, eccentricity)
    np.testing.assert_allclose(
        eccentric - eccentricity * np.sin(eccentric), mean, atol=3e-15
    )
    np.testing.assert_allclose(
        eccentric_from_true([0, np.pi], eccentricity), [0, np.pi]
    )
    orbit = Orbit("ellipse", 0, 1.2, eccentricity, 0.0, 0.0)
    state = state_at_time(orbit, [0.0, orbit.period / 2, orbit.period])
    np.testing.assert_allclose(
        state[:, 0],
        orbit.semimajor_axis
        * np.array([1 - eccentricity, -1 - eccentricity, 1 - eccentricity]),
    )
    np.testing.assert_allclose(state[0], state[2], atol=1e-14)
    np.testing.assert_allclose(
        physical_energy(state), -1 / (2 * orbit.semimajor_axis), atol=3e-12
    )
    np.testing.assert_allclose(
        angular_momentum(state),
        np.sqrt(orbit.semimajor_axis * (1 - eccentricity**2)),
    )


def test_velocity_and_force_agree_with_exact_trajectory() -> None:
    orbit = Orbit("ellipse", 0, 1.2, 0.65, 0.7, 1.1)
    times = np.linspace(0, orbit.period, 48)
    dt = 1e-6
    numerical = (
        state_at_time(orbit, times + dt) - state_at_time(orbit, times - dt)
    ) / (2 * dt)
    np.testing.assert_allclose(
        numerical, exact_field(state_at_time(orbit, times)), atol=3e-8
    )
    np.testing.assert_array_equal(exact_field([1, 0, 0, 1]), [0, 1, -1, 0])
    with pytest.raises(ValueError, match="singular"):
        exact_field([0, 0, 0, 1])
    with pytest.raises(ValueError, match="four|axis"):
        physical_energy([1, 0])


def test_angular_sampling_covers_periapsis_for_eccentric_orbit() -> None:
    orbit = Orbit("ellipse", 2, 1.0, 0.65, 0.0, 0.0)
    for count in (32, 64):
        samples = [
            sample_orbit(orbit, count, mode) for mode in ("time", "angle")
        ]
        np.testing.assert_allclose(samples[0][0], samples[1][0])
        anomalies = [
            np.arctan2(states[:, 1], states[:, 0]) for states in samples
        ]
        near = [
            np.count_nonzero(np.abs(values) <= np.pi / 6)
            for values in anomalies
        ]
        assert near[1] > near[0] >= 1


def test_orbit_splits_are_disjoint_stratified_and_reproducible() -> None:
    design = OrbitDesign()
    orbits = make_orbits(design)
    assert orbits == make_orbits(design)
    assert orbits != make_orbits(
        replace(design, orbit_seed=design.orbit_seed + 1)
    )
    seen = set()
    for split in orbits.values():
        sizes = np.bincount([orbit.band for orbit in split])
        assert sizes.max() - sizes.min() <= 1
        for orbit in split:
            low = design.eccentricity_edges[orbit.band]
            high = design.eccentricity_edges[orbit.band + 1]
            assert low <= orbit.eccentricity < high
            assert orbit.identifier not in seen
            seen.add(orbit.identifier)
