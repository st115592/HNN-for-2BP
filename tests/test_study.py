from dataclasses import replace
from math import tau
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

from hnn_twobody.config import Integration, OrbitDesign, Training
from hnn_twobody.kepler import Orbit, sample_orbit, state_at_time, exact_field
from hnn_twobody.study import (
    Study,
    sample_power,
    split_orbits,
    tasks,
    train_one,
)
from hnn_twobody.model import HamiltonianNetwork, hamiltonian_field, fit_paired
from hnn_twobody.diagnostics import (
    orbital_errors,
    native_acceleration,
    first_period,
    sector_mask,
    local_errors,
)
from hnn_twobody.measure import FrozenField, evaluate_one, collect
from hnn_twobody.statistics import analyze, paired, verify_grid, choose

ORBIT = Orbit("ell", 2, 1.15, 0.65, 0.31, 5.6)


@pytest.mark.parametrize("alpha", Study().alphas)
def test_power_sampling(alpha: float) -> None:
    c = replace(ORBIT, eccentricity=0.0)
    np.testing.assert_allclose(
        sample_power(c, 64, alpha, 8192),
        sample_orbit(c, 64, "time"),
        atol=1.0e-14,
    )
    x = sample_power(ORBIT, 64, alpha, 8192)
    np.testing.assert_allclose(x[0], state_at_time(ORBIT, 0), atol=1.0e-14)
    # Check the inverse grid and convergence even at alpha=3.
    fine = sample_power(ORBIT, 64, alpha, 65536)
    medium = sample_power(ORBIT, 64, alpha, 16384)
    error = np.max(abs(x - fine))
    assert error < 1.0e-6
    assert np.max(abs(medium - fine)) <= 0.4 * error + 1.0e-13
    if alpha in (0, 2):
        np.testing.assert_array_equal(
            x, sample_orbit(ORBIT, 64, "angle" if alpha else "time")
        )
    if alpha == 1:
        phi = ORBIT.orientation
        xy = x[:, :2] @ np.array(
            [[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]]
        )
        anomaly = np.arctan2(
            xy[:, 1] / np.sqrt(1 - ORBIT.eccentricity**2),
            xy[:, 0] + ORBIT.semimajor_axis * ORBIT.eccentricity,
        )
        np.testing.assert_allclose(np.diff(np.unwrap(anomaly)), tau / 64)


def test_sectors_and_splits() -> None:
    for deg in (20, 30, 40):
        inside = sector_mask(OrbitDesign(periapsis_half_angle_deg=deg))
        assert inside.sum() == deg + 1
        np.testing.assert_array_equal(inside[1:], inside[:0:-1])
    with pytest.raises(ValueError):
        sector_mask(OrbitDesign(field_test_points=1))
    with pytest.raises(ValueError):
        Integration(refinement_factor=1)
    with pytest.raises(ValueError):
        sample_power(ORBIT, 64, -1, 100)
    sets = split_orbits(Study())
    unique = {
        (o.semimajor_axis, o.eccentricity, o.orientation)
        for group in sets.values()
        for o in group
    }
    assert len(unique) == 248
    assert [len(g) for g in sets.values()] == [64, 16, 24, 48, 96]
    assert np.bincount([o.band for o in sets["final"]]).tolist() == [32] * 3


def test_native_acceleration_is_not_pdot() -> None:
    # H=|p|^2 - 1/r gives qdot=2p and qddot=2pdot.
    def field(x: torch.Tensor) -> torch.Tensor:
        q, p = x[..., :2], x[..., 2:]
        return torch.cat((2 * p, -q / q.norm(dim=-1, keepdim=True) ** 3), -1)

    obs = local_errors(field, [ORBIT], OrbitDesign())
    assert obs["pdot_peri"][0] < 1.0e-14
    assert obs["acc_peri"][0] == pytest.approx(1.0)
    assert obs["velocity_peri"][0] == pytest.approx(1.0)


def test_fast_field_and_directional_derivative() -> None:
    torch.manual_seed(4)
    net = HamiltonianNetwork(16)
    field = FrozenField(net)
    x = torch.from_numpy(sample_orbit(ORBIT, 32, "angle"))
    z = field(x)
    torch.testing.assert_close(
        z, hamiltonian_field(net, x), rtol=1.0e-12, atol=1.0e-14
    )
    h = 1.0e-5
    fd = (field(x + h * z) - field(x - h * z)) / (2 * h)
    torch.testing.assert_close(
        native_acceleration(field, x), fd[:, :2], atol=1.0e-10, rtol=1.0e-7
    )


def test_exact_ellipse_period_and_elements() -> None:
    x = state_at_time(ORBIT, ORBIT.period * np.arange(641) / 128)[None]
    q = x[..., :2]
    out = orbital_errors([ORBIT], q, x[..., 2:], q, 128)
    assert max(abs(value[0]) for value in out.values()) < 1.0e-10
    assert np.isnan(first_period(np.zeros((1, 10)), 4)[0])
    assert first_period(np.linspace(0, 4 * tau, 401)[None], 200)[
        0
    ] == pytest.approx(-0.5)
    fast = orbital_errors([ORBIT], q, x[..., 2:] * 10, q, 128)
    assert fast["unbound"][0] == 1 and np.isnan(fast["axis"][0])


def test_pure_timing_error_on_circle() -> None:
    t = tau * np.arange(641) / 128
    c = replace(ORBIT, semimajor_axis=1.0, eccentricity=0.0)
    x = state_at_time(c, t)[None]
    early = state_at_time(c, 1.1 * t)[None]
    out = orbital_errors([c], early[..., :2], early[..., 2:], x[..., :2], 128)
    assert out["shape"][0] < 1.0e-12
    assert out["timing"][0] == pytest.approx(out["pos_full"][0])
    assert out["period"][0] == pytest.approx(1 - 1 / 1.1)
    assert np.isnan(out["turn_deg"][0])


def test_validation_checkpoints() -> None:
    tr = sample_orbit(ORBIT, 32, "time")
    val = {k: sample_orbit(ORBIT, 16, k) for k in ("angle", "time")}
    models, log = fit_paired(
        tr, val, Training(width=8, updates=15, validation_interval=3), 11
    )
    for k, model in models.items():
        pred = hamiltonian_field(model, torch.from_numpy(val[k])).numpy()
        key = "validation_mse" if k == "angle" else "time_mse"
        assert np.mean((pred - exact_field(val[k])) ** 2) == pytest.approx(
            min(row[key] for row in log)
        )


def test_bootstrap_pairing_and_selection() -> None:
    data = pd.DataFrame(
        dict(seed=[1, 1, 2, 2], orbit=["a", "b"] * 2, m=[1.0, 2.0, 3.0, 5.0])
    )
    res = paired(data, data.assign(m=data.m + 2).iloc[::-1], "m", Study())
    assert res["low"] == res["high"] == res["delta"] == -2.0
    with pytest.raises(ValueError):
        paired(data, data.iloc[:-1], "m", Study())
    t = pd.DataFrame(
        dict(
            split=["selection"] * 2 + ["final"] * 2,
            points=64,
            validation="angle",
            band=2,
            alpha=[0, 2, 0, 2],
            acc_peri=[2, 1, 0, 9],
            pos_full=[1, 3, 7, 0],
        )
    )
    assert choose(t).alpha.tolist() == [2, 0]


def test_small_pipeline(tmp_path: Path) -> None:
    cfg = Study(
        design=OrbitDesign(
            train_count=3,
            validation_count=3,
            test_count=3,
            training_sizes=(8, 4),
            field_test_points=12,
            validation_points=8,
        ),
        training=Training(
            width=8, seeds=(12, 13), updates=3, validation_interval=1
        ),
        integration=Integration(steps_per_period=16, periods=2),
        selection=3,
        final=6,
        alphas=(0.0, 2.0),
        bootstrap=20,
    )
    for k in tasks(cfg):
        train_one((tmp_path, cfg, *k))
        evaluate_one((tmp_path, cfg, *k))
    collect(tmp_path, tmp_path, cfg)
    analyze(tmp_path, cfg)
    data = pd.read_csv(tmp_path / "metrics.csv")
    assert len(data) == 144
    with pytest.raises(ValueError):
        verify_grid(data.iloc[1:], cfg)
    assert len(pd.read_csv(tmp_path / "joint.csv")) == 12
