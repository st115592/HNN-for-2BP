from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from hnn_twobody.attribution import Probe, MODES, gravity, projected
from hnn_twobody.contrasts import contrasts
from hnn_twobody.impulses import response
from hnn_twobody.model import integrate_rk4
from hnn_twobody.kepler import Orbit, state_at_time


def test_masks_and_limits() -> None:
    angle = torch.deg2rad(
        torch.tensor([0.0, 30.0, 90.0, 150.0, 180.0], dtype=torch.float64)
    )
    rays = torch.stack((angle.cos(), angle.sin()), 1)
    x = torch.cat((rays, torch.zeros_like(rays)), 1).repeat(len(MODES), 1)
    axes = rays[:1].expand(len(angle), 2)

    def offset(state: torch.Tensor) -> torch.Tensor:
        result = gravity(state)
        result[:, 2:] += torch.tensor([0.25, -0.5])
        return result

    y = projected(offset, axes, Probe())(x)
    diff = (y - gravity(x))[:, 2:].reshape(len(MODES), -1, 2)
    np.testing.assert_allclose(diff[:3].sum(0), diff[-1], atol=1e-14)
    np.testing.assert_allclose(diff[3] + diff[4], diff[-1], atol=1e-14)
    np.testing.assert_allclose((diff[3] * diff[4]).sum(1), 0, atol=1e-14)
    np.testing.assert_allclose(
        diff[0, :, 0], [0.25, 0.125, 0, 0, 0], atol=1e-14
    )
    np.testing.assert_allclose(
        diff[1, :, 0], [0, 0, 0, 0.125, 0.25], atol=1e-14
    )
    start = -len(angle)
    torch.testing.assert_close(y[start:], offset(x[start:]))
    torch.testing.assert_close(
        projected(gravity, axes, Probe())(x), gravity(x)
    )
    with pytest.raises(ValueError):
        projected(offset, axes, Probe())(x[:-1])
    with pytest.raises(ValueError):
        Probe(taper_deg=31)


def test_no_error_reproduces_ellipse() -> None:
    o = Orbit("test", 1, 1.0, 0.4, 0.0, 0.1)
    n = 256
    x = torch.from_numpy(state_at_time(o, np.arange(n + 1) * o.period / n))
    dt = torch.full((len(MODES),), o.period / n, dtype=x.dtype)
    axes = torch.tensor([[1.0, 0.0]], dtype=x.dtype)
    z = integrate_rk4(
        projected(gravity, axes, Probe()), x[:1].repeat(len(MODES), 1), dt, n
    )
    np.testing.assert_allclose(z[0, :, :2], x[:, :2], atol=1e-5)
    torch.testing.assert_close(z, z[:1].expand_as(z))


def test_impulse_symmetry() -> None:
    cfg = replace(Probe(), eccentricities=(0.0,), nodes=8)
    d = response(cfg)
    for name, g in d.groupby("direction"):
        assert np.ptp(g.rms_5) < 1e-7
        # T ~ a^(3/2), E=-1/(2a). Unit circle: dT/T=3 dv_t.
        np.testing.assert_allclose(
            g.end_5, 15 if name == "transverse" else 0, atol=1e-5
        )
    with pytest.raises(ValueError):
        response(cfg, scale=0)


def test_common_draws_and_interaction() -> None:
    study = replace(Probe().trial.study, alphas=(0.0, 3.0), bootstrap=50)
    d = pd.DataFrame(
        [
            (b, a, s, i, s + i + a * b)
            for b in (0, 1)
            for a in study.alphas
            for s in study.training.seeds
            for i in range(4)
        ],
        columns=["band", "alpha", "seed", "orbit", "value"],
    )
    result = contrasts(d, "value", study)
    np.testing.assert_allclose(
        result[["lower", "effect", "upper"]], [[0] * 3, [3] * 3, [3] * 3]
    )
    with pytest.raises(ValueError):
        contrasts(d.iloc[1:], "value", study)


def test_return_time_for_changed_gravity() -> None:
    from hnn_twobody.return_time import kernel, terms

    o = Orbit("circle", 0, 1.0, 0.0, 0.0, 0.0)
    x, k = kernel([o], 512)
    # T(mu)/T(1)=mu/(2mu-1)^(3/2) for the fixed circular initial state
    # (vis-viva and Kepler's third law, Tatum ch. 9). Derivative at 1: -2.
    result = terms(x, k, -x[:, :, :2], np.zeros(1), Probe())
    np.testing.assert_allclose(result["linear"], -2, atol=1e-7)
    np.testing.assert_allclose(
        sum(v for key, v in result.items() if key != "linear"),
        result["linear"],
    )
    assert np.max(abs(result["apo_t"])) < 1e-12
    with pytest.raises(ValueError):
        kernel([o], 3)


def test_radial_correction() -> None:
    from hnn_twobody.correction import corrected

    z = torch.tensor(
        [[-1.0, 0.0, 0.0, -1.0], [1.0, 0.0, 0.0, 1.0]], dtype=torch.float64
    )
    axes = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=z.dtype)
    prediction = gravity(z)
    prediction[:, 2:] += 0.1
    diff = corrected(z, prediction, axes, Probe()) - gravity(z)
    np.testing.assert_allclose(diff[:, 2:], [[0, 0.1], [0.1, 0.1]], atol=1e-14)
    torch.testing.assert_close(
        corrected(z, gravity(z), axes, Probe()), gravity(z)
    )


def test_additional_orbits_do_not_overlap() -> None:
    from hnn_twobody.correction import additional_orbits
    from hnn_twobody.physics_eval import fresh
    from hnn_twobody.study import split_orbits

    cfg = Probe()
    orbits = additional_orbits(cfg)
    main = {o.identifier for o in fresh(cfg.trial)}
    sets = split_orbits(cfg.trial.study)
    training = {
        o.identifier for key in ("train", "validation") for o in sets[key]
    }
    ids = {o.identifier for o in orbits}
    assert len(orbits) == len(ids) == 32
    assert ids.isdisjoint(main | training)
    assert all(o.band == 2 for o in orbits)


def test_update_only_refined_mask() -> None:
    from hnn_twobody.return_time import replace_refined_row

    data = pd.DataFrame(
        {
            "orbit": ["test-218", "test-218", "test-219"],
            "alpha": [3.0, 3.0, 3.0],
            "seed": [12, 12, 12],
            "mode": ["apo", "full", "apo"],
            "pos_full": [0.72, 0.4, 0.5],
            "phase_deg": [200.0, 10.0, 20.0],
            "step_difference": [28.0, 0.001, 0.002],
        }
    )
    metrics = pd.DataFrame({"pos_full": [0.849], "phase_deg": [42.0]})
    replace_refined_row(data, "test-218", 3.0, 12, metrics)
    np.testing.assert_allclose(data.pos_full, [0.849, 0.4, 0.5])
    np.testing.assert_allclose(data.phase_deg, [42.0, 10.0, 20.0])
    np.testing.assert_allclose(data.step_difference, [28.0, 0.001, 0.002])
    with pytest.raises(ValueError):
        replace_refined_row(data, "unknown", 3.0, 12, metrics)
