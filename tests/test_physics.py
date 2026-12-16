from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

from hnn_twobody.config import Integration, Training
from hnn_twobody.diagnostics import native_acceleration, project_errors
from hnn_twobody.kepler import Orbit, sample_orbit
from hnn_twobody.measure import FrozenField
from hnn_twobody.model import HamiltonianNetwork, hamiltonian_field, fit_paired
from hnn_twobody.physics import Trial, Run, designs, angle_weights, fit_one
from hnn_twobody.physics_eval import fresh, assess, path_for
from hnn_twobody.physics_stats import interaction, verify
from hnn_twobody.study import split_orbits


def test_weights() -> None:
    c = Orbit("test", 0, 1.0, 0.0, 0.0, 0.0)
    x = sample_orbit(c, 64, "time")
    np.testing.assert_allclose(angle_weights(x), 1)
    x = sample_orbit(replace(c, eccentricity=0.5), 64, "time")
    w = angle_weights(x)
    assert w.mean() == pytest.approx(1)
    assert w[0] / w[32] == pytest.approx(9)
    with pytest.raises(ValueError):
        angle_weights(np.zeros((3, 4)))
    with pytest.raises(ValueError):
        angle_weights(x[0])


def test_known_kinetic() -> None:
    torch.manual_seed(12)
    model = HamiltonianNetwork(8, True)
    x = torch.randn(11, 4, dtype=torch.float64)
    x[1, :2] = x[0, :2]
    y = hamiltonian_field(model, x)
    frozen = FrozenField(model)
    torch.testing.assert_close(y, frozen(x))
    torch.testing.assert_close(y[:, :2], x[:, 2:])
    torch.testing.assert_close(y[1, 2:], y[0, 2:])
    torch.testing.assert_close(native_acceleration(frozen, x), y[:, 2:])
    with pytest.raises(ValueError):
        frozen(x[:, :3])


def test_weighted_fit_circle() -> None:
    x = sample_orbit(Orbit("test", 0, 1, 0, 0, 0), 16, "time")
    c = Training(width=4, batch_size=8, updates=3, validation_interval=1)
    a = fit_paired(x, {"angle": x}, c, 12, True)[0]["angle"]
    b = fit_paired(x, {"angle": x}, c, 12, True, np.ones(len(x)))[0]["angle"]
    torch.testing.assert_close(a(torch.from_numpy(x)), b(torch.from_numpy(x)))
    with pytest.raises(ValueError):
        fit_paired(x, {"angle": x}, c, 12, True, np.ones(len(x) - 1))


def test_polar_components() -> None:
    q = np.array([[[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]])
    mask = np.array([True, False, False, False])
    error = 0.03 * q + 0.04 * np.stack((-q[..., 1], q[..., 0]), axis=-1)
    out = project_errors(q, error, mask)
    np.testing.assert_allclose(out["radial_peri"], 0.03)
    np.testing.assert_allclose(out["transverse_apo"], 0.04)
    assert np.hypot(
        out["radial_all"][0], out["transverse_all"][0]
    ) == pytest.approx(0.05)
    with pytest.raises(ValueError):
        project_errors(q, error, mask[:2])


def test_reserved_orbits() -> None:
    c = Trial()
    old = {o.identifier for v in split_orbits(c.study).values() for o in v}
    new = fresh(c)
    assert old.isdisjoint(o.identifier for o in new)
    assert np.bincount([o.band for o in new]).tolist() == [32] * 3
    runs = designs(c)
    assert len({r.path(Path("."), c) for r in runs}) == 128
    assert sum(r.weighted or r.kind == "potential" for r in runs) == 72


def test_interaction() -> None:
    c = Trial()
    df = pd.DataFrame(
        dict(seed=[1, 1, 2, 2], orbit=["a", "b"] * 2, m=[0.0, 1.0, 2.0, 3.0])
    )
    assert interaction([df, df, df, df], "m", c) == (0.0, 0.0, 0.0)
    bump = df.assign(m=df.m + 2)
    assert interaction([bump, df, df, df], "m", c) == pytest.approx((2, 2, 2))
    with pytest.raises(ValueError):
        interaction([df, df, df, df.iloc[:2]], "m", c)


def test_control_pipeline(tmp_path: Path) -> None:
    cfg = Trial(independent=3)
    study = replace(
        cfg.study,
        training=Training(
            width=6, updates=2, validation_interval=1, seeds=(12,)
        ),
        integration=Integration(steps_per_period=32, periods=1),
    )
    cfg = replace(cfg, study=study)
    run = Run("potential", 0.0, True, 12)
    (tmp_path / "physics").mkdir()
    fit_one((tmp_path, cfg, run))
    assess((tmp_path, cfg, run))
    result = pd.read_csv(path_for(tmp_path, cfg, run))
    np.testing.assert_allclose(result.acc_peri, result.pdot_peri)
    assert np.isfinite(result.torque_residual).all()
    with pytest.raises(ValueError):
        verify(result, cfg)


def test_independent_results() -> None:
    root = Path(__file__).resolve().parents[1] / "results/physics"
    results = pd.read_csv(root / "metrics.csv")
    verify(results, Trial())
    np.testing.assert_allclose(results.phase_deg, results.phase_5)
    keys = ["seed", "weighted", "kind", "alpha"]
    history = pd.read_csv(root / "training.csv")
    best = history.loc[history.groupby(keys).validation_mse.idxmin()]
    expected = best.set_index(keys)["update"].sort_index()
    assert results.groupby(keys)["update"].nunique().eq(1).all()
    pd.testing.assert_series_equal(
        expected, results.groupby(keys)["update"].first()
    )


def test_study_graph_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hnn_twobody.study_report import curves, plt
    from matplotlib.figure import Figure

    captured = []

    def check(fig: Figure, path: Path, **kwargs: object) -> None:
        for ax in fig.axes:
            assert "%" in ax.get_ylabel()
            assert "на орбиту" in ax.get_title()
            for line in ax.lines:
                x, y = line.get_data()
                assert ax.get_xlim()[0] < min(x) <= max(x) < ax.get_xlim()[1]
                assert ax.get_ylim()[0] < min(y) <= max(y) < ax.get_ylim()[1]
        captured.append(path.stem)

    monkeypatch.setattr(plt.Figure, "savefig", check)
    curves(Path(__file__).resolve().parents[1] / "results/extended", tmp_path)
    assert captured == ["profiles", "geometry", "validation"]
