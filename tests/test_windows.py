from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
import torch

from hnn_twobody.kepler import Orbit, state_at_time, sample_orbit
from hnn_twobody.model import HamiltonianNetwork, hamiltonian_field
from hnn_twobody.measure import NetworkField
from hnn_twobody.windows import (
    ArcStudy,
    windows,
    arc_loss,
    runs,
    finetune,
    result_path,
)
from hnn_twobody.window_eval import test_orbits as reserved_orbits
from hnn_twobody.study import split_orbits
from hnn_twobody.physics_eval import fresh


@pytest.mark.parametrize("alpha", [0, 2])
@pytest.mark.parametrize("e", [0.0, 0.65])
def test_arcs_wrap_without_extra_data(alpha: int, e: float) -> None:
    o = Orbit("arc", 2, 1.1, e, 1.3, 5.95)
    z, h = windows(o, 64, 4, alpha)
    assert h.min() > 0
    assert h[:, 0].sum() == pytest.approx(o.period)
    grid = sample_orbit(o, 64, "angle" if alpha else "time")
    np.testing.assert_array_equal(z[:, 0], grid)
    np.testing.assert_array_equal(z[-1, 1:], grid[:4])
    t = np.r_[0, np.cumsum(h[:-1, 0])]
    times = t[:, None] + np.cumsum(h, axis=1)
    np.testing.assert_allclose(z[:, 1:], state_at_time(o, times), atol=2e-13)
    if alpha == 0 or e == 0:
        np.testing.assert_allclose(h, o.period / 64)


def test_constant_velocity() -> None:
    h = torch.tensor([[0.08, 0.12]], dtype=torch.float64)
    x = torch.tensor(
        [[[0.0, 0.0, 1.0, 0.0], [0.08, 0.0, 1.0, 0.0], [0.2, 0.0, 1.0, 0.0]]],
        dtype=h.dtype,
    )

    def uniform(z: torch.Tensor) -> torch.Tensor:
        return torch.cat((z[:, 2:], torch.zeros_like(z[:, :2])), dim=1)

    assert arc_loss(uniform, x, h, 2).item() < 1e-25
    with pytest.raises(ValueError):
        arc_loss(uniform, x, h * 0, 2)
    with pytest.raises(ValueError):
        arc_loss(uniform, x[:, :2], h, 2)


def test_arc_gradient_through_all_steps() -> None:
    torch.manual_seed(73)
    model = HamiltonianNetwork(5, True)
    f = NetworkField(model)
    z, h = windows(Orbit("a", 2, 1.0, 0.6, 0.3, 2.1), 64, 4, 2)
    x, dt = torch.from_numpy(z[:4]), torch.from_numpy(h[:4])
    torch.testing.assert_close(f(x[:, 0]), hamiltonian_field(model, x[:, 0]))
    loss = arc_loss(f, x, dt, 2)
    loss.backward()
    w = model.layers[0].weight
    actual = w.grad[0, 0].item()
    assert abs(actual) > 1e-8
    with torch.no_grad():
        eps = 1e-5
        w[0, 0] += eps
        plus = arc_loss(f, x, dt, 2)
        w[0, 0] -= 2 * eps
        minus = arc_loss(f, x, dt, 2)
        w[0, 0] += eps
    assert actual == pytest.approx(
        ((plus - minus) / (2 * eps)).item(), rel=1e-5, abs=1e-7
    )


def test_test_split_and_duration() -> None:
    cfg = ArcStudy()
    prior = {
        o.identifier for v in split_orbits(cfg.trial.study).values() for o in v
    }
    prior.update(o.identifier for o in fresh(cfg.trial))
    new = reserved_orbits(cfg)
    assert len(set(o.identifier for o in new)) == 96
    assert prior.isdisjoint(o.identifier for o in new)
    assert np.bincount([o.band for o in new]).tolist() == [32, 32, 32]
    assert len(runs(cfg)) == 16
    with pytest.raises(ValueError):
        replace(cfg, length=64)


def test_matching_start_and_first_batch(tmp_path: Path) -> None:
    cfg = replace(ArcStudy(), updates=2)
    r = runs(cfg)[0]
    (tmp_path / "windows").mkdir()
    (tmp_path / "physics").mkdir()
    net = HamiltonianNetwork(cfg.trial.study.training.width, True)
    torch.save({"angle": net.state_dict()}, r.path(tmp_path, cfg.trial))
    finetune((tmp_path, cfg, r))
    out = torch.load(result_path(tmp_path, r, cfg), weights_only=True)
    for name, w in net.state_dict().items():
        torch.testing.assert_close(out["initial"][name], w)
    assert out["history"][0]["local"] == out["history"][2]["local"]
    assert out["history"][2]["arc"] > 0
    assert any(
        not torch.equal(out["field"][k], out["mixed"][k]) for k in out["field"]
    )


def test_published_pairs() -> None:
    import pandas as pd
    from hnn_twobody.window_eval import verify

    out = Path(__file__).resolve().parents[1] / "results/windows"
    cfg = ArcStudy()
    data = pd.read_csv(out / "metrics.csv")
    verify(data, cfg)
    with pytest.raises(ValueError):
        verify(pd.concat([data.iloc[1:], data.iloc[[1]]]), cfg)
    history = pd.read_csv(out / "training.csv")
    series = history.groupby(["seed", "alpha", "mode"])
    assert series.size().eq(cfg.updates).all()
    assert len(series) == 2 * len(runs(cfg))
    first = history.loc[history["update"] == 1]
    assert first.groupby(["seed", "alpha"]).local.nunique().eq(1).all()
    assert np.isfinite(history.loc[history["mode"] == "mixed", "arc"]).all()
    assert data.step_difference.count() == cfg.test_count * 6
    means = pd.read_csv(out / "durations.csv")["mean"]
    np.testing.assert_allclose(means, cfg.length / cfg.trial.points)
