from dataclasses import replace

import numpy as np
import pytest
import torch

from hnn_twobody.config import Integration, OrbitDesign, Training
from hnn_twobody.evaluate import (
    field_metrics,
    position_error,
    trajectory_metrics,
)
from hnn_twobody.kepler import Orbit, exact_field, sample_orbit
from hnn_twobody.model import (
    HamiltonianNetwork,
    fit,
    hamiltonian_field,
    integrate_rk4,
)


def analytic_hamiltonian(state: torch.Tensor) -> torch.Tensor:
    q, p = state[..., :2], state[..., 2:]
    return p.square().sum(dim=-1) / 2 - 1 / torch.linalg.vector_norm(q, dim=-1)


def analytic_field(state: torch.Tensor) -> torch.Tensor:
    return hamiltonian_field(analytic_hamiltonian, state)


def test_hamiltonian_gradient_matches_kepler_and_backpropagates() -> None:
    state = torch.tensor(
        [[1.0, 0, 0, 1], [1.3, 1.0, 1.2, -0.5]], dtype=torch.float64
    )
    np.testing.assert_allclose(
        analytic_field(state), exact_field(state.numpy()), atol=1e-14
    )
    model = HamiltonianNetwork(8)
    model_field = hamiltonian_field(model, state, differentiable=True)
    model_field.square().mean().backward()
    assert all(param.grad is not None for param in model.parameters())
    assert model(state).shape == (2,)
    with pytest.raises(ValueError, match="four"):
        model(state[:, :3])


def test_fit_reduces_derivative_error_on_small_circular_data() -> None:
    circle = Orbit("circle", 0, 1.0, 0.0, 0.0, 0.0)
    train = sample_orbit(circle, 20, "angle")
    val = sample_orbit(replace(circle, phase=0.1), 20, "angle")
    settings = Training(
        width=16, batch_size=20, updates=100, validation_interval=20
    )
    model, history = fit(train, val, settings, seed=10)
    assert len(history) == 5
    assert history[-1]["validation_mse"] < history[0]["validation_mse"]
    prediction = hamiltonian_field(model, torch.from_numpy(val)).numpy()
    expected = min(row["validation_mse"] for row in history)
    assert np.mean((prediction - exact_field(val)) ** 2) == pytest.approx(
        expected
    )


def test_rk4_preserves_exact_zero_field() -> None:
    initial = torch.ones((2, 4), dtype=torch.float64)
    step = torch.tensor([0.1, 0.2])
    trajectory = integrate_rk4(torch.zeros_like, initial, step, 6)
    assert trajectory.shape == (2, 7, 4)
    torch.testing.assert_close(trajectory[:, -1], initial)
    with pytest.raises(ValueError, match="step per orbit"):
        integrate_rk4(torch.zeros_like, initial, step[:1], 6)


def test_exact_dynamics_metrics_converge_when_step_is_halved() -> None:
    orbit = Orbit("ellipse", 2, 1.0, 0.65, 0.0, 0.0)
    config = Integration(steps_per_period=128, periods=1)
    local = field_metrics(analytic_field, [orbit], OrbitDesign())[0]
    coarse, errors = trajectory_metrics(analytic_field, [orbit], config)
    fine, _ = trajectory_metrics(
        analytic_field, [orbit], replace(config, steps_per_period=256)
    )
    assert max(local.values()) < 2e-15
    assert errors[0, 0] == 0
    assert fine[0]["pos_full"] < coarse[0]["pos_full"] / 10
    assert fine[0]["energy"] < coarse[0]["energy"] / 8
    zero = np.zeros((2, 4))
    np.testing.assert_array_equal(position_error(zero, zero), [0, 0])
