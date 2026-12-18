import numpy as np
import pytest
import torch

from hnn_twobody.architecture_study import (
    DirectMLP,
    EvaluationField,
    RadialHamiltonian,
    predict,
)
from hnn_twobody.config import Training
from hnn_twobody.kepler import Orbit, sample_orbit
from hnn_twobody.model import fit_models, hamiltonian_field


def test_radial_hamiltonian_field() -> None:
    model = RadialHamiltonian(8)
    state = torch.tensor(
        [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, -1.0, 0.0], [1.0, 2.0, 0.3, 0.4]],
        dtype=torch.float64,
    )
    field = model.vector_field(state)
    torch.testing.assert_close(field, hamiltonian_field(model, state))
    torch.testing.assert_close(field[:, :2], state[:, 2:])
    torque = state[:, 0] * field[:, 3] - state[:, 1] * field[:, 2]
    torch.testing.assert_close(torque, torch.zeros_like(torque))
    torch.testing.assert_close(field[0, 2:].norm(), field[1, 2:].norm())
    with pytest.raises(ValueError):
        model.vector_field(torch.zeros(1, 4, dtype=torch.float64))


@pytest.mark.parametrize("cls", [RadialHamiltonian, DirectMLP])
def test_shared_training_protocol(
    cls: type[RadialHamiltonian | DirectMLP],
) -> None:
    orbit = Orbit("test", 0, 1.0, 0.0, 0.0, 0.0)
    states = sample_orbit(orbit, 16, "angle")
    config = Training(width=8, batch_size=8, updates=4, validation_interval=2)
    models, history = fit_models(
        states,
        {"angle": states},
        config,
        12,
        lambda: cls(config.width),
        predict,
    )
    assert [row["update"] for row in history] == [2, 4]
    assert all(np.isfinite(row["validation_mse"]) for row in history)
    field = EvaluationField(models["angle"])
    x = torch.from_numpy(states)
    assert field(x).shape == x.shape
    with pytest.raises(ValueError):
        field(x[:, :3])
