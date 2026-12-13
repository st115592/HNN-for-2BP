from collections.abc import Callable
from typing import TypeAlias

import torch
from torch import Tensor, nn

from .config import Training
from .kepler import FloatArray, exact_field

TensorField: TypeAlias = Callable[[Tensor], Tensor]


class HamiltonianNetwork(nn.Module):
    """Fit one scalar and use its input gradient as a Hamiltonian field."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(4, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, 1, bias=False),
        ).double()

    def forward(self, state: Tensor) -> Tensor:
        if state.ndim == 0 or state.shape[-1] != 4:
            raise ValueError("The last tensor axis must have four components.")
        return self.layers(state).squeeze(-1)


@torch.enable_grad()
def hamiltonian_field(
    energy: TensorField, state: Tensor, differentiable: bool = False
) -> Tensor:
    # Equations (1) and (2) in Greydanus et al. (NeurIPS 2019).
    inputs = state.detach().requires_grad_(True)
    gradient = torch.autograd.grad(
        energy(inputs).sum(), inputs, create_graph=differentiable
    )[0]
    return torch.cat((gradient[..., 2:], -gradient[..., :2]), dim=-1)


def fit(
    train_states: FloatArray,
    validation_states: FloatArray,
    config: Training,
    seed: int,
) -> tuple[HamiltonianNetwork, list[dict[str, float | int]]]:
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    model = HamiltonianNetwork(config.width)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    train = torch.from_numpy(train_states)
    train_target = torch.from_numpy(exact_field(train_states))
    val = torch.from_numpy(validation_states)
    val_target = torch.from_numpy(exact_field(validation_states))
    if train.ndim != 2 or val.ndim != 2 or not len(train) or not len(val):
        raise ValueError(
            "Expected nonempty training and validation state matrices."
        )

    history = []
    best_loss = float("inf")
    best_state = None
    update = 0
    while update < config.updates:
        order = torch.randperm(len(train), generator=shuffle)
        for indices in order.split(config.batch_size):
            optimizer.zero_grad(set_to_none=True)
            prediction = hamiltonian_field(
                model, train[indices], differentiable=True
            )
            loss = (prediction - train_target[indices]).square().mean()
            loss.backward()
            optimizer.step()
            update += 1
            if (
                update % config.validation_interval == 0
                or update == config.updates
            ):
                val_error = hamiltonian_field(model, val) - val_target
                val_loss = val_error.square().mean().item()
                history.append(
                    {
                        "update": update,
                        "batch_mse": loss.item(),
                        "validation_mse": val_loss,
                    }
                )
                if val_loss < best_loss:
                    best_loss = val_loss
                    best_state = {
                        name: value.detach().clone()
                        for name, value in model.state_dict().items()
                    }
            if update == config.updates:
                break

    if best_state is None:
        raise RuntimeError(
            "Training did not produce a finite validation checkpoint."
        )
    model.load_state_dict(best_state)
    return model.eval(), history


@torch.no_grad()
def integrate_rk4(
    field: TensorField, initial: Tensor, step: Tensor, steps: int
) -> Tensor:
    """Integrate a batch of four-component states with one step per orbit."""

    if initial.ndim != 2 or initial.shape[-1] != 4:
        raise ValueError("Expected initial states of shape (orbits, 4).")
    if step.shape != initial.shape[:1] or steps < 1:
        raise ValueError(
            "Expected one time step per orbit and positive step count."
        )
    if torch.any(step <= 0):
        raise ValueError("Time-step sizes must be positive.")
    h = step[:, None]
    # Classical RK4: Hairer, Norsett and Wanner, Solving ODE I, section II.1.
    trajectory = [initial]
    for _ in range(steps):
        state = trajectory[-1]
        k1 = field(state)
        k2 = field(state + h * k1 / 2)
        k3 = field(state + h * k2 / 2)
        k4 = field(state + h * k3)
        trajectory.append(state + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6)
    return torch.stack(trajectory, dim=1)
