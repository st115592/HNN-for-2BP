from collections.abc import Callable
from typing import TypeAlias, TypeVar

import torch
from torch import Tensor, nn

from .config import Training
from .kepler import FloatArray, exact_field

TensorField: TypeAlias = Callable[[Tensor], Tensor]
Model = TypeVar("Model", bound=nn.Module)


class HamiltonianNetwork(nn.Module):
    """Fit one scalar and use its input gradient as a Hamiltonian field."""

    def __init__(self, width: int, known_kinetic: bool = False) -> None:
        super().__init__()
        self.known_kinetic = known_kinetic
        self.layers = nn.Sequential(
            nn.Linear(2 if known_kinetic else 4, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, 1, bias=False),
        ).double()

    def forward(self, state: Tensor) -> Tensor:
        if state.ndim == 0 or state.shape[-1] != 4:
            raise ValueError("The last tensor axis must have four components.")
        if self.known_kinetic:
            # Cheng (2026): use the known dimensionless T = |p|^2 / 2.
            kinetic = 0.5 * state[..., 2:].square().sum(-1)
            return kinetic + self.layers(state[..., :2]).squeeze(-1)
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
    models, history = fit_paired(
        train_states, {"angle": validation_states}, config, seed
    )
    return models["angle"], history


def fit_paired(
    train_states: FloatArray,
    validation: dict[str, FloatArray],
    config: Training,
    seed: int,
    known_kinetic: bool = False,
    weights: FloatArray | None = None,
) -> tuple[dict[str, HamiltonianNetwork], list[dict[str, float | int]]]:
    """Choose one checkpoint per validation measure along one training run."""
    return fit_models(
        train_states,
        validation,
        config,
        seed,
        lambda: HamiltonianNetwork(config.width, known_kinetic),
        hamiltonian_field,
        weights,
    )


def fit_models(
    train_states: FloatArray,
    validation: dict[str, FloatArray],
    config: Training,
    seed: int,
    build_model: Callable[[], Model],
    predict: Callable[[Model, Tensor, bool], Tensor],
    weights: FloatArray | None = None,
) -> tuple[dict[str, Model], list[dict[str, float | int]]]:
    """Train a vector-field predictor using the shared validation protocol."""
    from copy import deepcopy

    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    model = build_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    train = torch.from_numpy(train_states)
    train_target = torch.from_numpy(exact_field(train_states))
    if (
        not validation
        or train.ndim != 2
        or not len(train)
        or any(x.ndim != 2 or not len(x) for x in validation.values())
    ):
        raise ValueError(
            "Expected nonempty training and validation state matrices."
        )

    if weights is not None and (
        weights.shape != (len(train),)
        or not torch.isfinite(torch.from_numpy(weights)).all()
        or (weights <= 0).any()
    ):
        raise ValueError("Expected one positive weight per observation.")
    importance = None if weights is None else torch.from_numpy(weights)
    checks = {
        key: (torch.from_numpy(x), torch.from_numpy(exact_field(x)))
        for key, x in validation.items()
    }
    history = []
    best_loss = dict.fromkeys(checks, float("inf"))
    best = {}
    update = 0
    while update < config.updates:
        order = torch.randperm(len(train), generator=shuffle)
        for indices in order.split(config.batch_size):
            optimizer.zero_grad(set_to_none=True)
            prediction = predict(model, train[indices], True)
            errors = (prediction - train_target[indices]).square()
            if importance is not None:
                errors = errors * importance[indices, None]
            loss = errors.mean()
            loss.backward()
            optimizer.step()
            update += 1
            if (
                update % config.validation_interval == 0
                or update == config.updates
            ):
                row = {"update": update, "batch_mse": loss.item()}
                for key, (val, target) in checks.items():
                    error = predict(model, val, False) - target
                    score = error.square().mean().item()
                    label = (
                        "validation_mse" if key == "angle" else key + "_mse"
                    )
                    row[label] = score
                    if score < best_loss[key]:
                        best_loss[key] = score
                        best[key] = deepcopy(model).eval()
                history.append(row)
            if update == config.updates:
                break

    if len(best) != len(checks):
        raise RuntimeError(
            "Training did not produce a finite validation checkpoint."
        )
    return best, history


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
    if torch.any(step <= 0) or not torch.isfinite(step).all():
        raise ValueError("Time-step sizes must be positive.")
    h = step[:, None]
    # Classical RK4: Hairer, Norsett and Wanner, Solving ODE I, section II.1.
    trajectory = [initial]
    for _ in range(steps):
        state = trajectory[-1]
        k1 = field(state)
        if k1.shape != state.shape:
            raise ValueError("Field and state shapes must agree.")
        k2 = field(state + h * k1 / 2)
        k3 = field(state + h * k2 / 2)
        k4 = field(state + h * k3)
        trajectory.append(state + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6)
    return torch.stack(trajectory, dim=1)
