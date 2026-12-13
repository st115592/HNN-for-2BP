from dataclasses import replace
from math import tau

import numpy as np
import torch

from .config import Integration, OrbitDesign
from .kepler import (
    FloatArray,
    Orbit,
    angular_momentum,
    exact_field,
    physical_energy,
    sample_orbit,
    state_at_time,
)
from .model import TensorField, integrate_rk4


def position_error(
    trajectory: FloatArray, reference: FloatArray
) -> FloatArray:
    if trajectory.shape != reference.shape or trajectory.shape[-1] != 4:
        raise ValueError(
            "Expected equally shaped arrays of four-component states."
        )
    return np.linalg.norm(trajectory[..., :2] - reference[..., :2], axis=-1)


def _relative_rms(prediction: FloatArray, target: FloatArray) -> float:
    return float(
        np.sqrt(np.sum((prediction - target) ** 2) / np.sum(target**2))
    )


def _max_relative_change(values: FloatArray) -> float:
    return float(np.max(np.abs(values - values[0])) / abs(values[0]))


def field_metrics(
    field: TensorField, orbits: list[Orbit], design: OrbitDesign
) -> list[dict[str, float]]:
    phase_grid = (
        np.arange(design.field_test_points) * tau / design.field_test_points
    )
    wrapped = (phase_grid + np.pi) % tau - np.pi
    in_periapsis = np.abs(wrapped) <= np.deg2rad(
        design.periapsis_half_angle_deg
    )
    state = np.stack(
        [
            sample_orbit(
                replace(orbit, phase=0.0), design.field_test_points, "angle"
            )
            for orbit in orbits
        ]
    )
    target = exact_field(state)[..., 2:]
    prediction = field(torch.from_numpy(state)).numpy()[..., 2:]
    return [
        {
            "field_peri": _relative_rms(
                pred[in_periapsis], true[in_periapsis]
            ),
            "field_else": _relative_rms(
                pred[~in_periapsis], true[~in_periapsis]
            ),
            "field_all": _relative_rms(pred, true),
        }
        for pred, true in zip(prediction, target)
    ]


def trajectory_metrics(
    field: TensorField, orbits: list[Orbit], config: Integration
) -> tuple[list[dict[str, float]], FloatArray]:
    periods = np.array([orbit.period for orbit in orbits])
    axes = np.array([orbit.semimajor_axis for orbit in orbits])
    steps = config.steps_per_period * config.periods
    dt = periods / config.steps_per_period
    reference = np.stack(
        [
            state_at_time(orbit, h * np.arange(steps + 1))
            for orbit, h in zip(orbits, dt)
        ]
    )
    initial = torch.from_numpy(reference[:, 0].copy())
    step = torch.from_numpy(dt)
    prediction = integrate_rk4(field, initial, step, steps).numpy()
    factor = config.refinement_factor
    refined = integrate_rk4(
        field, initial, step / factor, steps * factor
    ).numpy()
    errors = position_error(prediction, reference) / axes[:, None]
    step_difference = (
        position_error(prediction, refined[:, ::factor]) / axes[:, None]
    )
    metrics = []
    for trajectory, error, difference in zip(
        prediction, errors, step_difference
    ):
        metrics.append(
            {
                "pos_one": float(
                    np.sqrt(np.mean(error[: config.steps_per_period + 1] ** 2))
                ),
                "pos_full": float(np.sqrt(np.mean(error**2))),
                "pos_end": float(error[-1]),
                "energy": _max_relative_change(physical_energy(trajectory)),
                "angular": _max_relative_change(angular_momentum(trajectory)),
                "step_difference": float(np.sqrt(np.mean(difference**2))),
            }
        )
    return metrics, errors


def sampled_trajectory(
    field: TensorField, orbit: Orbit, config: Integration
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return reference and forecast states at the same times for one orbit."""

    steps = config.steps_per_period * config.periods
    normalized_time = np.arange(steps + 1) / config.steps_per_period
    reference = state_at_time(orbit, normalized_time * orbit.period)
    initial = torch.from_numpy(reference[:1].copy())
    step = torch.tensor(
        [orbit.period / config.steps_per_period], dtype=initial.dtype
    )
    prediction = integrate_rk4(field, initial, step, steps)[0].numpy()
    return normalized_time, reference, prediction
