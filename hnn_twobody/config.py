from dataclasses import dataclass
from math import sqrt, isfinite


@dataclass(frozen=True)
class Units:
    """Reference scales for the relative two-body problem in SI."""

    length_m: float = 1.0e7
    gravitational_parameter_m3_s2: float = 4.0e14

    def __post_init__(self) -> None:
        if not all(
            isfinite(x) and x > 0
            for x in (self.length_m, self.gravitational_parameter_m3_s2)
        ):
            raise ValueError("Reference length and gravity must be positive.")

    @property
    def time_s(self) -> float:
        return sqrt(self.length_m**3 / self.gravitational_parameter_m3_s2)

    @property
    def velocity_m_s(self) -> float:
        return self.length_m / self.time_s


@dataclass(frozen=True)
class OrbitDesign:
    orbit_seed: int = 102
    semimajor_axis: tuple[float, float] = (0.85, 1.15)
    eccentricity_edges: tuple[float, ...] = (0.10, 0.28, 0.47, 0.65)
    train_count: int = 64
    validation_count: int = 16
    test_count: int = 24
    training_sizes: tuple[int, ...] = (64, 32)
    validation_points: int = 128
    field_test_points: int = 180
    periapsis_half_angle_deg: float = 30.0


@dataclass(frozen=True)
class Training:
    width: int = 64
    batch_size: int = 256
    updates: int = 6400
    validation_interval: int = 160
    learning_rate: float = 0.001
    seeds: tuple[int, ...] = (12, 73, 113)


@dataclass(frozen=True)
class Integration:
    steps_per_period: int = 256
    periods: int = 5
    refinement_factor: int = 2

    def __post_init__(self) -> None:
        if (
            self.steps_per_period < 1
            or self.periods < 1
            or self.refinement_factor < 2
        ):
            raise ValueError(
                "Positive duration and real step refinement required."
            )
