import numpy as np
import pandas as pd

from hnn_twobody.config import Integration, OrbitDesign
from hnn_twobody.evaluate import sampled_trajectory
from hnn_twobody.kepler import Orbit
from hnn_twobody.report_data import _comparison, _rows

from test_model_and_evaluation import analytic_field


def test_representative_path_agrees_with_circular_reference() -> None:
    orbit = Orbit("example", 0, 1.0, 0.0, 0.4, 0.8)
    config = Integration(steps_per_period=128, periods=1)
    time, exact, predicted = sampled_trajectory(analytic_field, orbit, config)
    assert (time[0], time[-1]) == (0.0, 1.0)
    np.testing.assert_array_equal(predicted[0], exact[0])
    fine = Integration(steps_per_period=256, periods=1)
    _, exact_fine, predicted_fine = sampled_trajectory(
        analytic_field, orbit, fine
    )
    np.testing.assert_allclose(exact, exact_fine[::2], atol=2e-15)
    coarse_error = np.max(np.abs(predicted - exact))
    fine_error = np.max(np.abs(predicted_fine - exact_fine))
    assert fine_error < coarse_error / 10


def test_paired_wins_and_seed_medians_are_counted_separately() -> None:
    data = pd.DataFrame(
        {
            "points": [64] * 8,
            "band": [2] * 8,
            "seed": [1] * 4 + [2] * 4,
            "orbit": ["a", "a", "b", "b"] * 2,
            "sampling": ["time", "angle"] * 4,
            "pos_full": [4, 2, 1, 2, 1, 3, 5, 6],
        }
    )
    assert _comparison(data, "pos_full", 64, 2) == (1, 4, 1)


def test_report_rows_use_the_same_source_values() -> None:
    design = OrbitDesign()
    index = pd.MultiIndex.from_product(
        [design.training_sizes, ["time", "angle"], range(3)],
        names=["points", "sampling", "band"],
    )
    summary = pd.DataFrame(
        {"field_peri_mean": 0.016, "field_else_mean": 0.009}, index=index
    )
    table = _rows(summary, design, ("field_peri", "field_else"))
    assert table.count(r"\\") == 6
    assert "64 & $0{,}10$--$0{,}28$ & 1{,}6 & 1{,}6 & 0{,}9 & 0{,}9" in table
