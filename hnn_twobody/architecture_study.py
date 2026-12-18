"""Compare rotationally invariant HNN and an unconstrained phase MLP."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from .kepler import sample_orbit
from .measure import diagnose, reference_inputs
from .model import fit_models
from .physics import Trial
from .physics_eval import fresh
from .physics_stats import interaction
from .statistics import paired
from .study import sample_power, split_orbits


@dataclass(frozen=True)
class Comparison:
    trial: Trial = Trial()
    alphas: tuple[float, ...] = (0.0, 3.0)

    def __post_init__(self) -> None:
        if (
            len(self.alphas) < 2
            or tuple(sorted(set(self.alphas))) != self.alphas
            or not set(self.alphas).issubset(self.trial.study.alphas)
        ):
            raise ValueError("Sampling must match the original experiment.")


class RadialHamiltonian(nn.Module):
    """Dimensionless H = |p|^2/2 + V_theta(|q|), with mu_gravity = 1."""

    known_kinetic = True

    def __init__(self, width: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(1, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, 1, bias=False),
        ).double()

    def forward(self, state: Tensor) -> Tensor:
        if state.ndim == 0 or state.shape[-1] != 4:
            raise ValueError("Expected (qx, qy, px, py).")
        radius = state[..., :2].norm(dim=-1, keepdim=True)
        kinetic = state[..., 2:].square().sum(-1) / 2
        return kinetic + self.layers(radius).squeeze(-1)

    def vector_field(self, state: Tensor) -> Tensor:
        if state.ndim == 0 or state.shape[-1] != 4:
            raise ValueError("Expected (qx, qy, px, py).")
        q = state[..., :2]
        radius = q.norm(dim=-1, keepdim=True)
        if (radius <= 0).any():
            raise ValueError("The relative radius must be positive.")
        first, second, last = self.layers[::2]
        y = first(radius).tanh()
        z = second(y).tanh()
        back = (1 - z * z) * last.weight[0]
        gradient = ((back @ second.weight) * (1 - y * y)) @ first.weight
        # Chain rule and Hamilton equations (Greydanus et al. 2019, eq. 1-2):
        # dq/dt = p, dp/dt = -V'(r) q/r. Thus q cross dp/dt = 0.
        return torch.cat((state[..., 2:], -gradient * q / radius), dim=-1)


class DirectMLP(nn.Module):
    """Ordinary MLP taking (q,p) and directly predicting (dq/dt,dp/dt)."""

    known_kinetic = False

    def __init__(self, width: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(4, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, 4),
        ).double()

    def forward(self, state: Tensor) -> Tensor:
        if state.ndim == 0 or state.shape[-1] != 4:
            raise ValueError("Expected (qx, qy, px, py).")
        return self.layers(state)

    def vector_field(self, state: Tensor) -> Tensor:
        return self(state)


class EvaluationField:
    def __init__(self, model: RadialHamiltonian | DirectMLP) -> None:
        self.model = model.requires_grad_(False).eval()
        self.known_kinetic = model.known_kinetic

    def __call__(self, x: Tensor) -> Tensor:
        return self.model.vector_field(x)


def predict(
    model: RadialHamiltonian | DirectMLP, state: Tensor, differentiable: bool
) -> Tensor:
    with torch.set_grad_enabled(differentiable):
        return model.vector_field(state)


def run_one(job: tuple[Path, Comparison, str, float, int]) -> None:
    root, cfg, kind, alpha, seed = job
    c = cfg.trial.study
    torch.set_num_threads(1)
    start = time.monotonic()
    name = f"{kind}-a{alpha:g}-{seed}"
    checkpoint = root / (name + ".pt")
    target = checkpoint.with_suffix(".csv")
    if target.exists() and checkpoint.exists():
        return
    cls = {"radial": RadialHamiltonian, "mlp": DirectMLP}[kind]
    if not checkpoint.exists():
        sets = split_orbits(c)
        train = np.concatenate(
            [
                sample_power(o, cfg.trial.points, alpha, c.quadrature)
                for o in sets["train"]
            ]
        )
        validation = np.concatenate(
            [
                sample_orbit(o, c.design.validation_points, "angle")
                for o in sets["validation"]
            ]
        )
        models, history = fit_models(
            train,
            {"angle": validation},
            c.training,
            seed,
            lambda: cls(c.training.width),
            predict,
        )
        tmp = checkpoint.with_suffix(".tmp")
        torch.save(
            {"angle": models["angle"].state_dict(), "history": history}, tmp
        )
        tmp.replace(checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = cls(c.training.width)
    model.load_state_dict(state["angle"])
    inputs = reference_inputs(fresh(cfg.trial), c)
    field = EvaluationField(model)
    frame = pd.DataFrame(
        diagnose(field, c, seed == c.training.seeds[0], inputs)
    )
    if kind == "radial" and frame.transverse_all.max() > 1e-12:
        raise ValueError("The radial model must preserve central symmetry.")
    frame = frame.assign(
        kind=kind,
        alpha=alpha,
        seed=seed,
        weighted=False,
        orbit=[o.identifier for o in inputs[0]],
        band=[o.band for o in inputs[0]],
        update=min(state["history"], key=lambda row: row["validation_mse"])[
            "update"
        ],
    )
    tmp = target.with_suffix(".part")
    frame.to_csv(tmp, index=False)
    tmp.replace(target)
    print(name, round(time.monotonic() - start, 1), "s", flush=True)


def summarize(output: Path, cfg: Comparison) -> None:
    data = pd.read_csv(output / "metrics.csv")
    keys = ["kind", "alpha", "band"]
    cols = [
        "acc_peri",
        "acc_all",
        "pos_full",
        "phase_deg",
        "period",
        "radial_apo",
        "transverse_apo",
        "energy_error",
        "momentum_error",
    ]
    summary = (
        data.groupby(keys + ["seed"])[cols].median().groupby(level=keys).mean()
    )
    events = data.groupby(keys).agg(
        count=("orbit", "size"),
        no_turn=("no_turn", "sum"),
        unbound=("unbound", "sum"),
        fail=("pos_full", lambda x: (x > 1).sum()),
        step_difference=("step_difference", "max"),
    )
    summary.join(events).reset_index().to_csv(
        output / "summary.csv", index=False
    )
    rows = []
    for (band, alpha), frame in data.groupby(["band", "alpha"]):
        for kind, other in (
            ("radial", "potential"),
            ("full", "mlp"),
            ("potential", "mlp"),
        ):
            for metric in ("acc_peri", "pos_full"):
                effect = paired(
                    frame[frame.kind == kind],
                    frame[frame.kind == other],
                    metric,
                    cfg.trial.study,
                )
                rows.append(
                    dict(
                        band=band,
                        alpha=alpha,
                        kind=kind,
                        reference=other,
                        metric=metric,
                        **effect,
                    )
                )
    for (band, kind), frame in data.groupby(["band", "kind"]):
        for alpha in cfg.alphas[1:]:
            for metric in ("acc_peri", "pos_full"):
                effect = paired(
                    frame[frame.alpha == alpha],
                    frame[frame.alpha == cfg.alphas[0]],
                    metric,
                    cfg.trial.study,
                )
                rows.append(
                    dict(
                        band=band,
                        alpha=alpha,
                        kind=kind,
                        reference=f"alpha={cfg.alphas[0]:g}",
                        metric=metric,
                        **effect,
                    )
                )
    pd.DataFrame(rows).to_csv(output / "comparisons.csv", index=False)
    effects = []
    for band, frame in data.groupby("band"):
        for alpha in cfg.alphas[1:]:
            parts = [
                frame[(frame.kind == kind) & (frame.alpha == a)]
                for kind in ("potential", "radial")
                for a in (alpha, cfg.alphas[0])
            ]
            effect, low, high = interaction(parts, "pos_full", cfg.trial)
            effects.append(
                dict(
                    band=band,
                    alpha=alpha,
                    effect=effect,
                    lower=low,
                    upper=high,
                )
            )
    pd.DataFrame(effects).to_csv(output / "interactions.csv", index=False)


def archive_training(root: Path, output: Path, cfg: Comparison) -> None:
    rows = []
    for kind in ("mlp", "radial"):
        for alpha in cfg.alphas:
            for seed in cfg.trial.study.training.seeds:
                state = torch.load(
                    root / f"{kind}-a{alpha:g}-{seed}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                rows.extend(
                    dict(kind=kind, alpha=alpha, seed=seed, **row)
                    for row in state["history"]
                )
    pd.DataFrame(rows).to_csv(output / "training.csv", index=False)


def generate(
    root: Path, output: Path, workers: int, cfg: Comparison = Comparison()
) -> None:
    root.mkdir(exist_ok=True, parents=True)
    settings = root / "settings.json"
    text = json.dumps(asdict(cfg), indent=2)
    if settings.exists() and settings.read_text() != text:
        raise ValueError("Select an empty cache for changed settings.")
    settings.write_text(text)
    jobs = [
        (root, cfg, kind, alpha, seed)
        for kind in ("mlp", "radial")
        for alpha in cfg.alphas
        for seed in cfg.trial.study.training.seeds
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run_one, jobs))
    new = pd.concat(
        [
            pd.read_csv(root / f"{kind}-a{alpha:g}-{seed}.csv")
            for _, _, kind, alpha, seed in jobs
        ]
    )
    original = pd.read_csv(output.parent / "physics/metrics.csv").query(
        "not weighted and alpha in @cfg.alphas"
    )
    data = pd.concat([original, new], ignore_index=True)
    key = ["kind", "alpha", "seed", "orbit"]
    expected = pd.MultiIndex.from_product(
        [
            ("full", "potential", "radial", "mlp"),
            cfg.alphas,
            cfg.trial.study.training.seeds,
            [o.identifier for o in fresh(cfg.trial)],
        ],
        names=key,
    )
    actual = pd.MultiIndex.from_frame(data[key])
    if (
        not actual.is_unique
        or len(actual) != len(expected)
        or not actual.isin(expected).all()
    ):
        raise ValueError("Incomplete architecture comparisons.")
    output.mkdir(exist_ok=True, parents=True)
    data.to_csv(output / "metrics.csv", index=False, float_format="%.11g")
    (output / "settings.json").write_text(text + "\n")
    archive_training(root, output, cfg)
    summarize(output, cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, default=Path(".study-cache/architectures")
    )
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    generate(args.cache, Path("results/architectures"), args.workers)
