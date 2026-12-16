"""Fresh, matched orbits for both architectures and the weight control."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from .kepler import Orbit, FloatArray, make_orbits
from .measure import FrozenField, diagnose, reference_inputs
from .model import HamiltonianNetwork
from .physics import Run, Trial, designs


def fresh(cfg: Trial) -> list[Orbit]:
    c = cfg.study
    n = c.design.test_count + c.selection + c.final + cfg.independent
    start = n - cfg.independent
    return make_orbits(replace(c.design, test_count=n))["test"][start:]


@lru_cache(maxsize=1)
def inputs(cfg: Trial) -> tuple[list[Orbit], FloatArray, torch.Tensor]:
    return reference_inputs(fresh(cfg), cfg.study)


def path_for(root: Path, cfg: Trial, r: Run) -> Path:
    return root / "physics" / r.path(root, cfg).with_suffix(".csv").name


def assess(job: tuple[Path, Trial, Run]) -> None:
    root, cfg, r = job
    torch.set_num_threads(1)
    net = HamiltonianNetwork(cfg.study.training.width, r.kind == "potential")
    state = torch.load(
        r.path(root, cfg), map_location="cpu", weights_only=True
    )
    net.load_state_dict(state["angle"])
    field = FrozenField(net.eval())
    ref = inputs(cfg)
    metrics = diagnose(
        field, cfg.study, r.seed == cfg.study.training.seeds[0], ref
    )
    df = pd.DataFrame(metrics)
    df["orbit"] = [o.identifier for o in ref[0]]
    df["band"] = [o.band for o in ref[0]]
    df["update"] = min(state["history"], key=lambda v: v["validation_mse"])[
        "update"
    ]
    target = path_for(root, cfg, r)
    tmp = target.with_suffix(".part")
    df.assign(**asdict(r)).to_csv(tmp, index=False)
    tmp.replace(target)
    print(target.name, flush=True)


def map_values(root: Path, cfg: Trial) -> dict[str, np.ndarray]:
    """First preassigned initialization on the uniform angle grid."""
    run = Run("potential", 2, False, cfg.study.training.seeds[0])
    model = HamiltonianNetwork(cfg.study.training.width, True)
    state = torch.load(
        run.path(root, cfg), map_location="cpu", weights_only=True
    )
    model.load_state_dict(state["angle"])
    field = FrozenField(model.eval())
    low, high = cfg.map_radii
    u = np.linspace(-high, high, cfg.map_nodes)
    x, y = np.meshgrid(u, u)
    r = np.hypot(x, y)
    keep = (r >= low) & (r <= high)
    q = np.stack((x, y), axis=-1)[keep]
    z = torch.from_numpy(np.column_stack((q, np.zeros_like(q))))
    # Fix the arbitrary constant by matching the reference at (1,0).
    anchor = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=z.dtype)
    potential = (model(z) - model(anchor) - 1).numpy()
    force = field(z).numpy()[:, 2:]
    radius = r[keep]
    ray = q / radius[:, None]
    radial = np.sum(force * ray, axis=1) * radius**2 + 1
    transverse = (
        ray[:, 0] * force[:, 1] - ray[:, 1] * force[:, 0]
    ) * radius**2
    return dict(
        x=q[:, 0],
        y=q[:, 1],
        potential=potential,
        radial=radial,
        transverse=transverse,
    )


def measure_physics(
    root: Path, output: Path, cfg: Trial, workers: int, follow: bool = False
) -> None:
    spec = root / "physics/settings.json"
    if json.loads(spec.read_text()) != json.loads(json.dumps(asdict(cfg))):
        raise ValueError("Check physics settings.")
    pending = [r for r in designs(cfg) if not path_for(root, cfg, r).exists()]
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            while pending:
                jobs = [
                    (root, cfg, r)
                    for r in pending
                    if r.path(root, cfg).exists()
                ]
                if jobs:
                    list(pool.map(assess, jobs))
                    pending = [
                        r
                        for r in pending
                        if not path_for(root, cfg, r).exists()
                    ]
                elif follow:
                    time.sleep(3)
                else:
                    raise FileNotFoundError("Incomplete training.")
    frames = []
    histories = []
    for run in designs(cfg):
        frame = pd.read_csv(path_for(root, cfg, run))
        if len(frame) != cfg.independent:
            raise ValueError("Missing orbits.")
        frames.append(frame)
        history = torch.load(
            run.path(root, cfg), map_location="cpu", weights_only=True
        )["history"]
        histories.extend(dict(**asdict(run), **row) for row in history)
    output.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(
        output / "metrics.csv", index=False
    )
    pd.DataFrame(histories).to_csv(output / "training.csv", index=False)
    pd.DataFrame([asdict(o) for o in fresh(cfg)]).to_csv(
        output / "orbits.csv", index=False
    )
    pd.DataFrame(map_values(root, cfg)).to_csv(output / "map.csv", index=False)
    (output / "settings.json").write_text(spec.read_text() + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path(".study-cache"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    measure_physics(
        args.cache, Path("results/physics"), Trial(), args.workers, args.follow
    )
