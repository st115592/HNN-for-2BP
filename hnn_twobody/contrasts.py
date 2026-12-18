"""Crossed paired resampling, with a shared training draw across bands."""

from pathlib import Path
import numpy as np
import pandas as pd

from .study import Study


def contrasts(data: pd.DataFrame, metric: str, study: Study) -> pd.DataFrame:
    """Owen (2007), pigeonhole bootstrap adapted to mean of medians."""
    rng = np.random.default_rng(study.random_seed)
    n = len(study.training.seeds)
    seeds = rng.integers(n, size=(study.bootstrap, n, 1))
    rows = []

    def record(
        band: str, alpha: float, est: np.ndarray, boot: np.ndarray
    ) -> None:
        low, high = np.quantile(boot, [0.025, 0.975])
        rows.append(
            dict(
                metric=metric,
                band=band,
                alpha=alpha,
                effect=est.mean(),
                lower=low,
                upper=high,
                increased=(est > 0).sum(),
                decreased=(est < 0).sum(),
            )
        )

    groups = {}
    for band, frame in data.groupby("band"):
        grid = frame.pivot(
            index=["alpha", "seed"], columns="orbit", values=metric
        )
        if (
            not grid.index.equals(
                pd.MultiIndex.from_product(
                    [study.alphas, sorted(study.training.seeds)]
                )
            )
            or grid.isna().any().any()
        ):
            raise ValueError("Incomplete paired design")
        m = grid.shape[1]
        ids = rng.integers(m, size=(study.bootstrap, 1, m))
        values = grid.to_numpy().reshape(len(study.alphas), n, m)
        baseline = values[0]
        med = np.median(baseline, axis=1)
        ref = np.median(baseline[seeds, ids], axis=2).mean(1)
        groups[band] = {}
        for alpha, x in zip(study.alphas[1:], values[1:]):
            effect = np.median(x, axis=1) - med
            draw = np.median(x[seeds, ids], axis=2).mean(1) - ref
            record(str(band), alpha, effect, draw)
            groups[band][alpha] = (effect, draw)
    for i in groups:
        for j in groups:
            if i > j:
                for a, (est, boot) in groups[i].items():
                    other, draws = groups[j][a]
                    record(f"{i}-{j}", a, est - other, boot - draws)
    return pd.DataFrame(rows)


def summarize(results: Path) -> None:
    out = results / "probes"
    d = pd.read_csv(results / "physics/metrics.csv").query(
        "kind=='potential' and not weighted"
    )
    frames = [
        contrasts(d, key, Study())
        for key in (
            "pos_full",
            "acc_peri",
            "period",
            "phase_deg",
            "timing",
            "shape",
        )
    ]
    if (out / "masks.csv").exists():
        data = pd.read_csv(out / "masks.csv")
        for mode, group in data.groupby("mode"):
            if mode != "full":
                frames.append(
                    contrasts(group, "pos_full", Study()).assign(metric=mode)
                )
        by_seed = data.groupby(["mode", "band", "alpha", "seed"]).median(
            numeric_only=True
        )
        by_seed.groupby(level=[0, 1, 2]).mean().drop(
            columns=["step_difference"]
        ).to_csv(out / "summary.csv", float_format="%.10g")
    if (out / "linear.csv").exists() and (out / "masks.csv").exists():
        signed = (
            pd.read_csv(out / "linear.csv")
            .query("steps==512")
            .merge(
                data.query("mode=='full'"),
                on=["alpha", "seed", "orbit", "band"],
                validate="one_to_one",
            )
        )
        signed["residual"] = signed.linear - signed.period_signed
        signed["without_apo_r"] = signed.linear - signed.apo_r
        signed["opposite"] = signed.period_signed * signed.end_deg < 0
        signed["apo"] = signed.apo_r + signed.apo_t
        signed["peri"] = signed.peri_r + signed.peri_t
        signed["rest"] = signed.rest_r + signed.rest_t
        cols = [
            "peri_r",
            "peri_t",
            "apo_r",
            "apo_t",
            "rest_r",
            "rest_t",
            "linear",
            "residual",
            "without_apo_r",
            "apo",
            "peri",
            "rest",
        ]
        signed[cols] = signed[cols].abs()
        for key in ["apo_r", "apo_t", "without_apo_r", "linear"]:
            frames.append(contrasts(signed, key, Study()))
        grouped = signed.groupby(["band", "alpha", "seed"])[cols].median()
        grouped.groupby(level=[0, 1]).mean().to_csv(
            out / "response.csv", float_format="%.10g"
        )
        signed.groupby(["band", "alpha"]).opposite.sum().to_csv(
            out / "signs.csv"
        )
    if (out / "corrected.csv").exists():
        from dataclasses import replace

        check = pd.read_csv(out / "corrected.csv")
        from .physics_stats import interaction
        from .physics import Trial

        source = data.query("mode=='full'")
        effects = []
        for band in sorted(check.band.unique()):
            parts = [
                d[(d.band == band) & (d.alpha == a)]
                for d in (source, check)
                for a in (3.0, 0.0)
            ]
            effect, low, high = interaction(parts, "pos_full", Trial())
            effects.append(
                dict(band=band, effect=effect, lower=low, upper=high)
            )
        pd.DataFrame(effects).to_csv(out / "gap.csv", index=False)
        cfg = replace(Study(), alphas=(0.0, 3.0))
        for key in ["pos_full", "period", "phase_deg"]:
            frames.append(
                contrasts(check, key, cfg).assign(metric="corrected_" + key)
            )
        check.groupby(["alpha", "band", "seed"])[
            ["pos_full", "period", "phase_deg"]
        ].median().groupby(level=[0, 1]).mean().to_csv(
            out / "check.csv", float_format="%.10g"
        )
    if (out / "additional.csv").exists():
        from .physics_stats import interaction
        from .physics import Trial

        extra = pd.read_csv(out / "additional.csv")
        parts = [
            extra[(extra["mode"] == mode) & (extra.alpha == alpha)]
            for mode in ("full", "corrected")
            for alpha in (3.0, 0.0)
        ]
        effect, low, high = interaction(parts, "pos_full", Trial())
        pd.DataFrame([dict(effect=effect, lower=low, upper=high)]).to_csv(
            out / "additional_gap.csv", index=False, float_format="%.10g"
        )
        extra.groupby(["mode", "alpha", "seed"])[
            ["pos_full", "period", "phase_deg"]
        ].median().groupby(level=[0, 1]).mean().to_csv(
            out / "additional_summary.csv", float_format="%.10g"
        )
    pd.concat(frames).to_csv(
        out / "contrasts.csv", index=False, float_format="%.10g"
    )


if __name__ == "__main__":
    summarize(Path("results"))
