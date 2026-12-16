"""Run the experiment and build the coursework PDF in one command."""

import argparse
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .config import OrbitDesign
from .experiment import run
from .report_plots import (
    plot_field_comparison,
    plot_training,
    plot_trajectory_example,
)
from .report_data import write_report_data
from .study import Study, train
from .measure import evaluate, collect
from .study_report import update_report
from .physics import Trial, train_physics
from .physics_eval import measure_physics
from .physics_report import report_physics
from .windows import ArcStudy, train_arcs
from .window_eval import collect_arcs
from .window_report import report_arcs


def build_pdf(report: Path, pdflatex: str, font_maps: list[str]) -> None:
    if any(not re.fullmatch(r"[\w.-]+\.map", name) for name in font_maps):
        raise ValueError("Font maps must be simple names ending with .map.")
    source = "report.tex"
    if font_maps:
        source = (
            "".join(rf"\pdfmapfile{{+{name}}}" for name in font_maps)
            + r"\input{report.tex}"
        )
    with TemporaryDirectory(prefix="hnn-tex-") as directory:
        command = [
            pdflatex,
            "-interaction=nonstopmode",
            "-halt-on-error",
            "-jobname=report",
            f"-output-directory={directory}",
            source,
        ]
        for _ in range(4):
            result = subprocess.run(
                command, cwd=report, capture_output=True, check=False
            )
            if result.returncode:
                tail = (result.stdout + result.stderr).decode(
                    "utf-8", errors="replace"
                )
                raise RuntimeError("\n".join(tail.splitlines()[-24:]))
        log = (Path(directory) / "report.log").read_text(
            encoding="utf-8", errors="replace"
        )
        if any(
            s in log
            for s in (
                "There were undefined references",
                "There were undefined citations",
                "Missing character:",
            )
        ):
            raise RuntimeError("The PDF contains undefined references.")
        shutil.copyfile(
            Path(directory) / "report.pdf", report / "coursework.pdf"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdflatex", default="pdflatex")
    parser.add_argument("--font-map", action="append", default=[])
    parser.add_argument("--reuse-results", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cache", type=Path, default=Path(".study-cache"))
    args = parser.parse_args()
    engine = shutil.which(args.pdflatex)
    if engine is None:
        parser.error(
            "pdflatex was not found. See the TeX requirements in README.md."
        )
    root = Path(__file__).resolve().parents[1]
    report = root / "report"
    results = root / "results"
    figures = report / "figures"
    if not args.reuse_results:
        run(results, figures, pilot=False)
        cfg = Study()
        train(args.cache, cfg, args.workers)
        evaluate(args.cache, cfg, args.workers)
        collect(args.cache, results / "extended", cfg)
        trial = Trial(study=cfg)
        train_physics(args.cache, trial, args.workers)
        measure_physics(args.cache, results / "physics", trial, args.workers)
        arcs = ArcStudy(trial=trial)
        train_arcs(args.cache, arcs, args.workers)
        collect_arcs(args.cache, results / "windows", arcs, args.workers)
    plot_field_comparison(
        pd.read_csv(results / "metrics.csv"), OrbitDesign(), figures
    )
    plot_training(pd.read_csv(results / "training.csv"), figures)
    plot_trajectory_example(
        pd.read_csv(results / "example_trajectory.csv"), figures
    )
    write_report_data(results, report / "generated")
    update_report(root)
    report_physics(root)
    report_arcs(root)
    build_pdf(report, engine, args.font_map)
    print(f"PDF: {report / 'coursework.pdf'}")


if __name__ == "__main__":
    main()
