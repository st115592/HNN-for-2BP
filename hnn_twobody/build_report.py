"""Run the experiment and build the coursework PDF in one command."""

import argparse
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .physics import Trial, train_physics
from .physics_eval import measure_physics
from .physics_stats import analyze_physics
from .study import Study, train
from .attribution import run_probes
from .impulses import generate
from .return_time import generate_return, refine_case
from .correction import generate_check, generate_additional
from .contrasts import summarize
from .probe_plots import draw
from .architecture_study import (
    Comparison,
    generate as generate_architectures,
    summarize as summarize_architectures,
)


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
    out = results / "probes"
    if not args.reuse_results:
        cfg = Study()
        train(args.cache, cfg, args.workers)
        trial = Trial(study=cfg)
        train_physics(args.cache, trial, args.workers)
        measure_physics(args.cache, results / "physics", trial, args.workers)
        analyze_physics(results / "physics", trial)
        run_probes(args.cache, out, args.workers)
        generate(args.cache, out)
        generate_return(args.cache, out)
        refine_case(args.cache, out)
        generate_check(args.cache, out, args.workers)
        generate_additional(args.cache, out, args.workers)
        generate_architectures(
            args.cache / "architectures",
            results / "architectures",
            args.workers,
            Comparison(trial=trial),
        )
    summarize(results)
    summarize_architectures(results / "architectures", Comparison())
    draw(root)
    build_pdf(report, engine, args.font_map)
    print(f"PDF: {report / 'coursework.pdf'}")


if __name__ == "__main__":
    main()
