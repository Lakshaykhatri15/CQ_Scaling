"""Copy figure PDFs from results/figures/ to paper/figures/.

This script ensures paper figures come from the generated results,
never from hand-edited files.

Usage:
    uv run python scripts/copy_figures.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

RESULTS_FIGURES = Path("results/figures")
PAPER_FIGURES = Path("paper/figures")

EXPECTED_FIGURES = [
    "e2_pareto.pdf",
    "e3_advantage_vs_delay.pdf",
    "e6_ablation.pdf",
    "example_timeseries.pdf",
]


def main() -> None:
    PAPER_FIGURES.mkdir(parents=True, exist_ok=True)

    if not RESULTS_FIGURES.exists():
        print(f"WARNING: {RESULTS_FIGURES} does not exist. Run experiments first.")
        print("Creating placeholder .gitkeep in paper/figures/")
        (PAPER_FIGURES / ".gitkeep").touch()
        return

    copied = 0
    for fig_name in EXPECTED_FIGURES:
        src = RESULTS_FIGURES / fig_name
        dst = PAPER_FIGURES / fig_name
        if src.exists():
            shutil.copy2(src, dst)
            print(f"  Copied {fig_name}")
            copied += 1
        else:
            print(f"  MISSING: {fig_name}")

    for extra in RESULTS_FIGURES.glob("*.pdf"):
        if extra.name not in EXPECTED_FIGURES:
            dst = PAPER_FIGURES / extra.name
            shutil.copy2(extra, dst)
            print(f"  Copied (extra): {extra.name}")
            copied += 1

    print(f"\nCopied {copied} figures to {PAPER_FIGURES}")


if __name__ == "__main__":
    main()
