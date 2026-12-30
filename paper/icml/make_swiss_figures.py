#!/usr/bin/env python3
"""Rebuild all 10 locked Swiss ICML vector PDFs directly into paper/icml/figures/.

Usage:
  python paper/icml/make_swiss_figures.py
  python paper/icml/make_swiss_figures.py --poster   # also export 600-DPI PNGs to paper/icml/out/poster/
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = Path(__file__).resolve().parent / "make_swiss_figures"
FIG_DIR = Path(__file__).resolve().parent / "figures"

# (script inside make_swiss_figures/, source PDF written by script, final PDF in paper/icml/figures/)
MANIFEST = [
    ("g1_method.py",         "paper/figures_v2/round8/r8_g1_swiss.pdf",           "fig_method.pdf"),
    ("g2_ladder.py",         "paper/figures_v2/round11/r11_g2_icml.pdf",          "fig1_ladder.pdf"),
    ("g3_mechanism.py",      "paper/figures_v2/round19/r19_g3_swiss.pdf",         "fig2_mechanism.pdf"),
    ("g4_curves.py",         "paper/figures_v2/round24/r24_g4_swiss.pdf",         "fig3_curves.pdf"),
    ("g4b_gap_appendix.py",  "paper/figures_v2/round23/r23_g4_appendix_gap.pdf",  "gap_over_training.pdf"),
    ("g5_carry_deadzone.py", "paper/figures_v2/round29/r29_g5_swiss.pdf",         "fig_carry_deadzone.pdf"),
    ("g6_rl_08b.py",         "paper/figures_v2/round34/r34_g6_swiss.pdf",         "fig4_rl.pdf"),
    ("g7_rl_4b.py",          "paper/figures_v2/round35/r35_g7_swiss.pdf",         "fig5_rl4b.pdf"),
    ("g8_t4_memory_speed.py","paper/figures_v2/round36/r36_g8_swiss.pdf",         "fig_t4_memory_speed.pdf"),
    ("g9_state_bytes.py",    "paper/figures_v2/round37/r37_g9_swiss.pdf",         "fig_state_bytes.pdf"),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Rebuild all locked Swiss ICML vector figures.")
    parser.add_argument("--poster", action="store_true", help="Also render 600-DPI PNGs via pdftoppm.")
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    poster_dir = Path(__file__).resolve().parent / "out" / "poster"
    if args.poster:
        poster_dir.mkdir(parents=True, exist_ok=True)

    for script_name, built_rel, final_name in MANIFEST:
        script_path = SCRIPTS_DIR / script_name
        print(f"Building {final_name} via {script_name} ...")
        subprocess.run([sys.executable, str(script_path)], cwd=str(ROOT), check=True)
        src_pdf = ROOT / built_rel
        dst_pdf = FIG_DIR / final_name
        shutil.copy2(src_pdf, dst_pdf)
        if args.poster:
            stem = poster_dir / dst_pdf.stem
            subprocess.run(
                ["pdftoppm", "-png", "-r", "600", "-singlefile", str(dst_pdf), str(stem)],
                check=True,
            )

    print(f"Done — {len(MANIFEST)} verified 1:1 Swiss PDFs written to {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
