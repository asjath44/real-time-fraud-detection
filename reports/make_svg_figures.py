"""Regenerate SVG figures (make_figures.py writes PNG + SVG together)."""
import runpy
from pathlib import Path
if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("make_figures.py")),
                   run_name="__main__")
