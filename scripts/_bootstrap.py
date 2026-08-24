"""Run an installed-source module from a release checkout."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


def run(module_name: str) -> None:
    src = Path(__file__).resolve().parents[1] / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    runpy.run_module(module_name, run_name="__main__")
