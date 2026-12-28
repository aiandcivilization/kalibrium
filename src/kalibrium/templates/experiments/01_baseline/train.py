"""Run the shared training entry point with this experiment's config.

Copy this folder to ``experiments/02_<slug>/``, edit ``config.yaml`` and rerun.
The experiment folder stays the unit of reproducibility: config, description and
entry point live together.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

CONFIG = Path(__file__).with_name("config.yaml")


def main() -> None:
    """Delegate to ``src/train.py`` with the experiment config."""
    project_root = CONFIG.parents[2]
    sys.argv = [
        sys.argv[0],
        "--config",
        str(CONFIG),
        "--experiment",
        CONFIG.parent.name,
        *sys.argv[1:],
    ]
    runpy.run_path(str(project_root / "src" / "train.py"), run_name="__main__")


if __name__ == "__main__":
    main()
