"""Run the shared evaluation entry point with this experiment's config."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

CONFIG = Path(__file__).with_name("config.yaml")


def main() -> None:
    """Delegate to ``src/evaluate.py`` with the experiment config."""
    project_root = CONFIG.parents[2]
    sys.argv = [
        sys.argv[0],
        "--config",
        str(CONFIG),
        "--experiment",
        CONFIG.parent.name,
        *sys.argv[1:],
    ]
    runpy.run_path(str(project_root / "src" / "evaluate.py"), run_name="__main__")


if __name__ == "__main__":
    main()
