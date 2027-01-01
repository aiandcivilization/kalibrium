"""Editorial matplotlib charts, ML diagnostic plots, and galleries.

Submodules are imported lazily so core ``kalibrium`` stays usable without
the optional ``plots`` extra (``matplotlib``).
"""

from __future__ import annotations

import importlib
from types import ModuleType

__all__ = [
    "plot_style",
    "plots",
    "plots_gallery",
    "plots_ml",
    "plots_ml_gallery",
    "plots_pipeline",
]


def __getattr__(name: str) -> ModuleType:
    """Lazily import visualization submodules on first attribute access."""
    if name in __all__:
        return importlib.import_module(f"kalibrium.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
