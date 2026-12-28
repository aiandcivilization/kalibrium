"""Upstream Cautious Optimizers (C-Optim) copied from ``kyleliang919/C-Optim`` (MIT).

Source:
    https://github.com/kyleliang919/C-Optim (commit ``a506ee3``, 2025-09-26)
"""

from __future__ import annotations

from kalibrium.vendor.c_optim.c_adamw import AdamW as CAdamW

__all__ = ["CAdamW"]
