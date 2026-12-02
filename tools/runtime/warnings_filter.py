"""Targeted warning filters suppressing known noisy third-party deprecations."""

from __future__ import annotations

import warnings
from dataclasses import dataclass


@dataclass(frozen=True)
class WarningPatterns:
    """Regex-and-category pairs for known third-party warnings silenced at startup."""

    ignored : tuple[tuple[str, type[Warning]], ...] = (
        (r".*pynvml package is deprecated.*", FutureWarning),
        (r".*can be accelerated via the 'torch-scatter' package.*", UserWarning),
    )


class ThirdPartyWarnings:
    """Applies configured third-party warning filters."""

    @staticmethod
    def silence() -> None:
        """Register ignore filters for every entry in WarningPatterns.ignored."""
        for message, category in WarningPatterns.ignored:
            warnings.filterwarnings("ignore", message=message, category=category)
