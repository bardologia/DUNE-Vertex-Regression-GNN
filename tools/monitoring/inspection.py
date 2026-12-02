"""Parameter-count inspection and Markdown summary reporting for PyTorch models."""

from __future__ import annotations

from pathlib import Path

import torch.nn as nn

from tools.monitoring.logger  import Logger
from tools.reporting.markdown import MarkdownDoc, MarkdownTable


class ModelSummary:
    """Tabulates per-layer parameter counts and exports Markdown model summaries."""

    def __init__(self, logger: Logger, model: nn.Module) -> None:
        """Initialize the model summary inspector for a PyTorch module.

        Args:
            logger : Logger receiving section headings and output-path notices.
            model  : PyTorch module whose parameterized submodules are inspected.
        """
        self.logger       = logger
        self.model        = model
        self.rows         : list[tuple[str, str, int]] = []
        self.total_params : int                        = 0

    def count_parameters(self, module: nn.Module) -> int:
        """Return the total number of scalar parameters owned by module."""
        return sum(parameter.numel() for parameter in module.parameters())

    def to_markdown(self, title: str = "Model Summary") -> str:
        """Render collected layer parameter rows into a Markdown document string."""
        table = MarkdownTable(["Layer", "Type", "Parameters"], align=["left", "left", "right"])
        for name, module_type, parameters in self.rows:
            table.add_row(name, module_type, f"{parameters:,}")

        document = MarkdownDoc(title)
        document.table(table)
        document.paragraph(f"Total Parameters: {self.total_params:,}")
        return document.render()

    def save_markdown(self, path: str | Path, title: str = "Model Summary") -> None:
        """Write the rendered Markdown summary to path and log its destination."""
        Path(path).write_text(self.to_markdown(title=title), encoding="utf-8")
        self.logger.subsection(f"Model summary saved to {path}")

    def run(self) -> None:
        """Populate per-submodule parameter rows and total parameter count."""
        self.logger.section("[Model Summary]")
        self.total_params = self.count_parameters(self.model)

        for name, module in self.model.named_modules():
            if not name:
                continue

            parameters = sum(parameter.numel() for parameter in module.parameters(recurse=False))
            if parameters == 0:
                continue

            self.rows.append((name, module.__class__.__name__, parameters))
