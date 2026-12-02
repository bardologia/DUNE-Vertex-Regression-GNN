"""Markdown scalar formatting, aligned table rendering, and document assembly."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib         import Path

from configuration.tools import MarkdownSettings


class ScalarFormatter:
    """Formats scalar and sequence values into compact Markdown table cells."""

    @staticmethod
    def format_scalar(value: object, precision: int = MarkdownSettings.precision, adaptive: bool = False, empty: str = MarkdownSettings.empty_cell) -> str:
        """Render a scalar, None, or sequence value into a display string.

        Args:
            value     : Value to format for table or prose display.
            precision : Significant digits used for standard float formatting.
            adaptive  : Whether extreme magnitudes switch to scientific notation.
            empty     : Placeholder string returned when value is None.

        Returns:
            Formatted cell string.
        """
        if value is None:
            return empty

        if isinstance(value, float):
            if adaptive and (abs(value) >= MarkdownSettings.adaptive_upper or 0 < abs(value) < MarkdownSettings.adaptive_lower):
                return f"{value:.4e}"
            return f"{value:.{precision}g}"

        if isinstance(value, (list, tuple)):
            return ", ".join(str(item) for item in value)

        return str(value)


class MarkdownTable:
    """Builder for pipe-delimited GitHub-Flavored Markdown tables with column alignment."""

    def __init__(self, columns: Sequence[object], align: Sequence[str] | None = None) -> None:
        """Initialize the table header labels and per-column alignment rules.

        Args:
            columns : Sequence of column header labels.
            align   : Optional per-column alignments ('left', 'right', or 'center').
        """
        self.columns : list[str]       = [str(column) for column in columns]
        self.align   : list[str]       = list(align) if align is not None else ["left"] * len(self.columns)
        self.rows    : list[list[str]] = []

    def add_row(self, *cells: object) -> MarkdownTable:
        """Append one row, padding missing trailing cells with the empty-cell placeholder.

        Args:
            cells : Positional cell values corresponding to self.columns.

        Returns:
            Self for fluent chaining.

        Raises:
            ValueError : If more cells are supplied than declared columns.
        """
        if len(cells) > len(self.columns):
            raise ValueError(f"Row has {len(cells)} cells but the table declares {len(self.columns)} column(s): {self.columns}.")

        padded = list(cells) + [None] * (len(self.columns) - len(cells))
        self.rows.append([MarkdownSettings.empty_cell if cell is None else str(cell) for cell in padded])
        return self

    def add_rows(self, rows: Iterable[Sequence[object]]) -> MarkdownTable:
        """Append every row from an iterable of cell sequences and return self."""
        for row in rows:
            self.add_row(*row)
        return self

    def is_empty(self) -> bool:
        """Return whether zero data rows have been added."""
        return not self.rows

    def _widths(self) -> list[int]:
        """Compute padded character widths across headers and all data rows."""
        widths = [max(MarkdownSettings.min_rule_width, len(column)) for column in self.columns]
        for row in self.rows:
            widths = [max(width, len(cell)) for width, cell in zip(widths, row)]
        return widths

    def _separator(self, width: int, align: str) -> str:
        """Render the header divider rule for one column of the given width and alignment."""
        if align == "right":
            return "-" * (width - 1) + ":"
        if align == "center":
            return ":" + "-" * (width - 2) + ":"
        return "-" * width

    def _aligned(self, cell: str, width: int, align: str) -> str:
        """Pad cell text to width according to its column alignment."""
        if align == "right":
            return f"{cell:>{width}}"
        if align == "center":
            return f"{cell:^{width}}"
        return f"{cell:<{width}}"

    def _row_line(self, cells: Sequence[str], widths: Sequence[int]) -> str:
        """Format a single pipe-delimited table row."""
        body = " | ".join(self._aligned(cell, width, align) for cell, width, align in zip(cells, widths, self.align))
        return f"| {body} |"

    def render(self) -> list[str]:
        """Render the complete header, separator, and body rows as Markdown lines."""
        widths    = self._widths()
        separator = "| " + " | ".join(self._separator(width, align) for width, align in zip(widths, self.align)) + " |"

        lines  = [self._row_line(self.columns, widths), separator]
        lines += [self._row_line(row, widths) for row in self.rows]
        return lines


class MarkdownDoc:
    """Fluent builder for structured Markdown reports with headings, tables, and figures."""

    def __init__(self, title: str | None = None) -> None:
        """Initialize an empty document, optionally starting with a level-1 title."""
        self.lines : list[str] = []
        if title is not None:
            self.heading(title, level=1)

    def heading(self, text: str, level: int = 1) -> MarkdownDoc:
        """Append an ATX heading at the requested level and return self."""
        if self.lines:
            self.lines.append("")
        self.lines.append(f"{'#' * level} {text}")
        self.lines.append("")
        return self

    def paragraph(self, text: str) -> MarkdownDoc:
        """Append a paragraph followed by a blank line and return self."""
        self.lines.append(str(text))
        self.lines.append("")
        return self

    def raw(self, text: str) -> MarkdownDoc:
        """Append an unmodified line without a trailing blank line and return self."""
        self.lines.append(str(text))
        return self

    def blank(self) -> MarkdownDoc:
        """Append an empty line and return self."""
        self.lines.append("")
        return self

    def bold_kv(self, key: str, value: object) -> MarkdownDoc:
        """Append a bold key with an inline-code value and return self."""
        self.lines.append(f"**{key}:** `{value}`")
        return self

    def table(self, table: MarkdownTable) -> MarkdownDoc:
        """Append a rendered MarkdownTable followed by a blank line and return self."""
        self.lines.extend(table.render())
        self.lines.append("")
        return self

    def kv_table(self, items: Mapping[str, object] | Iterable[tuple[object, object]], header: Sequence[str] = ("Key", "Value"), code_keys: bool = True) -> MarkdownDoc:
        """Build and append a two-column key-value table from a mapping or pair iterable."""
        table = MarkdownTable(header)
        pairs = items.items() if isinstance(items, Mapping) else items

        for key, value in pairs:
            rendered_key = f"`{key}`" if code_keys else str(key)
            table.add_row(rendered_key, value)

        return self.table(table)

    def image(self, alt: str, path: str | Path) -> MarkdownDoc:
        """Append a Markdown image reference followed by a blank line and return self."""
        self.lines.append(f"![{alt}]({path})")
        self.lines.append("")
        return self

    def render(self) -> str:
        """Join all accumulated document lines into a single trailing-newline string."""
        return "\n".join(self.lines).rstrip() + "\n"

    def save(self, path: str | Path) -> Path:
        """Write the rendered Markdown document to path, creating parent directories as needed."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(self.render(), encoding="utf-8")
        return destination
