"""Rich console and file logging, progress bars, live metric monitor, and null logger."""

from __future__ import annotations

import functools
import logging
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib      import contextmanager
from datetime        import datetime
from pathlib         import Path
from pstats          import Stats
from types           import TracebackType

from rich.console  import Console, RenderableType
from rich.live     import Live
from rich.logging  import RichHandler
from rich.panel    import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.rule     import Rule
from rich.table    import Table
from rich.text     import Text
from rich.theme    import Theme

from configuration.shared     import IoNames, LogSettings, MeasurementUnits
from tools.reporting.markdown import MarkdownDoc, MarkdownTable
from tools.runtime.run_tag    import RunTag


class SharedConsole:
    """Process-wide cached Rich console configured with the canonical theme."""

    @staticmethod
    @functools.cache
    def get() -> Console:
        """Return the singleton themed Rich Console instance."""
        return Console(
            theme          = Theme(dict(LogSettings.console_theme)),
            highlight      = False,
            soft_wrap      = False,
            force_terminal = True,
            color_system   = LogSettings.console_color_system,
            legacy_windows = False,
            no_color       = False,
        )


class LiveMonitor:
    """Context-managed Rich live panel displaying continuously updated scalar metrics."""

    def __init__(self, console: Console, title: str = "Training Monitor", enabled: bool = True) -> None:
        """Initialize the live monitor bound to console.

        Args:
            console : Rich Console used to render live updates.
            title   : Panel header title.
            enabled : Whether live rendering is active on entry.
        """
        self.console = console
        self.title   = title
        self.enabled = bool(enabled)

        self._metrics : dict[str, object] = {}
        self._live    : Live | None       = None

    def __enter__(self) -> LiveMonitor:
        """Start the Rich Live display when enabled and return self."""
        if not self.enabled:
            return self

        self._live = Live(self._render(), console=self.console, refresh_per_second=LogSettings.live_refresh_per_second, transient=False)
        self._live.__enter__()
        return self

    def update(self, **kwargs: object) -> None:
        """Merge metric values and refresh the live panel if active."""
        self._metrics.update(kwargs)
        if self._live is not None:
            self._live.update(self._render())

    def _render(self) -> Panel:
        """Render current sorted metrics into a bordered Rich Panel."""
        table = Table(show_header=True, header_style=LogSettings.heading_style, box=None, expand=False)
        table.add_column("Metric", style="key", no_wrap=True)
        table.add_column("Value", style="value", justify="right")

        for key, value in sorted(self._metrics.items()):
            if isinstance(value, float):
                table.add_row(key, f"{value:.6f}" if abs(value) < LogSettings.live_fixed_point_limit else f"{value:.2f}")
            else:
                table.add_row(key, str(value))

        return Panel(table, title=f"[{LogSettings.heading_style}]{self.title}[/{LogSettings.heading_style}]", border_style=LogSettings.accent_style)

    def __exit__(self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: TracebackType | None) -> bool:
        """Stop the Rich Live display without suppressing exceptions."""
        if self._live is not None:
            self._live.__exit__(exc_type, exc_val, exc_tb)
            self._live = None
        return False


class Logger:
    """Structured terminal and file logger for training, analysis, and utility pipelines."""

    def __init__(self, log_dir: str | Path = IoNames.logs_dir, name: str = IoNames.default_log_name, level: str = LogSettings.level, config: object = None) -> None:
        """Initialize Rich console and optional file handlers and emit the run banner.

        Args:
            log_dir : Directory for the .log file, or empty string for console-only output.
            name    : Logger name and base filename for the log file.
            level   : Minimum severity name from LogSettings.level_names.
            config  : Optional configuration object attached for reference.
        """
        self.log_dir          = str(log_dir)
        self.name             = name
        self.start_time       = datetime.now()
        self.config           = config
        self._section_started : datetime | None            = None
        self._file_handler    : logging.FileHandler | None = None
        self.console          : Console                    = SharedConsole.get()

        log_level = self._configure_logger(level)
        self._attach_console_handler(log_level)
        self._attach_file_handler(log_level)
        self._header(log_level)

    def _configure_logger(self, level: str) -> int:
        """Reset existing handlers on the named stdlib logger and apply the numeric log level."""
        self.logger           = logging.getLogger(self.name)
        self.logger.propagate = False
        if self.logger.hasHandlers():
            for handler in list(self.logger.handlers):
                handler.close()
                self.logger.removeHandler(handler)

        log_levels = {level_name: getattr(logging, level_name) for level_name in LogSettings.level_names}
        log_level  = log_levels[str(level).upper()]
        self.logger.setLevel(log_level)
        return log_level

    def _attach_console_handler(self, log_level: int) -> None:
        """Attach a formatted RichHandler targeting the shared console."""
        rich_handler = RichHandler(
            console         = self.console,
            level           = log_level,
            show_time       = True,
            show_level      = True,
            show_path       = False,
            markup          = True,
            rich_tracebacks = True,
            log_time_format = LogSettings.console_time_format,
        )
        rich_handler.setLevel(log_level)
        self.logger.addHandler(rich_handler)

    def _attach_file_handler(self, log_level: int) -> None:
        """Create self.log_dir and attach a UTF-8 FileHandler when file logging is enabled."""
        if not self.log_dir:
            return

        os.makedirs(self.log_dir, exist_ok=True)
        file_formatter = logging.Formatter(LogSettings.file_format, datefmt=LogSettings.timestamp_format)
        file_handler   = logging.FileHandler(os.path.join(self.log_dir, f"{self.name}{IoNames.log_suffix}"), mode="w", encoding="utf-8")
        file_handler.setFormatter(file_formatter)
        file_handler.setLevel(log_level)
        self.logger.addHandler(file_handler)
        self._file_handler = file_handler

    def _header(self, log_level: int) -> None:
        """Print the opening run banner and log-file location to console and file."""
        started = self.start_time.strftime(LogSettings.timestamp_format)
        level   = logging.getLevelName(log_level)

        self.console.print()
        self.console.print(Rule(Text(self.name, style="section"), style=LogSettings.accent_style))
        self.console.print(f"  [key]Started[/key]  : [value]{started}[/value]")
        if self._file_handler is not None:
            self.console.print(f"  [key]Log file[/key] : [value]{self._file_handler.baseFilename}[/value]")

        self._file_banner(f">>> RUN {self.name}  |  started {started}  |  level {level}")

    def section(self, title: str) -> None:
        """Render a major uppercase section divider annotated with elapsed time since the previous section."""
        text  = str(title).upper()
        delta = None if self._section_started is None else self._fmt_duration((datetime.now() - self._section_started).total_seconds())

        self._section_started = datetime.now()

        label = Text(text, style="section")
        if delta is not None:
            label.append(f"  (+{delta})", style=LogSettings.elapsed_style)

        self.console.print()
        self.console.print(Rule(label, style=LogSettings.accent_style))

        suffix = "" if delta is None else f"  (+{delta})"
        self._file_banner(f">>> {text}{suffix}")

    @staticmethod
    def _fmt_duration(seconds: float) -> str:
        """Format an elapsed duration in seconds as s, m+s, or h+m+s."""
        if seconds < MeasurementUnits.seconds_per_minute:
            return f"{seconds:.1f}s"

        minutes, secs    = divmod(int(seconds), MeasurementUnits.seconds_per_minute)
        hours,   minutes = divmod(minutes, MeasurementUnits.minutes_per_hour)
        return f"{hours}h{minutes:02d}m{secs:02d}s" if hours else f"{minutes}m{secs:02d}s"

    def subsection(self, title: str) -> None:
        """Emit an indented subsection status line to console and log file."""
        line = f"  [{LogSettings.accent_style}]>[/{LogSettings.accent_style}] {title}"
        self.console.print(line, style=LogSettings.subsection_style)
        self._to_file(f"  > {title}")

    def debug(self, message: str) -> None:
        """Log a DEBUG-level message."""
        self.logger.debug(message)

    def info(self, message: str) -> None:
        """Log an INFO-level message."""
        self.logger.info(message)

    def warning(self, message: str) -> None:
        """Log a WARNING-level message."""
        self.logger.warning(message)

    def error(self, message: str) -> None:
        """Log an ERROR-level message."""
        self.logger.error(message)

    def critical(self, message: str) -> None:
        """Log a CRITICAL-level message."""
        self.logger.critical(message)

    def ok(self, message: str) -> None:
        """Emit a highlighted success line to console and log file."""
        self.console.print(f"  [ok]+[/ok] {message}")
        self._to_file(f"  + {message}")

    def render(self, renderable: RenderableType) -> None:
        """Print an arbitrary Rich renderable directly to the console."""
        self.console.print(renderable)

    def panel(self, body: RenderableType, title: str | None = None, style: str = LogSettings.accent_style) -> None:
        """Print a bordered Rich Panel wrapping body."""
        self.console.print(Panel(body, title=title, border_style=style))

    def rule(self, title: str = "", style: str = LogSettings.accent_style) -> None:
        """Print a horizontal Rich Rule across the console."""
        self.console.print(Rule(title, style=style))

    def kv_table(self, data: Mapping[str, object], title: str | None = None, key_header: str = "Field", value_header: str = "Value") -> None:
        """Render a two-column key-value table to console and mirrored plain text in the log file."""
        table = Table(title=title, show_header=True, header_style=LogSettings.heading_style, expand=False)
        table.add_column(key_header, style="key", no_wrap=True)
        table.add_column(value_header, style="value")

        for key, value in data.items():
            table.add_row(str(key), self._fmt(value))

        self.console.print(table)

        if not data:
            return

        if title:
            self._to_file(f"  > {title}")

        key_width = max(len(str(key)) for key in data)
        for key, value in data.items():
            self._to_file(f"      {str(key):<{key_width}} : {self._fmt(value)}")

    def metrics_table(self, rows: Sequence[Mapping[str, object]], columns: Sequence[str], title: str | None = None, column_styles: Mapping[str, str] | None = None) -> None:
        """Render a multi-column metrics table to console and mirrored aligned text in the log file.

        Args:
            rows          : Sequence of row mappings keyed by column name.
            columns       : Ordered column headers to render.
            title         : Optional table caption printed above console and file output.
            column_styles : Optional per-column Rich style overrides.
        """
        styles = column_styles or {}
        table  = Table(title=title, show_header=True, header_style=LogSettings.heading_style, expand=False)

        for column in columns:
            table.add_column(column, style=styles.get(column, "value"))

        for row in rows:
            table.add_row(*[self._fmt(row.get(column, "")) for column in columns])

        self.console.print(table)

        if title:
            self._to_file(f"  > {title}")

        cells  = [[self._fmt(row.get(column, "")) for column in columns] for row in rows]
        widths = [max(len(str(columns[index])), *(len(row[index]) for row in cells)) if cells else len(str(columns[index])) for index in range(len(columns))]

        self._to_file("      " + "  ".join(str(columns[index]).ljust(widths[index]) for index in range(len(columns))))
        for row in cells:
            self._to_file("      " + "  ".join(row[index].ljust(widths[index]) for index in range(len(columns))))

    @staticmethod
    def _fmt(value: object) -> str:
        """Format a scalar cell value with six significant digits for floats."""
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value)

    @contextmanager
    def timer(self, label: str) -> Iterator[None]:
        """Time a code block and log completion or failure duration."""
        start = datetime.now()
        try:
            yield
        except BaseException:
            elapsed = (datetime.now() - start).total_seconds()
            self.error(f"{label} failed after {elapsed:.2f}s")
            raise
        else:
            elapsed = (datetime.now() - start).total_seconds()
            self.info(f"{label} completed in {elapsed:.2f}s")

    @contextmanager
    def track(self, transient: bool = False) -> Iterator[Progress]:
        """Yield a configured Rich Progress context attached to the shared console."""
        progress = Progress(
            SpinnerColumn(style=LogSettings.accent_style),
            TextColumn(LogSettings.progress_description_format),
            BarColumn(bar_width=None),
            MofNCompleteColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console            = self.console,
            transient          = transient,
            refresh_per_second = LogSettings.progress_refresh_per_second,
        )
        with progress:
            yield progress

    @contextmanager
    def live_monitor(self, title: str = "Training Monitor", enabled: bool = True) -> Iterator[LiveMonitor]:
        """Yield a context-managed LiveMonitor attached to this logger's console."""
        monitor = LiveMonitor(self.console, title=title, enabled=enabled)
        with monitor:
            yield monitor

    def save_profiler_results(self, stats: Stats, output: str | Path) -> str | Path:
        """Write cProfile statistics sorted by cumulative time to a Markdown table file.

        Args:
            stats  : Populated pstats.Stats instance to tabulate.
            output : Destination path for the Markdown report.

        Returns:
            The output path argument after saving the report.
        """
        sorted_stats = sorted(stats.stats.items(), key=lambda entry: entry[1][3], reverse=True)

        columns = ["Function", "Calls", "Total Time (s)", "Per Call (s)", "Cumulative Time (s)", "Cumulative Per Call (s)", "Location"]
        align   = ["left", "right", "right", "right", "right", "right", "left"]
        table   = MarkdownTable(columns, align=align)

        for function, (call_count, calls, total_time, cumulative_time, callers) in sorted_stats:
            filename, line_number, function_name = function

            per_call_total      = total_time / calls if calls > 0 else 0.0
            per_call_cumulative = cumulative_time / calls if calls > 0 else 0.0

            table.add_row(function_name, calls, f"{total_time:.6f}", f"{per_call_total:.6f}", f"{cumulative_time:.6f}", f"{per_call_cumulative:.6f}", f"{filename}:{line_number}")

        document = MarkdownDoc("Profiler Results")
        document.paragraph(f"Generated: {RunTag.timestamp()}")
        document.table(table)
        document.save(output)

        self.info(f"Full profiler results saved to: {output}")
        return output

    def close(self) -> None:
        """Emit the closing banner with total run duration and detach all logging handlers."""
        elapsed          = datetime.now() - self.start_time
        hours, remainder = divmod(int(elapsed.total_seconds()), MeasurementUnits.seconds_per_hour)
        minutes, seconds = divmod(remainder, MeasurementUnits.seconds_per_minute)

        self.console.print()
        self.console.print(Rule(Text(f"END {self.name}", style="section"), style=LogSettings.accent_style))
        self._file_banner(f">>> END {self.name}")
        self.logger.info(f"[End] Duration: {hours:02d}:{minutes:02d}:{seconds:02d}")

        for handler in self.logger.handlers[:]:
            handler.close()
            self.logger.removeHandler(handler)
        self._file_handler = None

    def _file_banner(self, line: str) -> None:
        """Write a framed banner heading to the log file."""
        bar = LogSettings.file_rule_character * LogSettings.file_rule_width
        self._file_raw()
        self._file_raw(bar)
        self._to_file(line)
        self._file_raw(bar)

    def _file_raw(self, text: str = "") -> None:
        """Write an unformatted line directly to the log file stream."""
        if self._file_handler is None:
            return
        self._file_handler.stream.write(text + "\n")
        self._file_handler.flush()

    def _to_file(self, message: str, level: int = logging.INFO) -> None:
        """Write a timestamped log record solely to the file handler."""
        if self._file_handler is None:
            return
        self._file_handler.handle(self.logger.makeRecord(self.name, level, "", 0, message, None, None))

    def __enter__(self) -> Logger:
        """Return self when entering a logger context."""
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: TracebackType | None) -> bool:
        """Log any aborting exception and close handlers on context exit."""
        if exc_type is not None:
            self.error(f"Aborted by {exc_type.__name__}: {exc_val}")
        self.close()
        return False


class NullLogger:
    """Drop-in silent logger replacement whose methods are no-ops."""

    def __getattr__(self, name: str) -> Callable[..., None]:
        """Return a no-op callable for any requested logger method name."""
        return lambda *args, **kwargs: None
