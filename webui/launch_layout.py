"""Launch form layout expansion and field coverage validation."""

from __future__ import annotations

import copy
from collections     import Counter
from collections.abc import Mapping, Sequence
from typing          import Any

from configuration.webui.general import LaunchForms


class LayoutError(Exception):
    """Raised when a script launch layout is missing or mismatches configuration leaves."""


class LaunchLayout:
    """Expands declarative launch layouts and validates complete configuration field coverage."""

    def _expand(self, key: str) -> dict[str, Any]:
        """Expands the declared layout specification for a script into panels and widgets.

        Args:
            key : Registered script key.

        Returns:
            Expanded layout dictionary containing essentials, sections, and widget overrides.
        """
        spec    = dict(LaunchForms.layouts)[key]
        widgets : dict[str, dict[str, Any]] = {}

        essentials = [self._field_entry(item, "", widgets) for item in spec.get("essentials", [])]
        sections   = [{"key": section["key"], "title": section["title"], "panels": [self._expand_panel(panel, widgets) for panel in section["panels"]]} for section in spec["sections"]]

        return {"essentials": essentials, "sections": sections, "widgets": widgets}

    def _expand_panel(self, panel: Mapping[str, Any], widgets: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """Expands a single section panel definition.

        Args:
            panel   : Panel declaration from LaunchForms.
            widgets : Mutable widget map populated for fields declaring explicit widgets.

        Returns:
            Expanded panel payload ready for the frontend.
        """
        if panel["kind"] == "special":
            return {"kind": "special", "panel": panel["panel"], "fields": list(panel["fields"])}

        if panel["kind"] == "hidden":
            return {"kind": "hidden", "fields": list(panel["fields"])}

        groups = dict(LaunchForms.templates)[panel["template"]] if "template" in panel else panel["groups"]
        return {"kind": "fields", "title": panel["title"], "groups": self._expand_groups(groups, panel.get("at", ""), widgets)}

    def _expand_groups(self, groups: Sequence[Mapping[str, Any]], prefix: str, widgets: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        """Expands field groups under a shared configuration path prefix.

        Args:
            groups  : Sequence of group declarations.
            prefix  : Dotted configuration prefix applied to each field name.
            widgets : Mutable widget map populated for fields declaring explicit widgets.

        Returns:
            List of expanded group dictionaries.
        """
        return [{"title": group["title"], "fields": [self._field_entry(item, prefix, widgets) for item in group["fields"]]} for group in groups]

    def _field_entry(self, item: str | Mapping[str, Any], prefix: str, widgets: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """Normalizes a single field or gated field group entry and registers any widget.

        Args:
            item    : Field name string, gated group mapping, or field-with-widget mapping.
            prefix  : Dotted configuration prefix applied to relative paths.
            widgets : Mutable widget map populated when item specifies a widget.

        Returns:
            Normalized field or gate entry dictionary.
        """
        if isinstance(item, str):
            return {"path": self._join(prefix, item)}

        if "gate" in item:
            return {"gate": self._join(prefix, item["gate"]), "fields": [self._field_entry(sub, prefix, widgets) for sub in item["fields"]]}

        path = self._join(prefix, item["path"])
        if "widget" in item:
            widgets[path] = dict(item["widget"])
        return {"path": path}

    def _join(self, prefix: str, name: str) -> str:
        """Joins an optional dotted prefix with a relative field name."""
        return f"{prefix}.{name}" if prefix else name

    def _validate(self, key: str, layout: Mapping[str, Any], leaves: Sequence[Mapping[str, Any]]) -> None:
        """Verifies that a layout claims every configuration leaf exactly once.

        Args:
            key    : Registered script key used in error reporting.
            layout : Expanded layout dictionary.
            leaves : Introspected configuration leaf descriptors.

        Raises:
            LayoutError : If unknown, duplicate, or unclaimed configuration fields exist.
        """
        paths   = [leaf["path"] for leaf in leaves]
        claimed = Counter(self._claims(layout))

        duplicates = sorted(path for path, count in claimed.items() if count > 1)
        unknown    = sorted(set(claimed) - set(paths))
        unclaimed  = [path for path in paths if path not in claimed]

        problems : list[str] = []
        if unknown:
            problems.append(f"layout for {key} names unknown fields: {', '.join(unknown)}")
        if duplicates:
            problems.append(f"layout for {key} claims fields twice: {', '.join(duplicates)}")
        if unclaimed:
            problems.append(f"layout for {key} leaves fields unclaimed: {', '.join(unclaimed)}")

        if problems:
            raise LayoutError("\n".join(problems))

    def _claims(self, layout: Mapping[str, Any]) -> list[str]:
        """Collects all field paths claimed across essentials, panels, and gates.

        Args:
            layout : Expanded layout dictionary.

        Returns:
            Flat list of claimed dotted field paths, preserving duplicates for validation.
        """
        claimed : list[str] = []

        for entry in layout["essentials"]:
            self._entry_claims(entry, claimed)

        for section in layout["sections"]:
            for panel in section["panels"]:
                if panel["kind"] in ("special", "hidden"):
                    claimed.extend(panel["fields"])
                    continue

                for group in panel["groups"]:
                    for entry in group["fields"]:
                        self._entry_claims(entry, claimed)

        return claimed

    def _entry_claims(self, entry: Mapping[str, Any], claimed: list[str]) -> None:
        """Appends field paths claimed by a single entry or nested gate to claimed.

        Args:
            entry   : Expanded field or gate dictionary.
            claimed : Accumulator list of claimed field paths.
        """
        if "gate" in entry:
            claimed.append(entry["gate"])
            for sub in entry["fields"]:
                self._entry_claims(sub, claimed)
            return

        claimed.append(entry["path"])

    def build(self, key: str, leaves: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Builds, validates, and returns the complete launch form layout for a script.

        Args:
            key    : Registered script key.
            leaves : Introspected configuration leaf descriptors.

        Returns:
            Validated layout dictionary with display mode attached.

        Raises:
            LayoutError : If no layout is declared for key or field validation fails.
        """
        if key not in dict(LaunchForms.layouts):
            raise LayoutError(f"no launch layout declared for {key}")

        layout = copy.deepcopy(self._expand(key))
        self._validate(key, layout, leaves)

        layout["mode"] = "single" if len(layout["sections"]) == 1 and not layout["essentials"] else "sections"
        return layout
