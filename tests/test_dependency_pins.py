from __future__ import annotations

import importlib.metadata
import re
import tomllib
from dataclasses import dataclass
from pathlib     import Path


@dataclass(frozen=True)
class _PinPolicy:
    pyproject_name    : str = "pyproject.toml"
    requirements_name : str = "requirements.txt"
    exact_pin_pattern : str = r"^[A-Za-z0-9_.-]+==[A-Za-z0-9_.+!-]+$"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _pyproject_data(repo_root: Path) -> dict[str, object]:
    raw = (repo_root / _PinPolicy.pyproject_name).read_text(encoding="utf-8")
    return tomllib.loads(raw)


def _declared_dependencies(repo_root: Path) -> list[str]:
    project = _pyproject_data(repo_root)["project"]
    assert isinstance(project, dict)
    return list(project["dependencies"])


def _optional_dependencies(repo_root: Path) -> list[str]:
    project  = _pyproject_data(repo_root)["project"]
    assert isinstance(project, dict)
    optional = project.get("optional-dependencies", {})
    assert isinstance(optional, dict)
    return [requirement for group in optional.values() for requirement in group]


def _requirements_lines(repo_root: Path) -> list[str]:
    raw   = (repo_root / _PinPolicy.requirements_name).read_text(encoding="utf-8")
    lines = raw.splitlines()
    return [line.strip() for line in lines if line.strip()]


def _split_pin(requirement: str) -> tuple[str, str]:
    name, version = requirement.split("==", maxsplit=1)
    return name.strip(), version.strip()


def test_requirements_mirror_pyproject_dependencies() -> None:
    repo_root = _repo_root()

    assert _requirements_lines(repo_root) == _declared_dependencies(repo_root)


def test_every_dependency_is_pinned_exactly() -> None:
    repo_root = _repo_root()
    pattern   = re.compile(_PinPolicy.exact_pin_pattern)
    all_deps  = _declared_dependencies(repo_root) + _optional_dependencies(repo_root)
    invalid   = [requirement for requirement in all_deps if not pattern.match(requirement)]

    assert invalid == []


def test_pinned_dependencies_match_active_environment() -> None:
    repo_root  = _repo_root()
    all_deps   = _declared_dependencies(repo_root) + _optional_dependencies(repo_root)
    mismatches : list[str] = []

    for requirement in all_deps:
        distribution, pinned = _split_pin(requirement)
        installed            = importlib.metadata.version(distribution)
        if installed != pinned:
            mismatches.append(f"{distribution}: pinned=={pinned}, installed=={installed}")

    assert mismatches == []
