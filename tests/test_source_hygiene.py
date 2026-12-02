from __future__ import annotations

import ast
import inspect
import io
import re
import tokenize
from collections.abc import Iterable, Sequence
from dataclasses     import dataclass
from pathlib         import Path


@dataclass(frozen=True)
class _HygienePolicy:
    source_roots       : tuple[str, ...] = ("configuration", "main", "models", "pipelines", "tools", "webui")
    test_roots         : tuple[str, ...] = ("tests",)
    bootstrap_files    : tuple[str, ...] = ("main/_bootstrap.py", "webui/serve.py")
    section_headers    : tuple[str, ...] = ("Args:", "Attributes:", "Raises:", "Keyword Args:")
    banned_typing      : tuple[str, ...] = ("TYPE_CHECKING", "Optional", "Union", "List", "Dict", "Tuple", "Set")
    bare_generics      : tuple[str, ...] = ("list", "dict", "set", "tuple", "frozenset", "Sequence", "Mapping", "MutableMapping", "Iterable", "Collection", "Callable", "Set", "Iterator", "MutableSequence", "MutableSet")
    entry_line_pattern : str             = r"^(\s*)(\*{0,2}[A-Za-z_][A-Za-z0-9_.\[\], |]*?)(\s*):(?:\s|$)"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _python_files(roots: Sequence[str]) -> list[Path]:
    repo_root = _repo_root()
    files     : list[Path] = []
    for root in roots:
        root_path = repo_root / root
        if not root_path.is_dir():
            continue
        for path in sorted(root_path.rglob("*.py")):
            if "__pycache__" in path.parts or "node_modules" in path.parts:
                continue
            files.append(path)
    return files


def _relative(path: Path) -> str:
    return path.relative_to(_repo_root()).as_posix()


def _parse_module(path: Path) -> tuple[str, ast.Module]:
    source = path.read_text(encoding="utf-8")
    return source, ast.parse(source, filename=str(path))


def _iter_definitions(node: ast.AST, in_class: bool = False) -> Iterable[tuple[ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef, bool]]:
    body = getattr(node, "body", ())
    for child in body:
        if isinstance(child, ast.ClassDef):
            yield child, False
            yield from _iter_definitions(child, in_class=True)
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield child, in_class
            yield from _iter_definitions(child, in_class=False)


def _check_docstring_section_alignment(path: Path, qualname: str, docstring: str) -> list[str]:
    lines      = inspect.cleandoc(docstring).splitlines()
    pattern    = re.compile(_HygienePolicy.entry_line_pattern)
    violations : list[str] = []
    index      = 0

    while index < len(lines):
        line = lines[index]
        if line.strip() not in _HygienePolicy.section_headers:
            index += 1
            continue

        header_indent = len(line) - len(line.lstrip(" "))
        section_lines : list[str] = []
        index        += 1

        while index < len(lines):
            candidate = lines[index]
            if candidate.strip() and (len(candidate) - len(candidate.lstrip(" "))) <= header_indent:
                break
            if candidate.strip():
                section_lines.append(candidate)
            index += 1

        if not section_lines:
            continue

        entry_indent = min(len(item) - len(item.lstrip(" ")) for item in section_lines)
        colon_cols   : list[int] = []

        for item in section_lines:
            if (len(item) - len(item.lstrip(" "))) != entry_indent:
                continue
            match = pattern.match(item)
            if match is None or not match.group(3):
                violations.append(f"{_relative(path)}:{qualname}: docstring entry missing space before ':' -> {item.strip()}")
                continue
            colon_cols.append(len(match.group(1)) + len(match.group(2)) + len(match.group(3)))

        if len(set(colon_cols)) > 1:
            violations.append(f"{_relative(path)}:{qualname}: misaligned ':' columns in {line.strip()} section")

    return violations


def _find_bare_generics(annotation: ast.AST, parent_is_subscript_value: bool = False) -> list[tuple[int, str]]:
    if isinstance(annotation, ast.Subscript):
        return _find_bare_generics(annotation.value, parent_is_subscript_value=True) + _find_bare_generics(annotation.slice, parent_is_subscript_value=False)

    if isinstance(annotation, ast.Name) and annotation.id in _HygienePolicy.bare_generics and not parent_is_subscript_value:
        return [(annotation.lineno, annotation.id)]

    if isinstance(annotation, ast.Attribute) and annotation.attr in _HygienePolicy.bare_generics and not parent_is_subscript_value:
        return [(annotation.lineno, annotation.attr)]

    found : list[tuple[int, str]] = []
    for child in ast.iter_child_nodes(annotation):
        found.extend(_find_bare_generics(child, parent_is_subscript_value=False))
    return found


def _is_len_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "len"


def _is_zero_constant(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) is int and node.value == 0


def _is_bad_len_condition(test: ast.AST) -> bool:
    if _is_len_call(test):
        return True
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not) and _is_len_call(test.operand):
        return True
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], (ast.Eq, ast.NotEq)):
        right = test.comparators[0]
        if (_is_len_call(test.left) and _is_zero_constant(right)) or (_is_zero_constant(test.left) and _is_len_call(right)):
            return True
    return False


def _is_none_or_bool_constant(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and (node.value is None or isinstance(node.value, bool))


def test_source_modules_and_definitions_have_google_docstrings() -> None:
    violations : list[str] = []

    for path in _python_files(_HygienePolicy.source_roots):
        _, tree = _parse_module(path)
        if not ast.get_docstring(tree):
            violations.append(f"{_relative(path)}:1 missing module docstring")

        for definition, _ in _iter_definitions(tree):
            if not ast.get_docstring(definition):
                violations.append(f"{_relative(path)}:{definition.lineno} missing docstring on {definition.name}")

    assert violations == []


def test_source_docstring_sections_are_aligned() -> None:
    violations : list[str] = []

    for path in _python_files(_HygienePolicy.source_roots):
        _, tree    = _parse_module(path)
        module_doc = ast.get_docstring(tree, clean=False)
        if module_doc:
            violations.extend(_check_docstring_section_alignment(path, "<module>", module_doc))

        for definition, _ in _iter_definitions(tree):
            raw_doc = ast.get_docstring(definition, clean=False)
            if raw_doc:
                violations.extend(_check_docstring_section_alignment(path, f"{definition.name}@L{definition.lineno}", raw_doc))

    assert violations == []


def test_tests_have_no_docstrings() -> None:
    violations : list[str] = []

    for path in _python_files(_HygienePolicy.test_roots):
        _, tree = _parse_module(path)
        if ast.get_docstring(tree) is not None:
            violations.append(f"{_relative(path)}:1 unexpected module docstring in test file")

        for definition, _ in _iter_definitions(tree):
            if ast.get_docstring(definition) is not None:
                violations.append(f"{_relative(path)}:{definition.lineno} unexpected docstring on {definition.name}")

    assert violations == []


def test_no_comments_in_python_files() -> None:
    violations : list[str] = []

    for path in _python_files(_HygienePolicy.source_roots + _HygienePolicy.test_roots):
        source = path.read_text(encoding="utf-8")
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for token in tokens:
            if token.type != tokenize.COMMENT:
                continue
            if token.start == (1, 0) and token.string.startswith("#!"):
                continue
            violations.append(f"{_relative(path)}:{token.start[0]} comment found")

    assert violations == []


def test_no_print_calls_in_source() -> None:
    violations : list[str] = []

    for path in _python_files(_HygienePolicy.source_roots):
        _, tree = _parse_module(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
                violations.append(f"{_relative(path)}:{node.lineno} print() call")

    assert violations == []


def test_no_local_imports() -> None:
    violations : list[str] = []

    for path in _python_files(_HygienePolicy.source_roots + _HygienePolicy.test_roots):
        _, tree = _parse_module(path)
        for definition, _ in _iter_definitions(tree):
            for node in ast.walk(definition):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    violations.append(f"{_relative(path)}:{node.lineno} local import inside {definition.name}")

    assert violations == []


def test_no_banned_typing_constructs() -> None:
    violations : list[str] = []

    for path in _python_files(_HygienePolicy.source_roots + _HygienePolicy.test_roots):
        _, tree = _parse_module(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "typing":
                for alias in node.names:
                    if alias.name in _HygienePolicy.banned_typing:
                        violations.append(f"{_relative(path)}:{node.lineno} banned typing import {alias.name}")
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "typing" and node.attr in _HygienePolicy.banned_typing:
                violations.append(f"{_relative(path)}:{node.lineno} banned typing attribute typing.{node.attr}")

    assert violations == []


def test_all_functions_and_methods_are_annotated() -> None:
    violations : list[str] = []

    for path in _python_files(_HygienePolicy.source_roots + _HygienePolicy.test_roots):
        _, tree = _parse_module(path)
        for definition, in_class in _iter_definitions(tree):
            if not isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue

            positional = list(definition.args.posonlyargs) + list(definition.args.args)
            first_arg  = positional[0] if positional else None
            all_args   = list(positional) + list(definition.args.kwonlyargs)
            if definition.args.vararg is not None:
                all_args.append(definition.args.vararg)
            if definition.args.kwarg is not None:
                all_args.append(definition.args.kwarg)

            for arg in all_args:
                if in_class and arg is first_arg and arg.arg in ("self", "cls"):
                    continue
                if arg.annotation is None:
                    violations.append(f"{_relative(path)}:{definition.lineno} {definition.name} missing annotation on '{arg.arg}'")

            if definition.returns is None:
                violations.append(f"{_relative(path)}:{definition.lineno} {definition.name} missing return annotation")

    assert violations == []


def test_no_bare_generic_containers_in_annotations() -> None:
    violations : list[str] = []

    for path in _python_files(_HygienePolicy.source_roots + _HygienePolicy.test_roots):
        _, tree = _parse_module(path)
        for node in ast.walk(tree):
            annotations : list[ast.AST] = []
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                all_args = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
                if node.args.vararg is not None:
                    all_args.append(node.args.vararg)
                if node.args.kwarg is not None:
                    all_args.append(node.args.kwarg)
                annotations.extend(arg.annotation for arg in all_args if arg.annotation is not None)
                if node.returns is not None:
                    annotations.append(node.returns)
            elif isinstance(node, ast.AnnAssign) and node.annotation is not None:
                annotations.append(node.annotation)

            for annotation in annotations:
                for line_number, name in _find_bare_generics(annotation):
                    violations.append(f"{_relative(path)}:{line_number} bare generic '{name}'")

    assert violations == []


def test_no_backslash_line_continuations() -> None:
    violations : list[str] = []

    for path in _python_files(_HygienePolicy.source_roots + _HygienePolicy.test_roots):
        source           = path.read_text(encoding="utf-8")
        string_body_rows : set[int] = set()

        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.STRING and token.end[0] > token.start[0]:
                string_body_rows.update(range(token.start[0], token.end[0]))

        for line_number, line in enumerate(source.splitlines(), start=1):
            if line_number not in string_body_rows and line.rstrip().endswith("\\"):
                violations.append(f"{_relative(path)}:{line_number} backslash line continuation")

    assert violations == []


def test_truth_and_identity_comparisons() -> None:
    violations : list[str] = []

    for path in _python_files(_HygienePolicy.source_roots + _HygienePolicy.test_roots):
        _, tree = _parse_module(path)
        for node in ast.walk(tree):
            if isinstance(node, (ast.If, ast.While, ast.IfExp)) and _is_bad_len_condition(node.test):
                violations.append(f"{_relative(path)}:{node.lineno} explicit len() truth test")
            if isinstance(node, ast.Compare):
                operands = [node.left, *node.comparators]
                for index, operator in enumerate(node.ops):
                    if isinstance(operator, (ast.Eq, ast.NotEq)):
                        if _is_none_or_bool_constant(operands[index]) or _is_none_or_bool_constant(operands[index + 1]):
                            violations.append(f"{_relative(path)}:{node.lineno} equality comparison with None or bool")

    assert violations == []


def test_no_dunder_del_destructors() -> None:
    violations : list[str] = []

    for path in _python_files(_HygienePolicy.source_roots + _HygienePolicy.test_roots):
        _, tree = _parse_module(path)
        for definition, _ in _iter_definitions(tree):
            if isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef)) and definition.name == "__del__":
                violations.append(f"{_relative(path)}:{definition.lineno} __del__ destructor defined")

    assert violations == []


def test_no_sys_path_manipulation_outside_bootstrap() -> None:
    violations : list[str] = []

    for path in _python_files(_HygienePolicy.source_roots + _HygienePolicy.test_roots):
        relative = _relative(path)
        if relative in _HygienePolicy.bootstrap_files:
            continue
        _, tree = _parse_module(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "sys" and node.attr == "path":
                violations.append(f"{relative}:{node.lineno} sys.path access outside bootstrap")

    assert violations == []
