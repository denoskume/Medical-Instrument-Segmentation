"""Detect drift between scientific signatures, NumPy docstrings and examples."""

import ast
import doctest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_parameter_contracts():
    """Check public functions and methods, including grouped array arguments."""
    paths = sorted((ROOT / "src" / "fluoroscopy").rglob("*.py"))
    assert paths
    for path in paths:
        module = ast.parse(path.read_text(encoding="utf-8"))
        if path.name != "__init__.py":
            description = ast.get_docstring(module) or ""
            for heading in ("Problem", "Approach", "Workflow"):
                assert heading + "\n" + "-" * len(heading) in description, path

        scopes = [module] + [item for item in module.body if isinstance(item, ast.ClassDef)]
        for scope in scopes:
            for node in scope.body:
                if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                    check_contract(node, path)


def check_contract(node, path):
    """Match documented names to positional and keyword-only arguments in order."""
    doc = ast.get_docstring(node) or ""
    location = (path, node.name)
    assert doc, location
    args = node.args
    expected = [
        arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)
        if arg.arg != "self"
    ]
    section = doc.partition("Parameters\n----------\n")[2].split("\n\n")[0]
    documented = []
    for line in section.splitlines():
        if line and not line.startswith(" "):
            names, _, kind = line.partition(" : ")
            assert kind, location
            documented.extend(name.strip() for name in names.split(","))
    assert documented == expected, location
    if node.returns and ast.unparse(node.returns) != "None":
        assert "Returns\n-------" in doc, location


def test_examples():
    """Run the small examples without fetching a dataset or model weights."""
    from fluoroscopy.backends import opencv_backend, scipy_backend
    from fluoroscopy.processing import preprocessing

    for module in (opencv_backend, scipy_backend, preprocessing):
        failures, attempted = doctest.testmod(module, raise_on_error=True)
        assert not failures and attempted > 0
