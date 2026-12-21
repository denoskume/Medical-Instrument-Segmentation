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
    if args.kwarg:
        expected.append("**" + args.kwarg.arg)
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


def test_entry_points_and_helpers():
    """Inspect scripts without importing models or starting the dashboard."""
    paths = [ROOT / "streamlit_app.py"]
    for folder in ("scripts", "app", "docs/tools", "experiments"):
        paths.extend((ROOT / folder).rglob("*.py"))
    for path in paths:
        module = ast.parse(path.read_text(encoding="utf-8"))
        description = ast.get_docstring(module)
        assert description, path
        if path.parent == ROOT / "scripts" and path.name != "__init__.py":
            for section in ("Usage", "Inputs", "Workflow", "Outputs"):
                assert section + "\n" + "-" * len(section) in description, path
            assert "python scripts/" + path.name in description, path
        for node in module.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                check_contract(node, path)


def test_test_documentation():
    """Keep the purpose of each test and fixture visible in the source."""
    missing = []
    for path in sorted((ROOT / "tests").rglob("*.py")):
        if path.name == "__init__.py":
            continue
        module = ast.parse(path.read_text(encoding="utf-8"))
        if not ast.get_docstring(module):
            missing.append(str(path.relative_to(ROOT)))
        for node in ast.walk(module):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if not ast.get_docstring(node):
                    missing.append(f"{path.relative_to(ROOT)} {node.name}")
    assert not missing, "Missing docstrings\n" + "\n".join(missing)
