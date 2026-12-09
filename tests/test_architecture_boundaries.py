"""Architecture boundaries test ensuring strict isolation between Team A and Team B."""

import ast
from pathlib import Path
from typing import List, Set


def get_imports_from_file(file_path: Path) -> Set[str]:
    """Extracts top-level and relative module imports from a Python file via AST."""
    imports: Set[str] = set()
    try:
        tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    except Exception:
        return imports

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.add(node.module.split(".")[0])

    return imports


def test_team_a_does_not_import_team_b() -> None:
    """Team A (perception, labeling) MUST NOT import assessment, api, or web."""
    repo_root = Path(__file__).resolve().parents[1]
    team_a_dirs = [repo_root / "packages" / "perception" / "src", repo_root / "apps" / "labeling" / "src"]
    forbidden_modules = {"criclens_assessment", "criclens_api", "criclens_web"}

    violations: List[str] = []
    for base_dir in team_a_dirs:
        for py_file in base_dir.rglob("*.py"):
            imported = get_imports_from_file(py_file)
            clashes = imported & forbidden_modules
            if clashes:
                violations.append(f"{py_file.relative_to(repo_root)} imports forbidden {clashes}")

    assert not violations, f"Architectural boundary violations found:\n" + "\n".join(violations)


def test_team_b_does_not_import_team_a() -> None:
    """Team B (assessment) MUST NOT import perception or labeling."""
    repo_root = Path(__file__).resolve().parents[1]
    team_b_dirs = [repo_root / "packages" / "assessment" / "src"]
    forbidden_modules = {"criclens_perception", "criclens_labeling"}

    violations: List[str] = []
    for base_dir in team_b_dirs:
        for py_file in base_dir.rglob("*.py"):
            imported = get_imports_from_file(py_file)
            clashes = imported & forbidden_modules
            if clashes:
                violations.append(f"{py_file.relative_to(repo_root)} imports forbidden {clashes}")

    assert not violations, f"Architectural boundary violations found:\n" + "\n".join(violations)


def test_api_routes_depend_only_on_contracts_and_composition_root() -> None:
    """API domain handlers/routes must depend on protocols, not concrete pipeline implementations."""
    repo_root = Path(__file__).resolve().parents[1]
    routes_file = repo_root / "apps" / "api" / "src" / "criclens_api" / "routes.py"
    if routes_file.exists():
        imported = get_imports_from_file(routes_file)
        forbidden = {"criclens_perception", "criclens_assessment"}
        clashes = imported & forbidden
        assert not clashes, f"API routes violate protocol boundary by importing {clashes}"
