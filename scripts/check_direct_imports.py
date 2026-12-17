"""Fail when a changed Python file imports a package that pyproject.toml does not declare.

Run as `uv run --locked python scripts/check_direct_imports.py BASE` in the repository root.
Only Python files changed between BASE and HEAD that still exist at HEAD are read (not a
repository-wide audit). A static import at any nesting depth fails when the locked environment
installs its top-level name only from distributions that no dependency list, optional extra
or dependency group in pyproject.toml names: it works only because another package pulls it
in. Standard library, relative, local and uninstalled imports are not judged; nor are dynamic
imports. Exits 1 on violations; an unknown BASE or an unreadable file fails too.
"""

import argparse
import ast
import subprocess
import sys
import tomllib
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def declared(pyproject: dict) -> set[str]:
    project = pyproject["project"]
    lists = [project.get("dependencies", [])]
    lists += project.get("optional-dependencies", {}).values()
    lists += pyproject.get("dependency-groups", {}).values()
    # Group entries may be {include-group = ...} tables; included groups are listed anyway.
    requirements = [r for group in lists for r in group if isinstance(r, str)]
    names = [project["name"], *(Requirement(r).name for r in requirements)]
    return {canonicalize_name(n) for n in names}


def imports(source: str) -> list[tuple[int, str]]:
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found += [(node.lineno, alias.name.split(".")[0]) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.append((node.lineno, node.module.split(".")[0]))
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("base", help="commit the changes are compared against")
    base = parser.parse_args(argv).base
    changed = subprocess.run(  # noqa: S603
        ["git", "diff", "--name-only", "-z", "--diff-filter=d", base, "HEAD", "--", "*.py"],  # noqa: S607
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split("\0")
    paths = [Path(p) for p in changed if p]
    allowed = declared(tomllib.loads(Path("pyproject.toml").read_text()))
    distributions = metadata.packages_distributions()
    violations = 0
    for path in paths:
        for line, name in imports(path.read_text()):
            dists = {canonicalize_name(d) for d in distributions.get(name, [])}
            if name not in sys.stdlib_module_names and dists and not dists & allowed:
                violations += 1
                print(f"{path}:{line}: {name} (installed by {', '.join(sorted(dists))})")
    noun = "file" if len(paths) == 1 else "files"
    if violations:
        print(
            f"{violations} import(s) in {len(paths)} changed Python {noun} rely on packages "
            "only installed as dependencies of others; declare them in pyproject.toml"
        )
        return 1
    print(f"direct imports declared: {len(paths)} changed Python {noun}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
