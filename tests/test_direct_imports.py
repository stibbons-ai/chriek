"""Changed-file direct-import check (scripts/check_direct_imports.py).

Runs the script on throwaway git repositories with the project's locked environment, where
PyYAML (import name `yaml`) is installed and pre-commit depends on it.
"""

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_direct_imports.py"
GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]


def manifest(dev: str = '"pre-commit"', extra: str = "", runtime: str = "") -> str:
    return (
        f'[project]\nname = "app"\ndependencies = [{runtime}]\n{extra}\n'
        f"[dependency-groups]\ndev = [{dev}]\n"
    )


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        [*GIT, *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def commit(repo: Path, files: dict[str, str | None]) -> str:
    for name, text in files.items():
        path = repo / name
        if text is None:
            path.unlink()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "--allow-empty", "-m", "change")
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    git(tmp_path, "init", "-q")
    return tmp_path


def check(repo: Path, base: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), base], cwd=repo, capture_output=True, text=True
    )


def test_a_changed_file_importing_a_transitive_only_package_fails(repo: Path) -> None:
    base = commit(repo, {"pyproject.toml": manifest(), "tests/test_x.py": "x = 1\n"})
    source = (
        "import os\n\nimport yaml\nimport yaml.constructor\nfrom yaml.loader import SafeLoader\n"
        "\n\ndef load():\n    import yaml\n\n\ntry:\n    from yaml import safe_load\n"
        "except ImportError:\n    pass\n"
    )
    commit(repo, {"tests/test_x.py": source})
    result = check(repo, base)
    assert result.returncode == 1
    # Dotted, `from`, function-nested and `try`-nested imports each report their own line.
    for line in (3, 4, 5, 9, 13):
        assert f"tests/test_x.py:{line}: yaml (installed by pyyaml)" in result.stdout.splitlines()


@pytest.mark.parametrize(
    ("dev", "extra", "runtime", "code"),
    [
        # Dependency group; the import name differs from the distribution name.
        ('{include-group = "x"}, "PyYAML>=6; python_version >= \'3\'"', "", "", 0),
        ('"pre-commit"', '[project.optional-dependencies]\nx = ["py-yaml", "pyyaml"]\n', "", 0),
        ('"pre-commit"', "", '"PyYAML"', 0),  # runtime dependencies
        ('"pre-commit", "py-yaml"', "", "", 1),  # a different distribution
    ],
)
def test_only_a_direct_declaration_passes(
    repo: Path, dev: str, extra: str, runtime: str, code: int
) -> None:
    base = commit(repo, {"pyproject.toml": manifest(dev, extra, runtime)})
    commit(repo, {"a.py": "from yaml import safe_load\n"})
    assert check(repo, base).returncode == code


def test_stdlib_local_relative_and_own_project_imports_pass(repo: Path) -> None:
    base = commit(repo, {"pyproject.toml": manifest('"pytest"').replace('"app"', '"chriek"')})
    commit(
        repo,
        {
            "src/pkg/helper.py": "x = 1\n",
            "src/pkg/mod.py": (
                "import json\nimport tomllib\nfrom . import helper\nimport helper\n"
                "import chriek.cli\nimport pytest\nimport not_installed_anywhere\n"
            ),
        },
    )
    result = check(repo, base)
    assert result.returncode == 0, result.stdout


def test_only_python_files_still_present_in_the_range_are_checked(repo: Path) -> None:
    old = "import yaml\n"
    base = commit(
        repo,
        {"pyproject.toml": manifest(), "unchanged.py": old, "removed.py": old, "kept.py": "x=1\n"},
    )
    # Several commits, as a push or a pull request brings them.
    commit(repo, {"removed.py": None, "notes.txt": "import yaml\n", "kept.py": "x = 2\n"})
    commit(repo, {"transient.py": old})
    commit(repo, {"transient.py": None})
    result = check(repo, base)
    assert result.returncode == 0, result.stdout
    assert result.stdout.strip() == "direct imports declared: 1 changed Python file"


def test_no_changed_python_files_passes(repo: Path) -> None:
    base = commit(repo, {"pyproject.toml": manifest(), "old.py": "import yaml\n"})
    commit(repo, {"README.md": "docs\n"})
    result = check(repo, base)
    assert result.returncode == 0
    assert "0 changed Python files" in result.stdout


def test_an_unknown_base_fails_instead_of_checking_nothing(repo: Path) -> None:
    commit(repo, {"pyproject.toml": manifest()})
    assert check(repo, "0" * 40).returncode != 0


def test_ci_checks_what_a_pull_request_or_push_changed() -> None:
    ci = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    assert ci["permissions"] == {"contents": "read"}
    steps = ci["jobs"]["check"]["steps"]
    assert steps[0]["with"]["fetch-depth"] == 0  # the base commit must be present
    (step,) = [s for s in steps if "check_direct_imports.py" in s.get("run", "")]
    assert step["run"] == 'uv run --locked python scripts/check_direct_imports.py "$BASE"'
    assert step["env"]["BASE"] == (
        "${{ github.event.pull_request.base.sha || github.event.before }}"
    )
