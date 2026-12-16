"""Safety contract of the scheduled dependency audit (.github/workflows/dependency-audit.yml).

Parses the real workflow; it does not simulate GitHub-hosted behaviour.
"""

import re
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "dependency-audit.yml"
# Exact commands: any appended masking (`|| true`, `; exit 0`) would turn a failure green.
AUDIT_RUN = "python3 scripts/dependency_alert.py audit"
NOTIFY_RUN = 'python3 scripts/dependency_alert.py notify --kind "$KIND"'


@pytest.fixture(scope="module")
def workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text())


def strings(node: object) -> list[str]:
    if isinstance(node, dict):
        return [s for value in node.values() for s in strings(value)]
    if isinstance(node, list):
        return [s for value in node for s in strings(value)]
    return [node] if isinstance(node, str) else []


def expression(value: str, pattern: str) -> re.Match[str]:
    match = re.fullmatch(r"\$\{\{\s*" + pattern + r"\s*\}\}", value)
    assert match, value
    return match


def step_running(job: dict, command: str) -> dict:
    (step,) = [s for s in job["steps"] if "scripts/dependency_alert.py" in s.get("run", "")]
    assert step["run"] == command
    return step


def test_runs_only_once_a_day_on_its_schedule(workflow: dict) -> None:
    triggers = workflow[True]  # YAML 1.1: PyYAML loads the bare `on` key as True.
    assert set(triggers) == {"schedule"}
    (schedule,) = triggers["schedule"]
    minute, hour, *rest = schedule["cron"].split()
    assert minute.isdigit() and hour.isdigit() and rest == ["*", "*", "*"]


def test_only_notify_can_write_issues_with_the_built_in_token(workflow: dict) -> None:
    jobs = workflow["jobs"]
    assert set(jobs) == {"audit", "notify"}
    assert workflow["permissions"] == {}
    assert jobs["audit"]["permissions"] == {"contents": "read"}
    assert jobs["notify"]["permissions"] == {"contents": "read", "issues": "write"}
    assert not [s for s in strings(workflow) if "secrets." in s]
    assert not [s for s in strings(jobs["audit"]) if "github.token" in s]
    assert step_running(jobs["notify"], NOTIFY_RUN)["env"]["GITHUB_TOKEN"] == "${{ github.token }}"
    checkouts = [
        step
        for job in jobs.values()
        for step in job["steps"]
        if step.get("uses", "").startswith("actions/checkout@")
    ]
    assert checkouts
    assert all((s.get("with") or {}).get("persist-credentials") is False for s in checkouts)


def test_notify_runs_after_every_failed_audit(workflow: dict) -> None:
    notify = workflow["jobs"]["notify"]
    assert notify["needs"] == "audit"
    # Exactly failure(): any narrowing (e.g. on a nonempty kind) drops setup and timeout alerts.
    assert notify["if"].removeprefix("${{").removesuffix("}}").strip() == "failure()"


def test_the_audit_verdict_reaches_the_notifier(workflow: dict) -> None:
    audit, notify = workflow["jobs"]["audit"], workflow["jobs"]["notify"]
    kind = step_running(notify, NOTIFY_RUN)["env"]["KIND"]
    output = expression(kind, r"needs\.audit\.outputs\.([\w-]+)").group(1)
    step_id = expression(audit["outputs"][output], r"steps\.([\w-]+)\.outputs\.kind").group(1)
    assert step_running(audit, AUDIT_RUN).get("id") == step_id


def test_notify_serializes_without_canceling_queued_alerts(workflow: dict) -> None:
    concurrency = workflow["jobs"]["notify"]["concurrency"]
    assert concurrency["group"]
    assert concurrency["queue"] == "max"
    assert not concurrency.get("cancel-in-progress")


def test_deadlines_sit_on_steps_and_errors_stay_failures(workflow: dict) -> None:
    for job in workflow["jobs"].values():
        # A job-level timeout cancels the audit job, which skips notify.
        assert "timeout-minutes" not in job
        assert not job.get("continue-on-error")
        for step in job["steps"]:
            assert step["timeout-minutes"] > 0
            assert not step.get("continue-on-error")
            assert "||" not in step.get("run", "")
