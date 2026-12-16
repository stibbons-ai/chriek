"""Safety contract of the scheduled dependency audit (.github/workflows/dependency-audit.yml).

Parses the real workflow; it does not simulate GitHub-hosted behaviour.
"""

import re
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "dependency-audit.yml"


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
    script = f"scripts/dependency_alert.py {command}"
    (step,) = [s for s in job["steps"] if script in s.get("run", "")]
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


def test_notify_runs_only_after_a_failed_audit(workflow: dict) -> None:
    notify = workflow["jobs"]["notify"]
    assert notify["needs"] == "audit"
    condition = notify["if"].removeprefix("${{").removesuffix("}}")
    # Further `&&` clauses may narrow it; nothing may widen it beyond a failed audit.
    assert condition.split("&&")[0].strip() == "failure()"
    assert "||" not in condition


def test_the_audit_verdict_reaches_the_notifier(workflow: dict) -> None:
    audit, notify = workflow["jobs"]["audit"], workflow["jobs"]["notify"]
    notify_step = step_running(notify, "notify")
    variable = re.search(r'--kind "\$(\w+)"', notify_step["run"]).group(1)
    output = expression(notify_step["env"][variable], r"needs\.audit\.outputs\.([\w-]+)").group(1)
    step_id = expression(audit["outputs"][output], r"steps\.([\w-]+)\.outputs\.kind").group(1)
    assert step_running(audit, "audit").get("id") == step_id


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
