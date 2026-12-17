"""The scheduled dependency audit's classification and Issues alert (scripts/dependency_alert.py).

Offline: `audit` runs against a fake `uv` on PATH, and `notify` against an in-process fake
GitHub REST API. No request reaches GitHub.
"""

import json
import os
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "dependency_alert.py"
REPO = "owner/repo"
BOT = {"login": "github-actions[bot]", "type": "Bot"}
HUMAN = {"login": "someone", "type": "User"}
MARKER = "<!-- chriek-dependency-audit-alert run={run} attempt={attempt} -->"


# --- audit: run the gate, classify its outcome, publish the kind as a step output ---


def run_audit(tmp_path: Path, uv_script: str | None) -> tuple[int, str, str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    if uv_script is not None:
        uv = bin_dir / "uv"
        uv.write_text("#!/bin/sh\n" + uv_script)
        uv.chmod(0o755)
    output = tmp_path / "github_output"
    output.write_text("")
    env = {**os.environ, "PATH": str(bin_dir), "GITHUB_OUTPUT": str(output)}
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "audit"], capture_output=True, text=True, env=env
    )
    return result.returncode, result.stdout, output.read_text()


@pytest.mark.parametrize(
    ("uv_script", "kind"),
    [
        # Completed audit with findings.
        (
            'echo "VULNERABLE x==1: PYSEC-1" >&2\n'
            'echo "DEPENDENCY AUDIT FAILED: 1 known vulnerabilities" >&2\nexit 1\n',
            "vulnerable",
        ),
        # The gate's own operational failure.
        (
            'echo "DEPENDENCY AUDIT ERROR (operational, nothing proven): x" >&2\nexit 2\n',
            "operational",
        ),
        # The vulnerable verdict line with a non-1 exit (crashed after printing it): not proof.
        ('echo "DEPENDENCY AUDIT FAILED: 1 known vulnerabilities" >&2\nexit 2\n', "operational"),
        # Exit 1 without the gate's verdict (a crash before main, a launcher error): not proof.
        ('echo "Traceback: ModuleNotFoundError" >&2\nexit 1\n', "operational"),
        # Exit 0 without the pass verdict proves nothing either.
        ("exit 0\n", "operational"),
        # A verdict line followed by a contradicting exit code.
        ('echo "DEPENDENCY AUDIT PASSED: ok"\nexit 3\n', "operational"),
    ],
)
def test_every_unproven_or_vulnerable_audit_fails_with_its_kind(
    tmp_path: Path, uv_script: str, kind: str
) -> None:
    code, _, output = run_audit(tmp_path, uv_script)
    assert code != 0
    assert output == f"kind={kind}\n"


def test_clean_audit_passes_and_streams_the_gate_output(tmp_path: Path) -> None:
    code, stdout, output = run_audit(
        tmp_path,
        'echo "inventory: 3"\necho "DEPENDENCY AUDIT PASSED: every locked package"\nexit 0\n',
    )
    assert code == 0
    assert output == "kind=clean\n"
    assert "inventory: 3" in stdout


def test_missing_launcher_is_operational(tmp_path: Path) -> None:
    code, _, output = run_audit(tmp_path, None)
    assert code != 0
    assert output == "kind=operational\n"


# --- notify: one open, workflow-owned alert per failure episode ---


class FakeGitHub:
    """Issues REST endpoints the notifier uses, over an in-memory issue list."""

    def __init__(self, page_size: int = 2) -> None:
        self.issues: list[dict] = []
        self.comments: dict[int, list[str]] = {}
        self.page_size = page_size
        self.fail: re.Pattern[str] | None = None  # "METHOD path" requests answered with 500
        self.drop_assignees = False  # GitHub drops assignees it cannot assign
        self.tokens: set[str] = set()

    def add(self, user: dict, body: str, state: str = "open", **extra: object) -> dict:
        issue = {
            "number": max((i["number"] for i in self.issues), default=0) + 1,
            "title": "existing",
            "body": body,
            "user": user,
            "state": state,
            "assignees": [],
            **extra,
        }
        self.issues.append(issue)
        return issue

    def owned(self, run: int, attempt: int = 1, **kwargs: object) -> dict:
        return self.add(BOT, MARKER.format(run=run, attempt=attempt) + "\nold", **kwargs)


def serve(fake: FakeGitHub):
    prefix = f"/repos/{REPO}/issues"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def reply(self, status: int, payload: object, headers: dict | None = None) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def handle_any(self, method: str) -> None:
            fake.tokens.add(self.headers.get("Authorization", ""))
            url = urlparse(self.path)
            if fake.fail and fake.fail.fullmatch(f"{method} {url.path}"):
                return self.reply(500, {"message": "boom"})
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length)) if length else {}
            rest = url.path.removeprefix(prefix).strip("/").split("/")
            if method == "GET" and rest == [""]:
                query = parse_qs(url.query)
                assert query["state"] == ["open"]
                page = int(query.get("page", ["1"])[0])
                size = min(int(query["per_page"][0]), fake.page_size)
                open_issues = [i for i in fake.issues if i["state"] == "open"]
                chunk = open_issues[(page - 1) * size : page * size]
                headers = {}
                if page * size < len(open_issues):
                    headers["Link"] = (
                        f"<http://{self.headers['Host']}{prefix}?state=open&per_page="
                        f'{query["per_page"][0]}&page={page + 1}>; rel="next"'
                    )
                return self.reply(200, chunk, headers)
            if method == "POST" and rest == [""]:
                issue = fake.add(BOT, body["body"], title=body["title"])
                if not fake.drop_assignees:
                    issue["assignees"] = [{"login": name} for name in body.get("assignees", [])]
                return self.reply(201, issue)
            (issue,) = [i for i in fake.issues if i["number"] == int(rest[0])]
            if method == "PATCH" and len(rest) == 1:
                issue.update({k: body[k] for k in ("title", "body")})
                return self.reply(200, issue)
            if method == "POST" and rest[1:] == ["assignees"]:
                if not fake.drop_assignees:
                    known = {a["login"] for a in issue["assignees"]}
                    issue["assignees"] += [
                        {"login": n} for n in body["assignees"] if n not in known
                    ]
                return self.reply(201, issue)
            if method == "POST" and rest[1:] == ["comments"]:
                fake.comments.setdefault(issue["number"], []).append(body["body"])
                return self.reply(201, {})
            return self.reply(404, {"message": "unexpected"})

        def do_GET(self) -> None:
            self.handle_any("GET")

        def do_POST(self) -> None:
            self.handle_any("POST")

        def do_PATCH(self) -> None:
            self.handle_any("PATCH")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture
def github():
    fake = FakeGitHub()
    server = serve(fake)
    fake.url = f"http://127.0.0.1:{server.server_address[1]}"
    yield fake
    server.shutdown()
    server.server_close()


def run_notify(
    github: FakeGitHub, kind: str, run: int, attempt: int = 1
) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "GITHUB_TOKEN": "test-token",
        "GITHUB_API_URL": github.url,
        "GITHUB_SERVER_URL": "https://github.example",
        "GITHUB_REPOSITORY": REPO,
        "GITHUB_RUN_ID": str(9000 + run),
        "GITHUB_RUN_NUMBER": str(run),
        "GITHUB_RUN_ATTEMPT": str(attempt),
        "GITHUB_SHA": "abc123",
    }
    return subprocess.run(
        [sys.executable, str(SCRIPT), "notify", "--kind", kind],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def notify(github: FakeGitHub, kind: str, run: int, attempt: int = 1) -> int:
    return run_notify(github, kind, run, attempt).returncode


def assert_failed_with_annotation(result: subprocess.CompletedProcess[str], message: str) -> None:
    assert result.returncode != 0
    # The Actions workflow command must start its own stdout line to become an annotation.
    assert re.search(rf"^::error::{message}", result.stdout, re.MULTILINE), result.stdout


def run_url(run: int, attempt: int = 1) -> str:
    return f"https://github.example/{REPO}/actions/runs/{9000 + run}/attempts/{attempt}"


def owned_open(github: FakeGitHub) -> list[dict]:
    return [
        i
        for i in github.issues
        if i["state"] == "open"
        and i["user"] == BOT
        and i["body"].startswith("<!-- chriek-dependency-audit-alert ")
    ]


@pytest.mark.parametrize(
    ("kind", "title_word"),
    [("vulnerable", "vulnerabilities"), ("operational", "could not"), ("", "before")],
)
def test_first_failure_opens_an_assigned_alert_naming_the_failed_run(
    github: FakeGitHub, kind: str, title_word: str
) -> None:
    assert notify(github, kind, run=5) == 0
    [alert] = github.issues
    assert title_word in alert["title"]
    assert alert["body"].startswith(MARKER.format(run=5, attempt=1))
    assert run_url(5) in alert["body"]
    assert [a["login"] for a in alert["assignees"]] == ["dVelopment"]
    assert github.tokens == {"Bearer test-token"}


def test_repeats_update_the_one_open_alert_to_the_latest_failure(github: FakeGitHub) -> None:
    assert notify(github, "operational", run=5) == 0
    assert notify(github, "vulnerable", run=6) == 0
    assert notify(github, "vulnerable", run=6, attempt=2) == 0
    [alert] = owned_open(github)
    assert "vulnerabilities" in alert["title"]
    assert alert["body"].startswith(MARKER.format(run=6, attempt=2))
    assert run_url(6, 2) in alert["body"]
    assert [run_url(6) in c for c in github.comments[alert["number"]]] == [True, False]
    assert [a["login"] for a in alert["assignees"]] == ["dVelopment"]


def test_an_older_overlapping_run_never_overwrites_a_newer_alert(github: FakeGitHub) -> None:
    assert notify(github, "vulnerable", run=7) == 0
    before = json.dumps(github.issues)
    assert notify(github, "operational", run=6) == 0
    assert notify(github, "operational", run=7) == 0  # same attempt delivered twice
    assert json.dumps(github.issues) == before
    assert github.comments == {}


def test_of_several_open_alerts_only_the_highest_numbered_is_updated(github: FakeGitHub) -> None:
    # Listing order, issue number and recorded run disagree, across two pages: the first
    # listed records the newest run, the last listed is not the highest number.
    github.owned(run=9, number=3)
    github.owned(run=6, number=5)
    highest = github.owned(run=4, number=8)
    github.owned(run=2, number=6)
    others = json.dumps([i for i in github.issues if i is not highest])
    assert notify(github, "vulnerable", run=10) == 0
    assert [i["number"] for i in github.issues] == [3, 5, 8, 6]
    assert json.dumps([i for i in github.issues if i is not highest]) == others
    assert highest["body"].startswith(MARKER.format(run=10, attempt=1))
    assert run_url(10) in highest["body"]
    assert "vulnerabilities" in highest["title"]
    assert [a["login"] for a in highest["assignees"]] == ["dVelopment"]
    assert github.comments == {8: [f"Failed again: {run_url(10)}"]}


def test_alert_is_found_beyond_the_first_page(github: FakeGitHub) -> None:
    for _ in range(5):
        github.add(HUMAN, "unrelated")
    github.owned(run=3)
    assert notify(github, "vulnerable", run=4) == 0
    assert len(github.issues) == 6
    assert github.issues[5]["body"].startswith(MARKER.format(run=4, attempt=1))


def test_lookalikes_are_never_touched(github: FakeGitHub) -> None:
    marker = MARKER.format(run=1, attempt=1)
    lookalikes = [
        github.add(HUMAN, marker),  # forged marker, wrong author
        github.add({"login": "github-actions[bot]", "type": "User"}, marker),
        github.add({"login": "dependabot[bot]", "type": "Bot"}, marker),  # another GitHub App
        github.add(BOT, "another workflow's issue"),
        github.add(BOT, "quoted later:\n" + marker),
        github.add(BOT, marker, pull_request={"url": "x"}),  # a pull request, not an issue
    ]
    snapshot = json.dumps(lookalikes)
    assert notify(github, "vulnerable", run=2) == 0
    assert json.dumps(github.issues[:6]) == snapshot
    assert len(github.issues) == 7
    assert github.comments == {}


def test_after_manual_closure_the_next_failure_opens_a_fresh_alert(github: FakeGitHub) -> None:
    closed = github.owned(run=3, state="closed")
    assert notify(github, "operational", run=4) == 0
    assert closed["body"].startswith(MARKER.format(run=3, attempt=1))
    [alert] = owned_open(github)
    assert alert["number"] != closed["number"]


@pytest.mark.parametrize(
    ("setup", "fail"),
    [
        ("none", "GET /repos/owner/repo/issues"),
        ("none", "POST /repos/owner/repo/issues"),
        ("owned", "PATCH /repos/owner/repo/issues/1"),
        ("owned", "POST /repos/owner/repo/issues/1/assignees"),
        ("owned", "POST /repos/owner/repo/issues/1/comments"),
    ],
)
def test_api_errors_fail_the_notification(github: FakeGitHub, setup: str, fail: str) -> None:
    if setup == "owned":
        github.owned(run=1)
    github.fail = re.compile(fail)
    result = run_notify(github, "vulnerable", run=2)
    assert_failed_with_annotation(result, r"dependency audit alert failed: <HTTPError 500: ")


@pytest.mark.parametrize("setup", ["none", "owned"])
def test_an_unassignable_alert_fails_the_notification(github: FakeGitHub, setup: str) -> None:
    if setup == "owned":
        github.owned(run=1)
    github.drop_assignees = True
    result = run_notify(github, "vulnerable", run=2)
    [alert] = owned_open(github)
    assert_failed_with_annotation(
        result, rf"alert #{alert['number']} could not be assigned to dVelopment$"
    )
    # The alert itself still records the failure.
    assert alert["body"].startswith(MARKER.format(run=2, attempt=1))


def test_unknown_kind_is_rejected_without_touching_issues(github: FakeGitHub) -> None:
    github.owned(run=1)
    snapshot = json.dumps(github.issues)
    result = run_notify(github, "clean", run=2)
    assert result.returncode != 0
    assert "argument --kind: invalid choice: 'clean'" in result.stderr
    assert json.dumps(github.issues) == snapshot
    assert github.comments == {}
    assert github.tokens == set()  # rejected before any request
