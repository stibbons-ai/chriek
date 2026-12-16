"""Scheduled dependency audit (.github/workflows/dependency-audit.yml): verdict and alert.

`audit` runs the gate (scripts/audit_dependencies.py), streams its output, writes
`kind=clean|vulnerable|operational` to $GITHUB_OUTPUT and exits 0 only for a proven clean run.
`vulnerable` needs the gate's exit 1 and its own verdict line; anything else unproven is
`operational`.

`notify --kind KIND` keeps one open, workflow-owned GitHub issue for the current failure
episode, assigned to ASSIGNEE: it opens one, or updates the open one if this run is newer than
the run it records. An empty KIND means the audit job failed or timed out before it classified
anything (checkout, setup, launcher, an interrupted audit). Owned means: opened by the workflow
token's bot user and starting with the alert marker. Any API error, or an alert left without its
assignee, exits 1.

Stdlib only: the notifier runs on the runner's own python3, without the project environment.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
GATE = ["uv", "run", "--locked", "python", "scripts/audit_dependencies.py"]
ASSIGNEE = "dVelopment"
BOT = "github-actions[bot]"
MARKER = "<!-- chriek-dependency-audit-alert run={run} attempt={attempt} -->"
MARKER_RE = re.compile(r"<!-- chriek-dependency-audit-alert run=(\d+) attempt=(\d+) -->")
TITLES = {
    "vulnerable": "Dependency audit: known vulnerabilities in locked dependencies",
    "operational": "Dependency audit: the audit could not complete (nothing proven)",
    "": "Dependency audit: the run failed or timed out before a verdict (nothing proven)",
}
SUMMARIES = {
    "vulnerable": "the audit found known vulnerabilities in locked dependencies",
    "operational": "the audit could not complete, so nothing was proven either way",
    "": "the run failed or timed out before the audit reached a verdict (checkout, setup, "
    "launcher or an interrupted audit), so nothing was proven either way",
}


def classify(returncode: int, lines: list[str]) -> str:
    if returncode == 0 and any(line.startswith("DEPENDENCY AUDIT PASSED") for line in lines):
        return "clean"
    if returncode == 1 and any(line.startswith("DEPENDENCY AUDIT FAILED:") for line in lines):
        return "vulnerable"
    return "operational"


def run_audit() -> int:
    lines: list[str] = []
    try:
        process = subprocess.Popen(  # noqa: S603
            GATE, cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
    except OSError as exc:
        print(f"cannot run {GATE[0]}: {exc}", flush=True)
        returncode = -1
    else:
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            lines.append(line)
        returncode = process.wait()
    kind = classify(returncode, lines)
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        output.write(f"kind={kind}\n")
    print(f"dependency audit: exit {returncode}, classified {kind}")
    return 0 if kind == "clean" else 1


class GitHub:
    def __init__(self) -> None:
        self.api = os.environ["GITHUB_API_URL"]
        self.repo = os.environ["GITHUB_REPOSITORY"]
        self.token = os.environ["GITHUB_TOKEN"]

    def request(self, method: str, url: str, payload: object = None) -> tuple[object, str]:
        """JSON response and its Link header; any HTTP or network error raises."""
        if not url.startswith("http"):
            url = f"{self.api}/repos/{self.repo}/{url}"
        request = urllib.request.Request(  # noqa: S310 - the Actions API URL
            url,
            method=method,
            data=None if payload is None else json.dumps(payload).encode(),
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {self.token}",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
            return json.load(response), response.headers.get("Link", "")

    def open_issues(self) -> list[dict]:
        """Every open issue and pull request, from the list endpoint (no search index lag)."""
        issues: list[dict] = []
        url = "issues?state=open&per_page=100"
        while url:
            page, link = self.request("GET", url)
            assert isinstance(page, list)
            issues += page
            match = re.search(r'<([^>]+)>;\s*rel="next"', link)
            url = match.group(1) if match else ""
        return issues


def recorded_run(issue: dict) -> tuple[int, int] | None:
    """The (run number, attempt) a workflow-owned open alert records; None if not owned."""
    if "pull_request" in issue or issue["user"]["login"] != BOT or issue["user"]["type"] != "Bot":
        return None
    match = MARKER_RE.match(issue.get("body") or "")
    return (int(match.group(1)), int(match.group(2))) if match else None


def assigned(issue: dict) -> bool:
    return any(a["login"].lower() == ASSIGNEE.lower() for a in issue["assignees"])


def notify(kind: str) -> int:
    github = GitHub()
    run, attempt = int(os.environ["GITHUB_RUN_NUMBER"]), int(os.environ["GITHUB_RUN_ATTEMPT"])
    url = (
        f"{os.environ['GITHUB_SERVER_URL']}/{github.repo}/actions/runs/"
        f"{os.environ['GITHUB_RUN_ID']}/attempts/{attempt}"
    )
    body = (
        f"{MARKER.format(run=run, attempt=attempt)}\n"
        f"The scheduled dependency audit failed: {SUMMARIES[kind]}.\n\n"
        f"- Failed run: {url}\n"
        f"- Run #{run}, attempt {attempt}, commit {os.environ['GITHUB_SHA']}\n\n"
        "The run log has the details. Later failed runs update this issue while it is open; "
        "close it once resolved, and the next failure opens a new one.\n"
    )
    owned = [(recorded_run(i), i) for i in github.open_issues()]
    owned = [(recorded, i) for recorded, i in owned if recorded is not None]
    if not owned:
        issue, _ = github.request(
            "POST", "issues", {"title": TITLES[kind], "body": body, "assignees": [ASSIGNEE]}
        )
        print(f"opened alert #{issue['number']}")
    else:
        # Only a manual reopen can leave several; the newest one is maintained.
        recorded, issue = max(owned, key=lambda pair: pair[1]["number"])
        if recorded >= (run, attempt):
            # Notifications queue in arrival order, not run order: never overwrite a newer run.
            print(f"alert #{issue['number']} already records run {recorded}; left unchanged")
            return 0
        number = issue["number"]
        github.request("PATCH", f"issues/{number}", {"title": TITLES[kind], "body": body})
        issue, _ = github.request("POST", f"issues/{number}/assignees", {"assignees": [ASSIGNEE]})
        github.request("POST", f"issues/{number}/comments", {"body": f"Failed again: {url}"})
        print(f"updated alert #{number}")
    if not assigned(issue):
        print(f"::error::alert #{issue['number']} could not be assigned to {ASSIGNEE}")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("audit")
    commands.add_parser("notify").add_argument("--kind", required=True, choices=list(TITLES))
    args = parser.parse_args(argv)
    if args.command == "audit":
        return run_audit()
    try:
        return notify(args.kind)
    except Exception as exc:
        print(f"::error::dependency audit alert failed: {exc!r}")
        raise


if __name__ == "__main__":
    sys.exit(main())
