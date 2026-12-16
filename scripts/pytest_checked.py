"""Run pytest once the test services named by CHRIEK_TEST_* settings accept connections.

Usage: uv run python scripts/pytest_checked.py [pytest arguments]

Probes, like CI's service health checks, each configured service: CHRIEK_TEST_POSTGRES_URL
with `pg_isready`, CHRIEK_TEST_S3_URL with `curl -fsS` against the endpoint's `/health`.
Unset settings are not probed. Starting services get about TOTAL_WAIT seconds to become ready.
If any configured service is invalid, missing its probe tool or not ready, this exits 1 with
one line per failing service and pytest does not run; otherwise it replaces itself with
`python -m pytest [pytest arguments]`, so pytest's exit status is the result.

Diagnostics never include credentials, URLs or probe output.
"""

import math
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlsplit

from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

SETTINGS = ("CHRIEK_TEST_POSTGRES_URL", "CHRIEK_TEST_S3_URL")
TOTAL_WAIT = 30.0
PROBE_TIMEOUT = 5.0
RETRY_INTERVAL = 1.0


@dataclass(frozen=True)
class Probe:
    setting: str
    service: str
    endpoint: str
    tool: str
    command: Callable[[int], list[str]]  # argv for one attempt with the given timeout in seconds


def postgres_probe(value: str) -> Probe:
    # Mirrors src/chriek/config.py:_database: a raw `@` outside the authority makes the parser
    # split the password into host or database names, which the probe would receive and print.
    if value.count("@") > 1 or re.search(r"://[^/?]*[/?].*@", value, re.DOTALL):
        raise ValueError("must percent-encode every @ as %40, except the one before the host")
    try:
        url = make_url(value)
    except ArgumentError, ValueError:
        raise ValueError("is not a database URL") from None
    if url.get_backend_name() != "postgresql":
        raise ValueError("is not a postgresql:// URL")
    try:
        # The dialect's connect arguments, as the test engine gets them (query hosts, host:port).
        params = url.get_dialect()().create_connect_args(url)[1]
    except ArgumentError, ValueError:
        raise ValueError("is not a database URL") from None
    host, port, user = (str(params.get(key) or "") for key in ("host", "port", "user"))
    if "\0" in host + port + user:  # subprocess cannot pass NUL in an argument
        raise ValueError("must not contain NUL characters (also as %00) in its user, host or port")
    args = [*(["-h", host] if host else []), *(["-p", port] if port else [])]
    if user:
        args += ["-U", user]
    return Probe(
        "CHRIEK_TEST_POSTGRES_URL",
        "PostgreSQL",
        f"{host or 'default host'}:{port or 'default port'}",
        "pg_isready (PostgreSQL client tools)",
        lambda timeout: ["pg_isready", "-q", *args, "-t", str(timeout)],
    )


def s3_probe(value: str) -> Probe:
    invalid = ValueError("is not an http(s)://ACCESS_KEY:SECRET@host:port/bucket URL")
    try:
        parts = urlsplit(value)
        port = parts.port
    except ValueError:
        raise invalid from None  # the parser's message may quote the credentials
    if not (
        parts.scheme in ("http", "https")
        and parts.hostname
        and port
        and parts.username
        and parts.password
        and parts.path.strip("/")
    ):
        raise invalid
    # The origin tests/conftest.py gives the S3 client, without credentials or bucket.
    origin = f"{parts.scheme}://{parts.hostname}:{port}"
    return Probe(
        "CHRIEK_TEST_S3_URL",
        "S3",
        f"{parts.hostname}:{port}",
        "curl",
        lambda timeout: ["curl", "-fsS", "--max-time", str(timeout), f"{origin}/health"],
    )


def attempt(probe: Probe, deadline: float, env: dict[str, str]) -> str | None:
    """None if the service is ready, else why not. Raises OSError if the tool cannot run."""
    # At least 1s: `pg_isready -t 0` waits forever.
    timeout = max(1, math.ceil(min(PROBE_TIMEOUT, deadline - time.monotonic())))
    command = probe.command(timeout)
    try:
        # Output is discarded unread: it may echo connection details.
        status = subprocess.run(  # noqa: S603
            command,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout + 1,
            check=False,
        ).returncode
    except subprocess.TimeoutExpired:
        return f"{command[0]} timed out"
    return f"{command[0]} exit status {status}" if status else None


def check() -> list[str]:
    """One diagnostic per configured service that is invalid, unprobeable or not ready."""
    failures = []
    pending: dict[Probe, str | None] = {}  # each probe's last failure
    for setting, parse in zip(SETTINGS, (postgres_probe, s3_probe), strict=True):
        value = os.environ.get(setting)
        if value is None:
            continue
        if not value:
            failures.append(f"{setting} is set but empty: set it to a service URL or unset it")
            continue
        try:
            pending[parse(value)] = None
        except ValueError as error:
            failures.append(f"{setting} {error}")

    # Probes need no credentials, so they never see the settings that carry them.
    env = {k: v for k, v in os.environ.items() if k not in SETTINGS} if pending else {}
    deadline = time.monotonic() + TOTAL_WAIT
    while True:
        for probe in list(pending):
            try:
                pending[probe] = attempt(probe, deadline, env)
            except OSError:
                failures.append(
                    f"{probe.setting}: cannot run {probe.tool}; install it or unset "
                    f"{probe.setting} to test without {probe.service}"
                )
                del pending[probe]
                continue
            if pending[probe] is None:
                print(f"{probe.service} at {probe.endpoint} is ready", file=sys.stderr)
                del pending[probe]
        if not pending or time.monotonic() + RETRY_INTERVAL >= deadline:
            break
        time.sleep(RETRY_INTERVAL)
    failures += [
        f"{probe.setting}: {probe.service} at {probe.endpoint} not ready within "
        f"{TOTAL_WAIT:g}s ({reason}); start it, or unset {probe.setting} to test without it"
        for probe, reason in pending.items()
    ]
    return failures


def main(args: list[str]) -> int:
    failures = check()
    if failures:
        for failure in failures:
            print(f"pytest not started: {failure}", file=sys.stderr)
        return 1
    os.execv(sys.executable, [sys.executable, "-m", "pytest", *args])  # noqa: S606


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
