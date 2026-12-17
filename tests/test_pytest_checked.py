"""scripts/pytest_checked.py starts pytest once, and only after every configured service is ready.

Probe tools are fakes on PATH (or real curl against a loopback server); the started pytest runs
a throwaway test file, never this suite, so no test here touches a configured test service.
"""

import http.server
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import conftest
import pytest

from chriek.config import ConfigError, Role, Settings

pytestmark = [pytest.mark.sqlite, pytest.mark.local_storage]

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "pytest_checked.py"
# Runs the CLI with short waits; users get the script's fixed defaults.
FAST = (
    "import sys; sys.path.insert(0, sys.argv.pop(1)); import pytest_checked as m; "
    "m.TOTAL_WAIT, m.PROBE_TIMEOUT, m.RETRY_INTERVAL = 2, 1, 0.05; sys.exit(m.main(sys.argv[1:]))"
)
SECRET = "pw-SENTINEL-4711"
POSTGRES = f"postgresql+psycopg://chriek:{SECRET}@127.0.0.1:55432/postgres"
S3 = f"http://AKSENTINEL:{SECRET}@127.0.0.1:59000/chriek-test"
PROBE_OUTPUT = "PROBE-OUTPUT-SENTINEL"
TARGET = """
import os
from pathlib import Path


def test_pass():
    with Path(os.environ["MARKER"]).open("a") as marker:
        marker.write("ran\\n")


def test_fail():
    assert False
"""


class World:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.bin = root / "bin"
        self.bin.mkdir()
        self.target = root / "target"
        self.target.mkdir()
        (self.target / "test_target.py").write_text(TARGET)
        self.marker = root / "marker"

    def fake(self, tool: str, fails: int = 0, hang: bool = False) -> None:
        """A probe tool failing (exit 2) its first `fails` calls, then succeeding."""
        script = self.bin / tool
        script.write_text(
            "#!/bin/sh\n"
            f'echo "$*" >> "{self.root}/{tool}.log"\n'
            '[ -z "${CHRIEK_TEST_POSTGRES_URL+x}${CHRIEK_TEST_S3_URL+x}" ] || '
            f'touch "{self.root}/{tool}.leak"\n'
            f'echo {PROBE_OUTPUT} "$*"; echo {PROBE_OUTPUT} "$*" >&2\n'
            + ("exec sleep 60\n" if hang else "")
            + f'n=$(wc -l < "{self.root}/{tool}.log")\n'
            + f'[ "$n" -gt {fails} ] || exit 2\n'
        )
        script.chmod(0o755)

    def calls(self, tool: str) -> list[str]:
        log = self.root / f"{tool}.log"
        return log.read_text().splitlines() if log.exists() else []

    def runs(self) -> int:
        return len(self.marker.read_text().splitlines()) if self.marker.exists() else 0

    def run(self, settings: dict[str, str], *args: str, fast: bool = True, path: str = ""):
        env = {k: v for k, v in os.environ.items() if not k.startswith("CHRIEK_TEST_")}
        env |= settings | {
            "MARKER": str(self.marker),
            "PATH": path or f"{self.bin}{os.pathsep}{os.environ['PATH']}",
        }
        command = ["-c", FAST, str(SCRIPT.parent)] if fast else [str(SCRIPT)]
        result = subprocess.run(
            [
                sys.executable,
                *command,
                *(args or ("test_target.py", "-k", "pass", "-p", "no:cacheprovider")),
            ],
            cwd=self.target,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        for text in (result.stdout, result.stderr):
            assert SECRET not in text
            assert "AKSENTINEL" not in text
            assert PROBE_OUTPUT not in text
        for tool in ("pg_isready", "curl"):
            assert all(SECRET not in c and "AKSENTINEL" not in c for c in self.calls(tool))
            assert not (self.root / f"{tool}.leak").exists(), f"{tool} saw a CHRIEK_TEST_ URL"
        return result


@pytest.fixture
def world(tmp_path: Path) -> World:
    w = World(tmp_path)
    w.fake("pg_isready")
    w.fake("curl")
    return w


@pytest.mark.parametrize(
    ("settings", "pg_calls", "curl_calls"),
    [
        ({}, [], []),
        (
            {"CHRIEK_TEST_POSTGRES_URL": POSTGRES},
            ["-q -h 127.0.0.1 -p 55432 -U chriek -t 1"],
            [],
        ),
        ({"CHRIEK_TEST_S3_URL": S3}, [], ["-fsS --max-time 1 http://127.0.0.1:59000/health"]),
        (
            {"CHRIEK_TEST_S3_URL": f"https://AKSENTINEL:{SECRET}@127.0.0.1:59443/chriek-test"},
            [],
            ["-fsS --max-time 1 https://127.0.0.1:59443/health"],
        ),
        (
            {"CHRIEK_TEST_POSTGRES_URL": f"postgresql://chriek:{SECRET}%40x@127.0.0.1:55432/db"},
            ["-q -h 127.0.0.1 -p 55432 -U chriek -t 1"],
            [],
        ),
        # libpq's default host and port, as the test engine gets them.
        ({"CHRIEK_TEST_POSTGRES_URL": "postgresql:///db"}, ["-q -t 1"], []),
        (
            {"CHRIEK_TEST_POSTGRES_URL": POSTGRES, "CHRIEK_TEST_S3_URL": S3},
            ["-q -h 127.0.0.1 -p 55432 -U chriek -t 1"],
            ["-fsS --max-time 1 http://127.0.0.1:59000/health"],
        ),
    ],
)
def test_probes_exactly_the_configured_services_then_runs_pytest(
    world, settings, pg_calls, curl_calls
):
    result = world.run(settings)
    assert result.returncode == 0, result.stderr
    assert world.calls("pg_isready") == pg_calls
    assert world.calls("curl") == curl_calls
    assert world.runs() == 1


def test_probes_get_no_test_urls_but_pytest_gets_them_unchanged(world):
    (world.target / "test_env.py").write_text(
        "import os\n\n\ndef test_env():\n"
        f"    assert os.environ['CHRIEK_TEST_POSTGRES_URL'] == {POSTGRES!r}\n"
        f"    assert os.environ['CHRIEK_TEST_S3_URL'] == {S3!r}\n"
    )
    settings = {"CHRIEK_TEST_POSTGRES_URL": POSTGRES, "CHRIEK_TEST_S3_URL": S3}
    result = world.run(settings, "test_env.py", "-p", "no:cacheprovider")
    assert result.returncode == 0
    assert len(world.calls("pg_isready")) == len(world.calls("curl")) == 1


@pytest.mark.parametrize(
    ("query", "args", "endpoint"),
    [
        ("host=/run/pg&port=6000", "-h /run/pg -p 6000", "/run/pg:6000"),
        ("host=127.0.0.1:55433", "-h 127.0.0.1 -p 55433", "127.0.0.1:55433"),
        ("host=h1:5432&host=h2:5433", "-h h1,h2 -p 5432,5433", "h1,h2:5432,5433"),
    ],
)
def test_postgres_host_and_port_may_come_from_the_query(world, query, args, endpoint):
    result = world.run({"CHRIEK_TEST_POSTGRES_URL": f"postgresql://chriek:{SECRET}@/db?{query}"})
    assert result.returncode == 0, result.stderr
    assert world.calls("pg_isready") == [f"-q {args} -U chriek -t 1"]
    assert f"PostgreSQL at {endpoint} is ready" in result.stderr
    assert world.runs() == 1


def test_pytest_arguments_and_exit_status_pass_through_unchanged(world):
    settings = {"CHRIEK_TEST_POSTGRES_URL": POSTGRES}
    failed = world.run(settings, "test_target.py", "-k", "fail", "-p", "no:cacheprovider")
    assert failed.returncode == 1
    assert "1 failed, 1 deselected" in failed.stdout
    usage = world.run(settings, "--no-such-option")
    assert usage.returncode == 4
    assert "--no-such-option" in usage.stderr
    assert world.runs() == 0


def test_default_timings_start_pytest_when_services_are_ready(world):
    settings = {"CHRIEK_TEST_POSTGRES_URL": POSTGRES, "CHRIEK_TEST_S3_URL": S3}
    start = time.monotonic()
    result = world.run(settings, fast=False)
    assert time.monotonic() - start < 10
    assert result.returncode == 0, result.stderr
    assert "1 passed, 1 deselected" in result.stdout
    assert world.calls("pg_isready") == ["-q -h 127.0.0.1 -p 55432 -U chriek -t 5"]
    assert world.runs() == 1


def test_default_timings_start_pytest_promptly_without_services(world):
    start = time.monotonic()
    result = world.run({}, fast=False)
    assert time.monotonic() - start < 10
    assert result.returncode == 0, result.stderr
    assert "1 passed, 1 deselected" in result.stdout
    assert world.calls("pg_isready") == world.calls("curl") == []
    assert world.runs() == 1


def test_waits_for_services_that_are_still_starting(world):
    world.fake("pg_isready", fails=3)
    world.fake("curl", fails=2)
    result = world.run({"CHRIEK_TEST_POSTGRES_URL": POSTGRES, "CHRIEK_TEST_S3_URL": S3})
    assert result.returncode == 0, result.stderr
    assert len(world.calls("pg_isready")) == 4
    assert len(world.calls("curl")) == 3
    assert "PostgreSQL at 127.0.0.1:55432 is ready" in result.stderr
    assert "S3 at 127.0.0.1:59000 is ready" in result.stderr
    assert world.runs() == 1


def test_reports_every_unavailable_service_and_skips_pytest(world):
    world.fake("pg_isready", fails=1000)
    world.fake("curl", fails=1000)
    result = world.run({"CHRIEK_TEST_POSTGRES_URL": POSTGRES, "CHRIEK_TEST_S3_URL": S3})
    assert result.returncode == 1
    assert result.stderr.splitlines() == [
        "pytest not started: CHRIEK_TEST_POSTGRES_URL: PostgreSQL at 127.0.0.1:55432 not ready "
        "within 2s (pg_isready exit status 2); start it, or unset CHRIEK_TEST_POSTGRES_URL to "
        "test without it",
        "pytest not started: CHRIEK_TEST_S3_URL: S3 at 127.0.0.1:59000 not ready within 2s "
        "(curl exit status 2); start it, or unset CHRIEK_TEST_S3_URL to test without it",
    ]
    assert len(world.calls("curl")) > 1
    assert world.runs() == 0


def test_reports_invalid_postgres_and_unavailable_s3_together(world):
    world.fake("curl", fails=1000)
    result = world.run({"CHRIEK_TEST_POSTGRES_URL": "", "CHRIEK_TEST_S3_URL": S3})
    assert result.returncode == 1
    assert result.stderr.splitlines() == [
        "pytest not started: CHRIEK_TEST_POSTGRES_URL is set but empty: set it to a service URL "
        "or unset it",
        "pytest not started: CHRIEK_TEST_S3_URL: S3 at 127.0.0.1:59000 not ready within 2s "
        "(curl exit status 2); start it, or unset CHRIEK_TEST_S3_URL to test without it",
    ]
    assert world.calls("curl")
    assert world.calls("pg_isready") == []
    assert world.runs() == 0


def test_a_hanging_probe_is_cut_off_within_the_wait(world):
    world.fake("pg_isready", hang=True)
    start = time.monotonic()
    result = world.run({"CHRIEK_TEST_POSTGRES_URL": POSTGRES})
    assert time.monotonic() - start < 10
    assert result.returncode == 1
    assert "(pg_isready timed out)" in result.stderr
    assert world.runs() == 0


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (
            {"CHRIEK_TEST_POSTGRES_URL": ""},
            "CHRIEK_TEST_POSTGRES_URL is set but empty: set it to a service URL or unset it",
        ),
        (
            {"CHRIEK_TEST_POSTGRES_URL": f"mysql://u:{SECRET}@h/db"},
            "CHRIEK_TEST_POSTGRES_URL is not a postgresql:// URL",
        ),
        (
            {"CHRIEK_TEST_POSTGRES_URL": f"postgresql://u:{SECRET}@h:notaport/db"},
            "CHRIEK_TEST_POSTGRES_URL is not a valid database URL",
        ),
        (
            {"CHRIEK_TEST_POSTGRES_URL": f"not a url {SECRET}"},
            "CHRIEK_TEST_POSTGRES_URL is not a valid database URL",
        ),
        *(
            (
                {"CHRIEK_TEST_POSTGRES_URL": url},
                "CHRIEK_TEST_POSTGRES_URL must percent-encode every @ as %40, except the one "
                "before the host",
            )
            for url in (
                f"postgresql://u:pw@{SECRET}@127.0.0.1:55432/db",
                f"postgresql://u:pw/{SECRET}@127.0.0.1:55432/db",
            )
        ),
        (
            {"CHRIEK_TEST_POSTGRES_URL": f"postgresql://u%00x:{SECRET}@127.0.0.1:55432/db"},
            "CHRIEK_TEST_POSTGRES_URL must not contain NUL characters (also as %00) or raw "
            "invalid UTF-8",
        ),
        (
            {"CHRIEK_TEST_S3_URL": ""},
            "CHRIEK_TEST_S3_URL is set but empty: set it to a service URL or unset it",
        ),
        (
            {
                "CHRIEK_TEST_POSTGRES_URL": (
                    f"postgresql://u:{SECRET}@/db?host=h1&host=h2&port=1&port=2&port=3"
                )
            },
            "CHRIEK_TEST_POSTGRES_URL is not a valid database URL",
        ),
        *(
            (
                {"CHRIEK_TEST_S3_URL": url},
                "CHRIEK_TEST_S3_URL is not an http(s)://ACCESS_KEY:SECRET@host:port/bucket URL",
            )
            for url in (
                f"http://AKSENTINEL:{SECRET}@127.0.0.1/chriek-test",
                f"ftp://AKSENTINEL:{SECRET}@127.0.0.1:59000/chriek-test",
                "http://127.0.0.1:59000/chriek-test",
                "http://AKSENTINEL@127.0.0.1:59000/chriek-test",
                f"http://:{SECRET}@127.0.0.1:59000/chriek-test",
                f"http://AKSENTINEL:{SECRET}@127.0.0.1:59000/",
                f"http://AKSENTINEL:{SECRET}@:59000/chriek-test",
                f"http://AKSENTINEL:{SECRET}@127.0.0.1:notaport/chriek-test",
                f"http://AKSENTINEL:se\uff03{SECRET}@127.0.0.1:59000/chriek-test",
            )
        ),
    ],
)
def test_invalid_settings_fail_without_probing(world, settings, message):
    result = world.run(settings)
    assert result.returncode == 1
    assert result.stderr.splitlines() == [f"pytest not started: {message}"]
    assert world.calls("pg_isready") == world.calls("curl") == []
    assert world.runs() == 0


def test_missing_probe_tools_are_reported_per_service(world, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    settings = {"CHRIEK_TEST_POSTGRES_URL": POSTGRES, "CHRIEK_TEST_S3_URL": S3}
    result = world.run(settings, path=str(empty))
    assert result.returncode == 1
    assert result.stderr.splitlines() == [
        "pytest not started: CHRIEK_TEST_POSTGRES_URL: cannot run pg_isready (PostgreSQL client "
        "tools); install it or unset CHRIEK_TEST_POSTGRES_URL to test without PostgreSQL",
        "pytest not started: CHRIEK_TEST_S3_URL: cannot run curl; install it or unset "
        "CHRIEK_TEST_S3_URL to test without S3",
    ]
    assert world.runs() == 0


@pytest.mark.parametrize("status", [200, 503])
def test_real_curl_checks_the_origin_health_without_credentials(world, status):
    requests = []

    class Health(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append((self.path, self.headers.get("Authorization")))
            self.send_response(status if self.path == "/health" else 404)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Health)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    # No user .curlrc, and loopback bypasses any proxy: a dead one here proves the bypass.
    config = world.root / "curl-config"
    config.mkdir()
    isolated = {
        **{name: str(config) for name in ("CURL_HOME", "XDG_CONFIG_HOME", "HOME")},
        **{name: "http://127.0.0.1:9" for name in ("http_proxy", "HTTP_PROXY", "ALL_PROXY")},
        **{name: "127.0.0.1,localhost" for name in ("NO_PROXY", "no_proxy")},
    }
    try:
        (world.bin / "curl").unlink()
        port = server.server_address[1]
        url = f"http://AKSENTINEL:{SECRET}@127.0.0.1:{port}/chriek-test/sub"
        result = world.run(isolated | {"CHRIEK_TEST_S3_URL": url})
    finally:
        server.shutdown()
        server.server_close()
    assert requests
    assert set(requests) == {("/health", None)}
    if status == 200:
        assert result.returncode == 0, result.stderr
        assert len(requests) == 1
        assert world.runs() == 1
    else:
        assert result.returncode == 1
        assert "(curl exit status 22)" in result.stderr
        assert world.runs() == 0


@pytest.mark.parametrize("option", ["service=demo", "hostaddr=127.0.0.2"])
def test_postgres_targets_libpq_would_resolve_elsewhere_are_refused_unprobed(world, option):
    url = f"postgresql://chriek:{SECRET}@127.0.0.1:55432/db?{option}"
    result = world.run({"CHRIEK_TEST_POSTGRES_URL": url})
    assert result.returncode == 1
    name = option.partition("=")[0]
    assert result.stderr.splitlines() == [
        f"pytest not started: CHRIEK_TEST_POSTGRES_URL sets the query option {name}, which "
        "this preflight cannot probe: use host and port instead, or run pytest directly"
    ]
    assert world.calls("pg_isready") == []
    assert world.runs() == 0


def test_ipv6_s3_endpoint_is_the_origin_the_probe_checks(world, monkeypatch):
    url = f"http://AKSENTINEL:{SECRET}@[::1]:9000/chriek-test"
    monkeypatch.setattr(conftest, "S3_URL", url)
    assert conftest.s3_env("p")["CHRIEK_S3_ENDPOINT_URL"] == "http://[::1]:9000"
    result = world.run({"CHRIEK_TEST_S3_URL": url})
    assert result.returncode == 0, result.stderr
    assert world.calls("curl") == ["-fsS --max-time 1 http://[::1]:9000/health"]
    assert "S3 at [::1]:9000 is ready" in result.stderr


@pytest.mark.parametrize(
    ("break_tool", "message"),
    [
        (
            lambda tool: tool.unlink(),
            "cannot run pg_isready (PostgreSQL client tools); install it or unset "
            "CHRIEK_TEST_POSTGRES_URL to test without PostgreSQL",
        ),
        (
            lambda tool: tool.chmod(0o644),
            "cannot run pg_isready (PostgreSQL client tools) (Permission denied); repair the "
            "pg_isready on PATH or unset CHRIEK_TEST_POSTGRES_URL to test without PostgreSQL",
        ),
        (
            lambda tool: tool.write_text("not a program\n"),
            "cannot run pg_isready (PostgreSQL client tools) (Exec format error); repair the "
            "pg_isready on PATH or unset CHRIEK_TEST_POSTGRES_URL to test without PostgreSQL",
        ),
        (
            # Installed, but the kernel reports ENOENT for its missing interpreter.
            lambda tool: tool.write_text("#!/nonexistent/sh\nexit 0\n"),
            "cannot run pg_isready (PostgreSQL client tools) (interpreter or loader not found); "
            "repair the pg_isready on PATH or unset CHRIEK_TEST_POSTGRES_URL to test without "
            "PostgreSQL",
        ),
    ],
    ids=["missing", "permission", "format", "interpreter"],
)
def test_unusable_probe_tools_fail_closed_with_safe_advice(world, break_tool, message):
    break_tool(world.bin / "pg_isready")
    # Only the broken tool's directory: a working pg_isready later on PATH would run instead.
    result = world.run({"CHRIEK_TEST_POSTGRES_URL": POSTGRES}, path=str(world.bin))
    assert result.returncode == 1
    assert result.stderr.splitlines() == [
        f"pytest not started: CHRIEK_TEST_POSTGRES_URL: {message}"
    ]
    assert str(world.root) not in result.stderr
    assert world.runs() == 0


@pytest.fixture
def preflight(monkeypatch):
    """The script's module in-process, with no CHRIEK_TEST_* setting of this run."""
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    import pytest_checked

    for setting in pytest_checked.SETTINGS:
        monkeypatch.delenv(setting, raising=False)
    return pytest_checked


class Clock:
    """A fake monotonic clock; each probe tool call takes its tool's duration and fails,
    unless the tool is in `ready`."""

    def __init__(self, durations: dict[str, float], ready: tuple[str, ...] = ()) -> None:
        self.now = 0.0
        self.durations = durations
        self.ready = ready
        self.events: list[tuple] = []  # ("sleep", seconds) or (tool, start, tool timeout, wait)

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.events.append(("sleep", seconds))
        self.now += seconds

    def run(self, command, *, timeout, **_):
        flag = "-t" if command[0] == "pg_isready" else "--max-time"
        self.events.append((command[0], self.now, int(command[command.index(flag) + 1]), timeout))
        self.now += self.durations[command[0]]
        return subprocess.CompletedProcess(command, 0 if command[0] in self.ready else 2)


@pytest.fixture
def clock(preflight, monkeypatch):
    def make(durations: dict[str, float], ready: tuple[str, ...] = ()) -> Clock:
        fake = Clock(durations, ready)
        monkeypatch.setattr(preflight, "time", fake)
        monkeypatch.setattr(preflight.subprocess, "run", fake.run)
        return fake

    return make


def test_attempts_get_bounded_timeouts_and_failed_rounds_pause(preflight, clock, monkeypatch):
    monkeypatch.setenv("CHRIEK_TEST_POSTGRES_URL", POSTGRES)
    fake = clock({"pg_isready": 0.7})
    failures = preflight.check()
    deadline, limit = preflight.TOTAL_WAIT, preflight.PROBE_TIMEOUT
    calls = fake.events[0::2]
    assert len(calls) > 2
    assert all(tool == "pg_isready" for tool, *_ in calls)
    # A pause between every two attempts, none after the last.
    assert fake.events[1::2] == [("sleep", preflight.RETRY_INTERVAL)] * (len(calls) - 1)
    for _, start, timeout, wait in calls:
        assert start < deadline
        # Positive, at most the per-attempt limit, and the remaining budget rounded up.
        assert 1 <= timeout <= limit
        assert timeout < deadline - start + 1
        assert wait == timeout + 1
    assert calls[-1][2] < limit  # the last attempt had less than the limit left
    assert failures == [
        "CHRIEK_TEST_POSTGRES_URL: PostgreSQL at 127.0.0.1:55432 not ready within 30s "
        "(pg_isready exit status 2); start it, or unset CHRIEK_TEST_POSTGRES_URL to test "
        "without it"
    ]


def test_no_retry_once_the_deadline_passes_mid_round(preflight, clock, monkeypatch):
    monkeypatch.setenv("CHRIEK_TEST_POSTGRES_URL", POSTGRES)
    monkeypatch.setenv("CHRIEK_TEST_S3_URL", S3)
    # Rounds start every 4.5s; the one at 27s ends its PostgreSQL attempt at the 30s deadline.
    fake = clock({"pg_isready": 3.0, "curl": 0.5})
    failures = preflight.check()
    calls = [event for event in fake.events if event[0] != "sleep"]
    assert all(start < preflight.TOTAL_WAIT for _, start, *_ in calls)
    assert [call[:2] for call in calls[-2:]] == [("curl", 25.5), ("pg_isready", 27.0)]
    assert failures == [
        "CHRIEK_TEST_POSTGRES_URL: PostgreSQL at 127.0.0.1:55432 not ready within 30s "
        "(pg_isready exit status 2); start it, or unset CHRIEK_TEST_POSTGRES_URL to test "
        "without it",
        "CHRIEK_TEST_S3_URL: S3 at 127.0.0.1:59000 not ready within 30s (curl exit status 2); "
        "start it, or unset CHRIEK_TEST_S3_URL to test without it",
    ]


def test_a_service_first_reached_after_the_deadline_still_gets_one_attempt(
    preflight, clock, monkeypatch, capsys
):
    monkeypatch.setenv("CHRIEK_TEST_POSTGRES_URL", POSTGRES)
    monkeypatch.setenv("CHRIEK_TEST_S3_URL", S3)
    # PostgreSQL's first attempt outlasts the whole wait; S3 has not been tried yet.
    fake = clock({"pg_isready": preflight.TOTAL_WAIT + 1, "curl": 0.0}, ready=("curl",))
    failures = preflight.check()
    # One attempt each, no pause or retry; the late one still gets a positive timeout.
    assert fake.events == [
        ("pg_isready", 0.0, preflight.PROBE_TIMEOUT, preflight.PROBE_TIMEOUT + 1),
        ("curl", preflight.TOTAL_WAIT + 1, 1, 2),
    ]
    assert "S3 at 127.0.0.1:59000 is ready" in capsys.readouterr().err
    assert failures == [
        "CHRIEK_TEST_POSTGRES_URL: PostgreSQL at 127.0.0.1:55432 not ready within 30s "
        "(pg_isready exit status 2); start it, or unset CHRIEK_TEST_POSTGRES_URL to test "
        "without it"
    ]


# One table for both PostgreSQL URL readers: None means valid, else the error after the setting.
AT = "must percent-encode every @ as %40, except the one before the host"
CONNINFO = "must not contain NUL characters (also as %00) or raw invalid UTF-8"
POSTGRES_URLS = [
    (f"postgresql://u:{SECRET}@h:notaport/db", "is not a valid database URL"),
    (f"not a url {SECRET}", "is not a valid database URL"),
    (f"postgresql://u:pw@{SECRET}@h/db", AT),
    (f"postgresql://u:pw/{SECRET}@h/db", AT),
    (f"postgresql://h?user=u&password=pw@{SECRET}", AT),
    (f"postgresql://u%00:{SECRET}@h/db", CONNINFO),
    (f"postgresql://u\udcff:{SECRET}@h/db", CONNINFO),
    (f"postgresql://u:{SECRET}%00@h/db", CONNINFO),
    (f"postgresql://u:{SECRET}\udcff@h/db", CONNINFO),
    (f"postgresql://u:{SECRET}@h\udcff/db", CONNINFO),
    (f"postgresql://u:{SECRET}@h/d%00b", CONNINFO),
    (f"postgresql://u:{SECRET}@h/d\udcffb", CONNINFO),
    (f"postgresql://u:{SECRET}@h/db?app%00name=x", CONNINFO),
    (f"postgresql://u:{SECRET}@h/db?application_name=a\udcffb", CONNINFO),
    (f"postgresql://u:{SECRET}@h/db?options=a&options=b%00", CONNINFO),
    (f"postgresql://u:{SECRET}@h/db?options=a&options=b\udcff", CONNINFO),
    (f"postgresql://u:{SECRET}%40x@127.0.0.1:55432/db", None),
    (f"postgresql+psycopg://u:{SECRET}%2Fx%3F@127.0.0.1/db", None),
]


@pytest.mark.parametrize(("url", "error"), POSTGRES_URLS)
def test_application_config_and_preflight_share_postgres_url_rules(
    preflight, clock, monkeypatch, tmp_path, url, error
):
    env = conftest.base_env(tmp_path) | {"CHRIEK_DATABASE_URL": url}
    monkeypatch.setenv("CHRIEK_TEST_POSTGRES_URL", url)
    fake = clock({"pg_isready": 0.0})
    if error is None:
        password = Settings.from_env(env, Role.HOME).database.password
        assert password.startswith(SECRET) and password != SECRET
        preflight.check()
        assert fake.events  # probed
        return
    with pytest.raises(ConfigError) as raised:
        Settings.from_env(env, Role.HOME)
    assert str(raised.value) == f"CHRIEK_DATABASE_URL {error}"
    assert preflight.check() == [f"CHRIEK_TEST_POSTGRES_URL {error}"]
    assert fake.events == []  # never probed
