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

import pytest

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
            "CHRIEK_TEST_POSTGRES_URL is not a database URL",
        ),
        (
            {"CHRIEK_TEST_POSTGRES_URL": f"not a url {SECRET}"},
            "CHRIEK_TEST_POSTGRES_URL is not a database URL",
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
            "CHRIEK_TEST_POSTGRES_URL must not contain NUL characters (also as %00) in its user, "
            "host or port",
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
            "CHRIEK_TEST_POSTGRES_URL is not a database URL",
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


def test_real_curl_checks_the_origin_health_without_credentials(world):
    requests = []

    class Health(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append((self.path, self.headers.get("Authorization")))
            self.send_response(200 if self.path == "/health" else 404)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Health)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        (world.bin / "curl").unlink()
        port = server.server_address[1]
        url = f"http://AKSENTINEL:{SECRET}@127.0.0.1:{port}/chriek-test/sub"
        result = world.run({"CHRIEK_TEST_S3_URL": url})
    finally:
        server.shutdown()
        server.server_close()
    assert result.returncode == 0, result.stderr
    assert requests == [("/health", None)]
    assert world.runs() == 1
