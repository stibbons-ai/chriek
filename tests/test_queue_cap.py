"""Admission never grows one owner's queued jobs beyond CHRIEK_MAX_QUEUED_JOBS."""

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing

import pytest
from conftest import (
    ALICE,
    BOB,
    POSTGRES_URL,
    SMALL,
    FakeClock,
    StepBackend,
    base_env,
    connect_db,
    db_dump,
    post_job,
    running,
    submit,
    wait_for,
    watch_admission,
)
from sqlalchemy import event, text
from sqlalchemy.exc import OperationalError
from test_references import _fault_in_create

from chriek.config import Role, Settings
from chriek.store import JobStore


def queue_full(cap: int) -> dict[str, str]:
    return {
        "detail": f"queue full: at most {cap} queued jobs per owner; "
        "new jobs are accepted only while fewer are queued"
    }


def post(client, prompt: str, headers=ALICE):
    return post_job(client, prompt, headers=headers, **SMALL)


def db_file(tmp_path) -> str:
    return base_env(tmp_path)["CHRIEK_DB_PATH"]


def stored_prompts(tmp_path) -> list[str]:
    with connect_db(tmp_path) as db:
        return list(db.scalars(text("SELECT prompt FROM jobs ORDER BY seq")))


@pytest.mark.parametrize(
    ("env", "cap"),
    [
        ({"CHRIEK_MAX_QUEUED_JOBS": "2"}, 2),
        ({}, 100),
        ({"CHRIEK_MAX_QUEUED_JOBS": "150"}, 150),
        pytest.param(
            {"CHRIEK_MAX_QUEUED_JOBS": "2", "CHRIEK_DB_PATH": ":memory:"},
            2,
            marks=pytest.mark.sqlite,
        ),
    ],
    ids=["configured", "default", "above-default", "memory-db"],
)
def test_full_queue_rejects_with_429_without_storing_or_running_the_job(tmp_path, env, cap):
    backend = StepBackend()
    with running(tmp_path, backend=backend, **env) as client:
        running_job = submit(client, prompt="running", **SMALL)
        backend.wait_started(1)  # a running job doesn't count against the cap
        queued = [submit(client, prompt=f"queued-{n}", **SMALL) for n in range(cap)]

        rejected = post(client, "rejected")

        assert rejected.status_code == 429
        assert rejected.json() == queue_full(cap)
        assert "location" not in rejected.headers
        invalid = client.post("/jobs", headers=ALICE, json={"prompt": "x", "width": 17})
        assert invalid.status_code == 422, "validation comes before the queue limit"

        backend.step(cap + 2)
        for job in (running_job, *queued):
            assert wait_for(client, job["id"])["status"] == "succeeded"
        # FIFO: had the rejected job been stored, it would have run before this one.
        after = submit(client, prompt="after", **SMALL)
        assert wait_for(client, after["id"])["status"] == "succeeded"
    assert backend.prompts == ["running", *(f"queued-{n}" for n in range(cap)), "after"]


@pytest.mark.sqlite  # holds SQLite's write lock; Postgres admission takes no table lock
def test_full_queue_rejects_while_another_connection_holds_the_write_lock(tmp_path):
    backend = StepBackend()
    with running(tmp_path, backend=backend, CHRIEK_MAX_QUEUED_JOBS="1") as client:
        held = submit(client, prompt="running", **SMALL)
        backend.wait_started(1)
        queued = submit(client, prompt="queued", **SMALL)

        # Another connection holds the write lock across these requests. A rejection that
        # needed the lock would block for SQLite's busy timeout and then raise "database is
        # locked" (a 500 in production; TestClient re-raises it).
        writer = sqlite3.connect(db_file(tmp_path), timeout=0, isolation_level=None)
        try:
            writer.execute("BEGIN IMMEDIATE")
            for _ in range(3):
                rejected = post(client, "rejected")
                assert (rejected.status_code, rejected.json()) == (429, queue_full(1))
            assert client.get(f"/jobs/{queued['id']}", headers=ALICE).status_code == 200
        finally:
            writer.close()

        backend.step(2)
        for job in (held, queued):
            assert wait_for(client, job["id"])["status"] == "succeeded"
    assert stored_prompts(tmp_path) == ["running", "queued"]


def test_each_owner_has_an_independent_queue(tmp_path):
    backend = StepBackend()
    with running(tmp_path, backend=backend, CHRIEK_MAX_QUEUED_JOBS="1") as client:
        submit(client, prompt="alice-running", **SMALL)
        backend.wait_started(1)
        submit(client, prompt="alice-queued", **SMALL)
        assert post(client, "alice-over").status_code == 429

        bob_queued = post(client, "bob-queued", headers=BOB)
        bob_over = post(client, "bob-over", headers=BOB)

        assert bob_queued.status_code == 202
        assert (bob_over.status_code, bob_over.json()) == (429, queue_full(1))
        assert post(client, "alice-still-over").status_code == 429
        backend.step(3)
        assert wait_for(client, bob_queued.json()["id"], headers=BOB)["status"] == "succeeded"


def test_capacity_returns_once_a_queued_job_starts_running(tmp_path):
    backend = StepBackend()
    with running(tmp_path, backend=backend, CHRIEK_MAX_QUEUED_JOBS="1") as client:
        first = submit(client, prompt="first", **SMALL)
        backend.wait_started(1)
        second = submit(client, prompt="second", **SMALL)
        assert post(client, "too-early").status_code == 429

        backend.step()  # first finishes; the worker moves second from queued to running
        backend.wait_started(2)
        assert client.get(f"/jobs/{second['id']}", headers=ALICE).json()["status"] == "running"
        third = post(client, "third")
        assert third.status_code == 202, third.text
        assert post(client, "fourth").status_code == 429

        backend.step(2)
        for job in (first, second, third.json()):
            assert wait_for(client, job["id"])["status"] == "succeeded"
        # Finished jobs don't count either.
        assert post(client, "after").status_code == 202
        backend.wait_started(4)
        backend.step()
    assert backend.prompts == ["first", "second", "third", "after"]


def test_lowering_the_cap_rejects_until_the_queue_drains_below_it(tmp_path):
    # The operator lowers CHRIEK_MAX_QUEUED_JOBS from 5 to 2 and restarts while alice has more
    # queued. Her jobs stay queued; new ones wait until fewer than 2 are.
    before, after = StepBackend(), StepBackend()
    with running(tmp_path, backend=before, CHRIEK_MAX_QUEUED_JOBS="5") as old:
        submit(old, prompt="interrupted", **SMALL)
        before.wait_started(1)
        queued = [submit(old, prompt=f"queued-{n}", **SMALL)["id"] for n in range(4)]

        # A second process on the same database, as after a restart; its worker takes queued-0.
        with running(tmp_path, backend=after, CHRIEK_MAX_QUEUED_JOBS="2") as client:
            after.wait_started(1)  # 3 queued at cap 2; no worker queries until a step
            with watch_admission() as seen:
                rejected = post(client, "over")
            assert (rejected.status_code, rejected.json()) == (429, queue_full(2))
            assert seen == ["count 3"], "the early count alone rejects an over-cap queue"
            with watch_admission(stale_early_count=True) as seen:
                rejected = post(client, "stale")
            assert (rejected.status_code, rejected.json()) == (429, queue_full(2))
            assert seen == ["count 3", "insert"]

            after.step(1)
            after.wait_started(2)  # 2 queued: still at the cap
            assert post(client, "at-cap").status_code == 429
            after.step(1)
            after.wait_started(3)  # 1 queued
            accepted = post(client, "accepted")
            assert accepted.status_code == 202, accepted.text

            after.step(3)
            for job_id in (*queued, accepted.json()["id"]):
                assert wait_for(client, job_id)["status"] == "succeeded"
        before.step(1)  # the first process's render ends; its job was already failed
    assert after.prompts == [*(f"queued-{n}" for n in range(4)), "accepted"]
    assert stored_prompts(tmp_path) == [
        "interrupted",
        *(f"queued-{n}" for n in range(4)),
        "accepted",
    ]


class FailingStepBackend(StepBackend):
    """StepBackend whose render of the prompt "fails" raises once stepped."""

    def render(self, prompt, width, height, seed, references=()):
        image = super().render(prompt, width, height, seed, references)
        if prompt == "fails":
            raise RuntimeError("injected backend failure")
        return image


def test_failed_jobs_do_not_take_queue_capacity(tmp_path):
    backend = FailingStepBackend()
    with running(tmp_path, backend=backend, CHRIEK_MAX_QUEUED_JOBS="1") as client:
        failed = submit(client, prompt="fails", **SMALL)
        backend.step()
        assert wait_for(client, failed["id"])["status"] == "failed"
        held = submit(client, prompt="running", **SMALL)
        backend.wait_started(2)

        queued = post(client, "queued")
        assert queued.status_code == 202, "a failed job must not use the only queued slot"
        over = post(client, "over")
        assert (over.status_code, over.json()) == (429, queue_full(1))

        backend.step(2)
        for job in (held, queued.json()):
            assert wait_for(client, job["id"])["status"] == "succeeded"
    assert backend.prompts == ["fails", "running", "queued"]


def test_concurrent_submissions_through_separate_connections_never_exceed_the_cap(tmp_path):
    # Two app instances on one database file only to get independent SQLite connections
    # (one server per database is supported). Both workers stay busy so jobs stay queued.
    backend = StepBackend()
    cap, attempts = 3, 16
    env = {"CHRIEK_MAX_QUEUED_JOBS": str(cap)}
    with (
        running(tmp_path, backend=backend, **env) as one,
        running(tmp_path, backend=backend, **env) as two,
    ):
        busy = [submit(one, headers=BOB, prompt="busy-1", **SMALL)]
        backend.wait_started(1)
        busy.append(submit(two, headers=BOB, prompt="busy-2", **SMALL))
        backend.wait_started(2)

        start = threading.Barrier(attempts)

        def race(n: int):
            client = (one, two)[n % 2]
            start.wait(10)
            return post(client, f"race-{n}")

        with ThreadPoolExecutor(attempts) as pool:
            responses = list(pool.map(race, range(attempts)))

        statuses = sorted(response.status_code for response in responses)
        assert statuses == [202] * cap + [429] * (attempts - cap)
        admitted = [r.json() for r in responses if r.status_code == 202]
        assert sorted(p for p in stored_prompts(tmp_path) if p.startswith("race-")) == sorted(
            job["params"]["prompt"] for job in admitted
        )
        assert post(two, "bob-has-room", headers=BOB).status_code == 202

        backend.step(len(busy) + cap + 1)
        for job in admitted:
            assert wait_for(one, job["id"])["status"] == "succeeded"


@pytest.mark.sqlite  # reads SQLite's index catalog
def test_existing_database_gains_the_owner_queue_index_and_keeps_its_jobs(tmp_path):
    # A database file from before the owner/status index: same schema, no such index.
    path = tmp_path / "existing.db"
    store = JobStore(path)
    job = {"prompt": "p", "image_count": 2, "width": 16, "height": 16, "seed": 7}
    for n in range(4):
        store.create(owner="alice", now=float(n), max_queued=100, **job)
    succeeded, failed, _running = (store.claim_next(now=10.0) for _ in range(3))
    store.succeed(succeeded.id, {"backend": "fake"}, now=11.0)
    store.fail(failed.id, "boom", {"backend": "fake"}, now=12.0)
    store.close()

    def owner_status_indexes(db) -> list[str]:
        return [
            name
            for _, name, *_ in db.execute("PRAGMA index_list(jobs)")
            if [row[2] for row in db.execute(f"PRAGMA index_info({name})")] == ["owner", "status"]
        ]

    def snapshot() -> tuple[list, list, list[str]]:
        with closing(sqlite3.connect(path)) as db:
            jobs = db.execute("SELECT * FROM jobs ORDER BY seq").fetchall()
            images = db.execute('SELECT * FROM images ORDER BY job_id, "index"').fetchall()
            return jobs, images, owner_status_indexes(db)

    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        for name in owner_status_indexes(db):
            db.execute(f"DROP INDEX {name}")
        statuses = [row[0] for row in db.execute("SELECT status FROM jobs ORDER BY seq")]
    assert statuses == ["succeeded", "failed", "running", "queued"]
    jobs, images, indexes = snapshot()
    assert len(images) == 2
    assert indexes == []

    for _ in range(2):  # starting again on an upgraded file changes nothing
        store = JobStore(path)
        try:
            upgraded_jobs, upgraded_images, indexes = snapshot()
            assert (upgraded_jobs, upgraded_images) == (jobs, images)
            assert len(indexes) == 1
            assert store.is_published(succeeded.id, 1)
        finally:
            store.close()

    store = JobStore(path)
    try:
        assert store.create(owner="alice", now=20.0, max_queued=1, **job) is None
        assert store.create(owner="alice", now=21.0, max_queued=2, **job) is not None
    finally:
        store.close()


@pytest.mark.parametrize(
    "options",
    [
        None,
        pytest.param(
            r"-c default_transaction_isolation=repeatable\ read",
            marks=pytest.mark.skipif(POSTGRES_URL is None, reason="sets a Postgres isolation"),
        ),
    ],
    ids=["server-default", "repeatable-read-default"],
)
def test_admission_racing_an_uncommitted_admission_never_exceeds_the_cap(tmp_path, options):
    # Two stores, so two independent connection pools on one database. The first admission is
    # paused after its INSERT, before COMMIT; the second must not admit past it. A stricter
    # server default must not change that (a REPEATABLE READ snapshot predates the lock wait).
    database = Settings.from_env(base_env(tmp_path), Role.HOME).database
    if options:
        database = database.update_query_dict({"options": options})
    first, second = JobStore(database), JobStore(database)
    inserted, release = threading.Event(), threading.Event()

    def pause_before_commit(_connection):
        inserted.set()
        release.wait(10)

    event.listen(first._engine, "commit", pause_before_commit)
    job = {"prompt": "p", "image_count": 1, "width": 16, "height": 16, "seed": 1}
    try:
        with ThreadPoolExecutor(2) as pool:
            paused = pool.submit(first.create, owner="alice", now=1.0, max_queued=1, **job)
            assert inserted.wait(10)
            racing = pool.submit(second.create, owner="alice", now=2.0, max_queued=1, **job)
            wait([racing], timeout=1)  # an unserialized admission completes within this window
            release.set()
            admitted, raced = paused.result(10), racing.result(10)
    finally:
        release.set()
        first.close()
        second.close()

    assert admitted is not None
    assert raced is None, "two admissions shared the last queued slot"
    assert stored_prompts(tmp_path) == ["p"]


# --- queued-job expiry (`chriek api`'s CHRIEK_QUEUED_TIMEOUT_SECONDS) ----------------------

QUEUED_TIMEOUT = 900
QUEUED_TIMED_OUT = "timed out: not picked up by a worker within 900 seconds"
JOB = {"prompt": "p", "image_count": 1, "width": 16, "height": 16, "seed": 1}


def job_store(tmp_path) -> JobStore:
    return JobStore(Settings.from_env(base_env(tmp_path), Role.HOME).database)


def admit(store: JobStore, now: float, owner: str = "alice", cap: int = 2):
    return store.create(owner=owner, now=now, max_queued=cap, queued_timeout=QUEUED_TIMEOUT, **JOB)


def outcome(store: JobStore, job_id: str, owner: str = "alice") -> tuple:
    job = store.get(owner, job_id)
    return job.status, job.error, job.finished_at


def test_admission_expires_the_owners_stale_queued_jobs_before_counting(tmp_path):
    store = job_store(tmp_path)
    try:
        stale = [admit(store, 1000.0).id, admit(store, 1001.0).id]
        bob_stale = admit(store, 1000.0, owner="bob").id
        now = 1001.0 + QUEUED_TIMEOUT + 1

        admitted = admit(store, now)

        assert admitted is not None and admitted.status == "queued"
        for job_id in stale:
            assert outcome(store, job_id) == ("failed", QUEUED_TIMED_OUT, now)
        assert outcome(store, bob_stale, "bob") == ("queued", None, None)
        assert admit(store, now).status == "queued", "both stale slots were freed"
        assert admit(store, now) is None
    finally:
        store.close()


@pytest.mark.parametrize("age", [QUEUED_TIMEOUT, QUEUED_TIMEOUT - 1], ids=["at-deadline", "young"])
def test_admission_keeps_a_full_queue_of_unexpired_jobs_and_rejects(tmp_path, age):
    store = job_store(tmp_path)
    try:
        admit(store, 1000.0)
        admit(store, 1000.0 + age / 2)
        before = db_dump(tmp_path)
        assert admit(store, 1000.0 + age) is None
        assert db_dump(tmp_path) == before
    finally:
        store.close()


def test_rejection_by_fresh_jobs_still_records_the_expiry_of_stale_ones(tmp_path):
    # A lowered cap: two fresh jobs alone fill it, two stale ones are over it.
    store = job_store(tmp_path)
    try:
        stale = [admit(store, 0.0, cap=4).id for _ in range(2)]
        fresh = [admit(store, 500.0, cap=4).id for _ in range(2)]
        now = 1000.0
        assert admit(store, now, cap=2) is None
        for job_id in stale:
            assert outcome(store, job_id) == ("failed", QUEUED_TIMED_OUT, now)
        for job_id in fresh:
            assert outcome(store, job_id) == ("queued", None, None)
    finally:
        store.close()


def test_a_lost_rejection_commit_acknowledgement_keeps_the_expiry_and_admits_nothing(
    tmp_path, monkeypatch
):
    # The rejection path's COMMIT runs, then its acknowledgement is lost: not an admission
    # commit, so the original error surfaces, not CommitOutcomeUnknown.
    store = job_store(tmp_path)
    try:
        stale = [admit(store, 0.0, cap=4).id for _ in range(2)]
        fresh = [admit(store, 500.0, cap=4).id for _ in range(2)]
        now = 1000.0
        error = OperationalError("COMMIT", {}, ConnectionError("connection lost"))
        with (
            _fault_in_create(monkeypatch, "after_commit", error) as fired,
            pytest.raises(OperationalError) as raised,
        ):
            admit(store, now, cap=2)
        assert fired == ["after_commit"]
        assert raised.value is error
        with connect_db(tmp_path) as db:  # nothing inserted
            assert sorted(db.scalars(text("SELECT id FROM jobs"))) == sorted(stale + fresh)
        for job_id in stale:
            assert outcome(store, job_id) == ("failed", QUEUED_TIMED_OUT, now)
        for job_id in fresh:
            assert outcome(store, job_id) == ("queued", None, None)
    finally:
        store.close()


def test_admission_expires_an_overdue_job_but_keeps_one_exactly_at_the_deadline(tmp_path):
    # The overdue job sends admission past the lock-free read; the locked expiry still
    # spares the job created exactly `QUEUED_TIMEOUT` seconds ago.
    store = job_store(tmp_path)
    try:
        overdue, at_deadline = admit(store, 0.0).id, admit(store, 100.0).id

        admitted = admit(store, 1000.0)

        assert admitted is not None and admitted.status == "queued"
        assert outcome(store, overdue) == ("failed", QUEUED_TIMED_OUT, 1000.0)
        assert outcome(store, at_deadline) == ("queued", None, None)
    finally:
        store.close()


def test_admission_never_expires_a_claimed_job_and_expiry_beats_a_later_claim(tmp_path):
    store = job_store(tmp_path)
    try:
        claimed, expiring = admit(store, 0.0).id, admit(store, 0.0).id
        assert store.claim(claimed, now=1.0) is not None
        now = 1000.0
        assert admit(store, now) is not None
        assert outcome(store, claimed) == ("running", None, None)
        assert outcome(store, expiring) == ("failed", QUEUED_TIMED_OUT, now)
        assert store.claim(expiring, now=now + 1) is None
        assert outcome(store, expiring) == ("failed", QUEUED_TIMED_OUT, now)
    finally:
        store.close()


def test_expiring_one_queued_job_leaves_its_siblings_and_other_jobs_alone(tmp_path):
    store = job_store(tmp_path)
    try:
        target, sibling = admit(store, 0.0).id, admit(store, 0.0).id
        young = admit(store, 500.0, cap=3).id
        bob = admit(store, 0.0, owner="bob").id
        now = 1000.0
        assert not store.fail_queued_timed_out("alice", young, QUEUED_TIMEOUT, now)
        assert not store.fail_queued_timed_out("bob", target, QUEUED_TIMEOUT, now)
        assert outcome(store, target) == ("queued", None, None)
        assert store.fail_queued_timed_out("alice", target, QUEUED_TIMEOUT, now)
        assert not store.fail_queued_timed_out("alice", target, QUEUED_TIMEOUT, now + 1)
        assert outcome(store, target) == ("failed", QUEUED_TIMED_OUT, now)
        for job_id, owner in ((sibling, "alice"), (young, "alice"), (bob, "bob")):
            assert outcome(store, job_id, owner) == ("queued", None, None)
    finally:
        store.close()


def test_concurrent_admissions_reclaiming_stale_slots_never_exceed_the_cap(tmp_path):
    database = Settings.from_env(base_env(tmp_path), Role.HOME).database
    stores = [JobStore(database) for _ in range(2)]
    cap, attempts = 3, 16
    start = threading.Barrier(attempts)

    def race(n: int):
        start.wait(10)
        return admit(stores[n % 2], 1000.0, cap=cap)

    try:
        stale = [admit(stores[0], 0.0, cap=cap).id for _ in range(cap)]
        with ThreadPoolExecutor(attempts) as pool:
            admitted = [job for job in pool.map(race, range(attempts)) if job is not None]
        assert len(admitted) == cap
        for job_id in stale:
            assert outcome(stores[1], job_id) == ("failed", QUEUED_TIMED_OUT, 1000.0)
        with connect_db(tmp_path) as db:
            queued = db.scalar(text("SELECT count(*) FROM jobs WHERE status = 'queued'"))
        assert queued == cap
    finally:
        for store in stores:
            store.close()


@pytest.mark.parametrize("trigger", ["admission", "poll"])
@pytest.mark.parametrize("winner", ["expiry", "claim"])
def test_expiry_and_claim_racing_on_separate_connections_have_one_winner(tmp_path, winner, trigger):
    # The winner pauses before its COMMIT; the loser, on its own connection, must wait for it
    # and then find the job no longer queued.
    database = Settings.from_env(base_env(tmp_path), Role.HOME).database
    first, second = JobStore(database), JobStore(database)
    job_id = admit(second, 0.0, cap=1).id
    written, release = threading.Event(), threading.Event()

    def pause_before_commit(_connection):
        written.set()
        release.wait(10)

    event.listen(first._engine, "commit", pause_before_commit)
    if trigger == "admission":
        expire = lambda store: admit(store, 1000.0, cap=1)  # noqa: E731
    else:
        expire = lambda store: store.fail_queued_timed_out(  # noqa: E731
            "alice", job_id, QUEUED_TIMEOUT, 1000.0
        )
    claim = lambda store: store.claim(job_id, 1000.0)  # noqa: E731
    paused_call, racing_call = (expire, claim) if winner == "expiry" else (claim, expire)
    try:
        with ThreadPoolExecutor(2) as pool:
            paused = pool.submit(paused_call, first)
            assert written.wait(10)
            racing = pool.submit(racing_call, second)
            wait([racing], timeout=1)
            release.set()
            paused_result, racing_result = paused.result(10), racing.result(10)
    finally:
        release.set()
        first.close()
        second.close()

    store = job_store(tmp_path)
    try:
        if winner == "expiry":
            # Admission returns the admitted job, poll expiry True.
            assert paused_result not in (None, False), "expiry won"
            assert racing_result is None, "the claim lost to expiry"
            assert outcome(store, job_id) == ("failed", QUEUED_TIMED_OUT, 1000.0)
        else:
            assert paused_result is not None, "the claim won"
            if trigger == "admission":
                assert racing_result is not None, "the claimed job freed the slot"
            else:
                assert racing_result is False, "the poll's expiry lost to the claim"
            assert outcome(store, job_id) == ("running", None, None)
    finally:
        store.close()


def test_home_queue_never_expires_queued_jobs(tmp_path):
    clock = FakeClock()
    backend = StepBackend()
    with running(tmp_path, backend=backend, clock=clock, CHRIEK_MAX_QUEUED_JOBS="1") as client:
        submit(client, prompt="running", **SMALL)
        backend.wait_started(1)
        queued = submit(client, prompt="queued", **SMALL)
        clock.advance(30 * 24 * 3600)

        assert client.get(f"/jobs/{queued['id']}", headers=ALICE).json()["status"] == "queued"
        assert post(client, "rejected").status_code == 429
        backend.step(2)
        assert wait_for(client, queued["id"])["status"] == "succeeded"
    assert backend.prompts == ["running", "queued"]
