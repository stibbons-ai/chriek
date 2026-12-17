"""Serverless push dispatch: `chriek api` sends each committed job's ID to the worker endpoint.

No retry and no polling (ADR-0001): a job whose delivery fails is failed while still queued,
so a client polling it sees why instead of waiting forever.
"""

import http.client
import json
import logging
import urllib.error
import urllib.request
from collections.abc import Callable

from chriek.config import WORKER_TOKEN_HEADER, Dispatch
from chriek.store import JobStore

log = logging.getLogger(__name__)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would resend the worker token and provider credential to another URL."""

    def redirect_request(self, *_args, **_kwargs) -> None:
        return None


def dispatch(settings: Dispatch, store: JobStore, job_id: str, clock: Callable[[], float]) -> None:
    """Deliver `job_id` once; on failure fail the job if it is still queued."""
    request = urllib.request.Request(  # noqa: S310 - http(s) URL checked by configuration
        settings.url,
        data=json.dumps({"job_id": job_id}).encode(),
        method="POST",
        headers={
            **settings.headers,
            # Validated distinct from every other header name, case-insensitively.
            **({settings.id_header: job_id} if settings.id_header else {}),
            "Content-Type": "application/json",
            # The job ID doubles as the request's idempotency key: a provider retry or a
            # duplicate delivery claims the same job, which the worker runs at most once.
            "Idempotency-Key": job_id,
            WORKER_TOKEN_HEADER: settings.worker_token,
        },
    )
    timed_out = False
    try:
        # Built per call, not at import: the HTTPS handler reads SSLKEYLOGFILE when created.
        opener = urllib.request.build_opener(_NoRedirect)
        with opener.open(request, timeout=settings.timeout_seconds):
            pass  # any 2xx is a delivery; the body carries nothing chriek uses
        return
    except urllib.error.HTTPError as error:
        reason = f"the worker endpoint answered HTTP {error.code}"
        error.close()
    except (OSError, ValueError, http.client.HTTPException) as error:  # timeouts, refusals
        # urllib wraps errors before the answer (connect, TLS, send) in URLError; errors while
        # reading the answer arrive bare. Only class names are reported: messages may carry
        # the URL or the endpoint's bytes.
        cause = error
        if isinstance(error, urllib.error.URLError) and isinstance(error.reason, BaseException):
            cause = error.reason
        timed_out = isinstance(cause, TimeoutError)
        if timed_out:
            reason = (
                f"the worker endpoint gave no answer within {settings.timeout_seconds:g} seconds"
            )
        elif isinstance(cause, http.client.HTTPException):  # bad status line, disconnect
            reason = f"the worker endpoint sent no valid HTTP answer ({type(cause).__name__})"
        else:
            # Refusal or a reset after connecting: true of both, so no "unreachable" claim.
            reason = f"the worker endpoint connection failed ({type(cause).__name__})"
    try:
        failed = store.fail_queued(job_id, f"dispatch failed: {reason}", clock())
    except Exception:
        log.exception("dispatching job %s failed (%s); recording that failed too", job_id, reason)
        return
    if failed:
        log.error("dispatching job %s failed: %s; the job failed", job_id, reason)
        return
    # The job left `queued` meanwhile: a worker claimed it, or queued expiry failed it, before
    # the dispatch failure could be recorded. A timeout is expected then (a synchronous
    # endpoint still rendering, or a delivery still held when the job expired); any other
    # failure, such as a 5xx for a result the worker could not save, may need an operator.
    log.log(
        logging.INFO if timed_out else logging.WARNING,
        "dispatching job %s got no 2xx answer (%s), but the job was no longer queued; "
        "its state stands",
        job_id,
        reason,
    )
