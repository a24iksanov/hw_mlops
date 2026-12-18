import asyncio
import concurrent.futures
import os
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from threading import Event, Lock
from time import monotonic

import httpx
from opentelemetry.trace import SpanKind

from nimbusdesk.telemetry import domain_headers, stage, upstream_retry


class RequestCancelled(RuntimeError):
    pass


class BudgetExceeded(RuntimeError):
    pass


class RequestBudget:
    def __init__(self, *, loop=None, on_retry=None, seconds: float | None = None):
        self.deadline = monotonic() + (seconds if seconds is not None else float(os.environ["AGENT_DEADLINE_SECONDS"]))
        self.loop = loop
        self.on_retry = on_retry
        self.cancelled = Event()
        self.lock = Lock()
        self.inflight = None
        self.model_calls = int(os.environ["AGENT_MAX_MODEL_CALLS"])
        self.output_tokens = int(os.environ["AGENT_MAX_OUTPUT_TOKENS"])

    def remaining(self) -> float:
        if self.cancelled.is_set():
            raise RequestCancelled()
        seconds = self.deadline - monotonic()
        if seconds <= 0:
            raise BudgetExceeded("deadline")
        return seconds

    def reserve_model(self, requested: int) -> int:
        self.remaining()
        available = min(requested, self.output_tokens)
        if self.model_calls <= 0 or available <= 0:
            raise BudgetExceeded("model budget")
        self.model_calls -= 1
        self.output_tokens -= available
        return available

    def cancel(self) -> None:
        with self.lock:
            self.cancelled.set()
            if self.inflight is not None:
                self.inflight.cancel()

    def pause(self, seconds: float) -> None:
        if seconds >= self.remaining():
            raise BudgetExceeded("retry delay exceeds deadline")
        if self.cancelled.wait(seconds):
            raise RequestCancelled()

    def run(self, operation, timeout: float):
        interval = min(timeout, self.remaining())

        async def bounded():
            async with asyncio.timeout(interval):
                return await operation()

        try:
            if self.loop is None:
                return asyncio.run(bounded())
            with self.lock:
                self.remaining()
                future = asyncio.run_coroutine_threadsafe(bounded(), self.loop)
                self.inflight = future
            try:
                return future.result(timeout=interval)
            finally:
                future.cancel()
                with self.lock:
                    self.inflight = None
        except concurrent.futures.CancelledError as error:
            raise RequestCancelled() from error
        except TimeoutError as error:
            self.remaining()
            raise httpx.ReadTimeout("upstream attempt exceeded its time budget") from error


def retry_after(value: str | None) -> float:
    if value is None:
        return 0
    try:
        return max(0, int(value))
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            return max(0, (when - datetime.now(timezone.utc)).total_seconds())
        except (ValueError, TypeError, OverflowError):
            return 0


def retry(operation, budget: RequestBudget, *, upstream: str, enabled: bool = True, retryable=lambda: True):
    attempts = int(os.environ["UPSTREAM_MAX_ATTEMPTS"]) if enabled else 1
    for attempt in range(1, attempts + 1):
        budget.remaining()
        try:
            return operation()
        except httpx.HTTPError as error:
            response = error.response if isinstance(error, httpx.HTTPStatusError) else None
            status = response.status_code if response is not None else None
            if attempt == attempts or (status is not None and status != 429 and not 500 <= status < 600) or not retryable():
                raise
            delay = 0.15 * 2 ** (attempt - 1)
            if response is not None:
                delay = max(delay, retry_after(response.headers.get("Retry-After")))
            budget.pause(delay)
            info = {"upstream": upstream, "status": status, "attempt": attempt + 1, "delay_seconds": delay}
            upstream_retry(info)
            if budget.on_retry:
                budget.on_retry(info)
    raise AssertionError("UPSTREAM_MAX_ATTEMPTS must be positive")


def request_json(method: str, url: str, *, budget: RequestBudget, timeout: float, upstream: str,
                 retry_enabled: bool = True, **kwargs) -> httpx.Response:
    def attempt():
        with stage(f"upstream.{upstream}", {"http.request.method": method}, kind=SpanKind.CLIENT) as span:
            call = kwargs if upstream != "nimbusdesk" else dict(kwargs, headers=domain_headers(kwargs.get("headers", {})))

            async def request():
                async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
                    return (await client.request(method, url, **call)).raise_for_status()

            response = budget.run(request, timeout)
            span.set_attribute("http.response.status_code", response.status_code)
            return response

    return retry(attempt, budget, upstream=upstream, enabled=retry_enabled)
