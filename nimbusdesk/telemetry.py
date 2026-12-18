import json
import os
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

import httpx
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.propagate import extract, inject
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import INVALID_SPAN, SpanKind, Status, StatusCode
from prometheus_client import CollectorRegistry, Counter, Histogram

current = ContextVar("observed_request", default=None)
BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 45, 90, 150)


class Telemetry:
    def __init__(self, service: str):
        self.provider = TracerProvider(resource=Resource.create({"service.name": service}), shutdown_on_exit=False)
        endpoint = os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
        if endpoint:
            self.provider.add_span_processor(BatchSpanProcessor(
                OTLPSpanExporter(endpoint=endpoint, timeout=3), schedule_delay_millis=250,
            ))
        self.tracer = self.provider.get_tracer("nimbusdesk", "1")
        self.registry = CollectorRegistry()
        registry = {"registry": self.registry}
        self.requests = Counter("nimbusdesk_requests", "Terminal HTTP requests", ("endpoint", "state"), **registry)
        self.duration = Histogram("nimbusdesk_request_duration_seconds", "HTTP request duration", ("endpoint", "state"),
                                  buckets=BUCKETS, **registry)
        self.ttft = Histogram("nimbusdesk_request_ttft_seconds", "Time until first nonempty SSE text", ("state",),
                              buckets=BUCKETS, **registry)
        self.retries = Counter("nimbusdesk_upstream_retries", "HTTP retry attempts", ("upstream", "status"), **registry)
        self.model_calls = Counter("nimbusdesk_model_calls", "Ollama chat HTTP attempts", ("phase", "state"), **registry)
        self.tokens = Counter("nimbusdesk_model_tokens", "Provider-reported Ollama chat tokens", ("direction",), **registry)
        self.model_missing_usage = Counter("nimbusdesk_model_usage_missing", "Model attempts with unknown token usage",
                                           ("phase", "state"), **registry)
        self.model_first = Histogram("nimbusdesk_model_ttft_seconds", "Time until first Ollama content chunk", ("phase",),
                                     buckets=BUCKETS, **registry)
        self.stage_duration = Histogram("nimbusdesk_stage_duration_seconds", "Duration of agent and upstream stages",
                                        ("stage",), buckets=BUCKETS, **registry)

    def shutdown(self):
        self.provider.shutdown()


class Observation:
    def __init__(self, telemetry: Telemetry, span, endpoint: str):
        self.telemetry = telemetry
        self.span = span
        self.endpoint = endpoint
        self.started = perf_counter()
        self.first_text = None
        self.state = None
        self.disconnected = False
        self.status = None
        self.model_attempts = 0
        self.missing_usage = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.retry_count = 0

    def observe_text(self, body: bytes) -> None:
        if self.first_text is not None or not body.startswith(b"event: delta\ndata: "):
            return
        data = json.loads(body.removeprefix(b"event: delta\ndata: "))
        if data.get("text", "").strip():
            self.first_text = perf_counter() - self.started
            self.span.add_event("first_text", {"ttft.ms": round(self.first_text * 1000, 3)})

    def finish(self):
        state = self.state
        if state is None:
            if self.disconnected:
                state = "cancelled"
            elif self.status in {409, 422, 429, 401, 403, 404}:
                state = "rejected"
            else:
                state = "error" if self.status is None or self.status >= 400 else "completed"
        duration = perf_counter() - self.started
        labels = {"endpoint": self.endpoint, "state": state}
        self.telemetry.requests.labels(**labels).inc()
        self.telemetry.duration.labels(**labels).observe(duration)
        self.span.set_attributes({
            "request.state": state, "request.duration_ms": round(duration * 1000, 3),
            "request.disconnected": self.disconnected, "upstream.retries": self.retry_count,
            "llm.attempts": self.model_attempts, "llm.attempts_missing_usage": self.missing_usage,
        })
        if self.model_attempts > self.missing_usage:
            self.span.set_attributes({"llm.input_tokens_known": self.input_tokens, "llm.output_tokens_known": self.output_tokens})
        if self.first_text is not None:
            self.span.set_attribute("request.ttft_ms", round(self.first_text * 1000, 3))
            self.telemetry.ttft.labels(state=state).observe(self.first_text)
        if state in {"error", "limit"}:
            self.span.set_status(Status(StatusCode.ERROR, state))


def route_name(path: str) -> str | None:
    if path in {"/chat", "/chat/stream", "/account"}:
        return path
    head = path.split("/")
    if len(head) == 3 and head[1] == "tickets":
        return "/tickets/{id}"
    if len(head) == 3 and head[1] == "ticket-proposals":
        return "/ticket-proposals/{id}"
    if len(head) == 4 and head[1] == "services" and head[3] == "status":
        return "/services/{id}/status"
    if len(head) == 4 and head[1] == "ticket-proposals" and head[3] == "confirm":
        return "/ticket-proposals/{id}/confirm"
    return None


class ObserveHTTP:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        route = route_name(scope["path"]) if scope["type"] == "http" else None
        telemetry = getattr(scope["app"].state, "telemetry", None) if route else None
        if telemetry is None:
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        parent = extract({name: headers[name.encode()].decode("latin1")
                          for name in ("traceparent", "tracestate") if name.encode() in headers})
        with telemetry.tracer.start_as_current_span(
            f"{scope['method']} {route}", context=parent, kind=SpanKind.SERVER,
            attributes={"http.request.method": scope["method"], "http.route": route},
            record_exception=False, set_status_on_exception=False,
        ) as span:
            observed = Observation(telemetry, span, route)
            configuration = getattr(scope["app"].state, "agent_configuration", None)
            if configuration is not None:
                span.set_attributes({"service.agent_profile": configuration.profile,
                                     "service.config_revision": configuration.revision})
            token = current.set(observed)

            async def observed_receive():
                message = await receive()
                if message["type"] == "http.disconnect":
                    observed.disconnected = True
                    span.add_event("client_disconnect")
                return message

            async def observed_send(message):
                if message["type"] == "http.response.start":
                    observed.status = message["status"]
                    span.set_attribute("http.response.status_code", observed.status)
                    trace_id = f"{span.get_span_context().trace_id:032x}"
                    message = dict(message, headers=[*message["headers"], (b"x-trace-id", trace_id.encode())])
                await send(message)
                if route == "/chat/stream" and message["type"] == "http.response.body":
                    observed.observe_text(message.get("body", b""))

            try:
                return await self.app(scope, observed_receive, observed_send)
            finally:
                observed.finish()
                current.reset(token)


def bind_request(request_id, *, replayed: bool, agent_profile: str | None, config_revision: str | None):
    if observed := current.get():
        observed.span.set_attributes({"request.id": str(request_id), "request.replayed": replayed})
        if agent_profile is not None and config_revision is not None:
            observed.span.set_attributes({"request.agent_profile": agent_profile, "request.config_revision": config_revision})


def set_request_state(state: str):
    if observed := current.get():
        observed.state = state


@contextmanager
def stage(name: str, attributes=None, *, kind=SpanKind.INTERNAL):
    observed = current.get()
    if observed is None:
        yield INVALID_SPAN
        return
    started = perf_counter()
    with observed.telemetry.tracer.start_as_current_span(
        name, kind=kind, attributes=attributes, record_exception=False, set_status_on_exception=False,
    ) as span:
        try:
            yield span
        except BaseException as error:
            failure = type(error).__name__
            span.set_attribute("failure.type", failure)
            if isinstance(error, httpx.HTTPStatusError):
                span.set_attribute("http.response.status_code", error.response.status_code)
            if failure not in {"RequestCancelled", "CancelledError"}:
                span.set_status(Status(StatusCode.ERROR, failure))
            raise
        finally:
            observed.telemetry.stage_duration.labels(stage=name).observe(perf_counter() - started)


def upstream_retry(info: dict):
    if observed := current.get():
        observed.retry_count += 1
        status = str(info["status"]) if info["status"] is not None else "transport"
        observed.telemetry.retries.labels(upstream=info["upstream"], status=status).inc()
        observed.span.add_event("upstream_retry", {**info, "status": status})


def domain_headers(headers: dict) -> dict:
    carrier = dict(headers)
    if current.get() is not None:
        inject(carrier)
    return carrier


class ModelObservation:
    def __init__(self, span, phase: str):
        self.observed = current.get()
        self.span = span
        self.phase = phase
        self.started = perf_counter()
        self.first_seen = False
        self.input = None
        self.output = None

    def first_chunk(self):
        if not self.first_seen:
            self.first_seen = True
            elapsed = perf_counter() - self.started
            self.span.set_attribute("llm.ttft_ms", round(elapsed * 1000, 3))
            if self.observed:
                self.observed.telemetry.model_first.labels(phase=self.phase).observe(elapsed)

    def usage(self, data: dict):
        self.input = data.get("prompt_eval_count")
        self.output = data.get("eval_count")
        for field in ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration"):
            if isinstance(data.get(field), int):
                self.span.set_attribute(f"ollama.{field}_ms", data[field] / 1e6)
        if data.get("done_reason"):
            self.span.set_attribute("llm.finish_reason", data["done_reason"])

    def finish(self, state: str):
        self.span.set_attribute("llm.state", state)
        if self.observed is None:
            return
        observed = self.observed
        observed.model_attempts += 1
        observed.telemetry.model_calls.labels(phase=self.phase, state=state).inc()
        if self.input is None or self.output is None:
            observed.missing_usage += 1
            observed.telemetry.model_missing_usage.labels(phase=self.phase, state=state).inc()
        for label, amount in (("input", self.input), ("output", self.output)):
            if isinstance(amount, int) and amount >= 0:
                observed.telemetry.tokens.labels(direction=label).inc(amount)
                self.span.set_attribute(f"llm.{label}_tokens", amount)
                if label == "input":
                    observed.input_tokens += amount
                else:
                    observed.output_tokens += amount
