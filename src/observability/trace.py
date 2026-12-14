"""Tracing for one question: each step is an OpenTelemetry span, and the same timings go into the log line.

Spans are exported only when OTEL_EXPORTER_OTLP_ENDPOINT or the three LANGFUSE_ variables are set. Outside a
question (product search, the evaluation commands) a step does nothing."""
import base64
import os
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, Iterator, Mapping, Optional, Tuple

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter

SERVICE = "product-qa"
INPUT, OUTPUT, KIND = "input.value", "output.value", "langfuse.observation.type"

_tracer: trace.Tracer = trace.NoOpTracer()
_provider: Optional[TracerProvider] = None
_steps: ContextVar[Optional[Dict[str, float]]] = ContextVar("steps", default=None)


def langfuse_target(env: Mapping[str, str]) -> Optional[Tuple[str, Dict[str, str]]]:
    """Endpoint and headers from the three variables Langfuse hands out with a new key."""
    public, secret, base = (env.get(k) for k in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL"))
    if not (public and secret and base):
        return None
    token = base64.b64encode(f"{public}:{secret}".encode()).decode()
    return (base.rstrip("/") + "/api/public/otel/v1/traces",
            {"Authorization": f"Basic {token}", "x-langfuse-ingestion-version": "4"})


def _otlp_exporter() -> Optional[SpanExporter]:
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return OTLPSpanExporter()
    target = langfuse_target(os.environ)
    return OTLPSpanExporter(endpoint=target[0], headers=target[1]) if target else None


def setup_tracing(exporter: Optional[SpanExporter] = None) -> bool:
    """Call after the environment is loaded. An exporter passed in (tests) is used directly."""
    global _tracer, _provider
    stop_tracing()
    batch = exporter is None
    exporter = exporter or _otlp_exporter()
    if exporter is None:
        return False
    _provider = TracerProvider(resource=Resource.create({"service.name": SERVICE}))
    _provider.add_span_processor(BatchSpanProcessor(exporter) if batch else SimpleSpanProcessor(exporter))
    _tracer = _provider.get_tracer(SERVICE)
    return True


def stop_tracing() -> None:
    """Send what is still waiting and go back to no-op spans."""
    global _tracer, _provider
    if _provider is not None:
        _provider.shutdown()
    _tracer, _provider = trace.NoOpTracer(), None


def annotate(span: trace.Span, **attributes: Any) -> None:
    span.set_attributes({k: v for k, v in attributes.items() if v is not None})


@contextmanager
def question(name: str) -> Iterator[Tuple[trace.Span, Dict[str, float]]]:
    """The root span of one question, and the dict its steps write their milliseconds into."""
    steps: Dict[str, float] = {}
    token = _steps.set(steps)
    try:
        with _tracer.start_as_current_span(name, record_exception=False) as span:
            yield span, steps
    finally:
        _steps.reset(token)


@contextmanager
def step(name: str) -> Iterator[trace.Span]:
    steps = _steps.get()
    if steps is None:
        yield trace.INVALID_SPAN
        return
    started = time.perf_counter()
    try:
        with _tracer.start_as_current_span(name, record_exception=False) as span:
            yield span
    finally:
        steps[name] = round(steps.get(name, 0.0) + (time.perf_counter() - started) * 1000, 2)
