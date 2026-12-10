from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING, Any, Literal, Mapping, MutableMapping
from urllib.parse import urlsplit


if TYPE_CHECKING:
    from opentelemetry.sdk.trace import TracerProvider


class _ExportWarningFilter(logging.Filter):
    def __init__(self) -> None:
        super().__init__()
        self.lock = threading.Lock()
        self.next_warning = 0.0

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno < logging.WARNING:
            return True
        with self.lock:
            now = time.monotonic()
            if now < self.next_warning:
                return False
            self.next_warning = now + 60
        # Keep the SDK's exporter status on a single log line.
        record.exc_info = None
        return True


_export_warning_filter = _ExportWarningFilter()


def configure_tracer_provider(
    *,
    service_name: str,
    run_id: str,
    endpoint: str,
    protocol: str = "grpc",
    check_receiver: bool = False,
) -> TracerProvider:
    if protocol != "grpc":
        raise ValueError(f"Unsupported OTel trace export protocol: {protocol!r}")
    try:
        import grpc
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError as exc:
        raise RuntimeError(
            "XTuner OTel tracing requires the official OpenTelemetry OTLP gRPC trace exporter. "
            "Install `opentelemetry-exporter-otlp-proto-grpc` before enabling trace."
        ) from exc
    if check_receiver:
        # Check connectivity once in the driver. Export retries remain on the background worker.
        address = urlsplit(endpoint).netloc or endpoint
        with grpc.insecure_channel(address) as channel:
            try:
                grpc.channel_ready_future(channel).result(timeout=1)
            except grpc.FutureTimeoutError:
                logging.getLogger(__name__).warning("XTuner OTLP receiver not reachable at startup: %s", endpoint)
    resource = Resource.create({"service.name": service_name, "run.id": run_id})
    for logger_name in ("opentelemetry.exporter.otlp.proto.grpc.exporter", "opentelemetry.sdk._shared_internal"):
        logging.getLogger(logger_name).addFilter(_export_warning_filter)
    # XTuner owns the shutdown order so the collector stays up through the flush.
    provider = TracerProvider(resource=resource, shutdown_on_exit=False)
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint, insecure=True)))
    trace.set_tracer_provider(provider)
    return provider


def inject_otel_context(
    context: Any | None = None,
    carrier: MutableMapping[str, str] | None = None,
) -> MutableMapping[str, str]:
    """Inject the current or provided OTel context into a W3C carrier."""

    from opentelemetry import propagate

    carrier = carrier if carrier is not None else {}
    propagate.inject(carrier, context=context)
    return carrier


def extract_otel_context(
    carrier: Mapping[str, str],
    context: Any | None = None,
) -> Any:
    """Extract W3C TraceContext from a carrier into an OTel context."""

    from opentelemetry import propagate

    return propagate.extract(carrier, context=context)


def context_with_baggage(name: str, value: object, context: Any | None = None) -> Any:
    """Return a context with one W3C Baggage item attached."""

    from opentelemetry import baggage

    return baggage.set_baggage(name, value, context=context)


def get_baggage(name: str, context: Any | None = None) -> object | None:
    """Read one W3C Baggage item from a context."""

    from opentelemetry import baggage

    return baggage.get_baggage(name, context=context)


def attach_otel_context(context: Any) -> object:
    """Attach extracted context to the current execution scope."""

    from opentelemetry import context as otel_context

    return otel_context.attach(context)


def detach_otel_context(token: object) -> None:
    """Detach a previously attached OTel context token."""

    from opentelemetry import context as otel_context

    otel_context.detach(token)


def start_span(name: str, *, attributes: Mapping[str, Any] | None = None):
    """Start a current OTel span with XTuner-managed exception handling."""

    from opentelemetry import trace

    return trace.get_tracer("xtuner").start_as_current_span(
        name,
        attributes=attributes,
        record_exception=False,
        set_status_on_exception=False,
    )


def current_span_ids() -> dict[str, str] | None:
    from opentelemetry import trace

    span = trace.get_current_span()
    span_context = span.get_span_context()
    if not span_context.is_valid:
        return None
    return {
        "trace_id": f"{span_context.trace_id:032x}",
        "span_id": f"{span_context.span_id:016x}",
    }


def add_event(name: str, *, attributes: Mapping[str, Any] | None = None) -> None:
    from opentelemetry import trace

    span = trace.get_current_span()
    if not span.is_recording():
        return
    span.add_event(name, attributes=attributes)


def set_attributes(attributes: Mapping[str, Any]) -> None:
    from opentelemetry import trace

    span = trace.get_current_span()
    if not span.is_recording():
        return
    for key, value in attributes.items():
        span.set_attribute(key, value)


def set_error_status(message: str | None = None) -> None:
    from opentelemetry import trace
    from opentelemetry.trace import Status, StatusCode

    span = trace.get_current_span()
    if not span.is_recording():
        return
    span.set_attribute("error", True)
    description = message or "error"
    span.set_attribute("error.message", description)
    span.set_status(Status(StatusCode.ERROR, description))


def record_failure(exc: BaseException, *, exception_mode: Literal["full", "type_only"] = "full") -> None:
    from opentelemetry import trace
    from opentelemetry.trace import Status, StatusCode

    span = trace.get_current_span()
    if not span.is_recording():
        return
    error_type = type(exc).__name__
    error_attributes: dict[str, Any] = {"error.type": error_type, "error": True}
    if exception_mode == "type_only":
        set_attributes(error_attributes)
        span.add_event("exception", attributes={"exception.type": error_type})
        span.set_status(Status(StatusCode.ERROR))
        return

    error_attributes["error.message"] = str(exc)
    for key, value in error_attributes.items():
        span.set_attribute(key, value)
    span.record_exception(exc, attributes=error_attributes)
    span.set_status(Status(StatusCode.ERROR, str(exc)))
