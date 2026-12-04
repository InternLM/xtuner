import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from opentelemetry import trace
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor


try:
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
except ImportError:
    from opentelemetry.sdk.trace.export import InMemorySpanExporter

import xtuner.v1.rl.trace.api as trace_api
from xtuner.v1.rl.observability import Observation, TrialObservation, read_report
from xtuner.v1.rl.trace import TraceConfig, close_trace, configure_trace
from xtuner.v1.rl.trace import runtime as trace_runtime


def _json_safe(value):
    if isinstance(value, (str, bool, int, float)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return str(value)


def _install_in_memory_exporter():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    return exporter


def _emit(payload: dict) -> None:
    print(json.dumps(payload, sort_keys=True))


def record_span() -> None:
    exporter = _install_in_memory_exporter()

    with (
        mock.patch.object(trace_api, "_ensure_trace_runtime_from_env"),
        mock.patch.object(trace_api, "is_trace_enabled", return_value=True),
    ):
        with trace_api.trace_span("unit.parent", attributes={"xtuner.stage": "unit"}):
            trace_api.set_trace_attributes({"unit.count": 1})
            trace_api.trace_event("unit.event", {"ok": True})

        try:
            with trace_api.trace_span("unit.failure"):
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        try:
            with trace_api.trace_span("unit.type_only", exception_mode="type_only"):
                raise RuntimeError("sensitive exception")
        except RuntimeError:
            pass

    spans = {span.name: span for span in exporter.get_finished_spans()}
    success = spans["unit.parent"]
    failure = spans["unit.failure"]
    type_only = spans["unit.type_only"]
    _emit(
        {
            "success_attributes": {key: _json_safe(value) for key, value in success.attributes.items()},
            "success_events": [event.name for event in success.events],
            "failure_status": failure.status.status_code.name,
            "failure_attributes": {key: _json_safe(value) for key, value in failure.attributes.items()},
            "type_only_status": type_only.status.status_code.name,
            "type_only_description": type_only.status.description,
            "type_only_attributes": dict(type_only.attributes),
            "type_only_events": {event.name: dict(event.attributes) for event in type_only.events},
        }
    )


def observation_faults() -> None:
    # Only the SDK sink is substituted. The real tracing and journal scopes see its failures.
    class FaultyProcessor(SpanProcessor):
        def on_start(self, span, parent_context=None):
            if span.attributes.get("xtuner.session_id") == "start-fault":
                raise RuntimeError("SDK start failure")

        def on_end(self, span):
            if span.attributes.get("xtuner.session_id") == "end-fault":
                raise RuntimeError("SDK end failure")

    async def cancel(observation):
        started = asyncio.Event()

        async def run():
            with TrialObservation(observation), observation.phase("agent/run"):
                started.set()
                await asyncio.Future()

        work = asyncio.create_task(run())
        await started.wait()
        work.cancel()
        try:
            await work
        except asyncio.CancelledError:
            return
        raise AssertionError("cancelled coroutine returned")

    exporter = _install_in_memory_exporter()
    provider = trace.get_tracer_provider()
    provider.add_span_processor(FaultyProcessor())
    with mock.patch.object(trace_runtime, "_configure_tracer_provider", return_value=provider):
        configure_trace(TraceConfig(enabled=True, enable_rollout_trace=True, external_otlp_endpoint="127.0.0.1:4317"))
    try:
        with TemporaryDirectory() as directory:
            journal = Path(directory)
            for sid in ("start-fault", "end-fault"):
                observation = Observation(journal, {"run_id": "test", "session_id": sid})
                error = RuntimeError("business exception")
                try:
                    with TrialObservation(observation), observation.phase("verification/run"):
                        raise error
                except RuntimeError as caught:
                    assert caught is error
                else:
                    raise AssertionError("business exception was suppressed")
                assert not trace.get_current_span().get_span_context().is_valid
            asyncio.run(cancel(Observation(journal, {"run_id": "test", "session_id": "cancelled"})))
            with Observation(None, {"session_id": "independent"}).phase("verification/run"):
                pass
            report = read_report(journal)
            spans = {span.attributes["xtuner.session_id"]: span for span in exporter.get_finished_spans()}
            assert spans["independent"].parent is None
            assert spans["cancelled"].attributes["xtuner.status"] == "cancelled"
            assert "business exception" not in "\n".join(span.to_json() for span in exporter.get_finished_spans())
            _emit({"attempts": report["execution"]["attempts"], "lone_span_parent": spans["independent"].parent})
    finally:
        close_trace()


def child_span() -> None:
    carrier = json.loads(os.environ["XTUNER_TEST_TRACE_CARRIER"])
    exporter = _install_in_memory_exporter()

    with (
        mock.patch.object(trace_api, "_ensure_trace_runtime_from_env"),
        mock.patch.object(trace_api, "is_trace_enabled", return_value=True),
    ):
        with trace_api.trace_span("child.phase", parent_carrier=carrier):
            pass

    (span,) = exporter.get_finished_spans()
    _emit(
        {
            "trace_id": f"{span.context.trace_id:032x}",
            "span_id": f"{span.context.span_id:016x}",
            "parent_span_id": f"{span.parent.span_id:016x}" if span.parent else None,
            "span_name_path": list(span.attributes.get("xtuner.span_name_path") or []),
        }
    )


def parent_child() -> None:
    exporter = _install_in_memory_exporter()

    with (
        mock.patch.object(trace_api, "_ensure_trace_runtime_from_env"),
        mock.patch.object(trace_api, "is_trace_enabled", return_value=True),
    ):
        with trace_api.trace_span("parent.phase"):
            carrier = trace_api.inject_trace_context({})
            env = os.environ.copy()
            env["XTUNER_TEST_TRACE_CARRIER"] = json.dumps(carrier)
            child_result = subprocess.run(
                [sys.executable, os.fspath(Path(__file__).resolve()), "child-span"],
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )

    (parent_span,) = exporter.get_finished_spans()
    child = json.loads(child_result.stdout.strip().splitlines()[-1])
    _emit(
        {
            "parent_trace_id": f"{parent_span.context.trace_id:032x}",
            "parent_span_id": f"{parent_span.context.span_id:016x}",
            "carrier": carrier,
            "child": child,
        }
    )


def nested_span_order() -> None:
    exporter = _install_in_memory_exporter()

    with (
        mock.patch.object(trace_api, "_ensure_trace_runtime_from_env"),
        mock.patch.object(trace_api, "is_trace_enabled", return_value=True),
    ):
        with trace_api.trace_span("order.parent"):
            with trace_api.trace_span("order.child"):
                pass

    spans = {span.name: span for span in exporter.get_finished_spans()}
    parent = spans["order.parent"]
    child = spans["order.child"]
    _emit(
        {
            "parent_span_id": f"{parent.context.span_id:016x}",
            "child_parent_span_id": f"{child.parent.span_id:016x}" if child.parent else None,
            "span_name_paths": {
                name: list(span.attributes.get("xtuner.span_name_path") or []) for name, span in spans.items()
            },
        }
    )


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "record-span":
        record_span()
    elif command == "observation-faults":
        observation_faults()
    elif command == "child-span":
        child_span()
    elif command == "parent-child":
        parent_child()
    elif command == "nested-span-order":
        nested_span_order()
    else:
        raise SystemExit(f"unknown trace utils command: {command}")


if __name__ == "__main__":
    main()
