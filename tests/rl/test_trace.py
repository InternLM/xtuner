import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
from urllib.request import urlopen


def _run_trace_utils(repo_root: Path, command: str) -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.fspath(repo_root) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, os.fspath(Path(__file__).with_name("trace_utils.py")), command],
        cwd=repo_root,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return json.loads(result.stdout.strip().splitlines()[-1])


class TestTrace(unittest.TestCase):
    def test_external_collector_skips_local_collector_and_propagates_endpoint(self):
        from xtuner.v1.rl.trace import runtime as trace_runtime

        class Provider:
            def shutdown(self):
                return None

        with TemporaryDirectory() as temp_dir:
            config = trace_runtime.TraceConfig(
                enabled=True,
                output_dir=temp_dir,
                external_otlp_endpoint="http://otel-collector.namespace.svc:4317",
            )
            handle = trace_runtime._build_trace_runtime_handle(config)

            self.assertFalse(handle.start_local_collector)
            self.assertIsNone(handle.collector_port)
            self.assertIsNone(handle.runtime.trace_jsonl_path)
            self.assertEqual(
                handle.env_vars["OTEL_EXPORTER_OTLP_ENDPOINT"],
                "http://otel-collector.namespace.svc:4317",
            )
            self.assertNotIn("XTUNER_OTEL_JSONL_PATH", handle.env_vars)

            with (
                mock.patch.object(trace_runtime._OTelCollector, "start") as start_collector,
                mock.patch.object(trace_runtime, "_configure_tracer_provider", return_value=Provider()),
            ):
                handle.start()
                handle.close()
            start_collector.assert_not_called()
            trace_runtime.clear_trace_env()

    def test_local_collector_remains_the_default(self):
        from xtuner.v1.rl.trace import runtime as trace_runtime

        with TemporaryDirectory() as temp_dir:
            with (
                mock.patch.object(trace_runtime, "find_free_ports", return_value=[4317]),
                mock.patch.object(trace_runtime, "_local_advertised_host", return_value="10.0.0.1"),
            ):
                handle = trace_runtime._build_trace_runtime_handle(
                    trace_runtime.TraceConfig(enabled=True, output_dir=temp_dir)
                )

            self.assertTrue(handle.start_local_collector)
            self.assertIsNotNone(handle.collector_port)
            self.assertIsNotNone(handle.runtime.trace_jsonl_path)
            self.assertTrue(handle.runtime.trace_jsonl_path.is_file())
            self.assertEqual(handle.endpoint, "http://10.0.0.1:4317")

    def test_external_trace_jsonl_is_owned_by_collector_and_not_propagated(self):
        from xtuner.v1.rl.trace import runtime as trace_runtime

        with TemporaryDirectory() as temp_dir:
            trace_path = Path(temp_dir) / "shared" / "traces.jsonl"
            handle = trace_runtime._build_trace_runtime_handle(
                trace_runtime.TraceConfig(
                    enabled=True,
                    output_dir=Path(temp_dir) / "runs",
                    external_otlp_endpoint="http://otel-collector.namespace.svc:4317",
                    external_trace_jsonl_path=trace_path,
                    xtuner_viewer_enabled=True,
                )
            )

            self.assertEqual(handle.runtime.trace_jsonl_path, trace_path)
            self.assertNotIn("XTUNER_OTEL_JSONL_PATH", handle.env_vars)
            self.assertFalse(trace_path.parent.exists())
            self.assertFalse(trace_path.exists())

    def test_external_viewer_lazily_loads_trace_jsonl(self):
        from recipe.trace.viewer.server import start_rollout_trace_viewer

        with TemporaryDirectory() as temp_dir:
            trace_path = Path(temp_dir) / "shared" / "traces.jsonl"
            viewer = start_rollout_trace_viewer(
                None,
                service_name="xtuner-rollout",
                run_id="run-1",
                trace_jsonl_path=trace_path,
                host="127.0.0.1",
                port=0,
                train_step="all",
            )
            try:
                self.assertTrue(viewer.thread.is_alive())
                self.assertFalse(trace_path.exists())

                with urlopen(f"{viewer.url}/api/trace?train_step=all", timeout=2) as response:
                    self.assertEqual(response.status, 200)
                    payload = json.load(response)
                self.assertEqual(payload["sample_count"], 0)
                self.assertEqual(payload["samples"], [])
                self.assertIn("unavailable", payload)

                trace_path.parent.mkdir(parents=True)
                trace_path.write_text(
                    json.dumps(
                        {
                            "traceID": "trace-1",
                            "processes": {
                                "p1": {
                                    "serviceName": "xtuner-rollout",
                                    "tags": [{"key": "run.id", "value": "run-1"}],
                                }
                            },
                            "spans": [
                                {
                                    "traceID": "trace-1",
                                    "spanID": "span-1",
                                    "operationName": "rollout.generate",
                                    "processID": "p1",
                                    "startTime": 1_000,
                                    "duration": 2_000,
                                    "tags": [{"key": "xtuner.rollout_id", "value": "rollout-1"}],
                                }
                            ],
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )

                with urlopen(f"{viewer.url}/api/trace?train_step=all", timeout=2) as response:
                    payload = json.load(response)

                self.assertEqual(payload["sample_count"], 1)
                self.assertEqual(payload["samples"][0]["rollout_id"], "rollout-1")
            finally:
                viewer.close()

    def test_external_viewer_process_starts_before_trace_jsonl_exists(self):
        from xtuner.v1.rl.trace import runtime as trace_runtime

        class Provider:
            def shutdown(self):
                return None

        with TemporaryDirectory() as temp_dir:
            trace_path = Path(temp_dir) / "shared" / "traces.jsonl"
            handle = trace_runtime._build_trace_runtime_handle(
                trace_runtime.TraceConfig(
                    enabled=True,
                    output_dir=Path(temp_dir) / "runs",
                    external_otlp_endpoint="http://otel-collector.namespace.svc:4317",
                    external_trace_jsonl_path=trace_path,
                    xtuner_viewer_enabled=True,
                    xtuner_viewer_port=0,
                )
            )
            try:
                with mock.patch.object(trace_runtime, "_configure_tracer_provider", return_value=Provider()):
                    handle.start()
                self.assertIsNotNone(handle.xtuner_viewer_process)
                self.assertIsNone(handle.xtuner_viewer_process.poll())
                self.assertFalse(trace_path.exists())
            finally:
                handle.close()
                trace_runtime.clear_trace_env()

    def test_ray_child_inherits_external_endpoint_without_trace_jsonl(self):
        from xtuner.v1.rl.trace import runtime as trace_runtime

        class Provider:
            def shutdown(self):
                return None

        with TemporaryDirectory() as temp_dir:
            trace_path = Path(temp_dir) / "shared" / "traces.jsonl"
            driver_handle = trace_runtime._build_trace_runtime_handle(
                trace_runtime.TraceConfig(
                    enabled=True,
                    output_dir=Path(temp_dir) / "runs",
                    external_otlp_endpoint="http://otel-collector.namespace.svc:4317",
                    external_trace_jsonl_path=trace_path,
                )
            )

            with (
                mock.patch.object(trace_runtime, "_RUNTIME", None),
                mock.patch.object(trace_runtime, "register_atexit_once"),
                mock.patch.object(trace_runtime._OTelCollector, "start") as start_collector,
                mock.patch.object(trace_runtime, "_configure_tracer_provider", return_value=Provider()) as configure,
                mock.patch.dict(os.environ, driver_handle.env_vars, clear=True),
            ):
                self.assertTrue(trace_runtime.ensure_trace_runtime_from_env())
                runtime = trace_runtime.current_trace_runtime()
                self.assertIsNotNone(runtime)
                self.assertEqual(runtime.mode, "inherited")
                self.assertIsNone(runtime.trace_jsonl_path)
                self.assertNotIn("XTUNER_OTEL_JSONL_PATH", trace_runtime.get_trace_env_vars())
                configure.assert_called_once_with(
                    service_name="xtuner-rollout",
                    run_id=driver_handle.runtime.run_id,
                    endpoint="http://otel-collector.namespace.svc:4317",
                    protocol="grpc",
                    check_receiver=False,
                )
                start_collector.assert_not_called()
                trace_runtime.close_trace()

    def test_external_viewer_requires_shared_trace_jsonl(self):
        from pydantic import ValidationError

        from xtuner.v1.rl.trace import runtime as trace_runtime

        with self.assertRaisesRegex(ValidationError, "external_trace_jsonl_path"):
            trace_runtime.TraceConfig(
                enabled=True,
                external_otlp_endpoint="http://otel-collector.namespace.svc:4317",
                xtuner_viewer_enabled=True,
            )

    def test_external_trace_jsonl_requires_external_endpoint(self):
        from pydantic import ValidationError

        from xtuner.v1.rl.trace import runtime as trace_runtime

        with self.assertRaisesRegex(ValidationError, "external_otlp_endpoint"):
            trace_runtime.TraceConfig(
                enabled=True,
                external_trace_jsonl_path="/shared/traces.jsonl",
            )

    def test_trace_span_records_attributes_events_and_errors(self):
        repo_root = Path(__file__).resolve().parents[2]
        output = _run_trace_utils(repo_root, "record-span")

        self.assertEqual(output["success_attributes"]["xtuner.stage"], "unit")
        self.assertEqual(output["success_attributes"]["unit.count"], 1)
        self.assertEqual(output["success_events"], ["unit.event"])
        self.assertEqual(output["failure_status"], "ERROR")
        self.assertEqual(output["failure_attributes"]["error"], True)
        self.assertEqual(output["failure_attributes"]["error.type"], "RuntimeError")
        self.assertEqual(output["failure_attributes"]["error.message"], "boom")
        self.assertEqual(output["type_only_status"], "ERROR")
        self.assertIsNone(output["type_only_description"])
        self.assertEqual(output["type_only_attributes"]["error.type"], "RuntimeError")
        self.assertNotIn("error.message", output["type_only_attributes"])
        self.assertEqual(output["type_only_events"], {"exception": {"exception.type": "RuntimeError"}})

    def test_rollout_observation_preserves_exceptions_and_cancellation_when_sdk_fails(self):
        repo_root = Path(__file__).resolve().parents[2]
        output = _run_trace_utils(repo_root, "observation-faults")

        self.assertEqual(output["attempts"]["failed"], 2)
        self.assertEqual(output["attempts"]["cancelled"], 1)
        self.assertIsNone(output["lone_span_parent"])

    def test_injected_parent_carrier_links_child_span_in_another_process(self):
        repo_root = Path(__file__).resolve().parents[2]
        output = _run_trace_utils(repo_root, "parent-child")

        self.assertEqual(output["child"]["trace_id"], output["parent_trace_id"])
        self.assertEqual(output["child"]["parent_span_id"], output["parent_span_id"])

    def test_nested_trace_span_preserves_parent_to_child_order(self):
        repo_root = Path(__file__).resolve().parents[2]
        output = _run_trace_utils(repo_root, "nested-span-order")

        self.assertEqual(output["child_parent_span_id"], output["parent_span_id"])
        self.assertEqual(output["span_name_paths"]["order.parent"], ["order.parent"])
        self.assertEqual(output["span_name_paths"]["order.child"], ["order.parent", "order.child"])

    def test_viewer_uses_span_name_path_for_display_chain(self):
        from recipe.trace.viewer.payload import build_rollout_view_payload_from_jaeger_traces

        traces = [
            {
                "traceID": "trace-1",
                "processes": {"p1": {"serviceName": "xtuner-test", "tags": []}},
                "spans": [
                    {
                        "traceID": "trace-1",
                        "spanID": "span-1",
                        "operationName": "parent.phase",
                        "processID": "p1",
                        "startTime": 1_000,
                        "duration": 2_000,
                        "tags": [
                            {"key": "xtuner.rollout_id", "value": "rollout-1"},
                            {"key": "xtuner.span_name_path", "value": ["parent.phase"]},
                        ],
                    },
                    {
                        "traceID": "trace-1",
                        "spanID": "span-2",
                        "operationName": "child.phase",
                        "processID": "p1",
                        "startTime": 2_000,
                        "duration": 1_000,
                        "references": [{"refType": "CHILD_OF", "traceID": "trace-1", "spanID": "span-1"}],
                        "tags": [
                            {"key": "xtuner.rollout_id", "value": "rollout-1"},
                            {"key": "xtuner.span_name_path", "value": ["parent.phase", "child.phase"]},
                        ],
                    },
                ],
            }
        ]

        payload = build_rollout_view_payload_from_jaeger_traces(traces, train_step="all")

        self.assertEqual(
            [node["name"] for node in payload["samples"][0]["display_path"]],
            ["parent.phase", "child.phase"],
        )
        self.assertEqual(payload["samples"][0]["chain"], "parent.phase -> child.phase")

    def test_viewer_filters_latest_train_step_and_renders_payload(self):
        from recipe.trace.viewer.payload import build_rollout_view_payload_from_jaeger_traces
        from recipe.trace.viewer.render import render_rollout_trace_html

        traces = [
            {
                "traceID": "trace-1",
                "processes": {"p1": {"serviceName": "xtuner-test", "tags": []}},
                "spans": [
                    {
                        "traceID": "trace-1",
                        "spanID": "span-1",
                        "operationName": "old.operation",
                        "processID": "p1",
                        "startTime": 1_000,
                        "duration": 1_000,
                        "tags": [
                            {"key": "xtuner.rollout_id", "value": "rollout-1"},
                            {"key": "xtuner.producer_future_step", "value": 1},
                            {"key": "xtuner.stage", "value": "stage_one"},
                        ],
                    }
                ],
            },
            {
                "traceID": "trace-2",
                "processes": {"p1": {"serviceName": "xtuner-test", "tags": []}},
                "spans": [
                    {
                        "traceID": "trace-2",
                        "spanID": "span-2",
                        "operationName": "new.operation",
                        "processID": "p1",
                        "startTime": 2_000,
                        "duration": 1_000,
                        "tags": [
                            {"key": "xtuner.rollout_id", "value": "rollout-2"},
                            {"key": "xtuner.producer_future_step", "value": 2},
                            {"key": "xtuner.stage", "value": "stage_two"},
                        ],
                    }
                ],
            },
        ]

        payload = build_rollout_view_payload_from_jaeger_traces(traces)
        html = render_rollout_trace_html(payload)

        self.assertEqual(payload["selected_train_step"], 2)
        self.assertEqual(payload["available_train_steps"], [1, 2])
        self.assertEqual(payload["sample_count"], 1)
        self.assertEqual(payload["samples"][0]["rollout_id"], "rollout-2")
        self.assertEqual(payload["samples"][0]["stage"], "stage_two")
        self.assertIn("XTuner Rollout Trace Viewer", html)
        self.assertIn("stage_two", html)


if __name__ == "__main__":
    unittest.main()
