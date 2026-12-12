"""The host/sandbox wire contract works without a training environment."""

import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest
from mini_agent import Failure, decode_worker_result
from mini_agent.protocol import JsonValue


INVALID_REPORT_FIELDS: list[tuple[JsonValue, JsonValue, JsonValue]] = [
    ("Unknown", None, ["r1"]),
    ("Complete", None, None),
    ("MaxTurns", None, [{}]),
    ("ContextLimit", 1, ["r1"]),
    ("Complete", None, "r1"),
    ([], None, []),
]


@pytest.mark.parametrize(
    "payload",
    [
        [],
        None,
        {},
        {"ok": 0, "failure": {"code": "X", "phase": "worker", "detail": "bad"}},
        {"ok": False, "failure": []},
        {"ok": False, "failure": {"code": 1, "phase": "worker", "detail": "bad"}},
        *[
            {"ok": True, "report": {"terminal": terminal, "submission": submission, "observed_request_ids": ids}}
            for terminal, submission, ids in INVALID_REPORT_FIELDS
        ],
    ],
)
def test_invalid_worker_envelopes_are_failures(payload):
    result = decode_worker_result(json.dumps(payload).encode())
    assert isinstance(result, Failure)
    assert result.code == "RESULT_INCOMPLETE"


def test_worker_request_rejects_non_boolean_reap_descendants():
    # wire 入口收到 int/字符串/null 时必须报错，不能按真值静默反转保留语义。
    from mini_agent import HarnessLimits, HarnessSpec, ModelSettings, SequenceLimits, WorkerRequest

    request = WorkerRequest(
        "/workspace",
        "x",
        HarnessSpec(module="mini_swe"),
        ModelSettings("http://model/v1", "s", "m", {}, SequenceLimits(10, 10, 1)),
        HarnessLimits(agent_seconds=1, request_seconds=1),
    )
    for bad in (1, "false", None):
        with pytest.raises(ValueError, match="reap_descendants"):
            WorkerRequest.from_json(json.dumps(dict(asdict(request), reap_descendants=bad)))


def test_worker_contract_roundtrips_in_stdlib_only_python():
    plugins = Path(__file__).resolve().parents[3] / "plugins"
    program = """
import json
import sys
from dataclasses import asdict, replace
import mini_agent as ma
request = ma.WorkerRequest(
    workspace="/workspace", instruction="fix the bug",
    harness=ma.HarnessSpec(module="mini_swe"),
    model=ma.ModelSettings("http://model/v1", "attempt-1", "model", {}, ma.SequenceLimits(1000, 1000, 100)),
    limits=ma.HarnessLimits(agent_seconds=30, request_seconds=10),
)
assert ma.WorkerRequest.from_json(json.dumps(asdict(request))) == request
legacy = asdict(request)
del legacy["trace_carrier"]
del legacy["max_request_body_bytes"]
del legacy["reap_descendants"]
default_request = ma.WorkerRequest.from_json(json.dumps(legacy))
assert default_request.trace_carrier == {}
assert default_request.max_request_body_bytes == 64 * 1024**2
# 旧请求文件缺少 reap_descendants 时保持既有隔离语义（默认 True）。
assert default_request.reap_descendants is True
opt_out = dict(asdict(request), reap_descendants=False)
assert ma.WorkerRequest.from_json(json.dumps(opt_out)).reap_descendants is False
# 非 bool（int/字符串/null）必须快速失败，不能静默反转保留语义。
for bad in (1, "false", None):
    try:
        replace(request, reap_descendants=bad)
    except ValueError:
        pass
    else:
        raise AssertionError(f"reap_descendants accepted {bad!r}")
# 旧请求文件缺少 idle_seconds 时沿用 900s 默认，保持向后兼容。
assert ma.HarnessLimits(agent_seconds=30, request_seconds=10).idle_seconds == 900.0
legacy_limits = {key: value for key, value in legacy["limits"].items() if key != "idle_seconds"}
assert ma.WorkerRequest.from_json(json.dumps(dict(legacy, limits=legacy_limits))).limits.idle_seconds == 900.0
custom = dict(legacy, max_request_body_bytes=2 * 1024**2)
parsed = ma.WorkerRequest.from_json(json.dumps(custom))
assert parsed.max_request_body_bytes == 2 * 1024**2
assert ma.WorkerRequest.from_json(json.dumps(asdict(parsed))) == parsed
parent = "00-" + "a" * 32 + "-" + "b" * 16 + "-01"
carrier = {
    "Traceparent": parent,
    "Tracestate": "vendor=opaque",
    "Baggage": "secret=hide,xtuner.span_name_path=%5B%22agent%2Frun%22%5D;property=drop",
    "Authorization": "Bearer never-forward",
}
assert ma.WorkerRequest.from_json(json.dumps(dict(legacy, trace_carrier=carrier))).trace_carrier == {
    "traceparent": parent,
    "tracestate": "vendor=opaque",
    "baggage": "xtuner.span_name_path=%5B%22agent%2Frun%22%5D",
}
external = dict(asdict(request), harness=dict(asdict(request.harness), module="my_package.harness:MyHarnessConfig"))
assert ma.WorkerRequest.from_json(json.dumps(external)).harness.module == "my_package.harness:MyHarnessConfig"
report = ma.AgentReport("MaxTurns", None, ["turn-1"])
assert ma.decode_worker_result(ma.encode_worker_result(report)) == report
assert set(json.loads(ma.encode_worker_result(report))["report"]) == {"terminal", "submission", "observed_request_ids"}
# 输出触顶是可验分终态，必须能完整穿过 worker wire。
overlong = ma.AgentReport("MaxOutputTokens", "partial", ["turn-1"])
assert ma.decode_worker_result(ma.encode_worker_result(overlong)) == overlong
assert ma.decode_worker_result(b"truncated").code == "RESULT_INCOMPLETE"
assert not {"torch", "ray", "xtuner", "httpx", "minisweagent", "opentelemetry"} & set(sys.modules)
"""
    subprocess.run([sys.executable, "-S", "-c", program], env={**os.environ, "PYTHONPATH": str(plugins)}, check=True)
