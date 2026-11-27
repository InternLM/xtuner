"""The host/sandbox wire contract works without a training environment."""

import os
import subprocess
import sys
from pathlib import Path


def test_worker_contract_roundtrips_in_stdlib_only_python():
    plugins = Path(__file__).resolve().parents[3] / "plugins"
    program = """
import json
import sys
from dataclasses import asdict
import mini_agent as ma
request = ma.WorkerRequest(
    workspace="/workspace", instruction="fix the bug",
    harness=ma.HarnessSpec(module="mini_swe"),
    model=ma.ModelSettings("http://model/v1", "attempt-1", "model", {}, ma.SequenceLimits(1000, 1000, 100)),
    limits=ma.HarnessLimits(agent_seconds=30, request_seconds=10),
)
assert ma.WorkerRequest.from_json(json.dumps(asdict(request))) == request
report = ma.AgentReport("MaxTurns", None, ["turn-1"])
assert ma.decode_worker_result(ma.encode_worker_result(report)) == report
assert set(json.loads(ma.encode_worker_result(report))["report"]) == {"terminal", "submission", "observed_request_ids"}
assert ma.decode_worker_result(b"truncated").code == "RESULT_INCOMPLETE"
assert not {"torch", "ray", "xtuner", "httpx", "minisweagent"} & set(sys.modules)
"""
    subprocess.run([sys.executable, "-S", "-c", program], env={**os.environ, "PYTHONPATH": str(plugins)}, check=True)
