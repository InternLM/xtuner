"""Installed module configuration is constructed through its public build API."""

import pytest
from mini_agent.worker import load_harness


@pytest.mark.parametrize("suffix", ["", ":HarnessConfig"])
def test_external_config_builds_a_new_harness_with_explicit_options(tmp_path, monkeypatch, suffix):
    (tmp_path / "configured_harness.py").write_text("""from dataclasses import dataclass
from mini_agent.harness_api import HarnessAdapter, HarnessOutcome, Invocation

class EchoHarness(HarnessAdapter):
    protocol = "chat"
    def __init__(self, text):
        self.text = text
    def prepare(self, options, ctx):
        return Invocation(("echo", self.text), "/tmp", {})
    def interpret(self, proc, ctx):
        return HarnessOutcome("Submitted", self.text)

@dataclass
class HarnessConfig:
    text: str
    def build(self):
        return EchoHarness(self.text)
""")
    monkeypatch.syspath_prepend(str(tmp_path))
    first = load_harness("configured_harness" + suffix, {"text": "configured"})
    second = load_harness("configured_harness" + suffix, {"text": "separate"})
    assert first.prepare({}, None).argv == ("echo", "configured")
    assert first.interpret(None, None).submission == "configured"
    assert second.interpret(None, None).submission == "separate"
    assert first is not second


def test_external_config_errors_do_not_fall_back_to_a_builtin(tmp_path, monkeypatch):
    (tmp_path / "bad_harness.py").write_text("""class WrongConfig:
    def build(self):
        return object()

class BrokenConfig:
    def build(self):
        raise RuntimeError("broken extension")
""")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(TypeError, match="must return a HarnessAdapter"):
        load_harness("bad_harness:WrongConfig")
    with pytest.raises(RuntimeError, match="broken extension"):
        load_harness("bad_harness:BrokenConfig")
    with pytest.raises(AttributeError, match="HarnessConfig"):
        load_harness("bad_harness")
