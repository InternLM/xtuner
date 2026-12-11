"""The native environment adapter preserves outcomes while bounding tool output."""

import json
import shlex
import subprocess
import sys

import pytest


pytest.importorskip("minisweagent")
from mini_agent.harnesses.mini_swe_env import MiniSweEnvironment


def test_task_environment_survives_control_injection_without_sdk_leakage(tmp_path, monkeypatch):
    import os

    task_path = tmp_path / "task-python"
    task_path.mkdir()
    (task_path / "task_dependency.py").write_text("value = 123\n")
    baseline = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "PYTHONPATH": str(task_path),
        "CONDA_PREFIX": "/original/task",
        "OMP_NUM_THREADS": "2",
    }
    monkeypatch.setenv("HOME", "/sdk/private")
    monkeypatch.setenv("PYTHONPATH", "/sdk/packages")
    monkeypatch.setenv("MINI_AGENT_CONTROL_ONLY", "private")
    environment = MiniSweEnvironment(cwd=str(tmp_path), tool_env=baseline)
    program = (
        "import json,os,task_dependency; print(json.dumps({'home':os.environ['HOME'],"
        "'pythonpath':os.environ['PYTHONPATH'],'prefix':os.environ['CONDA_PREFIX'],"
        "'threads':os.environ['OMP_NUM_THREADS'],'value':task_dependency.value,"
        "'leaked':'MINI_AGENT_CONTROL_ONLY' in os.environ}))"
    )
    result = environment.execute({"command": shlex.join([sys.executable, "-c", program])})
    assert result["returncode"] == 0, result
    assert json.loads(result["output"]) == {
        "home": str(tmp_path),
        "pythonpath": str(task_path),
        "prefix": "/original/task",
        "threads": "2",
        "value": 123,
        "leaked": False,
    }


def test_large_output_keeps_head_tail_and_finishes_command(tmp_path):
    env = MiniSweEnvironment(cwd=str(tmp_path), tool_user=None, tool_env={"TEST_TOOL_ENV": "present"})
    code = (
        "import os; print('HEAD-' + '汉😄' * 1000000 + '-TAIL'); open('marker','w').write(os.environ['TEST_TOOL_ENV'])"
    )
    result = env.execute({"command": shlex.join([sys.executable, "-c", code])})
    assert result["returncode"] == 0 and result["exception_info"] == ""
    full = "HEAD-" + "汉😄" * 1000000 + "-TAIL\n"
    assert result["output"] == full[:524288] + full[-524288:]
    assert result["output_chars"] == len(full)
    assert (tmp_path / "marker").read_text() == "present"


def test_normal_output_and_native_submission_are_preserved(tmp_path):
    from minisweagent.exceptions import Submitted

    env = MiniSweEnvironment(cwd=str(tmp_path), tool_user=None, tool_env={})
    result = env.execute({"command": "printf 'normal'; exit 7"})
    assert result["output"] == "normal" and result["returncode"] == 7 and result["output_chars"] == 6
    with pytest.raises(Submitted):
        env.execute({"command": "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\nfinished'"})


def test_print_loop_times_out_with_bounded_diagnostics(tmp_path):
    env = MiniSweEnvironment(cwd=str(tmp_path), tool_user=None, tool_env={}, timeout=1)
    code = "import os; chunk=b'Signal 11 caught\\n'*4096\nwhile True: os.write(1,chunk)"
    result = env.execute({"command": shlex.join([sys.executable, "-c", code])})
    assert result["returncode"] == -1
    assert result["extra"]["exception_type"] == "TimeoutExpired"
    assert result["output_chars"] > 10000 and len(result["output"]) == 1048576


def test_large_output_completes_under_real_memory_limit(tmp_path):
    script = tmp_path / "memory_limited.py"
    script.write_text(
        "import json,resource,sys\nfrom pathlib import Path\n"
        "from mini_agent.harnesses.mini_swe_env import MiniSweEnvironment\n"
        "vms=int(next(s.split()[1] for s in Path('/proc/self/status').read_text().splitlines() if s.startswith('VmSize:')))*1024\n"
        "limit=vms+192*1024*1024\nresource.setrlimit(resource.RLIMIT_AS,(limit,limit))\n"
        "env=MiniSweEnvironment(tool_user=None,tool_env={},timeout=15)\n"
        'command=sys.executable+" -c \'import os; chunk=b"+chr(34)+"x"+chr(34)+"*65536; [os.write(1,chunk) for _ in range(4096)]\'"\n'
        "r=env.execute({'command':command})\n"
        "assert r['returncode']==0,r\nassert len(r['output'])==1048576\nassert r['output_chars']==268435456\n"
        "print('BOUNDED_OUTPUT_OK',flush=True)\n"
    )
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr[-3000:]
    assert "BOUNDED_OUTPUT_OK" in result.stdout


@pytest.mark.parametrize(
    "profile,xml", [("mini.yaml", True), ("swebench.yaml", True), ("qwen3.6/qwen_tools.yaml", False)]
)
def test_model_observation_keeps_exact_head_tail_and_elision_count(tmp_path, profile, xml):
    from importlib import resources

    import yaml
    from jinja2 import Template

    env = MiniSweEnvironment(cwd=str(tmp_path), tool_user=None, tool_env={})
    text = "HEAD-" + "x" * 2000000 + "-TAIL\n"
    result = env.execute({"command": shlex.join([sys.executable, "-c", "print('HEAD-'+'x'*2000000+'-TAIL')"])})
    config = yaml.safe_load(resources.files("mini_agent").joinpath("prompts", profile).read_text())
    rendered = Template(config["model"]["observation_template"]).render(output=result)
    assert result["output_chars"] == len(text)
    if xml:
        assert "<returncode>0</returncode>" in rendered
        assert "<output_head>\n" + text[:5000] + "\n</output_head>" in rendered
        assert "<output_tail>\n" + text[-5000:] + "\n</output_tail>" in rendered
        assert f"<elided_chars>\n{len(text) - 10000} characters elided\n</elided_chars>" in rendered
    else:
        observation = json.loads(rendered)
        assert observation["output_head"] == text[:5000]
        assert observation["output_tail"] == text[-5000:]
        assert observation["elided_chars"] == len(text) - 10000
        assert observation["returncode"] == 0


@pytest.mark.parametrize("profile", ["mini.yaml", "swebench.yaml"])
def test_xml_profiles_echo_short_output_verbatim(tmp_path, profile):
    from importlib import resources

    import yaml
    from jinja2 import Template

    env = MiniSweEnvironment(cwd=str(tmp_path), tool_user=None, tool_env={})
    result = env.execute({"command": "printf 'a \"quoted\" value\\n'"})
    config = yaml.safe_load(resources.files("mini_agent").joinpath("prompts", profile).read_text())
    rendered = Template(config["model"]["observation_template"]).render(output=result)
    # XML 原样回显：普通输出不经过 tojson 转义。
    assert "<returncode>0</returncode>" in rendered
    assert '<output>\na "quoted" value\n</output>' in rendered


def test_ordinary_output_is_unchanged_before_prompt_truncation(tmp_path):
    env = MiniSweEnvironment(cwd=str(tmp_path), tool_user=None, tool_env={})
    result = env.execute({"command": shlex.join([sys.executable, "-c", "print('x'*30000)"])})
    assert result["output"] == "x" * 30000 + "\n"
    assert result["output_chars"] == 30001
    normalized = env.execute({"command": "printf 'line1\\r\\nline2\\r'"})
    assert normalized["output"] == "line1\nline2\n"
