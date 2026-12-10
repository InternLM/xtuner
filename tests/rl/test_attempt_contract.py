"""Public declarative contracts need no legacy Agent runtime."""

import json

from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import ResourceSpec, TaskInput, resolve_resources


def test_native_loop_import_does_not_load_legacy_runtime():
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import xtuner.v1.rl.agent_loop.trial_agent_loop.trial_agent_loop; "
            "assert not any(name.startswith(('lagent', 'xtuner.v1.rl.agent_loop.sandbox_agent_loop')) "
            "for name in sys.modules)",
        ],
        check=True,
    )


def test_task_json_preserves_identity_and_merges_per_field_resources():
    task = TaskInput(("swe", "case-1"), "fix", {"main": {"image": "test"}}, ResourceSpec(memory_mb=8192))
    restored = TaskInput.from_dict(json.loads(json.dumps(task.to_dict())))
    assert restored == task
    assert resolve_resources(
        restored.resources, ResourceSpec(cpus=2, memory_mb=2048, storage_mb=1000)
    ) == ResourceSpec(
        cpus=2,
        memory_mb=8192,
        storage_mb=1000,
    )
