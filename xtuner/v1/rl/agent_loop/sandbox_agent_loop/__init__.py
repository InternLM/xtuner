"""Legacy Lagent runtime; native Agents use xtuner.v1.rl.agent_loop.trial_agent_loop."""

from importlib import import_module


_EXPORTS = {
    "AgentInSandboxLoop": "agent_in_sandbox_loop",
    "AgentInSandboxLoopConfig": "agent_in_sandbox_loop",
    "BackgroundShellEntry": "background_entry",
    "DownloadHook": "hooks",
    "ExecHook": "hooks",
    "InstallLagent": "hooks",
    "ParseJudgerStdout": "hooks",
    "PickAgent": "hooks",
    "ReadFileHook": "hooks",
    "RunAgentInstallDeps": "hooks",
    "UploadAgentConfigSource": "hooks",
    "UploadChosenAgent": "hooks",
    "UploadHook": "hooks",
    "Judger": "judger",
    "Runner": "runner",
    "DetachedShellEntry": "sandbox",
    "DiagnosticFile": "sandbox",
    "EntryCapture": "sandbox",
    "EntryDiagnostics": "sandbox",
    "EntryFailurePolicy": "sandbox",
    "Hook": "sandbox",
    "SandboxPool": "sandbox",
    "SandboxStage": "sandbox",
    "ShellEntry": "sandbox",
    "AgentRolloutItem": "schemas",
    "AgentSpec": "schemas",
    "RolloutError": "schemas",
    "RolloutStatus": "schemas",
    "SandboxSpec": "schemas",
    "StageRecord": "schemas",
    "StageResult": "schemas",
    "StageStatus": "schemas",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(name)
    value = getattr(import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value
