"""Public rollout configuration; legacy Lagent components load on demand."""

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
    "SandboxAgentLoop": "loop",
    "SandboxAgentLoopConfig": "loop",
    "ResourceSpec": "attempt",
    "TaskInput": "attempt",
    "resolve_resources": "attempt",
    "Budgets": "attempt",
    "AttemptCtx": "attempt",
    "AttemptOutcome": "attempt",
    "AttemptRunner": "attempt",
    "AttemptRunnerConfig": "attempt",
    "SandboxConfig": "attempt",
    "ResourceHandle": "attempt",
    "TASK_DIR": "attempt",
    "RESULT_DIR": "attempt",
    "WORKSPACE": "attempt",
    "PUBLIC_DIR": "attempt",
    "CommandSpec": "attempt",
    "cmd": "attempt",
    "service_url": "attempt",
    "GradeEvidence": "attempt",
    "AgentResult": "attempt",
    "PreparedWorkspace": "attempt",
    "SandboxRunnerConfig": "sandbox_runner",
    "SandboxRunner": "sandbox_runner",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(name)
    value = getattr(import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value
