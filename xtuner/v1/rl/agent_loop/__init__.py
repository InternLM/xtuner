from .agent_loop import (
    AgentLoop,
    AgentLoopActor,
    AgentLoopConfig,
    AgentLoopSpec,
    BaseAgentLoop,
    IsValidSampleFn,
    RayAgentLoop,
    RayAgentLoopProxy,
    RouterAgentLoop,
    get_agent_loop_rollout_ctl,
    maybe_filter_invalid_sample,
)
from .multi_turn_tool_agent_loop import (
    AsyncToolExecutor,
    MultiTurnToolAgentLoop,
    MultiTurnToolAgentLoopConfig,
    ToolExecutor,
    ToolResult,
)
from .single_turn_agent_loop import SingleTurnAgentLoop, SingleTurnAgentLoopConfig


__all__ = [
    "AgentLoopConfig",
    "SingleTurnAgentLoopConfig",
    "MultiTurnToolAgentLoopConfig",
    "ToolExecutor",
    "AsyncToolExecutor",
    "ToolResult",
    "AgentLoop",
    "BaseAgentLoop",
    "AgentLoopSpec",
    "IsValidSampleFn",
    "AgentLoopActor",
    "RouterAgentLoop",
    "RayAgentLoop",
    "RayAgentLoopProxy",
    "maybe_filter_invalid_sample",
    "SingleTurnAgentLoop",
    "MultiTurnToolAgentLoop",
    "get_agent_loop_rollout_ctl",
]


# Legacy runtimes are optional; importing the new sandbox contracts must not
# import their Lagent dependencies as a side effect.
def __getattr__(name: str):
    from importlib import import_module

    modules = {
        "AgentInLocalhostLoop": "localhost_agent_loop.agent_in_localhost_loop",
        "AgentInLocalhostLoopConfig": "localhost_agent_loop.agent_in_localhost_loop",
        "AgentInSandboxLoop": "sandbox_agent_loop.agent_in_sandbox_loop",
        "AgentInSandboxLoopConfig": "sandbox_agent_loop.agent_in_sandbox_loop",
    }
    module = modules.get(name)
    if module is None:
        raise AttributeError(name)
    value = getattr(import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value


__all__ += ["AgentInLocalhostLoop", "AgentInLocalhostLoopConfig", "AgentInSandboxLoop", "AgentInSandboxLoopConfig"]
