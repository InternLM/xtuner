"""Check static Agent imports; public behavior tests cover dynamic construction."""

import ast
import sys
from importlib.util import resolve_name
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
modules = {}
for path in [*ROOT.joinpath("xtuner").rglob("*.py"), *ROOT.joinpath("plugins/mini_agent").rglob("*.py")]:
    parts = path.relative_to(ROOT / "plugins" if path.is_relative_to(ROOT / "plugins") else ROOT).with_suffix("").parts
    modules[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = path


def imports(node, package):
    if isinstance(node, ast.If) and ast.unparse(node.test) in {"TYPE_CHECKING", "typing.TYPE_CHECKING"}:
        for child in node.orelse:
            yield from imports(child, package)
        return
    if isinstance(node, ast.Import):
        yield from (alias.name for alias in node.names)
    elif isinstance(node, ast.ImportFrom):
        target = resolve_name("." * node.level + (node.module or ""), package) if node.level else node.module
        if target:
            yield target
            yield from (target + "." + alias.name for alias in node.names if target + "." + alias.name in modules)
    for child in ast.iter_child_nodes(node):
        yield from imports(child, package)


graph = {
    name: set(imports(ast.parse(path.read_text()), name if path.name == "__init__.py" else name.rpartition(".")[0]))
    for name, path in modules.items()
}


def reachable(start):
    pending, seen = [start], set()
    while pending:
        name = pending.pop()
        if name not in seen:
            seen.add(name)
            pending.extend(graph.get(name, ()))
    return seen


errors = []
for name in ("mini_agent", "mini_agent.protocol"):
    for dep in reachable(name):
        if dep.split(".")[0] not in sys.stdlib_module_names | {"mini_agent"}:
            errors.append(f"{name}: protocol must remain stdlib-only: {dep}")
for name in graph:
    if name.startswith("mini_agent"):
        for dep in reachable(name):
            if dep.split(".")[0] in {"xtuner", "ray", "torch", "opentelemetry"}:
                errors.append(f"{name}: worker depends on host runtime: {dep}")
prefix = "xtuner.v1.rl.agent_loop.trial_agent_loop."
for name in graph:
    if name.startswith(prefix):
        for dep in reachable(name):
            if dep.startswith("xtuner.v1.rl.agent_loop.sandbox_agent_loop") or dep.startswith("lagent"):
                errors.append(f"Native Agent imports a legacy runtime: {name} -> {dep}")
for dep in reachable(prefix + "sandbox.jobs"):
    if dep in {
        prefix + "sandbox.runtime",
        prefix + "trial_agent_loop",
        "xtuner.v1.rl.rollout.controller",
        "xtuner.v1.rl.rollout.trace_store",
    }:
        errors.append(f"Job depends on its owner: {dep}")
for dep in reachable(prefix + "trial_agent_loop"):
    if dep.startswith("mini_agent.harnesses") or dep == prefix + "sandbox.client":
        errors.append(f"Loop imports a concrete adapter: {dep}")
for name in ("xtuner.v1.rl.observability.events", prefix + "observation"):
    for dep in reachable(name):
        if dep in {
            prefix + "sandbox.runtime",
            prefix + "sandbox.client",
            prefix + "trial_agent_loop",
            "xtuner.v1.rl.rollout.controller",
            "xtuner.v1.rl.rollout.trace_store",
        }:
            errors.append(f"Observation depends on business execution: {dep}")
if errors:
    raise SystemExit("\n".join(sorted(set(errors))))
print("Agent import boundaries passed (relative imports, re-exports and runtime references).")
