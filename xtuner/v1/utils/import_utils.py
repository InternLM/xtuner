"""Resolve compile targets without package attributes shadowing submodules."""

from importlib import import_module
from typing import Any


def resolve_dotted_target(path: str) -> Any | None:
    """Import the longest module prefix, then traverse object attributes.

    Missing target paths return None. Errors inside an existing module propagate, including missing dependencies,
    rather than masquerading as missing targets.
    """
    parts = path.split(".")
    if not all(parts):
        return None
    for stop in range(len(parts), 0, -1):
        module_name = ".".join(parts[:stop])
        try:
            target = import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name and (module_name == exc.name or module_name.startswith(exc.name + ".")):
                continue
            raise
        for attribute in parts[stop:]:
            try:
                target = getattr(target, attribute)
            except AttributeError:
                return None
        return target
    return None
