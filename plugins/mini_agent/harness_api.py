"""Harness extension interface and tool-user invocation primitives."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Mapping, Sequence

from .protocol import (
    Failure,
    HarnessLimits,
    JsonScalar,
    ModelSettings,
    ProtocolName,
    TerminalStatus,
    resolve_max_tokens,
)


@dataclass(frozen=True)
class Invocation:
    argv: tuple[str, ...]
    cwd: str
    env: dict[str, str]


@dataclass(frozen=True)
class ProcessOutput:
    exit_code: int
    stdout: bytes
    stderr: bytes

    def require_zero_exit(self, label: str) -> Failure | None:
        """大多数黑盒 CLI 公共首步：非零退出统一转为 HARNESS_EXIT。"""
        return None if self.exit_code == 0 else Failure("HARNESS_EXIT", "agent", f"{label} exit={self.exit_code}")


@dataclass(frozen=True)
class HarnessOutcome:
    terminal: TerminalStatus
    submission: str | None = None


def restricted_argv(tool_user: str, env: Mapping[str, str], inner_argv: Sequence[str]) -> tuple[str, ...]:
    """以受限工具用户身份启动进程，隔离 /private 下的模型密钥与控制文件。"""
    return (
        "setpriv",
        f"--reuid={tool_user}",
        f"--regid={tool_user}",
        "--init-groups",
        "env",
        "-i",
        *(f"{k}={v}" for k, v in env.items()),
        *inner_argv,
    )


def _lookup_uid_gid(username: str) -> tuple[int, int]:
    import pwd

    entry = pwd.getpwnam(username)
    return entry.pw_uid, entry.pw_gid


@dataclass(frozen=True)
class HarnessContext:
    """传给每个 Harness 的统一上下文：封装隔离 HOME、可选降权启动与标准单位换算，消除重复样板。"""

    workspace: str
    instruction: str
    bridge_url: str  # 本机桥接根地址，如 "http://127.0.0.1:41235"
    bridge_token: str  # 本次运行一次性鉴权 token
    work_dir: Path  # 0700 私有临时目录
    model: ModelSettings
    limits: HarnessLimits
    tool_user: str | None
    tool_env: dict[str, str]
    env: dict[str, str]

    @property
    def openai_base_url(self) -> str:
        return f"{self.bridge_url}/v1"

    @property
    def max_tokens(self) -> int:
        return resolve_max_tokens(self.model)

    @property
    def context_limit(self) -> int:
        return self.model.sequence_limits.context

    @property
    def request_timeout_ms(self) -> int:
        return max(1000, int(self.limits.request_seconds * 1000))

    @property
    def command_timeout_ms(self) -> int | None:
        return None if self.limits.command_seconds is None else max(1000, int(self.limits.command_seconds * 1000))

    def make_cli_home(self, name: str, files: Mapping[str, str] | None = None) -> Path:
        """创建隔离 HOME 目录并写入配置文件；启用 tool_user 降权时自动递归 chown。"""
        home: Path = self.work_dir / name
        home.mkdir(parents=True, exist_ok=True)
        for rel_path, content in (files or {}).items():
            dest: Path = home / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content)
        if self.tool_user is not None:
            uid, gid = _lookup_uid_gid(self.tool_user)
            os.chown(home, uid, gid)
            for rel_path in files or {}:
                for p in (home / rel_path, *(home / rel_path).parents):
                    if p == self.work_dir:
                        break
                    os.chown(p, uid, gid)
        return home

    def cli_invocation(
        self,
        argv: Sequence[str],
        *,
        home: Path,
        env: Mapping[str, str] | None = None,
    ) -> Invocation:
        """构造标准 CLI 启动命令；配置了 tool_user 时自动套用 setpriv 降权。"""
        merged: dict[str, str] = {**self.tool_env, "HOME": str(home), **(env or {})}
        if self.tool_user is not None:
            return Invocation(
                argv=restricted_argv(self.tool_user, merged, argv),
                cwd=self.workspace,
                env={**os.environ, **self.env},
            )
        return Invocation(
            argv=tuple(argv),
            cwd=self.workspace,
            env={**os.environ, **self.env, **merged},
        )


class HarnessAdapter(ABC):
    """接入新 Harness 的唯一抽象：只需声明 protocol，实现 prepare / interpret。"""

    protocol: ClassVar[ProtocolName]

    @abstractmethod
    def prepare(self, options: Mapping[str, JsonScalar], ctx: HarnessContext) -> Invocation | Failure: ...

    @abstractmethod
    def interpret(self, proc: ProcessOutput, ctx: HarnessContext) -> HarnessOutcome | Failure: ...
