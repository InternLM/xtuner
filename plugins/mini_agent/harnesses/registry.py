"""Built-in adapters are explicit; registering a new Harness is a code change."""

from .claude_code import HARNESS as CLAUDE_CODE
from .codex import HARNESS as CODEX
from .mini_swe import HARNESS as MINI_SWE
from .opencode import HARNESS as OPENCODE


HARNESSES = {"mini_swe": MINI_SWE, "claude_code": CLAUDE_CODE, "codex": CODEX, "opencode": OPENCODE}
