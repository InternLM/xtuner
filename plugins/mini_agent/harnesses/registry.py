"""Built-in adapters are explicit; registering a new Harness is a code change."""

from .mini_swe import HARNESS as MINI_SWE


HARNESSES = {"mini_swe": MINI_SWE}
