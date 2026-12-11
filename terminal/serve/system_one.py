"""System One Mode - RELEASE STUB.

The real module (serve/system_one.py on the development tree) is dev-only: the release
tree ships this inert stand-in so the serve boots and the request paths run unchanged.
Every entry point keeps the real signature; the mode simply never engages:

  * `is_mode` returns False - no client level word enters the mode;
  * `SystemOne.report` returns the inactive block, the same shape the real module
    reports for a conversation that never signalled;
  * `enter` / `signal` / `remember` / `active` / `lapse` / `exit_tool` are no-ops.

The Pi plugin reads `strata_system_one` in every reply: this stub always says
`{"active": false, "mode": "system-one", "timeout_s": <n>, "restored": null}`.
"""
from __future__ import annotations

import time

MODE = "system-one"
EXIT_FIELD = "system_one_exit"
DEFAULT_TIMEOUT_S = 60.0


class SystemOne:
    def __init__(self, timeout_s: float | None = None, clock=time.monotonic) -> None:
        self.timeout_s = float(timeout_s) if timeout_s else DEFAULT_TIMEOUT_S

    def active(self, user) -> bool:
        return False

    def remember(self, user, level) -> None:
        pass

    def enter(self, user) -> None:
        pass

    def signal(self, user) -> None:
        pass

    def lapse(self, user) -> bool:
        return False

    def exit_tool(self, user) -> bool:
        return False

    def report(self, user, changed: str | None = None) -> dict:
        """The reply's `strata_system_one` block - the inactive shape, always."""
        out = {"active": False, "mode": MODE, "timeout_s": self.timeout_s}
        out["restored"] = None
        if changed:
            out["reason"] = changed
        return out


def is_mode(value) -> bool:
    """A client's level word names the mode - never, in the release."""
    return False
