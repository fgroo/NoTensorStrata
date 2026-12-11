"""End this process when the process that started it ends (standard library only; strata.py calls it first thing).

The app host starts Control programs that download and pack for minutes (`strata update`, `strata drafting fetch`, the picture reader's
fetch) with STRATA_EXIT_WITH_PARENT=1. When the app quits, the host stops them; this is the second line for the case where the host itself
is gone without saying so (killed, crashed): the program notices its parent has ended and stops instead of writing on for minutes.
setup.py starts its preparation tools with STRATA_EXIT_WITH_PARENT set to its own process id (#6190): the tool follows that id, so a
cancelled or killed setup does not leave a packer writing on its own (#3257: taskkill /T does not reach a grandchild whose parent is gone).
This module is the one copy of that watcher — the preparation tools under tools/ reach it through the two-line sys.path bootstrap at
their call sites (mtp_fetch.py, iq_pack.py); the duplicate module that used to live beside them is gone (the dedup, 10.12.).
"""
from __future__ import annotations

import os
import threading
import time


def exit_with_parent(env=None, poll: float = 1.5) -> bool:
    """Start the watcher when STRATA_EXIT_WITH_PARENT asks for it: "1" = whoever started me (the host contract), or a number = that
    process id (the setup contract, #6190). True when one runs. The process ends with exit code 1 (os._exit: nothing is flushed;
    what the program was writing is the part its next run resumes or redoes)."""
    env = os.environ if env is None else env
    raw = (env.get("STRATA_EXIT_WITH_PARENT") or "").strip()
    if raw == "1":                                           # "whoever started me": read the sentinel before the digits
        parent = os.getppid()
    elif raw.isdigit():                                      # setup.py names its own id: the tool follows the id it was told
        parent = int(raw)
    else:
        return False
    if parent <= 1 or parent == os.getpid():                 # watching our own id would never end, and never fire
        return False
    direct = os.getppid()
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.OpenProcess.restype = ctypes.c_void_p
        k32.WaitForSingleObject.argtypes = (ctypes.c_void_p, ctypes.c_ulong)
        handle = k32.OpenProcess(0x00100000, False, parent)  # SYNCHRONIZE: a handle keeps the answer true if the id is reused
        if not handle:
            return False                                     # no access (or already gone): nothing to watch
        gone = lambda: k32.WaitForSingleObject(handle, 0) == 0
    else:
        def _alive(pid):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return False
            except PermissionError:
                return True                                  # it exists; it is not ours to signal
            return True
        gone = lambda: os.getppid() != direct or not _alive(parent)

    def watch():
        while not gone():
            time.sleep(poll)
        try:
            os.write(2, b"the process that started this one has ended: stopping\n")
        except Exception:                                        # noqa: BLE001 - stderr is usually a pipe to the host that is gone: the write fails, the exit must not
            pass
        os._exit(1)
    threading.Thread(target=watch, daemon=True).start()
    return True
