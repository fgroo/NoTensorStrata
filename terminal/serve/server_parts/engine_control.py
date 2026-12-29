"""Moved unchanged out of serve/server.py (file split, cleanup step 5): the engine command bodies of
`StrataEngine` (the VRAM report, the elastic pad release/arm, the stop-and-drain of a stopped request).
The methods stay on the class as one-line delegations with their exact signatures, so every caller and
every `mock.patch.object(...)` spelling keeps working; the bodies here take the engine as their first
argument and reach the instance's state and helpers through it."""
from __future__ import annotations
import queue
import time

from serve.server_parts.core import NO_LINE
from serve.server_parts.engines import EngineDied


def vram(engine, reserve_mib: int | None, timeout: float = 120.0, device: int | None = None) -> dict:
    with engine._exclusive_control():
        return engine._vram(reserve_mib, timeout, device)


def _vram(engine, reserve_mib: int | None, timeout: float = 120.0, device: int | None = None) -> dict:
    """#533: `VRAM <reserve_mib>` between requests (the caller holds the service's FIFO): the engine shrinks its
    expert cache until that much VRAM is free, or grows it back when more is free; None: back to the reserve it
    started with.  -> the engine's figures (expert_slots, expert_cache_mib, vram_free_mib, ...); raises ValueError
    with the engine's reason (e.g. it was not started with --vram-elastic), EngineDied when it ended."""
    if not engine.alive():
        raise EngineDied("the engine is not running")
    if device is not None and reserve_mib is None:   # per-GPU (#533): a device only makes sense with an explicit reserve.
        raise ValueError("VRAM with a device needs an explicit reserve_mib")
    cmd = "VRAM" + ("" if reserve_mib is None else f" {int(reserve_mib)}" + (f" {int(device)}" if device is not None else ""))
    engine.proc.stdin.write(cmd + "\n")
    engine.proc.stdin.flush()
    deadline = time.time() + timeout
    while True:
        try:
            line = engine.lines.get(timeout=max(0.1, deadline - time.time()))
        except queue.Empty:
            raise EngineDied("the engine did not answer the VRAM command") from None
        if line is None:
            raise EngineDied("the engine ended")
        line = line.strip()
        if line.startswith("ERR"):
            raise ValueError(line[4:].strip() or "the engine refused the VRAM command")
        if line.startswith("VRAM "):
            out = {}
            for kv in line.split()[1:]:
                k, _, v = kv.partition("=")
                out[k] = int(v) if v.lstrip("-").isdigit() else v
            engine.info.update({k: out[k] for k in ("expert_slots", "vram_free_mib") if k in out})
            cards = out.get("cards")                     # #533 per-GPU free, keyed by CUDA device id (a card the command did not act on is reported too).
            if isinstance(cards, str):
                per = {}
                for part in cards.split("|"):
                    bits = part.split(":")
                    if len(bits) == 3 and all(b.isdigit() for b in bits):   # reject any sign: a malformed engine line cannot inject a negative device or figure.
                        dev, mapped_mib, free_mib = (int(b) for b in bits)
                        per[str(dev)] = {"mapped_mib": mapped_mib, "free_mib": free_mib}
                if per:
                    out["per_device"] = per
            engine.info["vram"] = out
            return out
        if time.time() > deadline:
            raise EngineDied("the engine did not answer the VRAM command")


def _elastic(engine, cmd: str, timeout: float = 60.0) -> dict:
    """`ELASTIC_RELEASE` / `ELASTIC_ARM <mib>` between requests (the caller holds the service's FIFO): the engine
    frees or re-takes the picture reader's pad it loaded with (--vision-elastic-mib, secure elastic).
    -> the engine's figures (vram_free_mib, and mib when armed); raises ValueError with the engine's reason
    (e.g. no pad: the engine was started without --vision-elastic-mib), EngineDied when it ended."""
    if not engine.alive():
        raise EngineDied("the engine is not running")
    engine.proc.stdin.write(cmd + "\n")
    engine.proc.stdin.flush()
    deadline = time.time() + timeout
    while True:
        try:
            line = engine.lines.get(timeout=max(0.1, deadline - time.time()))
        except queue.Empty:
            raise EngineDied(f"the engine did not answer {cmd.split()[0]}") from None
        if line is None:
            raise EngineDied("the engine ended")
        line = line.strip()
        if line.startswith("ERR"):
            raise ValueError(line[4:].strip() or f"the engine refused {cmd.split()[0]}")
        if line.startswith("ELASTIC "):
            out = {}
            for kv in line.split()[1:]:
                if "=" not in kv:        # "released" / "armed": the state word, not a figure
                    continue
                k, _, v = kv.partition("=")
                out[k] = int(v) if v.lstrip("-").isdigit() else v
            if "vram_free_mib" in out:
                engine.info["vram_free_mib"] = out["vram_free_mib"]
            return out
        if time.time() > deadline:
            raise EngineDied(f"the engine did not answer {cmd.split()[0]}")


def elastic_release(engine, timeout: float = 60.0) -> dict:
    """The picture reader's pad out (the engine's --vision-elastic-mib allocation freed), so the reader's spawn
    finds the room.  The caller holds the service's FIFO (a request must not run while the pad is out)."""
    with engine._exclusive_control():
        return engine._elastic("ELASTIC_RELEASE", timeout)


def elastic_arm(engine, mib: int | None = None, timeout: float = 60.0) -> dict:
    """The pad back: the engine allocates the picture reader's room again (the reader is idle/gone).
    mib None: the size the engine loaded with."""
    with engine._exclusive_control():
        return engine._elastic("ELASTIC_ARM" + ("" if mib is None else f" {int(mib)}"), timeout)


def _drain_stopped(engine, proc0, lines_q, carry, allow: float, stop_line: str = "STOP\n") -> None:
    """Stop the engine if it is still the same process and drain lines until DONE, ERR, or EOF."""
    # the engine can be ended or restarted on another thread meanwhile: Engine.close() closes stdin (a
    # write then raises ValueError) before it clears `proc` (None then) - the STOP has nobody to reach, and
    # the request's own outcome must not be replaced by that error
    proc = engine.proc
    if proc is not proc0:        # #5573: a restart replaced the engine; a STOP would end its successor's request
        proc = None
    if engine.can_stop and proc is not None:
        try:
            proc.stdin.write(stop_line)
            proc.stdin.flush()
        except (OSError, ValueError):
            pass
    # #481: never an untimed wait here - it holds the request FIFO, and an engine that lost step never
    # answers.  An engine that honours STOP gets the current allowance in all (a STOP during a prompt
    # chunk is seen after it); an older one runs on to max_new, so each line only has to come in time.
    heard = time.monotonic()
    while True:
        left = allow - (time.monotonic() - heard) if allow > 0 else None
        try:
            if carry is not NO_LINE:          # read already, after the last token
                line, carry = carry, NO_LINE
            elif left is not None and left <= 0:
                raise queue.Empty
            else:
                line = lines_q.get(timeout=left)
        except queue.Empty:
            raise engine._silent("the engine did not finish the request after it was stopped (STOP) "
                               f"within {allow:.0f} s") from None
        if line is None or line.startswith("ERR"):
            break
        if line.startswith("DONE"):
            engine._parse_done(line)
            break
        if not engine.can_stop:
            heard = time.monotonic()

