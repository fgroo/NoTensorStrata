"""The serve-side hook seams for an ``ext/<feature>/`` plugin (``ext/system-one`` today).  PROPOSED: staged under
``ext/system-one/design/`` as the file ``terminal/serve/ext_hooks.py`` would become; not applied to core.

The contract (``ext/README.md`` rule 4, "thin hooks, not inline forks"; the plan's P1, terminal/serve/ext_hooks.py):

* OFF is the default and is PROVABLY inert.  A plugin is loaded only when BOTH hold: ``STRATA_EXT_SYSTEM_ONE_ENABLE``
  is truthy AND the plugin's ``hooks/server_routes.py`` (``<repo>/ext/system-one/hooks``) imports.  Otherwise every
  entry point is the identity: ``wrap_engine_cmd`` returns its argument, ``on_request`` returns None (core proceeds
  unchanged), ``register_routes`` returns an empty table, ``route`` returns None.  No exception ever escapes: a
  missing, broken or raising plugin is "not enabled" (logged once to stderr, never raised into the serve loop).
* Import-safe: importing this module reads no environment, touches no disk and imports nothing from the plugin.
* ``terminal/serve/system_one.py`` is never referenced here (the release stub, gate-v2 section 3): the System One
  Mode's request path is core's own (``Service.system_one_request``); this module is the way a PLUGIN adds routes,
  engine flags or a request it answers itself - whatever the plugin is.
* Stdlib only.  Every plugin env var is ``STRATA_EXT_SYSTEM_ONE_*`` (the plan's rule); this module names exactly one.

What the plugin's ``hooks/server_routes.py`` may define (all optional; the registry picks up whatever is there)::

    def register_routes(svc) -> dict          # {(method, path): handler};  handler(svc, http_handler, req) -> None
    def wrap_engine_cmd(cmd: list, role: str) -> list
    def on_request(req: dict) -> dict | None  # a dict: the plugin's reply (200); None: core handles the request

The three core call sites are one to three lines each (APPLY.md): ``svc.ext_routes = ext_hooks.register_routes(svc)``
in ``make_handler``, ``ext_hooks.route(method, path)`` at the two 404 fallthroughs, ``args = ext_hooks.wrap_engine_cmd(args, role)``
in ``popen()``, and ``ext_hooks.on_request(req)`` at the top of the chat/completions handler.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any, Callable

ENABLE_ENV = "STRATA_EXT_SYSTEM_ONE_ENABLE"          # the one switch
HOOKS_DIR_ENV = "STRATA_EXT_SYSTEM_ONE_HOOKS_DIR"    # optional override of the plugin's hooks/ directory (tests, relocatable installs)
PLUGIN_MODULE = "server_routes"                      # <hooks dir>/server_routes.py
_TRUTHY = ("1", "true", "on", "yes")

Handler = Callable[..., Any]   # a plugin route: handler(svc, http_handler, req) -> None (it writes the reply itself)


def _truthy(value: str | None) -> bool:
    return value is not None and value.strip().lower() in _TRUTHY


def default_hooks_dir() -> Path:
    """``<repo>/ext/system-one/hooks``: this file lives at ``<repo>/terminal/serve/ext_hooks.py`` (parents[2] = the repo root)."""
    return Path(__file__).resolve().parents[2] / "ext" / "system-one" / "hooks"


def hooks_dir() -> Path:
    return Path(os.environ.get(HOOKS_DIR_ENV) or default_hooks_dir())


class _Registry:
    """One lazy decision, remembered: the env var is read and the plugin imported at most once per ``clear()``."""

    def __init__(self) -> None:
        self._plugin: Any = None
        self._loaded = False
        self._routes: dict[tuple[str, str], Handler] = {}
        self.registered_for: Any = None

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not _truthy(os.environ.get(ENABLE_ENV)):
            return
        directory = hooks_dir()
        source = directory / f"{PLUGIN_MODULE}.py"
        if not source.is_file():
            print(f"[strata] ext_hooks: {ENABLE_ENV} is set but {source} is absent - no plugin loaded", file=sys.stderr, flush=True)
            return
        try:
            spec = importlib.util.spec_from_file_location(f"strata_ext_hooks_{PLUGIN_MODULE}", source)
            if spec is None or spec.loader is None:
                raise ImportError(f"cannot spec {source}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module           # so the plugin's own relative imports and dataclasses resolve
            spec.loader.exec_module(module)
        except Exception as e:                        # a broken plugin is "not enabled", never a serve-down
            print(f"[strata] ext_hooks: plugin {source} failed to import ({type(e).__name__}: {e}) - no plugin loaded", file=sys.stderr, flush=True)
            return
        self._plugin = module

    @property
    def plugin(self) -> Any:
        self._load()
        return self._plugin

    def register_routes(self, svc: Any) -> dict[tuple[str, str], Handler]:
        self._load()
        self._routes = {}
        self.registered_for = svc
        fn = getattr(self._plugin, "register_routes", None) if self._plugin is not None else None
        if fn is None:
            return self._routes
        try:
            table = fn(svc) or {}
        except Exception as e:
            print(f"[strata] ext_hooks: register_routes raised ({type(e).__name__}: {e}) - no routes", file=sys.stderr, flush=True)
            return self._routes
        for key, handler in table.items():
            if isinstance(key, tuple) and len(key) == 2 and callable(handler):
                self._routes[(str(key[0]).upper(), str(key[1]))] = handler
        return self._routes

    def route(self, method: str, path: str) -> Handler | None:
        return self._routes.get((method.upper(), path.split("?", 1)[0]))

    def wrap_engine_cmd(self, cmd: list, role: str = "engine") -> list:
        self._load()
        fn = getattr(self._plugin, "wrap_engine_cmd", None) if self._plugin is not None else None
        if fn is None:
            return cmd
        try:
            out = fn(cmd, role)
        except Exception as e:
            print(f"[strata] ext_hooks: wrap_engine_cmd raised ({type(e).__name__}: {e}) - command unchanged", file=sys.stderr, flush=True)
            return cmd
        return cmd if not isinstance(out, list) else out

    def on_request(self, req: Any, ctx: dict | None = None) -> dict | None:
        self._load()
        fn = getattr(self._plugin, "on_request", None) if self._plugin is not None else None
        if fn is None:
            return None
        out = fn(req, ctx or {})          # S6: an ENABLED plugin sits on the request path - what it raises is the request's
        return out if isinstance(out, dict) else None                       # own error (do_POST maps it), never swallowed

    def clear(self) -> None:
        """Forget the decision (and the plugin): the next call re-reads the environment.  Tests, and a serve that
        reloads its configuration.  Does not unload an imported module from ``sys.modules`` (it may be referenced)."""
        self._plugin = None
        self._loaded = False
        self._routes = {}
        self.registered_for = None


_registry = _Registry()


# ---- the public seams (what core calls) ------------------------------------------------------------------------

def enabled() -> bool:
    """True iff the plugin is loaded: ``STRATA_EXT_SYSTEM_ONE_ENABLE`` truthy AND ``hooks/server_routes.py`` imported."""
    return _registry.plugin is not None


def register_routes(svc: Any) -> dict[tuple[str, str], Handler]:
    """Ask the plugin for its routes; an empty table when not enabled.  Called once per Service (make_handler)."""
    return _registry.register_routes(svc)


def route(method: str, path: str) -> Handler | None:
    """The plugin's handler for ``(method, path)``, or None (core's 404 stands)."""
    return _registry.route(method, path)


def wrap_engine_cmd(cmd: list, role: str = "engine") -> list:
    """Let the plugin add its own engine flags; the SAME list object when not enabled."""
    return _registry.wrap_engine_cmd(cmd, role)


def on_request(req: Any, ctx: dict | None = None) -> dict | None:
    """After core validated a chat request, before it runs: the plugin's reply (core answers 200 with it), or None (core
    proceeds).  ``ctx`` is what the handler already parsed for this request (S6-DESIGN.md section 2).  An enabled plugin's
    exception is the request's own (``do_POST`` maps it); a plugin that is off, missing or broken at import never runs."""
    return _registry.on_request(req, ctx)


def clear() -> None:
    _registry.clear()
