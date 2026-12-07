"""Rex / Open Terminal OSC 7501 Program Status bridge for FiniteLoop (`./anc`, `./anc-opt`).

Loads the shared `rex-kit/osc7501.py` helper when available and falls back to a
minimal zero-dependency no-op / built-in emitter so FiniteLoop remains self-contained.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

_REX_KIT_PATH = Path(__file__).resolve().parents[2] / "rex-kit" / "osc7501.py"


def _load_osc7501() -> Any:
    if _REX_KIT_PATH.is_file():
        spec = importlib.util.spec_from_file_location("rex_kit_osc7501", _REX_KIT_PATH)
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    return None


_MOD = _load_osc7501()

if _MOD is not None:
    StatusReporter = _MOD.StatusReporter
    emit = _MOD.emit
    format_osc7501 = _MOD.format_osc7501
    sanitize_segment = _MOD.sanitize_segment
else:
    import base64
    import os
    import re
    import sys
    from contextlib import AbstractContextManager

    def sanitize_segment(value: str, fallback: str = "task") -> str:
        cleaned = re.sub(r"[^A-Za-z0-9_.+-]+", "-", (value or "").strip()).strip("-")
        return (cleaned or fallback)[:32]

    def format_osc7501(
        state: str,
        *,
        app: str | None = None,
        id: str | None = None,
        title: str | None = None,
        msg: str | None = None,
        progress: int | float | None = None,
        kind: str | None = None,
    ) -> str:
        pairs = [f"state={state}"]
        if id:
            pairs.append(f"id={id}")
        if state != "clear":
            if app:
                pairs.append(f"app={sanitize_segment(app, 'app')}")
            if kind and state == "blocked":
                pairs.append(f"kind={kind}")
            if progress is not None and state in ("working", "blocked"):
                pairs.append(f"progress={max(0, min(100, int(round(float(progress)))))}")
            if title:
                t = re.sub(r"[\x00-\x1f\x7f-\x9f]+", " ", title).strip().encode("utf-8")[:120]
                if t:
                    pairs.append(f"title={base64.b64encode(t).decode('ascii')}")
            if msg:
                m = re.sub(r"[\x00-\x1f\x7f-\x9f]+", " ", msg).strip().encode("utf-8")[:240]
                if m:
                    pairs.append(f"msg={base64.b64encode(m).decode('ascii')}")
        return f"\x1b]7501;{':'.join(pairs)}\x1b\\"

    def emit(state: str, *, stream: Any = None, force: bool = False, **kwargs: Any) -> bool:
        target = stream if stream is not None else sys.stderr
        env = os.environ.get("REX_OSC7501", "").strip().lower()
        if not force:
            if env in ("0", "false", "no", "off") or os.environ.get("NO_OSC7501") == "1":
                return False
            if env not in ("1", "true", "yes", "on", "force"):
                try:
                    if not target.isatty():
                        return False
                except Exception:
                    return False
        try:
            target.write(format_osc7501(state, **kwargs))
            target.flush()
            return True
        except Exception:
            return False

    class StatusReporter(AbstractContextManager):  # type: ignore[no-redef]
        def __init__(
            self,
            *,
            app: str,
            title: str | None = None,
            id: str | None = None,
            stream: Any = None,
            force: bool = False,
            auto_start: bool = True,
            clear_on_exit: bool = False,
        ) -> None:
            self.app = sanitize_segment(app, "app")
            self.title = title
            self.id = id
            self.stream = stream
            self.force = force
            self.auto_start = auto_start
            self.clear_on_exit = clear_on_exit
            self._done = False

        def working(self, progress: int | float | None = None, msg: str | None = None, *, title: str | None = None) -> bool:
            return emit("working", app=self.app, id=self.id, title=title or self.title, msg=msg, progress=progress, stream=self.stream, force=self.force)

        def idle(self, msg: str | None = None) -> bool:
            self._done = True
            return emit("idle", app=self.app, id=self.id, title=self.title, msg=msg, stream=self.stream, force=self.force)

        def done(self, msg: str | None = None) -> bool:
            self._done = True
            return emit("done", app=self.app, id=self.id, title=self.title, msg=msg, stream=self.stream, force=self.force)

        def error(self, msg: str | None = None) -> bool:
            self._done = True
            return emit("error", app=self.app, id=self.id, title=self.title, msg=msg, stream=self.stream, force=self.force)

        def clear(self) -> bool:
            self._done = True
            return emit("clear", id=self.id, stream=self.stream, force=self.force)

        def subtask(self, segment: str, *, title: str | None = None, auto_start: bool = True) -> "StatusReporter":
            seg = sanitize_segment(segment, "sub")
            return StatusReporter(app=self.app, title=title or seg, id=f"{self.id}/{seg}" if self.id else seg, stream=self.stream, force=self.force, auto_start=auto_start)

        def __enter__(self) -> "StatusReporter":
            if self.auto_start:
                self.working(msg="starting")
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
            if exc_type is KeyboardInterrupt:
                self.idle("interrupted")
            elif exc_type is SystemExit:
                code = getattr(exc, "code", 0)
                if code in (0, None):
                    if not self._done:
                        self.done("finished")
                else:
                    self.error(f"exit {code}")
            elif exc_type is not None:
                self.error(f"{exc_type.__name__}: {exc}")
            elif not self._done:
                if self.clear_on_exit:
                    self.clear()
                else:
                    self.done("finished")
            return False
