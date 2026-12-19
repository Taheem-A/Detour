"""Non-blocking background worker runner keeping pygame-ce rendering responsive at 60 FPS."""

from __future__ import annotations

import threading
import traceback
from typing import Any, Callable, Generic, TypeVar

from detour.cancel import CancelToken

T = TypeVar("T")


class AsyncJob(Generic[T]):
    """Thread-safe handle for a single cancellable background task (AI search, solver, training, benchmark)."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.cancel_token = CancelToken()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._running: bool = False
        self._done: bool = False
        self._result: T | None = None
        self._error: str | None = None
        self._progress: Any = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def is_done(self) -> bool:
        with self._lock:
            return self._done

    @property
    def result(self) -> T | None:
        with self._lock:
            return self._result

    @property
    def error(self) -> str | None:
        with self._lock:
            return self._error

    @property
    def progress(self) -> Any:
        with self._lock:
            return self._progress

    def update_progress(self, payload: Any) -> None:
        with self._lock:
            self._progress = payload

    def start(self, target: Callable[[CancelToken, Callable[[Any], None]], T]) -> None:
        with self._lock:
            if self._running:
                return
            self.cancel_token.reset()
            self._running = True
            self._done = False
            self._result = None
            self._error = None
            self._progress = None

        def _runner() -> None:
            try:
                res = target(self.cancel_token, self.update_progress)
                with self._lock:
                    self._result = res
            except Exception as exc:
                tb = traceback.format_exc()
                with self._lock:
                    self._error = f"{exc}\n{tb}"
            finally:
                with self._lock:
                    self._running = False
                    self._done = True

        self._thread = threading.Thread(target=_runner, name=f"detour-{self.name}", daemon=True)
        self._thread.start()

    def cancel(self) -> None:
        self.cancel_token.cancel()

    def wait(self) -> None:
        """Join the worker after cooperative cancellation during application shutdown."""
        if self._thread is not None:
            self._thread.join()

    def consume_if_done(self) -> tuple[bool, T | None, str | None]:
        """Atomically inspect and reset `done` flag when the UI thread consumes the result."""
        with self._lock:
            if not self._done:
                return False, None, None
            res = self._result
            err = self._error
            self._done = False
            return True, res, err
