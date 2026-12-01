"""A process pool with a hard per-item timeout (D-042).

Each worker is a persistent spawned process that runs a module-level function on the items
it receives. An item that overruns its timeout gets its worker killed and replaced, and comes
back as a timeout, so one stuck item never blocks a run. With `workers=0` items run in the
calling thread (tests, small jobs), where only the function's own timeouts apply.
"""

from __future__ import annotations

import multiprocessing as mp
import queue
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from multiprocessing.connection import Connection
from typing import Any, Generic, TypeVar

T = TypeVar("T")
R = TypeVar("R")


@dataclass(frozen=True)
class PoolResult(Generic[R]):
    value: R | None
    error: str | None  # "timeout", "worker died", or "<Exception>: message"


def _serve(fn: Callable[[Any], Any], conn: Connection) -> None:
    while True:
        try:
            item = conn.recv()
        except (EOFError, OSError):
            return
        try:
            conn.send(("ok", fn(item)))
        except Exception as e:
            conn.send(("error", f"{type(e).__name__}: {e}"[:500]))


class _Worker:
    def __init__(self, ctx: Any, fn: Callable[[Any], Any]) -> None:
        self._ctx, self._fn = ctx, fn
        self._start()

    def _start(self) -> None:
        parent, child = self._ctx.Pipe()
        self.proc = self._ctx.Process(target=_serve, args=(self._fn, child), daemon=True)
        self.proc.start()
        child.close()
        self.conn = parent

    def _restart(self) -> None:
        self.proc.kill()
        self.proc.join()
        self.conn.close()
        self._start()

    def run(self, item: Any, timeout_s: float) -> PoolResult[Any]:
        try:
            self.conn.send(item)
            if not self.conn.poll(timeout_s):
                self._restart()
                return PoolResult(None, "timeout")
            kind, value = self.conn.recv()
        except (EOFError, OSError, BrokenPipeError):
            self._restart()
            return PoolResult(None, "worker died")
        return PoolResult(value, None) if kind == "ok" else PoolResult(None, value)

    def close(self) -> None:
        self.conn.close()
        self.proc.join(timeout=5)
        if self.proc.is_alive():
            self.proc.kill()
            self.proc.join()


class KillablePool(Generic[T, R]):
    def __init__(self, fn: Callable[[T], R], workers: int, timeout_s: float) -> None:
        if workers < 0:
            raise ValueError("workers must be >= 0")
        self.fn, self.timeout_s = fn, timeout_s
        ctx = mp.get_context("spawn")  # never fork a process that has threads
        self._workers = [_Worker(ctx, fn) for _ in range(workers)]

    def map(self, items: Sequence[T]) -> list[PoolResult[R]]:
        if not self._workers:
            return [self._inline(x) for x in items]
        results: list[PoolResult[R] | None] = [None] * len(items)
        todo: queue.Queue[int] = queue.Queue()
        for i in range(len(items)):
            todo.put(i)

        def drain(worker: _Worker) -> None:
            while True:
                try:
                    i = todo.get_nowait()
                except queue.Empty:
                    return
                results[i] = worker.run(items[i], self.timeout_s)

        threads = [threading.Thread(target=drain, args=(w,)) for w in self._workers]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return [r if r is not None else PoolResult(None, "not run") for r in results]

    def _inline(self, item: T) -> PoolResult[R]:
        try:
            return PoolResult(self.fn(item), None)
        except Exception as e:
            return PoolResult(None, f"{type(e).__name__}: {e}"[:500])

    def close(self) -> None:
        for w in self._workers:
            w.close()
        self._workers = []

    def __enter__(self) -> KillablePool[T, R]:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
