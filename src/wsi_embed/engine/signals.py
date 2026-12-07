"""Graceful shutdown on SIGTERM and SIGINT, with an exit code that asks SLURM to requeue."""

from __future__ import annotations

import os
import signal
import sys
import threading

EXIT_REQUEUE = 75
"""`EX_TEMPFAIL`: the run stopped early and can resume."""


class GracefulExit:
    """While active, the first SIGTERM or SIGINT sets `requested`. A second one exits at once with `EXIT_REQUEUE`.

    Handlers are installed only in the main thread. Elsewhere this does nothing. The old handlers come back on exit.
    System calls the signal lands in are restarted, so C code in reader threads (file reads, NVRTC) does not fail.
    """

    def __init__(self, signals: tuple[signal.Signals, ...] = (signal.SIGTERM, signal.SIGINT)) -> None:
        self.signals, self.requested, self._old = signals, False, {}

    def _handle(self, signum: int, frame: object) -> None:
        if self.requested:
            os._exit(EXIT_REQUEUE)
        self.requested = True
        name = signal.Signals(signum).name
        print(f"wsi-embed: got {name}, writing finished slides. Send it again to exit now.", file=sys.stderr)

    def __enter__(self) -> GracefulExit:
        if threading.current_thread() is threading.main_thread():
            self._old = {s: signal.signal(s, self._handle) for s in self.signals}
            for s in self.signals:
                signal.siginterrupt(s, False)
        return self

    def __exit__(self, *exc: object) -> None:
        for s, h in self._old.items():
            signal.signal(s, h)
