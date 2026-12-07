"""`GracefulExit` turns the first signal into a flag and restores the old handlers."""

import ctypes
import os
import signal
import threading
import time

import pytest

from wsi_embed.engine.signals import GracefulExit


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_first_signal_sets_flag_and_handlers_come_back(sig):
    old = signal.getsignal(sig)
    with GracefulExit() as g:
        assert not g.requested
        os.kill(os.getpid(), sig)
        assert g.requested
    assert signal.getsignal(sig) is old


def test_does_nothing_off_the_main_thread():
    old, seen = signal.getsignal(signal.SIGINT), []

    def run():
        with GracefulExit():
            seen.append(signal.getsignal(signal.SIGINT))

    t = threading.Thread(target=run)
    t.start()
    t.join()
    assert seen == [old]


def test_signal_does_not_interrupt_syscalls_in_other_threads():
    libc, (r, w) = ctypes.CDLL(None, use_errno=True), os.pipe()
    got = []
    t = threading.Thread(target=lambda: got.append(libc.read(r, ctypes.create_string_buffer(1), 1)))
    with GracefulExit() as g:
        t.start()
        time.sleep(0.2)
        assert t.ident
        signal.pthread_kill(t.ident, signal.SIGTERM)
        time.sleep(0.2)
        os.write(w, b"x")
        t.join()
        assert g.requested
    os.close(r)
    os.close(w)
    assert got == [1]
