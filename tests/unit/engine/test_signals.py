"""`GracefulExit` turns the first signal into a flag and restores the old handlers."""

import os
import signal
import threading

from wsi_embed.engine.signals import GracefulExit


def test_first_signal_sets_flag_and_handlers_come_back():
    old = signal.getsignal(signal.SIGTERM)
    with GracefulExit() as g:
        assert not g.requested
        os.kill(os.getpid(), signal.SIGTERM)
        assert g.requested
    assert signal.getsignal(signal.SIGTERM) is old


def test_does_nothing_off_the_main_thread():
    old, seen = signal.getsignal(signal.SIGINT), []

    def run():
        with GracefulExit():
            seen.append(signal.getsignal(signal.SIGINT))

    t = threading.Thread(target=run)
    t.start()
    t.join()
    assert seen == [old]
