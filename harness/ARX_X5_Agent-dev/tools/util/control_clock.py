"""Controller time excludes pauses waiting for the shared evaluator cohort."""
import time
import threading


def control_time(world):
    clock = getattr(world, 'control_time', None)
    return clock() if callable(clock) else time.monotonic()


def wall_deadline(world, deadline):
    """Translate remaining controller time for an isolated planning worker."""
    clock = getattr(world, 'control_time', None)
    return time.monotonic() + deadline - clock() if callable(clock) else deadline


class ControlClock:
    def __init__(self, monotonic=time.monotonic):
        self.monotonic = monotonic
        self.offset = 0.0
        self.wait_started = None
        self.lock = threading.RLock()

    def __call__(self):
        with self.lock:
            now = self.monotonic()
            return (self.wait_started if self.wait_started is not None else now) - self.offset

    def waiting_seconds(self):
        with self.lock:
            return self.offset + (0.0 if self.wait_started is None else self.monotonic()-self.wait_started)

    def pause(self):
        with self.lock:
            if self.wait_started is None:
                self.wait_started = self.monotonic()

    def resume(self):
        with self.lock:
            if self.wait_started is not None:
                self.offset += self.monotonic() - self.wait_started
                self.wait_started = None
