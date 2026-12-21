# SPDX-License-Identifier: GPL-3.0-or-later
"""Cooperative progress, cancellation and elapsed-time limits."""

import time
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from functools import wraps
from inspect import signature
from threading import RLock

from .profile import _positive_scalar

_active = ContextVar("sripple_control", default=None)
_frequency_owner = ContextVar("sripple_frequency_owner", default=None)


def _solve_frequency(solver, *args, **kwargs):
    """Let the caller report the row while a nested solver computes it."""
    token = _frequency_owner.set(_active.get())
    try:
        return solver(*args, **kwargs)
    finally:
        _frequency_owner.reset(token)


class CalculationInterrupted(RuntimeError):
    def __init__(self, message):
        super().__init__(message)
        self.result = None


class CalculationCancelled(CalculationInterrupted):
    pass


class CalculationTimeout(CalculationInterrupted):
    pass


class RunControl:
    """Cooperative progress, cancellation and elapsed-time control for one run.
    
    Parameters
    ----------
    progress : callable or None, optional
        Receives event dictionaries with phase, elapsed_seconds, eigenproblems
        and stage-specific fields. With worker threads, callbacks may run there.
    cancel : callable or Event-like or None, optional
        Zero-argument predicate or object with is_set(); True requests cancellation.
    max_seconds : float or None, optional
        Positive elapsed seconds from first use. None disables the deadline.
    
    Notes
    -----
    Create a new control per logical run. Cancellation/deadlines are checked
    between numerical stages, not inside an active native eigensolve.
    """

    def __init__(self, *, progress=None, cancel=None, max_seconds=None):
        if progress is not None and not callable(progress):
            raise TypeError("progress must be callable or None")
        if cancel is not None and not (
            callable(cancel) or callable(getattr(cancel, "is_set", None))
        ):
            raise TypeError("cancel must be callable, Event-like, or None")
        if max_seconds is not None:
            max_seconds = _positive_scalar(max_seconds, "max_seconds")
        self.progress, self.cancel, self.max_seconds = progress, cancel, max_seconds
        self._start = None
        self._lock = RLock()
        self.eigenproblems = 0

    def check(self):
        with self._lock:
            if self._start is None:
                self._start = time.monotonic()
            cancelled = (
                False
                if self.cancel is None
                else (
                    self.cancel.is_set()
                    if callable(getattr(self.cancel, "is_set", None))
                    else self.cancel()
                )
            )
            if cancelled:
                raise CalculationCancelled("Calculation cancelled at a numerical checkpoint")
            if self.max_seconds is not None and time.monotonic() - self._start >= self.max_seconds:
                raise CalculationTimeout("Elapsed-time limit reached at a numerical checkpoint")

    @property
    def elapsed_seconds(self):
        return 0.0 if self._start is None else time.monotonic() - self._start

    def notify(self, phase, **fields):
        with self._lock:
            self.check()
            if phase == "eigenproblem_started":
                self.eigenproblems += 1
            event = dict(
                phase=phase,
                elapsed_seconds=self.elapsed_seconds,
                eigenproblems=self.eigenproblems,
                **fields,
            )
            if self.progress is not None:
                self.progress(event)
            self.check()

    def snapshot(self):
        return {
            "max_seconds": self.max_seconds,
            "elapsed_seconds": self.elapsed_seconds,
            "eigenproblems": self.eigenproblems,
            "deadline_kind": "cooperative between numerical stages",
        }


def current_control():
    return _active.get()


def checkpoint(phase=None, **fields):
    control = _active.get()
    if control is not None:
        nested_row = control is _frequency_owner.get() and phase in (
            "synthetic_frequency_started",
            "synthetic_frequency_finished",
        )
        if phase and not nested_row:
            control.notify(phase, **fields)
        else:
            control.check()


@contextmanager
def using_control(control):
    token = _active.set(control)
    try:
        yield
    finally:
        _active.reset(token)


def controlled(function):
    sig = signature(function)

    @wraps(function)
    def wrapped(*args, **kwargs):
        supplied = sig.bind_partial(*args, **kwargs).arguments.get("control")
        if supplied is not None and not isinstance(supplied, RunControl):
            raise TypeError("control must be RunControl or None")
        inherited = _active.get()
        control = supplied or inherited or RunControl()
        root = inherited is None or (supplied is not None and supplied is not inherited)
        result = None
        with using_control(control):
            try:
                if root:
                    control.notify("calculation_started", operation=function.__name__)
                result = function(*args, **kwargs)
                if root:
                    control.notify("calculation_finished", operation=function.__name__)
                return result
            except CalculationInterrupted as error:
                if error.result is None:
                    error.result = result
                candidate = error.result
                if hasattr(candidate, "run_metadata"):
                    candidate.run_metadata.setdefault("settings", {})["status"] = "interrupted"
                    accuracy = (candidate.diagnostics or {}).get("accuracy")
                    if accuracy is not None:
                        accuracy["converged"] = False
                        accuracy["reason"] = str(error)
                raise

    return wrapped


def contextual_task(function):
    context = copy_context()
    return lambda argument: context.copy().run(function, argument)
