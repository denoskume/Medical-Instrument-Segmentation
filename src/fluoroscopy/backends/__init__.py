"""Run-scoped image operator selection.

Problem
-------
Benchmark either backend without changing unrelated code or allowing one run's
backend choice to leak into another.

Approach
--------
Use a context-local selection and restore it even after an error.

Workflow
--------
Validate the backend name, enter the selected context, dispatch operators,
restore the previous context.
"""
from contextvars import ContextVar
from contextlib import contextmanager
from . import scipy_backend, opencv_backend

_current = ContextVar('image_backend', default='reference')

@contextmanager
def use_backend(name):
    """Select a backend within the current execution context and restore the previous selection on exit.

    Parameters
    ----------
    name : str
        Operator selection, either reference or opencv.

    Yields
    ------
    None
        The selected backend remains active until context exit.

    Raises
    ------
    ValueError
        The backend name is unknown.
    """
    if name not in ('reference', 'opencv'):
        raise ValueError(f'Unknown backend: {name}')
    token = _current.set(name)
    try:
        yield
    finally:
        _current.reset(token)


def backend():
    """Return the operator module selected for the current execution context.

    Returns
    -------
    module
        Active image operators for this execution context.
    """
    return opencv_backend if _current.get() == 'opencv' else scipy_backend
