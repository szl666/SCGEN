"""Explicit, reversible native normal math for Optuna 4.7.0 TPE workers.

Importing this module never activates an adapter or edits installed packages.
The change is process-wide, not thread-local: use it inside an exclusively owned
optimizer worker, or an explicit context with no unrelated concurrent Optuna
calls. Sampler settings, random state, histories and objectives are untouched.

SciPy implements the same normal probability functions, but floating results are
not universally bitwise identical. Record the yielded metadata with each run and
retain the unmodified backend for replay / numerical regression comparisons.
"""

from contextlib import contextmanager

_SUPPORTED_OPTUNA = "4.7.0"
_FUNCTION_NAMES = ("_ndtr", "_log_ndtr", "_ndtri_exp")
_STACK = []


class TPEMathHandle:
    """An activation record and its explicit, idempotent restoration operation.

    ``metadata`` describes the configuration when opened, suitable for recording
    what a run used; restoring does not rewrite that historical activation record.
    Active handles must be restored in reverse order, as with nested contexts.
    """

    def __init__(self, metadata, module=None, previous=None):
        self.metadata = metadata
        self._module = module
        self._previous = previous
        self.restored = False

    def restore(self):
        """Restore prior process functions; reject out-of-order active handles."""
        if self.restored:
            return
        if self._previous is not None:
            if not _STACK or _STACK[-1] is not self:
                raise RuntimeError("Restore TPE math handles in reverse activation order")
            for name, function in self._previous.items():
                setattr(self._module, name, function)
            _STACK.pop()
        self.restored = True


def enable_tpe_math(enabled=True):
    """Return an explicit activation handle, with a no-change compatibility fallback.

    Only Optuna 4.7.0 is supported because this optimization uses private math
    entry points. Unknown versions and unavailable SciPy functions keep the
    existing implementation, and the returned metadata explains the fallback.
    Call ``handle.restore()`` in a finally block, or prefer ``tpe_math_context``.
    """
    import optuna

    active = _STACK[-1].metadata if _STACK else {}
    metadata = dict(
        requested=bool(enabled),
        enabled=bool(active.get("enabled", False)),
        backend=active.get("backend", "optuna"),
        scope="process",
        optuna_version=str(optuna.__version__),
        scipy_version=active.get("scipy_version"),
        reason="already_active" if active else "not_requested",
    )
    if not enabled:
        return TPEMathHandle(metadata)
    if optuna.__version__ != _SUPPORTED_OPTUNA:
        metadata["reason"] = "unsupported_optuna_version"
        return TPEMathHandle(metadata)
    try:
        import scipy
        from scipy import special
    except ImportError:
        metadata["reason"] = "scipy_unavailable"
        return TPEMathHandle(metadata)
    metadata["scipy_version"] = str(scipy.__version__)
    if not all(callable(getattr(special, name[1:], None)) for name in _FUNCTION_NAMES):
        metadata["reason"] = "missing_scipy_special_function"
        return TPEMathHandle(metadata)
    from optuna.samplers._tpe import _truncnorm

    if not all(callable(getattr(_truncnorm, name, None)) for name in _FUNCTION_NAMES):
        metadata["reason"] = "missing_optuna_math_function"
        return TPEMathHandle(metadata)
    previous = {name: getattr(_truncnorm, name) for name in _FUNCTION_NAMES}
    metadata.update(enabled=True, backend="scipy.special", reason="enabled")
    handle = TPEMathHandle(metadata, _truncnorm, previous)
    for name in _FUNCTION_NAMES:
        setattr(_truncnorm, name, getattr(special, name[1:]))
    _STACK.append(handle)
    return handle


@contextmanager
def tpe_math_context(enabled=False):
    """Explicit opt-in scope yielding a JSON-serializable activation record."""
    handle = enable_tpe_math(enabled=enabled)
    try:
        yield handle.metadata
    finally:
        handle.restore()
