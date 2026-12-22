# SPDX-License-Identifier: GPL-3.0-or-later
"""Bounded in-memory reuse of elastic reference eigenpairs."""

import hashlib
from collections import OrderedDict
from threading import RLock

import numpy as np

from .control import checkpoint
from .profile import _damping_ratio, _integer_count
from .tlm import _check_frequencies, _reference_key, _search_band, elastic_reference


def _reference_digest(ref):
    """Detect changes to a previously returned reference, including array edits."""
    digest = hashlib.sha256()

    def add(item):
        if isinstance(item, np.ndarray):
            digest.update(repr((item.dtype.str, item.shape)).encode())
            digest.update(np.ascontiguousarray(item).view(np.uint8))
        elif isinstance(item, (list, tuple)):
            digest.update(f"{type(item).__name__}:{len(item)}".encode())
            for value in item:
                add(value)
        else:
            digest.update(repr(item).encode())
        digest.update(b"\\0")

    add(ref.key)
    add(tuple(vars(ref.system).items()))
    add(ref.selections)
    return digest.digest()


class ElasticReferenceCache:
    """Bounded in-memory elastic-reference reuse across compatible modal runs.
    
    Parameters
    ----------
    max_entries : int, default 32
        Positive maximum number of stored reference entries.
    max_bytes : int, default 128*1024**2
        Positive budget for retained numeric arrays in bytes (default 128 MiB);
        this excludes temporary solver memory and Python object overhead.
    
    Notes
    -----
    Keys include elastic materials, geometry, mesh, frequencies and search bounds.
    Least recently used entries are removed as limits are reached. Oversized
    references can be used for the current solve without being retained.
    This cache creates no files; stats() reports hits, misses and retained size.
    """

    def __init__(self, max_entries=32, max_bytes=128 * 1024**2):
        self.max_entries = _integer_count(max_entries, "max_entries")
        self.max_bytes = _integer_count(max_bytes, "max_bytes")
        self._entries = OrderedDict()
        self._bytes = 0
        self._hits = 0
        self._misses = 0
        self._lock = RLock()

    def _cached(self, key):
        # Preserve object identity for unchanged references. A user may have
        # filtered returned selections or edited eigenvectors in place.
        if key not in self._entries:
            return None
        ref, size, digest = self._entries[key]
        try:
            intact = digest == _reference_digest(ref)
        except (TypeError, AttributeError, ValueError):
            intact = False
        if intact:
            self._entries.move_to_end(key)
            return ref
        del self._entries[key]
        self._bytes -= size
        return None

    def get_or_build(
        self, profile, frequencies, mesh, vmin_factor=None, vmax=None, *, damping=0.0, n_jobs=1
    ):
        if (
            isinstance(n_jobs, (bool, np.bool_))
            or not isinstance(n_jobs, (int, np.integer))
            or n_jobs < 1
        ):
            raise ValueError("n_jobs must be a positive integer")
        damping = _damping_ratio(damping)
        f = _check_frequencies(frequencies)
        lo, hi = _search_band(profile, vmin_factor, vmax)
        key = _reference_key(profile, f, mesh, lo, hi, requested_vmax=vmax, damping=damping)
        checkpoint()
        with self._lock:
            cached = self._cached(key)
            if cached is not None:
                self._hits += 1
                return cached
            self._misses += 1
        ref = elastic_reference(profile, f, mesh, vmin_factor, vmax, damping=damping, n_jobs=n_jobs)
        seen = set()

        def size(value):
            if isinstance(value, np.ndarray):
                if id(value) in seen:
                    return 0
                seen.add(id(value))
                return value.nbytes
            if isinstance(value, (list, tuple)):
                return sum(size(v) for v in value)
            if isinstance(value, dict):
                return sum(size(v) for v in value.values())
            return 0

        nbytes = size(vars(ref.system)) + size(ref.selections)
        with self._lock:
            cached = self._cached(key)
            if cached is not None:
                return cached
            if nbytes <= self.max_bytes:
                while self._entries and (
                    len(self._entries) >= self.max_entries or self._bytes + nbytes > self.max_bytes
                ):
                    _, (_, old, _) = self._entries.popitem(last=False)
                    self._bytes -= old
                self._entries[key] = (ref, nbytes, _reference_digest(ref))
                self._bytes += nbytes
        return ref

    def stats(self):
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "entries": len(self._entries),
                "array_bytes": self._bytes,
                "max_entries": self.max_entries,
                "max_bytes": self.max_bytes,
            }
