"""Pytest setup: make the packages importable, and hand memory back between test files.

The path entry lets pytest run without installing the project.

JAX keeps every program it compiles. Many tests here differentiate un-jitted functions,
which compile a new Newton loop on each call, so a full run in one process can use all of
the machine's memory. Only pytest loads this file; ``python -m unittest`` does not.
"""

import ctypes
import gc
import sys
from pathlib import Path

import jax
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="module", autouse=True)
def release_jax_memory():
    """After each test file, clear JAX's caches and return the freed memory to the OS."""
    yield
    jax.clear_caches()
    gc.collect()
    # glibc keeps freed memory in the process unless asked to trim it.
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass  # not glibc (macOS, Windows, musl)
