"""Test package for jax_pv01. Importing it turns on JAX's persistent compile cache.

Most of the suite's time is XLA compilation, so repeat runs reuse compiled programs from
``target/jax_cache`` at the repo root (git-ignored, safe to delete). JAX keys each entry on
the program, so changed code recompiles. The settings are environment variables so that
the example script, which a test runs as a child process, uses the cache too. JAX reads
them on import, so this must run before anything imports ``jax``.

Set ``JAX_ENABLE_COMPILATION_CACHE=0`` to time a run without the cache.
"""

import os
from pathlib import Path

os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    str(Path(__file__).resolve().parents[2] / "target" / "jax_cache"),
)
# JAX's default skips compiles under 1 s, which would miss most of the linear-curve ones.
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0.1")
