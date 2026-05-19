"""Comprehensive Hessian benchmark using the lineaxpr public API.

Calls `lineaxpr.hessian` (dense) and `lineaxpr.bcoo_hessian` (BCOO)
directly. Unlike the older `test_full.py`, this exercises:

  * the sum-of-squares fast path in `lineaxpr.hessian` (J^T J + residual
    Hessian decomposition for `f = sum(r**2)` problems), and
  * the `symmetric=True` flag that lets the BCOO boundary skip the
    `bcoo_transpose` (a real `jnp.flip` on the `(nse, 2)` index array
    that doesn't fuse).

Output tags: `*_full_hessian.json`, `*_full_hessian_folded.json`,
`*_full_hessian_linux.json` — kept distinct from `*_full*.json` because
the LSQ fast path and `symmetric=True` make the numbers not
apples-to-apples with the old `test_materialize` / `test_bcoo_jacobian`
sweeps.

Size tier: same as test_full.py (DENSE_MAX/BCOO_MAX env vars).
References (jax.hessian, asdex) still live in `test_full.py`.
"""

# pyright: reportMissingImports=false, reportAttributeAccessIssue=false
import os
import sys

import jax
import pytest
import sif2jax  # noqa: E402
import lineaxpr  # noqa: E402
from sif2jax._problem import (  # noqa: E402
    AbstractBoundedMinimisation,
    AbstractConstrainedQuadraticProblem,
    AbstractUnconstrainedMinimisation,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))
from test_sif2jax_sweep import KNOWN_UNIMPLEMENTED  # noqa: E402

DENSE_MAX = int(os.environ.get("DENSE_MAX", "2000"))
BCOO_MAX = int(os.environ.get("BCOO_MAX", "5000"))

ALL = list(sif2jax.problems)
SCALAR = [
    p for p in ALL
    if isinstance(p, (AbstractUnconstrainedMinimisation,
                      AbstractBoundedMinimisation,
                      AbstractConstrainedQuadraticProblem))
]
DENSE_PROBLEMS = [p for p in SCALAR if p.y0.size <= DENSE_MAX]
BCOO_PROBLEMS = [p for p in SCALAR if p.y0.size <= BCOO_MAX]


def _cls(p):
    for c in type(p).__mro__:
        if c.__name__.startswith("Abstract"):
            return c.__name__
    return type(p).__name__


def _id(p):
    return f"{_cls(p)}-{p.name}"


def _info(p, impl):
    return {"problem_name": p.name, "dimensionality": p.y0.size,
            "problem_type": _cls(p), "implementation": impl}


def _block(out):
    for l in jax.tree_util.tree_leaves(out): jax.block_until_ready(l)
    return out


import time

COMPILE_TIMEOUT_S = float(os.environ.get("COMPILE_TIMEOUT_S", "30"))


def _compile(fn, primal):
    """Compile + warm up; let walk-level errors propagate (strict=True
    semantics from test_full.py — these are lineaxpr code paths we own)."""
    t0 = time.perf_counter()
    compiled = fn.lower(primal).compile()
    compile_s = time.perf_counter() - t0
    if compile_s > COMPILE_TIMEOUT_S:
        pytest.skip(
            f"compile exceeded COMPILE_TIMEOUT_S={COMPILE_TIMEOUT_S}s "
            f"({compile_s:.1f}s)"
        )
    t0 = time.perf_counter()
    _block(compiled(primal))
    warmup_s = time.perf_counter() - t0
    if warmup_s > COMPILE_TIMEOUT_S:
        pytest.skip(
            f"warmup exceeded COMPILE_TIMEOUT_S={COMPILE_TIMEOUT_S}s "
            f"({warmup_s:.1f}s)"
        )
    return compiled


def _make(kind, problem):
    """kind: 'hes' (dense) or 'bcoo_hes' (BCOO)."""
    if problem.name in KNOWN_UNIMPLEMENTED:
        pytest.skip(f"known-unimplemented: {KNOWN_UNIMPLEMENTED[problem.name]}")

    args_c = problem.args

    def f(y):
        return problem.objective(y, args_c)

    if kind == "hes":
        @jax.jit
        def fn(y):
            return lineaxpr.hessian(f)(y)
        return _compile(fn, problem.y0)

    if kind == "bcoo_hes":
        @jax.jit
        def fn(y):
            return lineaxpr.bcoo_hessian(f)(y)
        return _compile(fn, problem.y0)

    raise ValueError(kind)


@pytest.mark.parametrize("problem", DENSE_PROBLEMS, ids=_id)
def test_hessian(benchmark, problem):
    benchmark.group = f"hessian-{_cls(problem)}"
    benchmark.name = f"test_hessian[{problem.name}]"
    c = _make("hes", problem)
    benchmark(lambda y: _block(c(y)), jax.device_put(problem.y0))
    benchmark.extra_info.update(_info(problem, "lineaxpr.hessian"))
    jax.clear_caches()


@pytest.mark.parametrize("problem", BCOO_PROBLEMS, ids=_id)
def test_bcoo_hessian(benchmark, problem):
    benchmark.group = f"bcoo_hessian-{_cls(problem)}"
    benchmark.name = f"test_bcoo_hessian[{problem.name}]"
    c = _make("bcoo_hes", problem)
    benchmark(lambda y: _block(c(y)), jax.device_put(problem.y0))
    benchmark.extra_info.update(_info(problem, "lineaxpr.bcoo_hessian"))
    jax.clear_caches()
