"""Format promotion for LinOp/array binary operations.

`promote_formats` brings a sequence of operands to a common format
type, analogous to `numpy.promote_types_inexact` for dtypes. Designed
to be op-agnostic: the same promote can front `add`, `mul`, `concat`,
etc. (currently used by `_add_rule`).

Lattice (lowest → highest):
  ConstantDiagonal → Diagonal → BEllpack → BCOO → dense (jax.Array)

Plus one demote: when any operand is a 1D linear form `(n,)` (ndarray
or 1D BCOO) and another is a no-op-squeezed `BE_T (n, 1)`, both
collapse to dense `(n,)` rather than the BE_T being inflated. This
matches the existing `_add_rule` `B.1` path; the alternative — demote
BCOO 1D to a structural row vector — is a future option.

Plus one shape broadcast: a BE singleton-row operand whose partner has
shape `(n, n)` gets pre-tiled to `(n, n)` via `broadcast_in_dim_op`'s
identity-bd path. Analogous to numpy broadcasting before binary ops.

Validation: mixed-flag BE_T + BE_F is a code smell pointing to an
upstream `transposed`-flag drop. Promote raises rather than silently
papering over it (per `feedback_be_mixed_flag_smell`).

Operands are treated uniformly — no traced/closure distinction. A
closure dense ndarray will pull a traced LinOp partner up to dense,
producing the desired "densify and add" behavior without per-op
gating.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax._src.interpreters.partial_eval import DynamicJaxprTracer
from jax.experimental import sparse

from .._linops import (
    BEllpack,
    ConstantDiagonal,
    Diagonal,
    LinOpProtocol,
    broadcast_in_dim_op,
)


def _diag_to_be(d, transposed):
    """Promote a Diagonal/ConstantDiagonal to a single-band BEllpack
    (in_cols=arange(n), data=values) at the requested transposed flag.

    CD → scalar (0-d) BE data; Diagonal → cols_equal-shape (n, 1).
    Preserving the CD's original 0-d Tracer identity is load-bearing
    for Phase D: `_add_be_dedup`'s same-data merge fires only when
    `BE.data is BE.data` (Python identity) across operands — handing
    `d.data` straight through avoids a `jnp.broadcast_to` that would
    create a distinct Tracer.
    """
    if isinstance(d, ConstantDiagonal):
        data = d.data  # already a 0-d jax.Array (CD interns at init)
    else:
        data = d.data
    return BEllpack(
        start_row=0, end_row=d.n,
        in_cols=(np.arange(d.n),),
        data=data,
        out_size=d.n, in_size=d.n,
        transposed=transposed,
    )


def promote_formats(invals, n):
    """Promote operands to a common format. Returns invals (unchanged
    length and order; types possibly converted)."""
    if len(invals) <= 1:
        return invals

    # Mixed-flag BE+BE handling:
    # - Pure mixed BE+BE (no other operands): code smell — raise
    #   (an upstream rule dropped the `transposed` flag).
    # - Mixed BE+BE + other operands: densify the T=True BEs so the
    #   downstream lattice paths see consistent forms (mirrors the
    #   old `B.2.e` last-resort behavior).
    be_vals = [v for v in invals if isinstance(v, BEllpack)]
    have_mixed_flag = (len(be_vals) >= 2
                       and len({v.transposed for v in be_vals}) > 1)
    if have_mixed_flag and len(be_vals) == len(invals):
        raise AssertionError(
            "promote_formats: mixed transposed-flag BEllpack operands "
            "(BE_T + BE_F) — this should not happen under the supported "
            "vmap convention (in_axes=-1, out_axes=-1). An upstream rule "
            "dropped the `transposed` flag (or put V at the wrong axis); "
            "audit the producers and file a lineaxpr issue with the "
            "minimal `f(y)` that triggers this:\n"
            + "\n".join(
                f"  BE shape={v.shape} T={v.transposed} k={v.k} "
                f"out_size={v.out_size} in_size={v.in_size} "
                f"batch={v.batch_shape}"
                for v in be_vals)
        )
    if have_mixed_flag:
        # Mixed flag with non-BE operands: densify the T=True BEs so
        # the lattice paths below see consistent operand types.
        invals = tuple(
            v.todense() if isinstance(v, BEllpack) and v.transposed else v
            for v in invals
        )

    # B.1 demote: BE_T (n, 1) singleton-row + 1D ndarray/BCOO → both 1D
    # ndarray. The eqn's expected output aval is 1D in this V-augmented
    # chain; without this demote the BE_T's `(n, 1)` `.todense()` would
    # broadcast to `(n, n)` against the dense vector.
    has_1d_linear_form = any(
        (isinstance(v, jax.Array) and not isinstance(v, sparse.BCOO)
         and v.ndim == 1 and v.shape[0] == n)
        or (isinstance(v, sparse.BCOO) and v.ndim == 1 and v.shape[0] == n)
        for v in invals
    )
    has_be_t_singleton = any(
        isinstance(v, BEllpack) and v.transposed and v.is_singleton_row()
        for v in invals
    )
    if has_1d_linear_form and has_be_t_singleton:
        return tuple(
            (v.todense()[:, 0]
             if isinstance(v, BEllpack) and v.transposed and v.is_singleton_row()
             else v.todense()
             if isinstance(v, sparse.BCOO) and v.ndim == 1
             else v)
            for v in invals
        )

    # Shape broadcast: bring operands to a common numpy-broadcast shape.
    # Specifically: a singleton-row BE operand whose partner has a
    # non-singleton shape that the singleton can broadcast to gets
    # pre-tiled via `broadcast_in_dim_op`'s identity-bd path. (No-op for
    # operands already at the target shape; the rule's identity-bd
    # branch handles that case.)
    shapes = [tuple(v.shape) for v in invals if hasattr(v, "shape")]
    if shapes:
        try:
            target_shape = tuple(int(s)
                                 for s in jnp.broadcast_shapes(*shapes))
        except Exception:
            target_shape = None
        if target_shape and any(target_shape != s for s in shapes):
            invals = tuple(
                (broadcast_in_dim_op(
                    v, n=n, shape=target_shape,
                    broadcast_dimensions=tuple(range(len(v.shape))))
                 if isinstance(v, BEllpack)
                 and tuple(v.shape) != target_shape
                 else v)
                for v in invals
            )

    # Format lattice. Pick the highest type present and promote
    # everything to it.
    has_bcoo = any(isinstance(v, sparse.BCOO) for v in invals)
    has_dense = any(
        (isinstance(v, jax.Array) or isinstance(v, DynamicJaxprTracer))
        and not isinstance(v, sparse.BCOO)
        for v in invals
    )
    has_be = any(isinstance(v, BEllpack) for v in invals)
    has_diag = any(isinstance(v, (Diagonal, ConstantDiagonal))
                   for v in invals)

    # Shape mismatch fallback: when operands have different shapes
    # (e.g. Diagonal (n, n) + BCOO (n, 1) — the linear-form column
    # vector broadcast case), densify everything so the dispatch can
    # use plain `+` with numpy-style broadcasting. Loses sparsity but
    # uniform and correct. Also catches the dense-present case.
    shapes_present = [tuple(v.shape) for v in invals if hasattr(v, "shape")]
    shapes_uniform = (len(set(shapes_present)) <= 1)
    if has_dense or not shapes_uniform:
        return tuple(
            (v.todense()
             if isinstance(v, (LinOpProtocol, sparse.BCOO))
             else v)
            for v in invals
        )
    if has_bcoo:
        # BCOO beats BE/Diag/CD (shapes match here, checked above).
        return tuple(
            (v.to_bcoo() if hasattr(v, 'to_bcoo') and not isinstance(v, sparse.BCOO)
             else v)
            for v in invals
        )
    if has_be and has_diag:
        # BE beats Diag/CD. Promote Diag/CD → single-band BE at the
        # BE's flag so all operands land at the same flag (a structural
        # invariant the all-BE add path relies on).
        be_flag = next(v.transposed for v in invals
                       if isinstance(v, BEllpack))
        return tuple(
            (_diag_to_be(v, be_flag)
             if isinstance(v, (Diagonal, ConstantDiagonal))
             else v)
            for v in invals
        )

    # CD + Diag mix (no BE, no BCOO, no dense): promote CD → Diag so
    # the dispatch sees uniform Diagonal operands.
    has_cd = any(isinstance(v, ConstantDiagonal) for v in invals)
    if has_diag and has_cd:
        return tuple(
            (Diagonal(jnp.broadcast_to(jnp.asarray(v.data), (v.n,)))
             if isinstance(v, ConstantDiagonal)
             else v)
            for v in invals
        )

    # No cross-type mix — all operands already same format. Pass.
    return invals
