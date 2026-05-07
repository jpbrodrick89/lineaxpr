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
    (in_cols=arange(n), data=values) at the requested transposed flag."""
    if isinstance(d, ConstantDiagonal):
        data = jnp.broadcast_to(jnp.asarray(d.data), (d.n,))
    else:
        data = d.data
    return BEllpack(
        start_row=0, end_row=d.n,
        in_cols=(np.arange(d.n),),
        data=data,
        out_size=d.n, in_size=d.n,
        transposed=transposed,
    )


def promote_formats(invals, traced, n):
    """Promote operands to a common LinOp/array format. Returns invals.

    Closures (traced[i] is False) pass through unchanged. Only
    traced operands participate in type analysis.
    """
    traced_vals = [v for v, t in zip(invals, traced) if t]
    if len(traced_vals) <= 1:
        return invals

    # Validate: mixed-flag BE+BE is a code smell.
    be_vals = [v for v in traced_vals if isinstance(v, BEllpack)]
    if len(be_vals) >= 2 and len({v.transposed for v in be_vals}) > 1:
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

    # B.1 demote: BE_T (n, 1) singleton-row + 1D ndarray/BCOO → both 1D
    # ndarray. The eqn's expected output aval is 1D in this V-augmented
    # chain; without this demote the BE_T's `(n, 1)` `.todense()` would
    # broadcast to `(n, n)` against the dense vector.
    has_1d_linear_form = any(
        (isinstance(v, jax.Array) and not isinstance(v, sparse.BCOO)
         and v.ndim == 1 and v.shape[0] == n)
        or (isinstance(v, sparse.BCOO) and v.ndim == 1 and v.shape[0] == n)
        for v in traced_vals
    )
    has_be_t_singleton = any(
        isinstance(v, BEllpack) and v.transposed and v.is_singleton_row()
        for v in traced_vals
    )
    if has_1d_linear_form and has_be_t_singleton:
        return tuple(
            (v.todense()[:, 0]
             if t and isinstance(v, BEllpack) and v.transposed
             and v.is_singleton_row()
             else v.todense()
             if t and isinstance(v, sparse.BCOO) and v.ndim == 1
             else v)
            for v, t in zip(invals, traced)
        )

    # Shape broadcast: pre-tile BE singleton-row to match a `(n, n)`
    # partner. Routes through `broadcast_in_dim_op@BEllpack`'s
    # identity-bd path which is no-op for already-(n,n) BEs.
    shapes = [tuple(v.shape) for v in traced_vals if hasattr(v, "shape")]
    if shapes and any(s == (n, n) for s in shapes):
        invals = tuple(
            (broadcast_in_dim_op(v, n=n, shape=(n, n),
                                 broadcast_dimensions=(0, 1))
             if t and isinstance(v, BEllpack)
             else v)
            for v, t in zip(invals, traced)
        )
        traced_vals = [v for v, t in zip(invals, traced) if t]

    # Format lattice. Pick the highest type present and promote
    # everything to it.
    has_bcoo = any(isinstance(v, sparse.BCOO) for v in traced_vals)
    has_dense = any(
        (isinstance(v, jax.Array) or isinstance(v, DynamicJaxprTracer))
        and not isinstance(v, sparse.BCOO)
        for v in traced_vals
    )
    has_be = any(isinstance(v, BEllpack) for v in traced_vals)
    has_diag = any(isinstance(v, (Diagonal, ConstantDiagonal))
                   for v in traced_vals)

    if has_dense:
        # Densify all LinOps. Dense beats every structural format.
        return tuple(
            (v.todense() if t and isinstance(v, LinOpProtocol) else v)
            for v, t in zip(invals, traced)
        )
    # BCOO promotion only when all operands have matching shape — `_bcoo_concat`
    # downstream requires it, and shape mismatches indicate the canonical body
    # has a more sophisticated path to handle the broadcast (e.g. linear-form
    # broadcast-add). Leave unchanged in that case; dispatch routes to canonical.
    if has_bcoo and all(hasattr(v, 'shape') for v in traced_vals) \
            and len({tuple(v.shape) for v in traced_vals}) == 1:
        # BCOO beats BE/Diag/CD. Promote each via to_bcoo.
        return tuple(
            (v.to_bcoo() if t and hasattr(v, 'to_bcoo') and not isinstance(v, sparse.BCOO)
             else v)
            for v, t in zip(invals, traced)
        )
    if has_be and has_diag:
        # BE beats Diag/CD. Promote Diag/CD → single-band BE at the
        # BE's flag so all operands land at the same flag (a structural
        # invariant the all-BE add path relies on).
        be_flag = next(v.transposed for v in traced_vals
                       if isinstance(v, BEllpack))
        return tuple(
            (_diag_to_be(v, be_flag)
             if t and isinstance(v, (Diagonal, ConstantDiagonal))
             else v)
            for v, t in zip(invals, traced)
        )

    # No cross-type mix — all operands already same format. Pass.
    return invals
