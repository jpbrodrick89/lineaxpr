"""Multi-operand structural rules: sub, dot_general, div."""

from __future__ import annotations

import string

import jax.numpy as jnp
import numpy as np
from jax import lax

from .._linops import (
    BEllpack,
    ConstantDiagonal,
    LinOpProtocol,
)
from .mul import _mul_rule


def _bcast(arr, shape):
    return (np if isinstance(arr, np.ndarray) else jnp).broadcast_to(arr, shape)


def _resolve_full(c, nrows, batch_shape):
    """Resolve a ColArr (slice | 1D | N-D) to shape `(*batch, nrows)`."""
    if isinstance(c, slice):
        c = c
    if c.ndim == 1:
        return _bcast(c, batch_shape + (nrows,))
    return c


def _be_dot_closure_matrix(be: BEllpack, M, c_be: int, c_M: int,
                           traced_is_first: bool):
    """Structural `BEllpack ⊗ closure_(matrix|vector)` contract.

    Handles `M.ndim` in `{1, 2}`. For 1D M the contract collapses
    BE's `c_be` batch axis without introducing a new free dim — output
    has one fewer structural axis. Returns `None` when dense would be
    no larger (gate `k_old * A >= in_size`), or when the contract axis
    isn't on the trailing batch / out_size axis (unsupported — would
    require reshuffling every per-band col tensor).

    Band enumeration (β, a) flattens to `β * A + a`; the einsum output
    order `(remaining, J, [K], contract)` is chosen so a trailing
    reshape produces that layout directly.
    """
    n_batch = be.n_batch
    aval_shape = (*be.batch_shape, be.out_size)
    k_old, in_size = be.k, be.in_size
    if not (n_batch - 1 <= c_be <= n_batch):
        return None
    A = aval_shape[c_be]
    if A != M.shape[c_M] or k_old * A >= in_size:
        return None

    M_is_vector = M.ndim == 1
    if M_is_vector:
        # 1D M: no free dim. Output structural shape is BE's aval with
        # the c_be axis removed.
        new_aval = aval_shape[:c_be] + aval_shape[c_be + 1:]
        # `new_out` is the trailing axis of the post-contract aval; the
        # remaining axes form `new_batch`. When `c_be == n_batch` (the
        # `out_size` axis) and this is a vector contract that fully
        # consumes out_size, the output BE collapses to a 1D linear
        # form (out_size becomes 1 — handled by the structural rule
        # caller via squeeze if needed). For our coverage here the
        # contract is on a batch axis (`c_be < n_batch`), keeping
        # `new_out = be.out_size` unchanged.
        new_batch, new_out = new_aval[:-1], (new_aval[-1] if new_aval else 1)
    else:
        B = M.shape[1 - c_M]
        new_aval = aval_shape[:c_be] + aval_shape[c_be + 1:] + (B,)
        new_batch, new_out = new_aval[:-1], new_aval[-1]
    M_for_einsum = (M if (M_is_vector or c_M == 0) else M.T)

    # 2D M: append a trailing size-1 axis (for M's free dim B) before
    # broadcasting to new_aval (= *new_batch, B). 1D M has no free dim,
    # so the take result already matches new_aval directly.
    def _band_col(c_full, a):
        taken = c_full.take(a, axis=c_be)
        if not M_is_vector:
            taken = taken[..., None]
        return _bcast(taken, new_aval)
    new_in_cols = tuple(
        _band_col(c_full, a)
        for c_full in (_resolve_full(c, be.nrows, be.batch_shape)
                       for c in be.in_cols)
        for a in range(A)
    )

    # einsum: one letter per aval axis, K for optional k, J for M's
    # free axis (omitted for 1D M). Trailing (K, contract) reshape
    # gives the β*A+a layout.
    letters = string.ascii_lowercase[:len(aval_shape)]
    assert len(letters) == len(aval_shape), "aval rank exceeds letter pool"
    ctr = letters[c_be]
    remaining = letters[:c_be] + letters[c_be + 1:]
    k_let = "K" if k_old > 1 else ""
    if M_is_vector:
        eq = f"{letters}{k_let},{ctr}->{remaining}{k_let}{ctr}"
    else:
        eq = f"{letters}{k_let},{ctr}J->{remaining}J{k_let}{ctr}"
    new_vals = jnp.einsum(eq, be.data, M_for_einsum)
    if k_old > 1:
        new_vals = new_vals.reshape(new_aval + (k_old * A,))

    out_be = BEllpack(
        start_row=0, end_row=new_out,
        in_cols=new_in_cols, data=new_vals,
        out_size=new_out, in_size=in_size, batch_shape=new_batch,
        transposed=be.transposed,
    )
    if not traced_is_first and not M_is_vector:
        # dot_general(closure, BE) aval is (*remaining_M, *remaining_BE);
        # BE's out axis is structurally last so we permute batch↔out.
        # Cheap: reorders the in_cols tuple + one values transpose.
        # 1D M has no free axis to swap with — skip.
        out_be = out_be.transpose((len(new_batch),) + tuple(range(len(new_batch))))
    # When V's JAXPR output position is middle, set v_axis to keep the
    # LinOp's `.shape` aligned with the eqn aval. For T=True traced_is_
    # first=False (EIGEN class) V lands at output axis = (M_free_count
    # + v_pos_among_BE_free).
    v_in_be = 0 if be.transposed else len(be.shape) - 1
    be_free = [a for a in range(len(be.shape)) if a != c_be + (1 if be.transposed else 0)]
    if v_in_be in be_free:
        v_pos_in_be_free = be_free.index(v_in_be)
        m_free_count = max(M.ndim - 1, 0)
        v_out_pos = (v_pos_in_be_free if traced_is_first
                     else m_free_count + v_pos_in_be_free)
        out_ndim = len(out_be.shape)
        if 0 < v_out_pos < out_ndim - 1:
            from .._linops.base import replace_slots  # noqa: PLC0415
            out_be = replace_slots(out_be, v_axis=v_out_pos)
    return out_be


def _be_outer_product_vector(be: BEllpack, M):
    """Structural `BE × M(M_free,)` outer product (no contraction).

    For traced_is_first=True: output JAXPR aval = `(in, *batch, out, M_free)`
    (for T=True) or `(*batch, out, in, M_free)` (for T=False). The
    structural representation absorbs M_free as a new trailing batch
    axis — old `out_size` becomes the second-to-last new batch dim,
    and `M_free` becomes the new `out_size`. Cols broadcast across
    M_free unchanged; data scales by `cl[m]` per M_free index.

    Sparsity check: per-(*new_batch) NSE = `nrows * k = old_NSE` (unchanged).
    Total NSE = `M_free * old_total_NSE`. Dense size = `M_free * old_dense`.
    Sparsity ratio preserved.
    """
    M_free = int(M.shape[0])
    K = be.k
    # New batch_shape adds old_out as a new batch axis.
    new_batch = be.batch_shape + (be.out_size,)
    new_out = M_free

    # Data: (*old_batch, old_out, [k]) → (*old_batch, old_out, M_free, [k])
    # Scaled by cl[m].
    if K == 1:
        # be.data shape (*old_batch, old_out)
        # new shape (*new_batch, new_out) = (*old_batch, old_out, M_free)
        new_data = be.data[..., None] * M
    else:
        # be.data shape (*old_batch, old_out, k)
        # new shape (*new_batch, new_out, k) = (*old_batch, old_out, M_free, k)
        # Insert M_free axis between old_out and k.
        new_data = be.data[..., None, :] * M[:, None]

    # Cols: each band's cols broadcast across the new M_free dim.
    # Shape goes from (*old_batch, old_out) → (*new_batch, new_nrows) =
    # (*old_batch, old_out, M_free). Col value independent of M_free.
    new_in_cols: list = []
    for c in be.in_cols:
        if isinstance(c, slice):
            arr = np.arange(c.start or 0,
                            c.stop or be.out_size,
                            c.step or 1)
            new_in_cols.append(
                np.broadcast_to(arr[..., None], arr.shape + (M_free,)))
        elif isinstance(c, np.ndarray):
            # Either 1D `(old_out,)` or per-batch `(*old_batch, old_out)`.
            new_in_cols.append(
                np.broadcast_to(c[..., None], c.shape + (M_free,)))
        elif hasattr(c, "ndim"):
            new_in_cols.append(
                jnp.broadcast_to(c[..., None], c.shape + (M_free,)))
        else:
            return None  # unhandled col type
    return BEllpack(
        start_row=0, end_row=new_out,
        in_cols=tuple(new_in_cols), data=new_data,
        out_size=new_out, in_size=be.in_size,
        batch_shape=new_batch,
        transposed=be.transposed,
    )


def _dot_general_rule(invals, traced, n, **params):
    x, y = invals
    tx, ty = traced
    (contract, batch) = params["dimension_numbers"]
    (cx, cy) = contract
    if batch != ((), ()):
        raise NotImplementedError("dot_general with batch dims not yet handled")

    if tx and ty:
        raise NotImplementedError("dot_general of two traced operands")
    if tx:
        traced_op, c_tr, M, c_M = x, list(cx), y, list(cy)
    else:
        traced_op, c_tr, M, c_M = y, list(cy), x, list(cx)
    traced_is_first = tx

    if len(c_tr) == 0 and len(c_M) == 0 and M.shape == ():
        if isinstance(traced_op, ConstantDiagonal):
            return ConstantDiagonal(traced_op.n, M * traced_op.data)
        return M * traced_op
    # Outer product (no contraction): structurally `BE × M_free → BE`
    # with M's free axes added as new batch dims. Sparsity ratio
    # preserved (NSE × prod(M.shape), DENSE × prod(M.shape) — same
    # ratio), so no NSE blow-up beyond dense and no dedup needed.
    # Targets the LUKSAN17LS chain's second dot_general (outer
    # product reconstructing q-axis after a contracted first
    # dot_general). Keeping this structural avoids a 19K-element
    # XLA layout-swap copy that dominated the dense fallback path.
    if (len(c_tr) == 0 and len(c_M) == 0
            and isinstance(traced_op, BEllpack)
            and M.ndim == 1 and traced_is_first
            and traced_op.start_row == 0
            and traced_op.end_row == traced_op.out_size
            and traced_op.v_axis is None):
        be_result = _be_outer_product_vector(traced_op, M)
        if be_result is not None:
            return be_result

    if isinstance(traced_op, ConstantDiagonal):
        remaining = [a for a in range(M.ndim) if a not in c_M]
        # dot_general(traced, M) output is (traced_free..., M_free...);
        # dot_general(M, traced) output is (M_free..., traced_free...).
        # For Identity, the "traced_free" slot has size n with values
        # equal to M along the contracted axis. Put c_M first (becomes
        # traced_free) when traced is first, else last.
        if traced_is_first:
            tensor = lax.transpose(M, c_M + remaining)
        else:
            tensor = lax.transpose(M, remaining + c_M)
        return traced_op.data * tensor

    # Structural BEllpack × closure-matrix path. Maps the jaxpr's
    # contract axis (in V-augmented coords) to walk-space:
    # * T=False BE: shape (*batch, out, V), V at axis -1. Structural
    #   axes are 0..n_batch (in_size at -1 = V is excluded). So
    #   c_be = c_tr when c_tr <= n_batch (else c_tr points at V,
    #   which we can't contract structurally — fall through to dense).
    # * T=True BE: shape (V, *batch, out), V at axis 0. Structural
    #   axes are 1..n_batch+1 (V excluded). So c_be = c_tr - 1 when
    #   1 <= c_tr <= n_batch+1.
    # T=True case is restricted to `traced_is_first=True` because the
    # `not traced_is_first` branch in `_be_dot_closure_matrix` permutes
    # batch↔out for T=False output layout; the equivalent T=True
    # permutation isn't implemented yet (V would land at the wrong
    # position vs vmap's choice for BE-second dot_general).
    if (isinstance(traced_op, BEllpack)
            and M.ndim in (1, 2)
            and len(c_tr) == 1 and len(c_M) == 1
            and traced_op.start_row == 0
            and traced_op.end_row == traced_op.out_size
            and traced_op.v_axis is None):
        n_batch = traced_op.n_batch
        if traced_op.transposed:
            if 1 <= c_tr[0] <= n_batch + 1:
                c_be = c_tr[0] - 1
            else:
                c_be = None
        else:
            if 0 <= c_tr[0] <= n_batch:
                c_be = c_tr[0]
            else:
                c_be = None
        if c_be is not None:
            be_result = _be_dot_closure_matrix(
                traced_op, M, c_be, c_M[0], traced_is_first,
            )
            if be_result is not None:
                return be_result

    # Dense fallback: just trust JAX vmap's c_tr/c_M (they already
    # account for V's position in each operand). No translation needed.
    # Dense fallback: trust JAX vmap to have placed V at the right
    # output axis already. (An older `moveaxis(out, ..., -1)` here
    # was a walk-frame leftover that double-shifted V on the
    # `traced_is_first` path.)
    dense = traced_op.todense() if isinstance(traced_op, LinOpProtocol) else traced_op
    if traced_is_first:
        return lax.dot_general(
            dense, M, ((tuple(c_tr), tuple(c_M)), ((), ()))
        )
    return lax.dot_general(M, dense, ((tuple(c_M), tuple(c_tr)), ((), ())))


def _sub_rule(invals, traced, n, **params):
    """a - b = a + (-b). Reuse add via negating the second operand if traced."""
    from .add import _add_rule
    a, b = invals
    ta, tb = traced
    if not ta and not tb:
        return None
    if not tb:
        # a is traced, b is closure. a - b is still linear with same A as a.
        return a if ta else None
    if not ta:
        return -b
    return _add_rule([a, -b], [True, True], n)


def _div_rule(invals, traced, n, **params):
    a, b = invals
    ta, tb = traced
    if not ta and not tb:
        return None
    if tb:
        raise NotImplementedError("div with traced denominator")
    # a / b where b is closure: equivalent to mul(a, 1/b).
    inv_b = jnp.reciprocal(jnp.asarray(b))
    return _mul_rule([a, inv_b], [True, False], n)
