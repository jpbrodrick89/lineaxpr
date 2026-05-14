"""BEllpack registrations for gather_op and scatter_add_op.

Extracted from _rules/indexing.py; singledispatch registrations extend the
base functions defined in _linops/base.py.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax
import numpy as np
from .base import gather_op, scatter_add_op
from .bcoo_extend import scatter_remap_bcoo
from .ellpack import BEllpack, ColArr


@gather_op.register(BEllpack) # pyrefly: ignore [bad-argument-type]
def _(op, *, n, start_indices, **params):
    dnums = params["dimension_numbers"]

    # 2D point-gather on batched BEllpack (n_batch==1).
    if (dnums.offset_dims == ()
            and dnums.collapsed_slice_dims == (0, 1)
            and dnums.start_index_map == (0, 1)
            and params["slice_sizes"] == (1, 1)):
        if (op.n_batch == 1
                and op.start_row == 0
                and op.end_row == op.out_size
                and start_indices.ndim >= 2):
            leading = start_indices.shape[:-1]
            new_batch = leading[:-1]
            new_out = leading[-1]
            idx_static = isinstance(start_indices, np.ndarray)
            if idx_static:
                row_flat = start_indices[..., 0].reshape(-1)
                col_flat = start_indices[..., 1].reshape(-1)
            else:
                row_flat = jnp.asarray(start_indices[..., 0]).reshape(-1)
                col_flat = jnp.asarray(start_indices[..., 1]).reshape(-1)
            from lineaxpr._rules.multilinear import _resolve_full  # noqa: PLC0415
            new_in_cols: list[ColArr] = []
            for c in op.in_cols:
                c_full = _resolve_full(c, op.nrows, op.batch_shape)
                if not idx_static and isinstance(c_full, np.ndarray):
                    c_full = jnp.asarray(c_full)
                new_in_cols.append(c_full[row_flat, col_flat].reshape(leading))
            vals = op.data[row_flat, col_flat]
            vals = vals.reshape(leading + (op.k,))
            return BEllpack(
                start_row=0, end_row=new_out,
                in_cols=tuple(new_in_cols), data=vals,
                out_size=new_out, in_size=op.in_size,
                batch_shape=new_batch,
            )
        dense = op.todense()
        row_idx = start_indices[..., 0]
        col_idx = start_indices[..., 1]
        return dense[row_idx, col_idx]

    # 1-D gather on unbatched BEllpack.
    point_gather_collapsed = (
        dnums.offset_dims == ()
        and dnums.collapsed_slice_dims == (0,)
        and dnums.start_index_map == (0,)
        and params["slice_sizes"] == (1,)
    )
    point_gather_kept = (
        dnums.offset_dims == (1,)
        and dnums.collapsed_slice_dims == ()
        and dnums.start_index_map == (0,)
        and params["slice_sizes"] == (1,)
    )
    # V-augmented gather (post jax.vmap, V at axis 0): the operand is a
    # `transposed=True` BE whose dense shape is (V=in_size, out_size).
    # The gather collapses the out_size axis (axis 1) and keeps V (axis
    # 0) as offset_dims. Structurally this gathers rows of the (out,
    # in)-canonical Jacobian — same semantics as point_gather_collapsed
    # but the dnums describe the V-augmented operand layout.
    sl = params["slice_sizes"]
    point_gather_v_collapsed_T = (
        op.transposed
        and op.n_batch == 0
        and dnums.offset_dims == (0,)
        and dnums.collapsed_slice_dims == (1,)
        and dnums.start_index_map == (1,)
        and len(sl) == 2 and sl[0] == op.in_size and sl[1] == 1
    )
    if not (point_gather_collapsed or point_gather_kept
            or point_gather_v_collapsed_T):
        # Unhandled dnums — densify and let `lax.gather` handle it.
        return lax.gather(
            op.todense(), start_indices, **params)

    if op.n_batch == 0:
        row_idx = start_indices[..., 0]
        batch_shape = tuple(row_idx.shape[:-1])
        N = row_idx.shape[-1]
        idx_static = isinstance(row_idx, np.ndarray)
        ridx_flat = row_idx.reshape(-1) if idx_static else jnp.asarray(
            row_idx).reshape(-1)
        # Padded-range support: rows outside [start_row, end_row) are
        # structurally zero. Clamp the lookup index and mask out-of-range
        # elements to zero.
        nrows = op.end_row - op.start_row
        local = ridx_flat - op.start_row
        if op.start_row == 0 and op.end_row == op.out_size:
            local_clipped = local
            mask = None
        else:
            clip_hi = max(nrows - 1, 0)
            if idx_static:
                local_clipped = np.clip(local, 0, clip_hi)
            else:
                local_clipped = jnp.clip(local, 0, clip_hi)
            mask = ((ridx_flat >= op.start_row) & (ridx_flat < op.end_row))
        new_in_cols: list[ColArr] = []
        for c in op.in_cols:
            cr = c
            if idx_static and isinstance(cr, np.ndarray):
                gathered = cr[local_clipped].reshape(batch_shape + (N,))
            else:
                gathered = jnp.asarray(cr)[local_clipped].reshape(
                    batch_shape + (N,))
            new_in_cols.append(gathered)
        vals = op.data[local_clipped].reshape(batch_shape + (N, op.k))
        if mask is not None:
            mask_r = mask.reshape(batch_shape + (N,))
            vals = jnp.where(mask_r[..., None], vals, 0)
        if point_gather_kept:
            return BEllpack(
                start_row=0, end_row=1,
                in_cols=tuple(c[..., None] for c in new_in_cols),
                data=vals[..., None, :],
                out_size=1, in_size=op.in_size,
                batch_shape=batch_shape + (N,),
            )
        return BEllpack(
            start_row=0, end_row=N,
            in_cols=tuple(new_in_cols), data=vals,
            out_size=N, in_size=op.in_size,
            batch_shape=batch_shape,
            transposed=op.transposed,
        )

    # Dense fallback for other BEllpack gather patterns.
    row_idx = start_indices[..., 0]
    dense = op.todense()
    if point_gather_kept:
        return dense[row_idx][..., None, :]
    return dense[row_idx]


def _try_unique_perm(batched_out_idx, out_size):
    """If `batched_out_idx` represents a unique-permutation scatter
    pattern (each batch's indices a contiguous unique range
    `[start, start+K)`), return `(start, K)`. Else None.

    Two cases:
    - Static np.ndarray indices: verify per-row that
      `max - min + 1 == K` AND all rows share `(start, K)` (no duplicates
      implied by the caller's `unique_hint=True`).
    - Traced jax.Array indices: can't inspect values, so only the
      full-coverage case fires (`K == out_size` ⇒ `start = 0` by
      shape). For partial coverage, `start` is traced and BE can't
      hold a traced start_row → caller falls back to BCOO."""
    if isinstance(batched_out_idx, np.ndarray):
        idx_2d = (batched_out_idx if batched_out_idx.ndim == 2
                  else batched_out_idx[None, :])
        K = idx_2d.shape[1]
        if K == 0:
            return None
        mins = idx_2d.min(axis=1)
        maxs = idx_2d.max(axis=1)
        if not ((mins == mins[0]).all() and (maxs - mins + 1 == K).all()):
            return None
        return int(mins[0]), K
    # Traced: only full-coverage fast path.
    K = batched_out_idx.shape[-1]
    if K != out_size:
        return None
    return 0, K


def _detect_be_structure(idx_2d):
    """Check if every row of `idx_2d` (shape `(B, K)`) maps to the SAME
    contiguous range `[start, start + K_unique)` with the SAME
    multiplicity `dup` per position. Return `(start, order_stack)`
    where `order_stack[b, r, d]` is the source row in slice b
    contributing the d-th hit to output row `start + r`. Else None.

    Used for the dup>=1 case. The unique (dup=1) case is handled
    earlier via `_try_unique_perm` + scatter-based build."""
    if idx_2d.size == 0:
        return None
    rows = []
    for row in idx_2d:
        unique_out, inverse = np.unique(row, return_inverse=True)
        K_b = int(unique_out.shape[0])
        if int(unique_out[-1] - unique_out[0]) + 1 != K_b:
            return None  # not contiguous
        counts = np.bincount(inverse, minlength=K_b)
        if int(counts.min()) != int(counts.max()):
            return None  # unequal multiplicity
        dup_b = int(counts[0])
        rows.append((int(unique_out[0]), K_b, dup_b,
                     np.argsort(inverse, kind="stable").reshape(K_b, dup_b)))
    if len({r[:3] for r in rows}) != 1:
        return None  # slices disagree
    start = rows[0][0]
    order_stack = np.stack([r[3] for r in rows], axis=0)
    return start, order_stack


def _be_build_via_scatter(updates, batched_perm, start, K, out_size):
    """Build the merged BE for a unique-permutation scatter. Each row
    of `batched_perm` (shape `(B, K)`) is a permutation of
    `[start, start + K)`. Output BE has `start_row=start`,
    `end_row=start+K`, `k = B * updates.k`.

    Uses scatter (`.at[].set()`) instead of argsort+gather — exactly
    the dual representation of the inverse permutation. Works for both
    np.ndarray (static) and jax.Array (traced) `batched_perm`."""
    B = batched_perm.shape[0]
    ep_k = updates.k
    k_out = B * ep_k
    is_traced = not isinstance(batched_perm, np.ndarray)
    arange_lib = jnp if is_traced else np

    # Normalise data to (B, K, ep_k); prepend a size-1 batch axis when
    # `updates` is unbatched.
    data_b = updates.data if updates.n_batch == 1 else updates.data[None]
    local_perm = batched_perm - start  # (B, K), values in [0, K)

    # Static-perm fast path: precompute the inverse permutation at
    # trace time and emit a plain gather instead of a scatter. Avoids
    # the `lax.scatter` HLO op (slower than gather on CPU). For NCXU2-
    # class problems (B=1, perm is a static np.ndarray bijection of
    # [0, K)), this collapses the whole scatter-add chain in the
    # walker output to one gather + in_cols precomputed at trace time.
    if not is_traced:
        # `inv_perm[b, dst]` = the k_src that maps to dst row.
        inv_perm = np.argsort(local_perm, axis=1)              # (B, K)
        if B == 1 and updates.n_batch == 0:
            # Most common: 1D gather, no batch axis on data.
            new_data = jnp.asarray(updates.data)[inv_perm[0]]   # (K, ep_k)
        else:
            b_idx = np.arange(B)[:, None]                       # (B, 1)
            data_gathered = data_b[b_idx, inv_perm]              # (B, K, ep_k)
            new_data = data_gathered.transpose(1, 0, 2).reshape(K, k_out)

        # in_cols: B * ep_k bands. Iterate (b, col) outer-to-inner.
        # For np / concrete-jax.Array cols, index with inv_perm at trace
        # time (no runtime work). Tracer cols need a runtime gather.
        new_in_cols: list[ColArr] = []
        for b in range(B):
            for col in updates.in_cols:
                if isinstance(col, np.ndarray):
                    src = col if col.ndim == 1 else col[b]
                    new_in_cols.append(src[inv_perm[b]].astype(np.intp))
                elif not isinstance(col, jax.core.Tracer):
                    col_np = np.asarray(col)
                    src = col_np if col_np.ndim == 1 else col_np[b]
                    new_in_cols.append(src[inv_perm[b]].astype(np.intp))
                else:
                    col_j = jnp.asarray(col)
                    src = col_j if col_j.ndim == 1 else col_j[b]
                    new_in_cols.append(src[jnp.asarray(inv_perm[b])])

        return BEllpack(
            start_row=start, end_row=start + K,
            in_cols=tuple(new_in_cols), data=new_data,
            out_size=out_size, in_size=updates.in_size,
            transposed=updates.transposed,
        )

    # Traced perm fallback: keep the scatter. Each source entry
    # `data_b[b, k_src, k_idx]` writes to
    # `new_data[local_perm[b, k_src], b * ep_k + k_idx]`. `col_idx`
    # encodes the band-ordering (b outermost, k_idx inside) so the
    # output bands line up the same way as `_be_build_from_order_stack`.
    row_idx = local_perm[:, :, None]                       # (B, K, 1)
    col_idx = arange_lib.arange(k_out).reshape(B, ep_k)    # band indices
    new_data = (jnp.zeros((K, k_out), dtype=updates.data.dtype)
                .at[row_idx, col_idx[:, None, :]].set(data_b))

    # in_cols: B * ep_k bands. Traced fallback — emit jnp scatter that
    # supports both np.ndarray (preserved as concrete) and Tracer cols.
    new_in_cols: list[ColArr] = []
    for b in range(B):
        for col in updates.in_cols:
            if isinstance(col, np.ndarray):
                col_dtype = col.dtype
                src = col if col.ndim == 1 else col[b]
            elif not isinstance(col, jax.core.Tracer):
                col_np = np.asarray(col)
                col_dtype = col_np.dtype
                src = col_np if col_np.ndim == 1 else col_np[b]
            else:
                col_j = jnp.asarray(col)
                col_dtype = col_j.dtype
                src = col_j if col_j.ndim == 1 else col_j[b]
            buf = (jnp.zeros(K, dtype=col_dtype)
                   .at[local_perm[b]].set(src))
            new_in_cols.append(buf.astype(jnp.int64))

    return BEllpack(
        start_row=start, end_row=start + K,
        in_cols=tuple(new_in_cols), data=new_data,
        out_size=out_size, in_size=updates.in_size,
        transposed=updates.transposed,
    )


def _be_build_from_order_stack(updates, order_stack, start, out_size):
    """Build the merged BE: gather `updates`' rows via `order_stack`
    (shape `(B, K, dup)`), flatten the `(B, dup)` shuffle into the
    band axis. Output has `k = B * updates.k * dup` bands at rows
    `[start, start + K)`.

    Works on `updates.data` / `updates.in_cols` directly (no
    `_bellpack_unbatch`). Expects `updates.n_batch <= 1` — asserted
    upstream in the handler.

    Why flatten and not reduce_sum across `(B, dup)`: each band
    carries its own `in_col` and they're generally different —
    summing would only be correct if in_cols matched, which they
    don't in general."""
    B, K, dup = order_stack.shape
    ep_k = updates.k
    k_out = B * dup * ep_k

    # Normalise data to (B, nrows, ep_k); prepend a size-1 batch axis
    # when the updates BE is unbatched.
    d2d = updates.data
    data_b = d2d if updates.n_batch == 1 else d2d[None]

    # Data: one fancy-gather → transpose+flatten band dims.
    batch_idx = jnp.arange(B)[:, None, None]
    gathered = data_b[batch_idx, order_stack]  # (B, K, dup, ep_k)
    new_data = gathered.transpose(1, 0, 2, 3).reshape(K, k_out)

    # in_cols: iterate (b, d, k_idx) matching the data flatten order.
    # Shared 1D cols (no batch axis) index directly by src; batched
    # cols index per-batch.
    new_in_cols: list[ColArr] = []
    for b in range(B):
        for d in range(dup):
            src = order_stack[b, :, d]
            for col in updates.in_cols:
                col_np = col if isinstance(col, np.ndarray) else np.asarray(col)
                gathered_col = col_np[src] if col_np.ndim == 1 else col_np[b, src]
                new_in_cols.append(gathered_col.astype(np.intp))

    return BEllpack(
        start_row=start, end_row=start + K,
        in_cols=tuple(new_in_cols), data=new_data,
        out_size=out_size, in_size=updates.in_size,
        transposed=updates.transposed,
    )


# Vmap-shifted dnums forms the BE scatter_add handler recognises.
# (uw, iw) → `kept_single`. The `sd` (scatter_dims_to_operand_dims)
# component is asserted separately to equal the operand's primal axis
# (= `operand.ndim - 1`) — V is at axis 0 (T=True) and the scatter
# always targets the trailing primal axis. Unbatched forms (no V in
# dnums) never arise from `lineaxpr.materialize` (which always vmaps).
_BE_SCATTER_FORMS = {
    # scatter_scalar: one scalar per scatter index.
    ((0,),   (1,)):    False,
    # kept-window single-shot: one start index + a kept window of size
    # K. We synthesise `start + arange(K)` as the output range.
    ((0, 1), ()):      True,
}

_GH_ISSUES = "https://github.com/jpbrodrick89/lineaxpr/issues"


@scatter_add_op.register(BEllpack)  # pyrefly: ignore [bad-argument-type]
def _(updates, *, n, operand, scatter_indices, **params):
    # Cheap structural rejections first.
    if updates.n_batch > 1:
        raise NotImplementedError(
            f"scatter_add on BEllpack with more than one batch axis "
            f"(updates.n_batch={updates.n_batch}) is not supported. "
            f"If you require this, please raise a github issue at {_GH_ISSUES} "
            f"detailing your use case."
        )
    if not updates.transposed:
        raise NotImplementedError(
            f"scatter_add on BEllpack requires updates.transposed=True "
            f"(V-at-axis-0 convention) under vmap; got transposed=False. "
            f"If you require this, please raise a github issue at {_GH_ISSUES} "
            f"detailing your use case."
        )
    dnums = params["dimension_numbers"]
    primal_axis = operand.ndim - 1 # Change when we support transposed = False
    if dnums.scatter_dims_to_operand_dims != (primal_axis,):
        raise NotImplementedError(
            f"scatter_add on BEllpack must target the operand's primal "
            f"axis (axis {primal_axis} of the V-batched operand of shape "
            f"{operand.shape}); got "
            f"sd={dnums.scatter_dims_to_operand_dims}. "
            f"If you require this, please raise a github issue at {_GH_ISSUES} "
            f"detailing your use case."
        )
    form = (dnums.update_window_dims, dnums.inserted_window_dims)
    if form not in _BE_SCATTER_FORMS:
        raise NotImplementedError(
            f"scatter_add on BEllpack: unsupported (uw, iw) = {form}. "
            f"Supported forms (post-vmap): scatter_scalar (uw=(0,), iw=(1,)) "
            f"and kept-window single-shot (uw=(0,1), iw=()). "
            f"If you require this, please raise a github issue at {_GH_ISSUES} "
            f"detailing your use case."
        )
    kept_single = _BE_SCATTER_FORMS[form]

    out_size = operand.shape[primal_axis]

    # Materialise concrete indices to np.ndarray so the structural
    # path's np ops (unique, bincount, argsort) work uniformly.
    # Tracers fall through and route to BCOO.
    if not isinstance(scatter_indices, jax.core.Tracer):
        scatter_indices = np.asarray(scatter_indices)

    # Per-slice output positions `(*batch, K)`.
    #   scatter_scalar:           idx[..., 0]
    #   kept-window single-shot:  start + arange(K)
    # `arange` mirrors the input library so np.ndarray inputs stay np.
    if kept_single:
        K = updates.out_size
        arange_lib = np if isinstance(scatter_indices, np.ndarray) else jnp
        batched_out_idx = (scatter_indices[..., 0, None]
                           + arange_lib.arange(K, dtype=scatter_indices.dtype))
    else:
        batched_out_idx = scatter_indices[..., 0]

    # Unique-permutation fast path. JAX's scatter-add doesn't auto-
    # detect uniqueness (`params["unique_indices"]` defaults to False
    # even when the indices ARE a permutation). We self-detect for
    # static np indices via min/max/K check in `_try_unique_perm`. For
    # traced indices we only fire when the upstream hint says unique
    # (the existing traced-path BE construction has latent bugs the
    # auto-fire would expose otherwise).
    unique_hint = kept_single or params.get("unique_indices", False)
    is_static_idx = isinstance(batched_out_idx, np.ndarray)
    if is_static_idx or unique_hint:
        detection = _try_unique_perm(batched_out_idx, out_size)
        if detection is not None:
            start, K = detection
            perm_2d = (batched_out_idx if batched_out_idx.ndim == 2
                       else batched_out_idx[None, :])
            return _be_build_via_scatter(
                updates, perm_2d, start, K, out_size)

    # General structural path: static indices, contiguous + equal
    # multiplicity (dup>=1) across all slices → merged BE via
    # argsort-based gather.
    if isinstance(batched_out_idx, np.ndarray):
        idx_2d = (batched_out_idx if batched_out_idx.ndim == 2
                  else batched_out_idx[None, :])
        detection = _detect_be_structure(idx_2d)
        if detection is not None:
            start, order_stack = detection
            return _be_build_from_order_stack(
                updates, order_stack, start, out_size)

    # BCOO fallback: convert BE → BCOO and remap via the shared helper.
    # `BE.to_bcoo()` preserves V at axis 0 for T=True, matching
    # `scatter_remap_bcoo`'s input convention.
    return scatter_remap_bcoo(updates.to_bcoo(), batched_out_idx, out_size)
