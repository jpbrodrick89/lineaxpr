"""BEllpack registrations for gather_op and scatter_add_op.

Extracted from _rules/indexing.py; singledispatch registrations extend the
base functions defined in _linops/base.py.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax
import numpy as np
from jax.experimental import sparse

from .base import gather_op, scatter_add_op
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
            if op.k == 1:
                vals = vals.reshape(leading)
            else:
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
        if op.k == 1:
            vals = op.data[local_clipped].reshape(batch_shape + (N,))
        else:
            vals = op.data[local_clipped].reshape(batch_shape + (N, op.k))
        if mask is not None:
            mask_r = mask.reshape(batch_shape + (N,))
            if op.k == 1:
                vals = jnp.where(mask_r, vals, 0)
            else:
                vals = jnp.where(mask_r[..., None], vals, 0)
        if point_gather_kept:
            return BEllpack(
                start_row=0, end_row=1,
                in_cols=tuple(c[..., None] for c in new_in_cols),
                data=vals[..., None] if op.k == 1 else vals[..., None, :],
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

    # Normalise data to (B, K[, ep_k]). updates.out_size == K by
    # construction of `batched_perm` (one perm position per source row).
    data_b = updates.data if updates.n_batch == 1 else updates.data[None]
    local_perm = batched_perm - start  # (B, K), values in [0, K)
    batch_idx_lib = jnp if is_traced else np
    batch_idx = batch_idx_lib.arange(B)[:, None]

    # Data scatter: out_data_b[b, local_perm[b, k], ...] = data_b[b, k, ...].
    # updates.data is always a tracer/jax under linearize, so use jnp.
    out_shape = (B, K) + ((ep_k,) if ep_k > 1 else ())
    out_data_b = (jnp.zeros(out_shape, dtype=updates.data.dtype)
                  .at[batch_idx, local_perm].set(data_b))
    # Transpose to (K, B[, ep_k]) → reshape to (K, k_out). Band order
    # is (b, k_idx) with b outermost, matching `_be_build_from_order_stack`.
    perm = (1, 0) if ep_k == 1 else (1, 0, 2)
    new_data = out_data_b.transpose(*perm)
    if ep_k > 1:
        new_data = new_data.reshape(K, k_out)
    if k_out == 1:
        new_data = new_data.reshape(K)

    # in_cols: B * ep_k bands. Iterate (b, col) outer-to-inner. Preserve
    # np.ndarray for static perms so downstream BE optimisations that
    # check `isinstance(col, np.ndarray)` still fire.
    new_in_cols: list[ColArr] = []
    for b in range(B):
        for col in updates.in_cols:
            col_np = col if isinstance(col, np.ndarray) else np.asarray(col)
            src = col_np if col_np.ndim == 1 else col_np[b]
            if is_traced:
                buf = (jnp.zeros(K, dtype=col_np.dtype)
                       .at[local_perm[b]].set(src))
                new_in_cols.append(buf.astype(jnp.int64))
            else:
                buf = np.zeros(K, dtype=col_np.dtype)
                buf[local_perm[b]] = src
                new_in_cols.append(buf.astype(np.intp))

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

    # Normalise data to (B, nrows[, ep_k]). n_batch=0 prepends a size-1
    # batch axis; n_batch=1 passes through unchanged.
    data_b = updates.data if updates.n_batch == 1 else updates.data[None]

    # Data: one fancy-gather → transpose+flatten band dims.
    batch_idx = jnp.arange(B)[:, None, None]
    gathered = data_b[batch_idx, order_stack]  # (B, K, dup[, ep_k])
    perm = (1, 0, 2) if ep_k == 1 else (1, 0, 2, 3)
    new_data = gathered.transpose(*perm).reshape(K, k_out)
    if k_out == 1:
        new_data = new_data.reshape(K)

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


def _be_scatter_remap_to_bcoo(updates, batched_out_idx, out_size):
    """Remap a BE's scatter to BCOO. Handles n_batch=0 and n_batch=1
    uniformly by operating on the batched `to_bcoo()` indices directly.

    `updates` must be T=True (asserted upstream). The BCOO layout from
    `BEllpack.to_bcoo()` is then `(in/V, [batch,] struct/out)` with
    struct at the trailing axis of `bc.indices`. We remap struct to
    output positions and (for n_batch=1) collapse the batch axis into
    nse — duplicate indices are accumulated by downstream
    densification. Output BCOO shape: `(in_size, out_size)`.

    `batched_out_idx` shape: (K,) for n_batch=0, (B, K) for n_batch=1.
    May be np.ndarray (static) or jax.Array; we promote to jax for
    indexing because `bc.indices` is jax-traced under jit."""
    bc = updates.to_bcoo()
    out_idx = jnp.asarray(batched_out_idx)  # np → jax for jax-traced index
    in_idx = bc.indices[..., 0]
    struct_idx = bc.indices[..., -1]
    if updates.n_batch == 0:
        new_out = out_idx[struct_idx]
    else:
        b_idx = bc.indices[..., 1]
        new_out = out_idx[b_idx, struct_idx]
    new_indices = jnp.stack([in_idx, new_out], axis=-1)
    return sparse.BCOO(
        (bc.data, new_indices), shape=(updates.in_size, out_size))


# Vmap-shifted dnums forms the BE scatter_add handler recognises.
# (uw, iw, sd) → `kept_single`. Both forms place V at axis 0 of the
# dense view of `updates` (T=True). Unbatched forms (no V in dnums)
# never arise from `lineaxpr.materialize` (which always vmaps) and
# are rejected by the table.
_BE_SCATTER_FORMS = {
    # scatter_scalar: one scalar per scatter index.
    ((0,),   (1,),    (1,)):    False,
    # kept-window single-shot: one start index + a kept window of size
    # K. We synthesise `start + arange(K)` as the output range.
    ((0, 1), (),      (1,)):    True,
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
    form = (dnums.update_window_dims,
            dnums.inserted_window_dims,
            dnums.scatter_dims_to_operand_dims)
    if form not in _BE_SCATTER_FORMS:
        raise NotImplementedError(
            f"scatter_add on BEllpack: unsupported dimension numbers "
            f"{dnums}. Supported forms (post-vmap): "
            f"scatter_scalar (uw=(0,), iw=(1,), sd=(1,)) and kept-window "
            f"single-shot (uw=(0,1), iw=(), sd=(1,)). "
            f"If you require this, please raise a github issue at {_GH_ISSUES} "
            f"detailing your use case."
        )
    kept_single = _BE_SCATTER_FORMS[form]

    # `out_size` is the size of operand's scatter target axis.
    out_size = operand.shape[form[2][0]]  # form[2] is `sd`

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

    # Unique-permutation fast path: when indices are known unique
    # (kept_single by construction, or eqn-level unique_indices=True)
    # the scatter is a contiguous row reshuffle and we can build the BE
    # directly via scatter on data and in_cols — no argsort needed.
    # Works for both static (np.ndarray) and traced (jax.Array, when
    # K == out_size) indices.
    unique_hint = kept_single or params.get("unique_indices", False)
    if unique_hint:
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

    # BCOO fallback: one batched-direct remap. Indices from
    # `BEllpack.to_bcoo()` already enumerate all entries across batches,
    # so we don't need to unbatch + concat. Output carries possible
    # duplicate indices; densification accumulates them.
    return _be_scatter_remap_to_bcoo(updates, batched_out_idx, out_size)
