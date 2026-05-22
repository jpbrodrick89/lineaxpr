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
            # Scalar (0-d) data: every (r, b) point holds the same
            # value — point-gather and reshape are both data no-ops.
            if op.data.ndim == 0:
                vals = op.data
            else:
                vals = op.data_broadcast[row_flat, col_flat]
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
        # Compression-aware gather. Scalar / rows_equal layouts encode
        # "all rows identical" — gathering rows can't change the stored
        # tensor, so the data passes through unchanged. cols_equal
        # `(nrows, 1)` gathers to `(N, 1)` and stays cols_equal. Full
        # `(nrows, k)` gathers normally.
        kind = op._data_layout_kind()
        if kind in ("scalar", "rows_equal"):
            vals = op.data
            sentinel_zero = jnp.zeros((), op.dtype)
            if mask is not None:
                if op.data.ndim == 0:
                    # Result must vary across the gathered rows (some
                    # are masked, some aren't) — promote to cols_equal.
                    mask_r = mask.reshape(batch_shape + (N,))
                    vals = jnp.where(mask_r[..., None],
                                     jnp.broadcast_to(vals,
                                                      batch_shape + (N, 1)),
                                     sentinel_zero)
                else:
                    # rows_equal `(1, k)` → mask promotes to `(N, k)`.
                    mask_r = mask.reshape(batch_shape + (N,))
                    vals = jnp.where(mask_r[..., None],
                                     jnp.broadcast_to(vals,
                                                      batch_shape + (N, op.k)),
                                     sentinel_zero)
        else:
            # cols_equal / full both have nrows as their first axis (or
            # `n_batch=0` then leading axis); `data_broadcast[local]`
            # selects rows; cols_equal stays cols_equal `(N, 1)`, full
            # stays full `(N, k)`.
            if kind == "cols_equal":
                # data is `(nrows, 1)`; gather rows → `(N, 1)` cols_equal.
                vals = op.data[local_clipped].reshape(batch_shape + (N, 1))
            else:
                vals = op.data[local_clipped].reshape(
                    batch_shape + (N, op.k))
            if mask is not None:
                mask_r = mask.reshape(batch_shape + (N,))
                vals = jnp.where(mask_r[..., None], vals, 0)
        if point_gather_kept:
            # `kept` form bumps batch by N and sets nrows=1, k stays.
            # Scalar / rows_equal data is invariant under the batch
            # expansion; cols_equal `(N, 1)` becomes scalar (one value
            # per batch slot; nrows=1 collapses the row axis).
            if kind in ("scalar", "rows_equal") and mask is None:
                data_kept = vals
            elif kind == "cols_equal" and mask is None:
                # `vals` is `(batch, N, 1)` after gather. The kept-form
                # output BE has batch=`batch + (N,)`, nrows=1, k=1 → tail
                # `(1, 1)` is scalar layout. Drop the gather dim via the
                # natural `[..., None, :]` shape promotion: that yields
                # `(batch, N, 1, 1)` which is scalar for the new BE.
                data_kept = vals[..., None, :]
            else:
                data_kept = vals[..., None, :]
            return BEllpack(
                start_row=0, end_row=1,
                in_cols=tuple(c[..., None] for c in new_in_cols),
                data=data_kept,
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


def _try_unique_perm(batched_out_idx, out_size, unique_hint):
    """If `batched_out_idx` represents a unique-permutation scatter
    pattern (each batch's indices a contiguous unique range
    `[start, start+K)`), return `(start, K)`. Else None.

    Static np.ndarray indices: contiguous min/max/K covers the range
    but doesn't prove uniqueness (e.g. `[0, 1, 1, 3]` has min=0,
    max=3, K=4 yet duplicates 1). If `unique_hint` is set we trust
    it; otherwise verify via `np.unique(...).size == K`.

    Traced jax.Array indices: values can't be inspected. Require
    `unique_hint=True` — coverage alone doesn't imply uniqueness
    (NCXUN/U2's `(2*(i+1) - 1) % n` for even n hits each odd value
    twice and misses all evens, yet has K == out_size)."""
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
        if not unique_hint:
            # Verify uniqueness statically (each row must have K distinct values).
            for row in idx_2d:
                if np.unique(row).size != K:
                    return None
        return int(mins[0]), K
    # Traced: trust upstream's unique_hint only.
    if not unique_hint:
        return None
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
    """Build the merged BE for a TRACED unique-permutation scatter.
    Static-perm callers go through `_be_build_from_order_stack` with
    dup=1 (cleaner; gather via precomputed inverse perm). This builder
    is the traced-perm fallback: emits a real `lax.scatter` HLO op.

    Each row of `batched_perm` (shape `(B, K)`) must be a permutation
    of `[start, start + K)` — the caller's `_try_unique_perm` only
    returns the traced fast path when `unique_hint=True`.

    Output BE has `start_row=start`, `end_row=start+K`, `k = B * updates.k`."""
    assert not isinstance(batched_perm, np.ndarray), (
        "_be_build_via_scatter is for traced perms; static goes via "
        "_be_build_from_order_stack with dup=1")
    B = batched_perm.shape[0]
    ep_k = updates.k
    k_out = B * ep_k

    kind = updates._data_layout_kind()
    local_perm = batched_perm - start  # (B, K), values in [0, K)

    # `batched_perm` is a unique permutation of [start, start+K) per
    # batch, so the scatter touches every (K row × ep_k band) slot of
    # the output buffer (per output band group b*ep_k..(b+1)*ep_k):
    #   scalar  source → every output slot gets the same scalar; result
    #                    stays 0-d scalar. No scatter needed.
    #   rows_equal `(*B, 1, ep_k)` source → all source rows uniform;
    #                    after scatter every output row of band
    #                    `b*ep_k + k_idx` holds the constant per (b,
    #                    k_idx). Output collapses to rows_equal
    #                    `(1, k_out)`; one reshape, no scatter.
    if kind == "scalar":
        new_data = updates.data
    elif kind == "rows_equal":
        if updates.n_batch == 0:
            # Unbatched (B=1): data is `(1, ep_k)`; output band layout
            # is just `(1, ep_k=k_out)` — pass through.
            new_data = updates.data
        else:
            # Batched: data shape `(B, 1, ep_k)`. Move the size-1 row
            # axis to the front and flatten `(B, ep_k)` band-major:
            # output band `b*ep_k + k_idx` = data[b, 0, k_idx].
            new_data = updates.data.transpose(1, 0, 2).reshape(1, k_out)
    else:
        # Normalise data to (B, K, ep_k); prepend a size-1 batch axis
        # when `updates` is unbatched.
        data_b = (updates.data_broadcast if updates.n_batch == 1
                  else updates.data_broadcast[None])

        # Single scatter into the final (K, k_out) buffer. Each source
        # entry `data_b[b, k_src, k_idx]` writes to
        # `new_data[local_perm[b, k_src], b * ep_k + k_idx]`. `col_idx`
        # encodes the band-ordering (b outermost, k_idx inside) so the
        # output bands line up the same way as `_be_build_from_order_stack`.
        row_idx = local_perm[:, :, None]                       # (B, K, 1)
        col_idx = jnp.arange(k_out).reshape(B, ep_k)           # band indices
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
    kind = updates._data_layout_kind()

    # `data_b` is the broadcast-to-full updates tensor that the
    # general-path fancy-gather indexes. Build it lazily — the B=1,
    # dup=1 fast path below never touches `data_b`, so for that
    # common case (NCXU2) the cols_equal `(11, 1)` data is never
    # broadcast to `(11, 3)`, leaving a dead `broadcast_in_dim` in
    # the emitted jaxpr that misleads XLA fusion downstream.
    data_b = None

    # B=1, dup=1 special case (NCXU2-class unique-permutation scatter).
    # Skip the fancy-gather + transpose + reshape; just `data[perm]`.
    if B == 1 and dup == 1:
        perm = order_stack[0, :, 0]                          # (K,)
        if kind == "scalar":
            # All entries the same → gathered rows are the same value.
            new_data = updates.data
        elif kind == "rows_equal":
            # Every row of the source is identical; the output is k_out
            # = ep_k bands at K rows, but rows still uniform → stay
            # rows_equal `(1, ep_k)`. Peel a leading batch axis if
            # `updates` is batched (B=1 here means the single batch).
            new_data = (updates.data if updates.n_batch == 0
                        else updates.data[0])
        elif kind == "cols_equal":
            # Squeeze trailing 1-axis BEFORE the gather so JAX emits a
            # 1D `slice_sizes=(1,)` gather instead of 2D `(1, 1)`. The
            # 2D form on a `(nrows, 1)` operand causes XLA to fold the
            # gather into upstream fusions (giant single-kernel pattern),
            # measured 2x slowdown on NCXU2-class chains under ECF.
            # 1D gather sits in its own fusion, matching analytical
            # `d_s[perm]`-style performance. `perm` is a permutation in
            # `[0, K)` by construction → `unique_indices=True` and
            # `wrap_negative_indices=False` (all non-negative).
            data_1d = jnp.squeeze(
                updates.data if updates.n_batch == 0 else updates.data[0],
                axis=-1,
            )                                                  # (nrows,)
            new_data = data_1d.at[perm].get(
                unique_indices=True,
                wrap_negative_indices=False,
            )[:, None]                                         # (K, 1)
        elif updates.n_batch == 0:
            new_data = updates.data[perm]                    # (K, ep_k)
        else:
            new_data = updates.data[0][perm]
        new_in_cols: list[ColArr] = []
        for col in updates.in_cols:
            col_np = col if isinstance(col, np.ndarray) else np.asarray(col)
            gathered_col = col_np[perm] if col_np.ndim == 1 else col_np[0, perm]
            new_in_cols.append(gathered_col.astype(np.intp))
        return BEllpack(
            start_row=start, end_row=start + K,
            in_cols=tuple(new_in_cols), data=new_data,
            out_size=out_size, in_size=updates.in_size,
            transposed=updates.transposed,
        )

    # General path: build cols first (cheap np work), detect band
    # duplicates at trace time, then build data with the dedup baked
    # in. Scatter patterns with `dup > 1` and overlapping band-shuffles
    # routinely emit identical cols across multiple (b, d, k_idx)
    # tuples (e.g. the SCATTER_COMPACT_DUP synthetic's perms), and
    # passing those through unmerged would force downstream
    # `_add_be_dedup` to handle multi-band-per-operand groups.

    # in_cols: iterate (b, d, k_idx) matching the data flatten order.
    new_in_cols_raw: list[ColArr] = []
    for b in range(B):
        for d in range(dup):
            src = order_stack[b, :, d]
            for col in updates.in_cols:
                col_np = col if isinstance(col, np.ndarray) else np.asarray(col)
                gathered_col = col_np[src] if col_np.ndim == 1 else col_np[b, src]
                new_in_cols_raw.append(gathered_col.astype(np.intp))

    # Exact `_col_key` dedup over the gathered cols.
    group_cols_list: list[ColArr] = []
    group_key_to_idx: dict = {}
    inverse = np.empty(k_out, dtype=np.intp)
    for i, c in enumerate(new_in_cols_raw):
        cn = c if isinstance(c, np.ndarray) else np.asarray(c)
        key = (cn.shape, cn.tobytes())
        g = group_key_to_idx.get(key)
        if g is None:
            g = len(group_cols_list)
            group_key_to_idx[key] = g
            group_cols_list.append(c)
        inverse[i] = g
    new_k = len(group_cols_list)

    # Compute data. Build group-summed data directly where dedup is
    # available; otherwise the original "full k_out" tensor.
    if kind == "scalar":
        # Scalar-layout source: every (K, k_out) cell equals `updates.data`.
        # Group-sum reduces to: per-group, count of contributing
        # (b, d, k_idx) tuples scaled by the scalar.
        if new_k < k_out:
            counts = np.bincount(inverse, minlength=new_k).astype(
                np.dtype(updates.dtype))
            # broadcast count across rows → (K, new_k) full layout (the
            # merged data is row-uniform but may differ across bands
            # when group sizes differ → fall back to rows_equal layout
            # if counts are uniform, else full).
            if int(counts.min()) == int(counts.max()):
                # uniform → `(1, new_k)` rows_equal, scaled scalar value.
                new_data = (jnp.asarray(counts[None, :]) * updates.data)
            else:
                new_data = jnp.broadcast_to(
                    updates.data, (K, 1)
                ) * jnp.asarray(counts[None, :])
        else:
            new_data = updates.data
    elif kind == "rows_equal":
        # Row-uniform source → `(1, k_out)`; group-sum reduces to a
        # `segment_sum` along the band axis.
        if updates.n_batch == 0:
            base = jnp.tile(updates.data, (1, dup))             # (1, dup*ep_k)
        else:
            tiled = jnp.broadcast_to(
                jnp.transpose(updates.data, (1, 0, 2))[:, :, None, :],
                (1, B, dup, ep_k),
            )
            base = tiled.reshape(1, k_out)
        if new_k < k_out:
            new_data = jax.ops.segment_sum(
                base[0], jnp.asarray(inverse), num_segments=new_k)[None]
        else:
            new_data = base
    else:
        # cols_equal / full: fancy-gather into (K, k_out), then segment-
        # sum along the band axis when dedup fires.
        d2d = updates.data_broadcast
        data_b = d2d if updates.n_batch == 1 else d2d[None]
        batch_idx = jnp.arange(B)[:, None, None]
        gathered = data_b[batch_idx, order_stack]  # (B, K, dup, ep_k)
        base = gathered.transpose(1, 0, 2, 3).reshape(K, k_out)
        if new_k < k_out:
            new_data = jax.ops.segment_sum(
                base.T, jnp.asarray(inverse),
                num_segments=new_k).T                # (K, new_k)
        else:
            new_data = base

    return BEllpack(
        start_row=start, end_row=start + K,
        in_cols=tuple(group_cols_list), data=new_data,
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
    # even when the indices ARE a permutation). `_try_unique_perm`
    # encapsulates the gate: static path self-verifies via np.unique
    # when `unique_hint` is False; traced path requires `unique_hint`.
    unique_hint = kept_single or params.get("unique_indices", False)
    detection = _try_unique_perm(batched_out_idx, out_size, unique_hint)
    if detection is not None:
        start, K = detection
        perm_2d = (batched_out_idx if batched_out_idx.ndim == 2
                   else batched_out_idx[None, :])
        if isinstance(batched_out_idx, np.ndarray):
            # Static path: route through the order-stack builder with
            # dup=1. Sharing the path means the B=1, dup=1 special case
            # in `_be_build_from_order_stack` automatically handles
            # the unique-perm case (just `data[inv_perm]` — no transpose
            # or reshape). `argsort` runs at trace time; output is the
            # inverse permutation expressed as an (B, K, 1) order_stack.
            local_perm = perm_2d - start
            order_stack = np.argsort(local_perm, axis=1)[:, :, None]
            return _be_build_from_order_stack(
                updates, order_stack, start, out_size)
        # Traced path: use the scatter-based builder (only safe when
        # `unique_hint` was True — already enforced by `_try_unique_perm`).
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
