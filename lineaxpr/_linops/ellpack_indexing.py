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
from .bcoo_extend import _bcoo_concat
from .ellpack import BEllpack, _bellpack_unbatch, ColArr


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


def _detect_contiguous_equal_mult(idx_np, *, unique_hint=False):
    """If `idx_np` (1D) maps to a contiguous output range
    `[start, start + K)` with the same multiplicity `dup` at every
    unique position, return `(start, K, dup, order)` where `order` is
    shape `(K, dup)` and `order[r, d]` is the source row that
    contributes the d-th hit to output row `start + r`. Else None.

    `unique_hint=True` skips the equal-mult check (dup=1 by hypothesis)
    and uses min/max + argsort instead of np.unique + np.bincount —
    valid when the caller knows indices are unique (e.g. scatter_add
    with `unique_indices=True`, or our synthesised kept-window
    single-shot indices `start + arange(K)`)."""
    if idx_np.size == 0:
        return None
    if unique_hint:
        K = int(idx_np.shape[0])
        idx_min = int(idx_np.min())
        # Unique + (max - min + 1 == K) ⇒ values are exactly [min, min+K).
        if int(idx_np.max()) - idx_min + 1 != K:
            return None
        order = np.argsort(idx_np, kind="stable").reshape(K, 1)
        return idx_min, K, 1, order
    unique_out, inverse = np.unique(idx_np, return_inverse=True)
    K = int(unique_out.shape[0])
    if int(unique_out[-1] - unique_out[0]) + 1 != K:
        return None  # not contiguous
    counts = np.bincount(inverse, minlength=K)
    if int(counts.min()) != int(counts.max()):
        return None  # unequal multiplicity
    dup = int(counts[0])
    order = np.argsort(inverse, kind="stable").reshape(K, dup)
    return int(unique_out[0]), K, dup, order


def _be_merge_static(updates, orders, start, K, dup, out_size):
    """Build the single merged BE from `updates` using static per-slice
    `orders` (each shape `(K, dup)`). Output:
    `start_row=start, end_row=start+K, k = B * updates.k * dup` bands
    where `B = len(orders) = prod(updates.batch_shape)` (1 for n_batch=0).

    Works directly on `updates.data` / `updates.in_cols` — no per-slice
    BE construction or `_bellpack_unbatch` call. Handles arbitrary
    n_batch by flattening leading batch axes upfront.

    Note: we *flatten* the (B, dup) gather into separate bands rather
    than *reduce_sum* across them, because each band carries its own
    `in_col` and they're generally different — collapsing via sum would
    be mathematically wrong unless in_cols happened to match (which
    generally they don't)."""
    ep_k = updates.k
    B = len(orders)
    k_out = B * ep_k * dup
    n_batch = updates.n_batch

    # Flatten leading batch axes to a single axis of size B for both
    # data and any batched in_cols. n_batch=0 passes through unchanged.
    if n_batch == 0:
        data = updates.data  # (nrows[, ep_k])
    else:
        trailing = updates.data.shape[n_batch:]
        data = updates.data.reshape((B,) + trailing)  # (B, nrows[, ep_k])

    # Data: fancy-gather using stacked orders, then transpose+reshape
    # to flatten the (B, dup) shuffle into the band axis.
    if n_batch == 0:
        gathered = data[orders[0]]  # (K, dup[, ep_k])
        new_data = gathered if ep_k == 1 else gathered.reshape(K, k_out)
    else:
        order_stack = np.stack(orders, axis=0)  # (B, K, dup)
        batch_idx = jnp.arange(B)[:, None, None]
        gathered = data[batch_idx, order_stack]  # (B, K, dup[, ep_k])
        perm = (1, 0, 2) if ep_k == 1 else (1, 0, 2, 3)
        new_data = gathered.transpose(*perm).reshape(K, k_out)
    if k_out == 1:
        new_data = new_data.reshape(K)

    # Pre-flatten any batched in_cols. Shared 1D cols (n_batch independent)
    # stay 1D.
    flat_cols: list[np.ndarray] = []
    for col in updates.in_cols:
        col_np = col if isinstance(col, np.ndarray) else np.asarray(col)
        if n_batch > 0 and col_np.ndim > 1:
            trailing = col_np.shape[n_batch:]
            col_np = col_np.reshape((B,) + trailing)
        flat_cols.append(col_np)

    # in_cols: B * dup * ep_k bands. Iteration order (b, d, source-band)
    # matches the data band-flattening above.
    new_in_cols: list[ColArr] = []
    for b in range(B):
        src_per_d = orders[b]  # (K, dup)
        for d in range(dup):
            src = src_per_d[:, d]  # (K,)
            for col_np in flat_cols:
                gathered_col = (col_np[src] if col_np.ndim == 1
                                else col_np[b, src])
                new_in_cols.append(gathered_col.astype(np.intp))

    return BEllpack(
        start_row=start, end_row=start + K,
        in_cols=tuple(new_in_cols), data=new_data,
        out_size=out_size, in_size=updates.in_size,
        transposed=updates.transposed,
    )


def _be_scatter_remap_to_bcoo(ep, out_idx_flat, out_size):
    """Convert a single unbatched BE to BCOO and remap its OUT axis
    through `out_idx_flat`. Output BCOO shape is `(in_size, out_size)`
    for T=True (V at axis 0) and `(out_size, in_size)` for T=False
    (V at axis -1)."""
    bc = ep.to_bcoo()
    if ep.transposed:
        # to_bcoo() at T=True produces LOGICAL (V/in, struct/out) layout;
        # OUT is at index 1 of indices.
        new_out = out_idx_flat[bc.indices[:, 1]]
        new_indices = jnp.stack([bc.indices[:, 0], new_out], axis=1)
        return sparse.BCOO((bc.data, new_indices),
                           shape=(ep.in_size, out_size))
    # T=False: canonical (struct/out, in) layout; OUT is at index 0.
    new_out = out_idx_flat[bc.indices[:, 0]]
    new_indices = jnp.stack([new_out, bc.indices[:, 1]], axis=1)
    return sparse.BCOO((bc.data, new_indices),
                       shape=(out_size, ep.in_size))


@scatter_add_op.register(BEllpack)  # pyrefly: ignore [bad-argument-type]
def _(updates, *, n, operand, scatter_indices, **params):
    dnums = params["dimension_numbers"]
    uw, iw, sd = (dnums.update_window_dims,
                  dnums.inserted_window_dims,
                  dnums.scatter_dims_to_operand_dims)

    # Form detection — handler accepts:
    # - scatter_scalar (unbatched / vmap-shifted): scatter one value per
    #   scatter_indices entry. Operand is 1D or its V-batched (n, out_size).
    # - kept-window single-shot (unbatched / vmap-shifted): a single
    #   start index plus a kept window of size K. Mathematically a
    #   contiguous-range scatter_scalar — synthesise out_idx via
    #   `start + arange(K)`. Lowered from `arr.at[i:j].add(...)`.
    scatter_scalar_unbatched = (uw == () and iw == (0,) and sd == (0,))
    scatter_scalar_vmapped = (uw == (0,) and iw == (1,) and sd == (1,))
    kept_single_shot_unbatched = (uw == (0,) and iw == () and sd == (0,))
    kept_single_shot_vmapped = (uw == (0, 1) and iw == () and sd == (1,))

    handled = (scatter_scalar_unbatched or scatter_scalar_vmapped
               or kept_single_shot_unbatched or kept_single_shot_vmapped)
    if not handled:
        raise NotImplementedError(
            f"BE scatter-add: unhandled dnums {dnums}. "
            f"Aspirational targets: 2D point-scatter "
            f"(uw=(), iw=(0,1), sd=(0,1) — HADAMALS-class for BE updates), "
            f"multi-element kept-window scatter "
            f"(uw=(0,?), iw=(1,), sd=(1,) — `arr.at[idx].add(rows)` on 2D op), "
            f"double-vmapped scatter from nested vmap "
            f"(uw=(0,1), iw=(2,), sd=(2,) — would need batched-BCOO output). "
            f"See ellpack_indexing.py:scatter_add_op."
        )

    # Operand carries V at axis 0 only in the vmap-shifted forms;
    # out_size is the trailing axis there. In the unbatched forms
    # operand is 1D, so the leading axis is out_size.
    vmapped = scatter_scalar_vmapped or kept_single_shot_vmapped
    out_size = operand.shape[1] if vmapped else operand.shape[0]

    # Normalise concrete jax.Array → np.ndarray so the structural path
    # sees a static input. Tracers (DynamicJaxprTracer under jit
    # without ECF) stay as jax.Array and fall through to BCOO.
    if isinstance(scatter_indices, jax.Array) and not isinstance(
            scatter_indices, jax.core.Tracer):
        scatter_indices = np.asarray(scatter_indices)

    # Flatten any leading n_batch>1 axes of scatter_indices to a single
    # batch axis. Result has shape (*batch, K) for n_batch>=1 or (K,)
    # for n_batch=0.
    if updates.n_batch > 1:
        B = int(np.prod(updates.batch_shape))
        scatter_indices = scatter_indices.reshape(
            (B,) + scatter_indices.shape[updates.n_batch:])

    # Synthesise the output-position array. Operates on the full
    # `scatter_indices` (leading batch dims preserved):
    #   scatter_scalar:        result = idx[..., 0]                  → (*batch, K)
    #   kept-window single-shot: result = idx[..., 0, None] + arange(K) → (*batch, K)
    # `arange` mirrors the input library so np.ndarray inputs stay
    # np.ndarray (needed for the structural path's isinstance check).
    def out_idx_for(idx, k):
        if scatter_scalar_unbatched or scatter_scalar_vmapped:
            return idx[..., 0]
        arange = (np if isinstance(idx, np.ndarray) else jnp).arange(
            k, dtype=idx.dtype)
        return idx[..., 0, None] + arange

    batched_out_idx = out_idx_for(scatter_indices, updates.out_size)

    # ---- Structural BE path ------------------------------------------
    # When scatter_indices are statically inspectable and every slice
    # maps to the SAME contiguous output range `[start, start+K)` with
    # the SAME per-position multiplicity `dup`, the scatter is a
    # row-reshuffle (with band-widening for dup>1). Emit a single BE
    # with `k = B * updates.k * dup` and skip BCOO entirely.
    # `unique_hint` short-circuits the equal-mult check: `True` when
    # the eqn was emitted with `unique_indices=True` (e.g. user
    # `arr.at[perm].add(x, unique_indices=True)`), or when we
    # synthesised the indices ourselves via `start + arange(K)`
    # (kept-window single-shot).
    unique_hint = (
        params.get("unique_indices", False)
        or kept_single_shot_unbatched
        or kept_single_shot_vmapped
    )
    structural = _try_structural_be(
        updates, batched_out_idx, out_size, unique_hint=unique_hint)
    if structural is not None:
        return structural

    # ---- BCOO fallback -----------------------------------------------
    # Non-contiguous, unequal multiplicity, mismatched per-slice ranges,
    # or traced indices: unbatch and emit BCOO per slice + concat.
    # Output carries potential duplicate indices; densification
    # accumulates them.
    if updates.n_batch == 0:
        return _be_scatter_remap_to_bcoo(updates, batched_out_idx, out_size)
    slices = _bellpack_unbatch(updates)
    bcoo_pieces = [
        _be_scatter_remap_to_bcoo(ep, batched_out_idx[b], out_size)
        for b, ep in enumerate(slices)
    ]
    return _bcoo_concat(bcoo_pieces, shape=bcoo_pieces[0].shape)


def _try_structural_be(updates, batched_out_idx, out_size, *, unique_hint=False):
    """Return a single merged BE if the scatter pattern is contiguous
    with equal multiplicity across all slices. Else None (caller falls
    back to BCOO).

    `batched_out_idx` is the pre-computed per-row output-position array
    of shape `(*batch, K)` (1D `(K,)` for n_batch=0). Must be a static
    `np.ndarray` for the structural path to apply — anything else
    (tracer, jax.Array) falls back.

    Operates on `updates` directly — no unbatching. Supports any
    n_batch via `_be_merge_static`'s internal axis-flattening."""
    if not isinstance(batched_out_idx, np.ndarray):
        return None
    idx_np = batched_out_idx
    if idx_np.ndim == 1:
        # n_batch=0 case: wrap to (1, K) for uniform per-row iteration.
        idx_np = idx_np[None, :]
    infos: list[tuple[int, int, int, np.ndarray]] = []
    for b in range(idx_np.shape[0]):
        info = _detect_contiguous_equal_mult(idx_np[b], unique_hint=unique_hint)
        if info is None:
            return None
        infos.append(info)
    if len({i[:3] for i in infos}) != 1:
        return None
    start, K, dup, _ = infos[0]
    orders = tuple(info[3] for info in infos)
    return _be_merge_static(updates, orders, start, K, dup, out_size)
