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


def _detect_be_structure(idx_2d, *, unique_hint=False):
    """Check if every row of `idx_2d` (shape `(B, K)`) maps to the SAME
    contiguous range `[start, start + K_unique)` with the SAME
    multiplicity `dup` per position. Return `(start, K_unique, dup,
    order_stack)` where `order_stack[b, r, d]` is the source row in
    slice b contributing the d-th hit to output row `start + r`. Else
    return None.

    `unique_hint=True` skips the equal-mult check (dup=1 by hypothesis)
    and uses a vectorised min/max + argsort across all rows — valid
    when the caller knows indices are unique (eqn-level
    `unique_indices=True` or our synthesised `start + arange(K)`)."""
    if idx_2d.size == 0:
        return None
    if unique_hint:
        K = idx_2d.shape[1]
        mins = idx_2d.min(axis=1)
        maxs = idx_2d.max(axis=1)
        # Same start + same coverage range across all rows ⇒ structural.
        if not ((mins == mins[0]).all() and (maxs - mins + 1 == K).all()):
            return None
        order_stack = np.argsort(idx_2d, axis=1, kind="stable")[..., None]
        return int(mins[0]), K, 1, order_stack
    # General path: per-row np.unique. No batched equivalent.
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
    start, K_unique, dup, _ = rows[0]
    order_stack = np.stack([r[3] for r in rows], axis=0)
    return start, K_unique, dup, order_stack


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


# Dnums forms the BE scatter_add handler recognises. Each entry maps
# (uw, iw, sd) → (`kept_single`, `vmapped`). For unhandled forms we
# raise with the aspirational targets listed.
#
# T-flag invariant for vmapped forms: the dnums describe the dense
# view of `updates`. `uw=(0,)` or `(0, 1)` places V at axis 0 of the
# dense view, which corresponds to `updates.transposed=True` in BE
# (V-at-axis-0 convention). A T=False BE has V at axis -1 instead —
# inconsistent with vmap-shifted dnums. Asserted in the handler.
_BE_SCATTER_FORMS = {
    # scatter_scalar:        scatter one scalar per index position.
    ((),     (0,),    (0,)):    (False, False),  # unbatched
    ((0,),   (1,),    (1,)):    (False, True),   # vmap-shifted; T=True
    # kept-window single-shot: one start index + a kept window of size
    # K. `start + arange(K)` is the synthesised output range.
    ((0,),   (),      (0,)):    (True,  False),  # unbatched
    ((0, 1), (),      (1,)):    (True,  True),   # vmap-shifted; T=True
}


@scatter_add_op.register(BEllpack)  # pyrefly: ignore [bad-argument-type]
def _(updates, *, n, operand, scatter_indices, **params):
    dnums = params["dimension_numbers"]
    form = (dnums.update_window_dims,
            dnums.inserted_window_dims,
            dnums.scatter_dims_to_operand_dims)
    if form not in _BE_SCATTER_FORMS:
        raise NotImplementedError(
            f"BE scatter-add: unhandled dnums {dnums}. "
            f"Aspirational targets: 2D point-scatter "
            f"(uw=(), iw=(0,1), sd=(0,1) — HADAMALS-class for BE updates), "
            f"multi-element kept-window scatter "
            f"(uw=(0,?), iw=(1,), sd=(1,) — `arr.at[idx].add(rows)` on 2D op), "
            f"nested-vmap scatter (e.g. uw=(0,1) iw=(2,) sd=(2,) — the "
            f"parametric form generalises trivially but the semantics split "
            f"on `operand.ndim`: when operand carries the inner batch axis "
            f"(operand.ndim > len(sd) + (1 if T else 0)) each batch scatters "
            f"independently and the build must PRESERVE batch_shape in the "
            f"output BE; our current build collapses batches into bands, "
            f"only correct when operand has no extra batch axes). "
            f"See ellpack_indexing.py:scatter_add_op."
        )
    kept_single, vmapped = _BE_SCATTER_FORMS[form]

    # Vmap-shifted dnums require V at axis 0 of the dense view of
    # `updates` — i.e. T=True. T=False would put V at axis -1, which
    # the dnums don't describe. JAX's vmap canonicalises to T=True
    # before reaching scatter_add, but assert defensively so a future
    # upstream rule change that drops the flag surfaces here rather
    # than producing silently-wrong output.
    if vmapped and not updates.transposed:
        raise NotImplementedError(
            f"BE scatter-add (vmapped form) requires updates.transposed=True; "
            f"got T=False. dnums={dnums}. Upstream rule may have dropped the "
            f"flag — see CLAUDE.md memory `BE_T + BE_F is a code smell`."
        )

    # `out_size` is operand's primal axis. In vmap-shifted forms V sits
    # at axis 0 and out_size is the trailing axis; otherwise operand is
    # 1D and out_size is the (only) axis.
    out_size = operand.shape[1] if vmapped else operand.shape[0]

    # Anything that isn't a tracer is concrete (np.ndarray or concrete
    # jax.Array). Materialise to np.ndarray so the structural path's
    # np ops (unique, bincount, argsort) work uniformly. `np.asarray`
    # is a no-op on np.ndarray and a cheap host view on concrete
    # jax.Array (no-op on CPU).
    if not isinstance(scatter_indices, jax.core.Tracer):
        scatter_indices = np.asarray(scatter_indices)

    # Our form table only matches 0-1 V-layer dnums (`uw=(0,)` or
    # `uw=(0,1)`); nested-vmap dnums with more V layers raise NotImpl
    # above. Within those forms, updates.n_batch can be 0 (no scatter
    # batching) or 1 (one scatter-dim batch axis, e.g. _SYN_SCATTER_COMPACT_DUP
    # with B = perms.shape[0]). n_batch >= 2 would mean multiple
    # scatter-dim batch axes (plausible from e.g. 2D-perms-then-sum
    # patterns) and isn't observed in any current test or in the sweep.
    if updates.n_batch > 1:
        raise NotImplementedError(
            f"BE scatter-add with updates.n_batch={updates.n_batch} > 1 "
            f"not observed in practice. Build path supports it via flatten "
            f"if needed; restore by reshaping scatter_indices and updates "
            f"leading n_batch axes to a single batch of size "
            f"prod(batch_shape). See ellpack_indexing.py:scatter_add_op."
        )

    # Per-slice output-position array (*batch, K):
    #   scatter_scalar:           idx[..., 0]
    #   kept-window single-shot:  idx[..., 0, None] + arange(K)
    # `arange` mirrors the input library so np.ndarray inputs stay
    # np.ndarray (the structural path's isinstance gate).
    if kept_single:
        K = updates.out_size
        arange_lib = np if isinstance(scatter_indices, np.ndarray) else jnp
        batched_out_idx = (scatter_indices[..., 0, None]
                           + arange_lib.arange(K, dtype=scatter_indices.dtype))
    else:
        batched_out_idx = scatter_indices[..., 0]

    # ---- Structural BE path ------------------------------------------
    # Static, contiguous, equal-mult per slice → emit a single merged
    # BE. `unique_hint=True` short-circuits the equal-mult check when
    # indices are known unique (eqn-level flag, or synthesised by us).
    if isinstance(batched_out_idx, np.ndarray):
        idx_2d = (batched_out_idx if batched_out_idx.ndim == 2
                  else batched_out_idx[None, :])
        unique_hint = kept_single or params.get("unique_indices", False)
        detection = _detect_be_structure(idx_2d, unique_hint=unique_hint)
        if detection is not None:
            start, _K, _dup, order_stack = detection
            return _be_build_from_order_stack(
                updates, order_stack, start, out_size)

    # ---- BCOO fallback -----------------------------------------------
    # Non-contiguous / unequal-mult / disagreeing slices / traced
    # indices: emit BCOO per slice + concat. Output carries potential
    # duplicate indices; densification accumulates them.
    if updates.n_batch == 0:
        return _be_scatter_remap_to_bcoo(updates, batched_out_idx, out_size)
    slices = _bellpack_unbatch(updates)
    bcoo_pieces = [
        _be_scatter_remap_to_bcoo(ep, batched_out_idx[b], out_size)
        for b, ep in enumerate(slices)
    ]
    return _bcoo_concat(bcoo_pieces, shape=bcoo_pieces[0].shape)
