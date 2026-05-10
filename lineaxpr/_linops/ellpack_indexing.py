"""BEllpack registrations for gather_op and scatter_add_op.

Extracted from _rules/indexing.py; singledispatch registrations extend the
base functions defined in _linops/base.py.
"""

from __future__ import annotations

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

    # Synthesise per-row output positions: scatter_scalar gathers from
    # scatter_indices; kept-window single-shot emits a contiguous range
    # `start + arange(K)` where K = updates.out_size. For the n_batch>=1
    # case, scatter_indices may itself carry a per-slice axis — handled
    # below per-slice. For the n_batch=0 case, scatter_indices is 1D
    # (or scalar-with-extra-axis) and we use the global flat form.
    def _out_idx_for_slice(idx_slice, k):
        """Per-slice scatter-position vector."""
        if scatter_scalar_unbatched or scatter_scalar_vmapped:
            return idx_slice[..., 0].reshape(-1)
        # kept-window single-shot: one start + arange(k).
        start = idx_slice.reshape(-1)[0]
        return start + jnp.arange(k, dtype=idx_slice.dtype)

    if updates.n_batch == 0:
        return _be_scatter_remap_to_bcoo(
            updates, _out_idx_for_slice(scatter_indices, updates.out_size),
            out_size)

    # n_batch >= 1: per-slice BCOO emit + concat. Replaces the prior
    # static-BE-pieces path (which used `_add_chain` for a structural BE
    # output) with a uniform BCOO concat. The static path required
    # contiguous-and-equal-multiplicity scatter indices per slice (a
    # narrow pattern) and the BE-output advantage hasn't proven decisive
    # in benchmarks; BCOO is simpler and covers all cases.
    slices = _bellpack_unbatch(updates)
    bcoo_pieces = [
        _be_scatter_remap_to_bcoo(
            ep, _out_idx_for_slice(scatter_indices[b_idx], ep.out_size),
            out_size)
        for b_idx, ep in enumerate(slices)
    ]
    return _bcoo_concat(
        bcoo_pieces,
        shape=bcoo_pieces[0].shape if bcoo_pieces
        else (out_size, updates.in_size),
    )
