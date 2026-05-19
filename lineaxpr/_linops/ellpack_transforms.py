"""BEllpack registrations for reshape, broadcast_in_dim, reduce_sum, cumsum.

Extracted from _rules/unary.py; singledispatch registrations extend the
base functions defined in _linops/base.py.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import sparse

from .base import (
    broadcast_in_dim_op,
    reduce_sum_op,
    reshape_op,
)
from .dense import _bid_with_extra_batch
from .ellpack import BEllpack, _bellpack_unbatch, _is_static_col, ColArr


# ---------------------------------------------------------------------------
# reshape_op registrations
# ---------------------------------------------------------------------------

@reshape_op.register(BEllpack) # pyrefly: ignore [bad-argument-type]
def _(op, *, n, **params):
    # T=True unbatched → batched: `(in, total) → (in, *new_batch, out)`
    # where `total == prod(new_batch) * out`. Inverts the unbatching
    # reshape below (LUKSAN11LS: `BE_T(100, 198) k=2 → (100, 99, 2)`).
    if (op.transposed and op.n_batch == 0
            and op.start_row == 0 and op.end_row == op.out_size):
        full_new = tuple(int(s) for s in params["new_sizes"])
        if (len(full_new) >= 3
                and full_new[0] == op.in_size
                and int(np.prod(full_new[1:])) == op.out_size):
            new_batch = full_new[1:-1]
            new_out = full_new[-1]
            target_data_shape = new_batch + (new_out,)
            # Scalar-layout data (0-d) is invariant under any structural
            # reshape — the value covers every `(b, r, band)` slot in
            # the output BE just as it did in the input.
            if op.data.ndim == 0:
                new_values = op.data
            else:
                new_values = op.data_broadcast.reshape(target_data_shape + (op.k,))
            new_in_cols: list[ColArr] = []
            for c in op.in_cols:
                if isinstance(c, np.ndarray):
                    new_in_cols.append(c.reshape(target_data_shape))
                elif isinstance(c, slice):
                    rs = np.arange(
                        c.start or 0, c.stop or op.nrows, c.step or 1)
                    new_in_cols.append(rs.reshape(target_data_shape))
                else:
                    new_in_cols.append(jnp.asarray(c).reshape(
                        target_data_shape))
            return BEllpack(
                start_row=0, end_row=new_out,
                in_cols=tuple(new_in_cols), data=new_values,
                out_size=new_out, in_size=op.in_size,
                batch_shape=new_batch, transposed=True,
            )
    # T=True (V-at-0): `params["new_sizes"]` is the full V-augmented
    # target shape WITH V at axis 0 (no walk-frame strip). Flatten
    # `*batch, out_size → new out_size` while keeping in_size at axis 0.
    if op.transposed and op.n_batch >= 1:
        full_new = tuple(int(s) for s in params["new_sizes"])
        # Expected output of an unbatching reshape: (in_size, total) where
        # total = prod(batch) * out_size.
        if (len(full_new) == 2
                and full_new[0] == op.in_size
                and full_new[1] == int(np.prod(op.batch_shape)) * op.out_size):
            total = full_new[1]
            nrows = total
            if op.data.ndim == 0:
                new_values = op.data
            else:
                new_values = op.data_broadcast.reshape(nrows, op.k)
            new_in_cols: list[ColArr] = []
            for c in op.in_cols:
                if isinstance(c, np.ndarray):
                    if c.ndim == 1:
                        # 1D shared cols — broadcast across batch first,
                        # then reshape.
                        c_full = np.broadcast_to(
                            c, op.batch_shape + (op.nrows,))
                        new_in_cols.append(c_full.reshape(nrows))
                    else:
                        new_in_cols.append(c.reshape(nrows))
                elif isinstance(c, slice):
                    rs = np.arange(
                        c.start or 0, c.stop or op.nrows, c.step or 1)
                    c_full = np.broadcast_to(
                        rs, op.batch_shape + (op.nrows,))
                    new_in_cols.append(c_full.reshape(nrows))
                else:
                    ca = jnp.asarray(c)
                    if ca.ndim == 1:
                        ca = jnp.broadcast_to(
                            ca, op.batch_shape + (op.nrows,))
                    new_in_cols.append(ca.reshape(nrows))
            return BEllpack(
                start_row=0, end_row=nrows,
                in_cols=tuple(new_in_cols), data=new_values,
                out_size=nrows, in_size=op.in_size,
                transposed=True,
            )
    # Walk-frame new_sizes has n at -1; structural shape is the prefix.
    new_sizes = params["new_sizes"][:-1]

    # Pass-through: unbatched BCOO already the target shape.
    # (handled separately via BCOO base; this path won't fire for BEllpack)

    # Batched BEllpack → unbatched BEllpack: flatten leading (batch + out).
    if (op.n_batch >= 1
            and len(new_sizes) == 1
            and int(np.prod(op.batch_shape)) * op.out_size == int(new_sizes[0])):
        prod_b = int(np.prod(op.batch_shape))
        total = prod_b * op.out_size
        if op.data.ndim == 0:
            new_values = op.data
        else:
            new_values = op.data_broadcast.reshape(total, op.k)
        new_in_cols: list[ColArr] = []
        for c in op.in_cols:
            if isinstance(c, slice):
                rs = np.arange(c.start or 0, c.stop or op.nrows, c.step or 1)
                c_full = np.broadcast_to(rs, op.batch_shape + (op.nrows,))
                new_in_cols.append(c_full.reshape(total))
            elif isinstance(c, np.ndarray):
                if c.ndim == 1:
                    c_full = np.broadcast_to(c, op.batch_shape + (op.nrows,))
                    new_in_cols.append(c_full.reshape(total))
                else:
                    new_in_cols.append(c.reshape(total))
            else:
                ca = jnp.asarray(c)
                if ca.ndim == 1:
                    ca = jnp.broadcast_to(ca, op.batch_shape + (op.nrows,))
                # pyrefly: ignore [bad-argument-type]
                new_in_cols.append(ca.reshape(total))
        return BEllpack(
            start_row=0, end_row=total,
            in_cols=tuple(new_in_cols), data=new_values,
            out_size=total, in_size=op.in_size,
        )

    # Unbatched BEllpack (N,) → (A, B): unflatten into batched BE.
    if (op.n_batch == 0
            and len(new_sizes) == 2
            and int(new_sizes[0]) * int(new_sizes[1]) == op.out_size
            and int(new_sizes[1]) > 1
            and op.start_row == 0 and op.end_row == op.out_size):
        A = int(new_sizes[0])
        B_out = int(new_sizes[1])
        new_batch = (A,)
        if op.data.ndim == 0:
            new_values = op.data
        else:
            new_values = op.data_broadcast.reshape(A, B_out, op.k)
        new_in_cols: list[ColArr] = []
        for c in op.in_cols:
            if isinstance(c, slice):
                rs = np.arange(c.start or 0, c.stop or op.nrows, c.step or 1)
                new_in_cols.append(rs.reshape(A, B_out))
            elif isinstance(c, np.ndarray):
                new_in_cols.append(c.reshape(A, B_out))
            else:
                # pyrefly: ignore [bad-argument-type]
                new_in_cols.append(jnp.asarray(c).reshape(A, B_out))
        return BEllpack(
            start_row=0, end_row=B_out,
            in_cols=tuple(new_in_cols), data=new_values,
            out_size=B_out, in_size=op.in_size,
            batch_shape=new_batch,
        )

    # Leading-singleton reshape: (N,) → (1, ..., 1, N).
    if (op.n_batch == 0
            and len(new_sizes) >= 2
            and new_sizes[-1] == op.out_size
            and all(s == 1 for s in new_sizes[:-1])
            and op.start_row == 0 and op.end_row == op.out_size):
        new_batch = tuple(new_sizes[:-1])
        prefix = (1,) * len(new_batch)
        if op.data.ndim == 0:
            new_values = op.data
        else:
            new_values = op.data_broadcast.reshape(prefix + (op.nrows, op.k))
        new_in_cols: list[ColArr] = []
        for c in op.in_cols:
            if isinstance(c, np.ndarray):
                if c.ndim == 1:
                    # pyrefly: ignore [bad-argument-type]
                    new_in_cols.append(c)
                else:
                    # pyrefly: ignore [bad-argument-type]
                    new_in_cols.append(c.reshape(prefix + c.shape))
            else:
                ca = jnp.asarray(c)
                if ca.ndim == 1:
                    # pyrefly: ignore [bad-argument-type]
                    new_in_cols.append(ca)
                else:
                    # pyrefly: ignore [bad-argument-type]
                    new_in_cols.append(ca.reshape(prefix + ca.shape))
        return BEllpack(
            start_row=op.start_row, end_row=op.end_row,
            in_cols=tuple(new_in_cols), data=new_values,
            out_size=op.out_size, in_size=op.in_size,
            batch_shape=new_batch,
        )

    # Singleton-axis-insert: (N,) → (N, 1, ..., 1).
    if (op.n_batch == 0
            and len(new_sizes) >= 2
            and new_sizes[0] == op.out_size
            and all(s == 1 for s in new_sizes[1:])
            and op.start_row == 0 and op.end_row == op.out_size):
        new_batch = tuple(new_sizes[:-1])
        if op.data.ndim == 0:
            new_values = op.data
        else:
            new_values = op.data_broadcast.reshape(new_batch + (1, op.k))
        new_in_cols: list[ColArr] = []
        for c in op.in_cols:
            if isinstance(c, np.ndarray):
                # pyrefly: ignore [bad-argument-type]
                new_in_cols.append(c.reshape(new_batch + (1,) + c.shape[1:]))
            else:
                # pyrefly: ignore [bad-argument-type]
                new_in_cols.append(jnp.asarray(c).reshape(
                    new_batch + (1,) + c.shape[1:]))
        return BEllpack(
            start_row=0, end_row=1,
            in_cols=tuple(new_in_cols), data=new_values,
            out_size=1, in_size=op.in_size,
            batch_shape=new_batch,
        )

    # Dense fallback.
    return lax.reshape(op.todense(), params["new_sizes"],
                       dimensions=params.get("dimensions"),
                       out_sharding=params.get("sharding"))


# BCOO batched → flat reshape registration.
@reshape_op.register(sparse.BCOO)
def _(op, *, n, **params):
    full_sizes = tuple(params["new_sizes"])
    new_sizes = full_sizes[:-1]

    # Pass-through: already the target shape.
    if (op.n_batch == 0
            and len(new_sizes) == 1
            and op.shape == (int(new_sizes[0]), op.shape[-1])):
        return op

    # General-purpose path via `sparse.bcoo_reshape`. Try with the
    # full `new_sizes` first (V-at-0 BCOOs and V-at-last BCOOs both
    # ship with the V dim already in `new_sizes`), then fall back to
    # the legacy walk-frame stripped form. Wrapped in try/except
    # because `bcoo_reshape` raises on permutations that mix batch
    # with sparse axes.
    for candidate in (full_sizes, new_sizes):
        if op.shape == candidate:
            return op
        try:
            res = sparse.bcoo_reshape(op, new_sizes=candidate)
            if res.shape == candidate:
                return res
        except (NotImplementedError, ValueError):
            pass

    # Flatten batched BCOO's leading (batch + out) axes.
    if (op.n_batch >= 1
            and len(new_sizes) == 1
            and int(np.prod(op.shape[:-1])) == int(new_sizes[0])):
        nb = op.n_batch
        old_out = op.shape[nb]
        in_size = op.shape[-1]
        batch_total = int(np.prod(op.shape[:nb]))
        nse_per_batch = op.data.shape[nb]
        flat_data = op.data.reshape(batch_total, nse_per_batch)
        flat_indices = op.indices.reshape(batch_total, nse_per_batch, 2)
        offsets = jnp.arange(batch_total, dtype=flat_indices.dtype) * old_out
        new_rows = flat_indices[..., 0] + offsets[:, None]
        new_cols = flat_indices[..., 1]
        new_indices = jnp.stack(
            [new_rows.reshape(-1), new_cols.reshape(-1)], axis=1,
        )
        return sparse.BCOO(
            (flat_data.reshape(-1), new_indices),
            shape=(int(new_sizes[0]), in_size),
        )

    return lax.reshape(op.todense(), params["new_sizes"],
                       dimensions=params.get("dimensions"),
                       out_sharding=params.get("sharding"))


# ---------------------------------------------------------------------------
# broadcast_in_dim_op registrations
# ---------------------------------------------------------------------------

@broadcast_in_dim_op.register(BEllpack) # pyrefly: ignore [bad-argument-type]
def _(op, *, n, **params):
    # Post-no-op-squeeze 1-row BE (transposed=True, out_size=1) carries
    # logical-1D semantics in 2D form. The rewritten jaxpr's
    # broadcast_in_dim params describe a 1D operand input (the squeezed
    # form), but our BE has shape (in, 1).
    full_bd = tuple(params["broadcast_dimensions"])
    full_shape = tuple(params["shape"])
    # Identity-bd branch: source rank == target rank, source dimensions
    # map to themselves (`bd == range(ndim)`), and target only differs
    # from source on size-1 axes that get expanded. Covers programmatic
    # "tile" calls from rule preprocessing (e.g. `_add_rule`'s BE_T
    # (n,1) → BE_T (n,n) preprocessing). Also catches the no-op case
    # where source already matches target.
    if (tuple(full_bd) == tuple(range(len(op.shape)))
            and len(full_shape) == len(op.shape)
            and all(t == s or s == 1 for s, t in zip(op.shape, full_shape))):
        if tuple(full_shape) == tuple(op.shape):
            return op  # identity broadcast
        if op.is_singleton_row():
            # The size-1 axis is the out axis (per is_singleton_row).
            # Target's corresponding axis carries N. Tile preserves flag.
            out_axis = 1 if op.transposed else 0
            N = int(full_shape[out_axis])
            return op if N == 1 else op.tile_singleton_row(N)
    if (op.transposed and op.is_singleton_row()
            and len(full_bd) == 1 and full_bd[0] == 0
            and len(full_shape) == 2 and full_shape[0] == op.in_size):
        # Output shape (in_size, N) with bd=(0,) means: tile the
        # 1D-semantic row vector to N rows. Delegate to the structural
        # `tile_singleton_row` method (which preserves the transposed
        # flag and handles the N==1 no-op).
        N = int(full_shape[1])
        return op if N == 1 else op.tile_singleton_row(N)
    # transposed=True BE with broadcast that only adds trailing
    # size-1 axes (LUKSAN-class): emit a batched BE_T whose new
    # `batch_shape` absorbs the original out_size and the trailing
    # ones absorb the new singletons. Keeps everything as BE so
    # downstream `concat / reshape / split / reduce_sum` rules walk
    # via the BE-structural paths (band dedup) instead of the BCOO
    # paths (which accumulate sentinel entries).
    if (op.transposed
            and op.n_batch == 0
            and tuple(full_bd) == tuple(range(len(op.shape)))
            and full_shape[:len(op.shape)] == tuple(op.shape)
            and all(s == 1 for s in full_shape[len(op.shape):])):
        # Original 2D BE_T: shape (in_size, out_size). Goal: 3D shape
        # (in_size, out_size, 1), interpreted as
        # `batch=(out_size,), in=in_size, out=1`.
        n_extra = len(full_shape) - 2
        new_batch = (op.out_size,) + (1,) * (n_extra - 1)
        if op.data.ndim == 0:
            new_data = op.data
        else:
            new_data = op.data_broadcast.reshape(
                op.out_size, *([1] * n_extra), op.k)
        new_in_cols = []
        for c in op.in_cols:
            if isinstance(c, np.ndarray):
                new_in_cols.append(
                    c.reshape((op.out_size,) + (1,) * (n_extra - 1) + (1,))
                )
            else:
                new_in_cols.append(jnp.asarray(c).reshape(
                    (op.out_size,) + (1,) * (n_extra - 1) + (1,)
                ))
        return BEllpack(
            start_row=0, end_row=1,
            in_cols=tuple(new_in_cols), data=new_data,
            out_size=1, in_size=op.in_size,
            batch_shape=new_batch, transposed=True,
        )
    # Inside-vmap (transposed=True): V is at axis 0 in the jaxpr-frame
    # operand (externally), but BE's batch-at-front structure can't
    # natively represent V-at-front for rank > 2 outputs. Densify via
    # op.todense() (which puts V at 0 for transposed 2D BE) and use
    # lax.broadcast_in_dim — params apply unchanged. Only arises in
    # 1D→ND primal cases (the bcast+prim grid); sif2jax stays 2D and
    # falls through to the structural branches below with transposed=False.
    if op.transposed:
        # Insert a new size>1 batch axis between the V (axis 0) and
        # OUT (last) axes of an unbatched T=True BE: shape (in, out)
        # → (in, B, out) with bd=(0, 2). Structurally equivalent to
        # batched T=True BE with batch=(B,) and the same in_cols /
        # data broadcast across the batch. Triggered by the
        # `_SYN_SCATTER_COMPACT_DUP`-class chain
        # `gather → BE_T → reduce_sum → ... → broadcast_in_dim → scatter`.
        # Insert a new size>1 batch axis between the V (axis 0) and
        # OUT (last) axes of an unbatched T=True BE: shape (in, out)
        # → (in, B, out) with bd=(0, 2). Structurally equivalent to
        # batched T=True BE with batch=(B,) and the same in_cols /
        # data broadcast across the batch. Triggered by the
        # `_SYN_SCATTER_COMPACT_DUP`-class chain
        # `gather → BE_T → reduce_sum → ... → broadcast_in_dim → scatter`.
        # Size-1 placeholder middle dims (LUKSAN16LS / SPARSINE-class:
        # `(in, 1, ..., 1, out)`) need different downstream handling
        # — turning those into a batched BE_T breaks subsequent muls
        # that broadcast against the size-1 dims. Densify those
        # patterns instead via the fallback below.
        full_shape_t = tuple(params["shape"])
        full_bd_t = tuple(params["broadcast_dimensions"])
        if (op.n_batch == 0
                and len(full_shape_t) == 3
                and len(full_bd_t) == 2
                and full_bd_t[0] == 0
                and full_bd_t[1] == 2
                and full_shape_t[0] == op.shape[0]
                and full_shape_t[-1] == op.shape[1]
                and full_shape_t[1] > 1):
            new_batch = (int(full_shape_t[1]),)
            if op.data.ndim == 0:
                new_data = op.data  # scalar — invariant under new batch axis
            else:
                # Prepend a singleton batch axis without materialising;
                # data_broadcast will lazy-expand the size-1 axis to B at
                # consumer sites. Preserves whatever compressed layout
                # (full/rows_equal/cols_equal) op.data already carries.
                new_data = op.data.reshape((1,) + op.data.shape)
            new_in_cols: list[ColArr] = []
            for c in op.in_cols:
                # Keep 1D cols 1D (shared across batch) per BE convention.
                if isinstance(c, np.ndarray) and c.ndim == 1:
                    new_in_cols.append(c)
                elif isinstance(c, np.ndarray):
                    new_in_cols.append(np.broadcast_to(c, new_batch + c.shape).copy())
                else:
                    c_arr = jnp.asarray(c)
                    if c_arr.ndim == 1:
                        new_in_cols.append(c_arr)
                    else:
                        new_in_cols.append(jnp.broadcast_to(c_arr,
                                                           new_batch + c_arr.shape))
            return BEllpack(
                start_row=op.start_row, end_row=op.end_row,
                in_cols=tuple(new_in_cols), data=new_data,
                out_size=op.out_size, in_size=op.in_size,
                batch_shape=new_batch, transposed=True,
            )
        # Trailing tile pattern: `BE_T(in, out)` → `(in, out, B)` with
        # `bd=(0, 1)`. The new trailing dim is a tile (size B>=1) —
        # each (V, OUT) entry replicated B times. Emit a batched
        # T=True BE that re-labels the original out as a batch and
        # the new trailing dim as the new out: shape
        # `(in, *batch, out)` = `(in, orig_out, B)`. The data and
        # in_cols are broadcast across the new out axis. Triggered by
        # YATP1LS-class chains: `gather/slice/transpose → BE_T(in, k)
        # → broadcast_in_dim` where `bd[1]=1, len(shape)=3,
        # shape[1]==op.shape[1]`.
        if (op.n_batch == 0
                and len(full_shape_t) == 3
                and len(full_bd_t) == 2
                and full_bd_t[0] == 0
                and full_bd_t[1] == 1
                and full_shape_t[0] == op.shape[0]
                and full_shape_t[1] == op.shape[1]):
            B = int(full_shape_t[2])
            new_batch = (int(op.shape[1]),)  # original out becomes batch
            if op.data.ndim == 0:
                new_data = op.data  # scalar — tile is a data no-op
            else:
                # Insert a singleton axis between out (now batch) and k
                # without materialising the B-tile; data_broadcast will
                # lazy-expand `(out, 1, k)` → `(out, B, k)` at consumers.
                new_data = jnp.expand_dims(op.data, axis=-2)
            new_in_cols: list[ColArr] = []
            for c in op.in_cols:
                if isinstance(c, np.ndarray):
                    expanded_c = c.reshape(c.shape + (1,))
                    new_in_cols.append(np.broadcast_to(
                        expanded_c, c.shape + (B,)).copy())
                else:
                    c_arr = jnp.asarray(c)
                    expanded_c = c_arr.reshape(c_arr.shape + (1,))
                    new_in_cols.append(jnp.broadcast_to(
                        expanded_c, c_arr.shape + (B,)))
            return BEllpack(
                start_row=0, end_row=B,
                in_cols=tuple(new_in_cols), data=new_data,
                out_size=B, in_size=op.in_size,
                batch_shape=new_batch, transposed=True,
            )
        # Expand size-1 batch axes of an already-batched BE_T to the
        # target shape, keeping the BE structural. Triggered by
        # promote-driven shape broadcasts in `_add_rule` when one
        # operand has batch=(1,) and another has batch=(N,). Without
        # this path, the bid falls through to the
        # `op.todense() + lax.broadcast_in_dim` final fallback and
        # densifies the chain (DMN15103LS-class hessians lose the BE
        # propagation through the squared-residual term).
        if (op.n_batch >= 1
                and tuple(full_bd_t) == tuple(range(len(op.shape)))
                and len(full_shape_t) == len(op.shape)
                and full_shape_t[0] == op.in_size
                and full_shape_t[-1] == op.out_size):
            new_batch_list = []
            compat = True
            for i in range(op.n_batch):
                op_b = op.batch_shape[i]
                tgt_b = int(full_shape_t[1 + i])
                if op_b == tgt_b:
                    new_batch_list.append(op_b)
                elif op_b == 1:
                    new_batch_list.append(tgt_b)
                else:
                    compat = False
                    break
            if compat and tuple(new_batch_list) != op.batch_shape:
                new_batch = tuple(new_batch_list)
                # Keep op.data unchanged — its size-1 batch axis lazy-
                # expands to the target size via BE.data_broadcast at
                # consumer sites. Same trick as the prepend-batch path
                # above. For cols: 1D cols stay shared across batch;
                # batched cols broadcast.
                new_data = op.data
                new_in_cols: list[ColArr] = []
                for c in op.in_cols:
                    if isinstance(c, slice):
                        new_in_cols.append(c)  # pyrefly: ignore [bad-argument-type]
                    elif isinstance(c, np.ndarray):
                        if c.ndim == 1:
                            new_in_cols.append(c)
                        elif c.shape[:op.n_batch] == op.batch_shape:
                            new_in_cols.append(np.broadcast_to(
                                c, new_batch + c.shape[op.n_batch:]).copy())
                        else:
                            compat = False
                            break
                    else:
                        c_arr = jnp.asarray(c)
                        if c_arr.ndim == 1:
                            new_in_cols.append(c_arr)
                        else:
                            new_in_cols.append(jnp.broadcast_to(
                                c_arr, new_batch + c_arr.shape[op.n_batch:]))
                if compat:
                    return BEllpack(
                        start_row=op.start_row, end_row=op.end_row,
                        in_cols=tuple(new_in_cols), data=new_data,
                        out_size=op.out_size, in_size=op.in_size,
                        batch_shape=new_batch, transposed=True,
                    )
        # Prepend leading batch axes to an already-batched BE_T (V-at-0
        # analogue of main's "Prepend leading batch axes" path). Used by
        # LUKSAN16LS step 22: BE_T(in=V, batch=(4,), out=49) bid'd to
        # `(V, 3, 4, 49)` with `bd=(0, 2, 3)` — V stays at 0, the existing
        # batch+out shift right by `n_prepend`, new prepend axes occupy
        # positions 1..n_prepend.
        input_rank = op.n_batch + 2  # V + batch + out for T=True
        if (input_rank >= 2
                and len(full_bd_t) == input_rank
                and len(full_shape_t) > input_rank
                and full_bd_t[0] == 0
                and full_bd_t[1:] == tuple(
                    range(len(full_shape_t) - (input_rank - 1),
                          len(full_shape_t)))
                and full_shape_t[0] == op.in_size
                and full_shape_t[-1] == op.out_size):
            n_prepend = len(full_shape_t) - input_rank
            prepend = tuple(int(s) for s in full_shape_t[1:1 + n_prepend])
            new_batch = prepend + op.batch_shape
            if op.data.ndim == 0:
                new_data = op.data  # scalar — invariant under prepended batches
            else:
                # Prepend `len(prepend)` size-1 axes without materialising;
                # data_broadcast lazy-expands at consumers.
                new_data = op.data.reshape(
                    (1,) * len(prepend) + op.data.shape)
            new_in_cols: list[ColArr] = []
            for c in op.in_cols:
                if isinstance(c, slice):
                    new_in_cols.append(c)  # pyrefly: ignore [bad-argument-type]
                elif isinstance(c, np.ndarray):
                    if c.ndim == 1:
                        new_in_cols.append(c)  # 1D shared across batch
                    else:
                        new_in_cols.append(
                            np.broadcast_to(c, prepend + c.shape).copy())
                else:
                    c_arr = jnp.asarray(c)
                    if c_arr.ndim == 1:
                        new_in_cols.append(c_arr)
                    else:
                        new_in_cols.append(
                            jnp.broadcast_to(c_arr, prepend + c_arr.shape))
            return BEllpack(
                start_row=op.start_row, end_row=op.end_row,
                in_cols=tuple(new_in_cols), data=new_data,
                out_size=op.out_size, in_size=op.in_size,
                batch_shape=new_batch, transposed=True,
            )
        # Multi-axis size-1 placeholder middle-dims pattern (LUKSAN16LS-class):
        # `BE_T(in, out) → (in, 1, ..., 1, out)` with `bd=(0, ndim-1)`.
        # This is the V-at-0 analogue of the historical "trailing-singleton"
        # path (commit 0123250) for the user's pre-vmap `bid(vec → (1,..,1,k))`
        # pattern. Emit a batched T=True BE with `batch_shape=(1,...,1)` so
        # subsequent muls broadcast the size-1 placeholders against closures
        # of larger size and the chain stays structural.
        # Keep 1D cols as 1D (shared across batch) — this is the load-bearing
        # invariant for downstream `reduce_sum` partial-batch-reduction safe
        # check, which skips 1D cols (`c.ndim == 1: continue`) and so allows
        # the structural reduction over batch axes after `mul`s have expanded
        # the values' batch_shape but left cols 1D.
        if (op.n_batch == 0
                and len(full_shape_t) >= 4
                and len(full_bd_t) == 2
                and full_bd_t[0] == 0
                and full_bd_t[1] == len(full_shape_t) - 1
                and full_shape_t[0] == op.shape[0]
                and full_shape_t[-1] == op.shape[1]
                and all(s == 1 for s in full_shape_t[1:-1])):
            new_batch = tuple(int(s) for s in full_shape_t[1:-1])  # all 1s
            n_new = len(new_batch)
            # Scalar data is already invariant under added size-1 batch
            # axes — no expand_dims chain needed.
            if op.data.ndim == 0:
                new_data = op.data
            else:
                new_data = op.data_broadcast
                for _ in range(n_new):
                    new_data = jnp.expand_dims(new_data, axis=0)
            new_in_cols: list[ColArr] = []
            for c in op.in_cols:
                # Leave 1D cols 1D (shared across batch). Multi-D / traced
                # cols get the size-1 axes prepended.
                if isinstance(c, np.ndarray):
                    if c.ndim == 1:
                        new_in_cols.append(c)
                    else:
                        c_b = c
                        for _ in range(n_new):
                            c_b = np.expand_dims(c_b, 0)
                        new_in_cols.append(c_b)
                elif isinstance(c, slice):
                    new_in_cols.append(c)  # pyrefly: ignore [bad-argument-type]
                else:
                    c_arr = jnp.asarray(c)
                    if c_arr.ndim == 1:
                        new_in_cols.append(c_arr)
                    else:
                        for _ in range(n_new):
                            c_arr = jnp.expand_dims(c_arr, 0)
                        new_in_cols.append(c_arr)
            return BEllpack(
                start_row=op.start_row, end_row=op.end_row,
                in_cols=tuple(new_in_cols), data=new_data,
                out_size=op.out_size, in_size=op.in_size,
                batch_shape=new_batch, transposed=True,
            )
        return lax.broadcast_in_dim(
            op.todense(),
            tuple(params["shape"]),
            tuple(params["broadcast_dimensions"]),
        )

    # Inside-vmap untransposed row-vector BE (out_size=1): the strip
    # below assumes V at output axis -1, but row-vector chains routed
    # through transpose+squeeze+mul end up here with V at output axis
    # bd[0] != ndim_out - 1 (e.g. arrowhead's `bcast(q:(3,), bd=(0,),
    # shape=(3,1))` where V stays at axis 0). The strip then mis-tiles
    # the singleton primal axis. Sticking plaster: densify and use
    # direct lax.broadcast_in_dim. Loses any sparsity we'd have
    # recovered structurally, but fixes the wrong-shape output.
    full_bd = tuple(params["broadcast_dimensions"])
    full_shape = tuple(params["shape"])
    # Inside-vmap row-vector pattern (e.g. arrowhead's
    # `bcast(q:(3,), bd=(0,), shape=(3,1))`): jaxpr-frame input is 1D
    # (V only — the row vector's scalar primal output collapses to no
    # axis in jaxpr) and bd[0] != ndim_out - 1 means V is NOT at the
    # output's trailing axis. The `[:-1]` strip below would remove the
    # wrong slot (the new singleton primal axis instead of V's slot)
    # and the structural branches would mis-tile. Sticking plaster:
    # densify and let lax.broadcast_in_dim handle it.
    if (op.is_singleton_row()
            and len(full_bd) == 1
            and full_bd[0] != len(full_shape) - 1):
        # Inside-vmap row-vector BE viewed as 1D under jaxpr-frame:
        # the BE's `(1, in_size)` shape represents a sparse vector of
        # length `in_size`, and the bcast spreads it across an output
        # whose `bd[0]` axis takes that vector's values. Structurally:
        # build a BCOO of the output shape with one entry per non-
        # sentinel band, placed at `axis=bd[0]` and zero on every
        # other axis. Static cols → static indices (no sentinel
        # contamination); traced cols fall through to dense.
        if all(isinstance(c, np.ndarray) and c.ndim == 1 and c.shape[0] == 1
               for c in op.in_cols):
            # k bands × 1 row → at most k nonzeros
            cols_concat = np.concatenate(
                [c.reshape(1) for c in op.in_cols]
            )
            valid_idx = np.where(cols_concat >= 0)[0]
            valid_cols = cols_concat[valid_idx]
            # `op.data_broadcast` is traced under jit. `valid_idx` is static, so
            # gather via integer indexing rather than boolean indexing.
            vals_concat = jnp.asarray(op.data_broadcast).reshape(-1)
            valid_vals = vals_concat[jnp.asarray(valid_idx)]
            ndim = len(full_shape)
            ax = int(full_bd[0])
            indices = np.zeros((valid_idx.shape[0], ndim), np.intp)
            indices[:, ax] = valid_cols
            return sparse.BCOO(
                (valid_vals, jnp.asarray(indices)), shape=full_shape,
            )
        return lax.broadcast_in_dim(
            op.todense().squeeze(axis=0), full_shape, full_bd
        )

    # Walk-frame (transposed=False): shape ends in n, bd ends in n's
    # mapping. Strip both for the spatial-only structural checks below.
    shape = full_shape[:-1]
    broadcast_dimensions = full_bd[:-1]

    # Linear form (aval ()) broadcast to shape (1,): pass through BE row-vector.
    if (broadcast_dimensions == () and tuple(shape) == (1,)
            and op.is_singleton_row()):
        return op

    # Tile 1-row BEllpack to N-row vector via empty broadcast_dimensions.
    # Output convention: transposed=False (V at the trailing axis after
    # the rule appends V). For a BE_T input the data is the same — we
    # flip the flag so the result's primal axes match the rule contract.
    if (op.is_singleton_row()
            and broadcast_dimensions == () and len(shape) == 1):
        from .base import replace_slots
        N = int(shape[0])
        tiled = op.tile_singleton_row(N)
        return tiled if not tiled.transposed else replace_slots(tiled, transposed=False)

    # Fallback normalisation: BEllpack row-vector (aval ()) with non-trivial bd.
    if op.is_singleton_row() and broadcast_dimensions == ():
        op_dense = op.todense()[0]
        expected_ndim = len(broadcast_dimensions) + 1
        while op_dense.ndim > expected_ndim and op_dense.shape[0] == 1:
            op_dense = op_dense[0]
        out_dims = tuple(broadcast_dimensions) + (len(shape),)
        return lax.broadcast_in_dim(op_dense, tuple(shape) + (n,), out_dims)

    # Unbatched BE: append broadcast dimensions as new batch axes.
    if (op.n_batch == 0
            and len(broadcast_dimensions) == 1
            and broadcast_dimensions[0] == len(shape) - 1
            and shape[-1] == op.out_size):
        new_batch = tuple(shape[:-1])
        # Scalar-layout (0-d) data covers every (b, r, band) entry by
        # construction — prepending batch axes is a data no-op. Other
        # layouts need the explicit broadcast so consumers that read
        # data via `data_broadcast` see the correct per-batch view.
        if op.data.ndim == 0:
            new_values = op.data
        else:
            # Prepend `len(new_batch)` size-1 axes without materialising;
            # data_broadcast lazy-expands to `new_batch + ...` at consumers.
            new_values = op.data.reshape(
                (1,) * len(new_batch) + op.data.shape)
        return BEllpack(
            start_row=op.start_row, end_row=op.end_row,
            in_cols=op.in_cols, data=new_values,
            out_size=op.out_size, in_size=op.in_size,
            batch_shape=new_batch,
        )

    # Prepend leading batch axes to an already-batched BE.
    input_rank = op.n_batch + 1
    if (len(broadcast_dimensions) == input_rank
            and len(shape) > input_rank
            and broadcast_dimensions == tuple(
                range(len(shape) - input_rank, len(shape)))
            and shape[-1] == op.out_size):
        prepend = tuple(shape[:len(shape) - input_rank])
        new_batch = prepend + op.batch_shape
        if op.data.ndim == 0:
            new_values = op.data
        else:
            # Prepend `len(prepend)` size-1 axes without materialising;
            # data_broadcast lazy-expands at consumers.
            new_values = op.data.reshape(
                (1,) * len(prepend) + op.data.shape)
        new_in_cols: list[ColArr] = []
        for c in op.in_cols:
            if c.ndim == 1:
                new_in_cols.append(c)
                continue
            target = prepend + c.shape
            if isinstance(c, np.ndarray):
                new_in_cols.append(np.broadcast_to(c, target))
            else:
                new_in_cols.append(jnp.broadcast_to(c, target))
        return BEllpack(
            start_row=op.start_row, end_row=op.end_row,
            in_cols=tuple(new_in_cols), data=new_values,
            out_size=op.out_size, in_size=op.in_size,
            batch_shape=new_batch,
        )

    # Trailing-singleton: unbatched BE aval-(n,) → (n, 1, ..., 1).
    if (op.n_batch == 0
            and len(broadcast_dimensions) == 1
            and broadcast_dimensions[0] == 0
            and len(shape) >= 2
            and shape[0] == op.out_size
            and all(s == 1 for s in shape[1:])
            and op.start_row == 0 and op.end_row == op.out_size):
        new_batch = tuple(shape[:-1])
        # Output BE has nrows=1, k=op.k; the (n,) → (n, 1,..,1) bcast
        # collapses the original out axis into a new batch dim and
        # leaves nrows=1. Scalar data is invariant under that shape
        # change (still covers all (b, r=0, band)).
        if op.data.ndim == 0:
            new_values = op.data
        else:
            new_values = op.data_broadcast.reshape(new_batch + (1, op.k))
        new_in_cols: list[ColArr] = []
        for c in op.in_cols:
            new_in_cols.append(c.reshape(new_batch + (1,) + c.shape[1:]))
        return BEllpack(
            start_row=0, end_row=1,
            in_cols=tuple(new_in_cols), data=new_values,
            out_size=1, in_size=op.in_size,
            batch_shape=new_batch,
        )

    # Leading-dim row-broadcast: unbatched BE out=N → (N, M_1, ..., M_{r-1}).
    if (op.n_batch == 0
            and len(broadcast_dimensions) == 1
            and broadcast_dimensions[0] == 0
            and len(shape) >= 2
            and shape[0] == op.out_size
            and any(s > 1 for s in shape[1:])
            and op.start_row == 0 and op.end_row == op.out_size):
        new_batch = tuple(shape[:-1])
        new_out = int(shape[-1])
        N = op.out_size
        if op.data.ndim == 0:
            # Scalar covers every (b, r, band) — no reshape/broadcast.
            new_values = op.data
        else:
            reshape_shape = (N,) + (1,) * (len(new_batch) - 1) + (1, op.k)
            new_values = jnp.broadcast_to(
                op.data_broadcast.reshape(reshape_shape),
                new_batch + (new_out, op.k),
            )
        new_in_cols: list[ColArr] = []
        for c in op.in_cols:
            if isinstance(c, np.ndarray):
                reshape_c = (N,) + (1,) * (len(new_batch) - 1) + (1,) + c.shape[1:]
                new_in_cols.append(
                    # pyrefly: ignore [bad-argument-type]
                    np.broadcast_to(c.reshape(reshape_c),
                                    new_batch + (new_out,) + c.shape[1:])
                )
            else:
                ca = jnp.asarray(c)
                reshape_c = (N,) + (1,) * (len(new_batch) - 1) + (1,) + c.shape[1:]
                new_in_cols.append(
                    # pyrefly: ignore [bad-argument-type]
                    jnp.broadcast_to(ca.reshape(reshape_c),
                                     new_batch + (new_out,) + c.shape[1:])
                )
        return BEllpack(
            start_row=0, end_row=new_out,
            in_cols=tuple(new_in_cols), data=new_values,
            out_size=new_out, in_size=op.in_size,
            batch_shape=new_batch,
        )

    # Dense fallback.
    return _bid_with_extra_batch(op.todense(), shape, broadcast_dimensions, n)


# ---------------------------------------------------------------------------
# Batch-reduction sum of unbatched BEllpack slices
# ---------------------------------------------------------------------------

def _reduce_sum_batched_be(op, n):
    """Sum a batched BEllpack `op` over all its batch axes, returning
    an unbatched LinOp.

    Single dispatch point for `reduce_sum_op[BEllpack]`'s full-batch
    and full-structural reductions. Tiers:

    1. BE-aware fast paths (operate on `op` directly, no unbatch):
       * all-identical bands — every `in_cols[b]` is batch-shared
         (1D ndarray or slice) → sum `op.data_broadcast` over batch
         axes; emit unbatched BE with the same cols.
       * all-per-batch bands — every `in_cols[b]` is per-batch
         (`ndim == 1 + n_batch`) → build the widened unbatched BE
         directly (single `lax.reshape` for data, exploded cols).
         If `k_total >= in_size` the widened BE densifies anyway →
         return `.todense()` (T=True writes straight into V-at-0,
         skipping the transpose canonical does on its BE_F form).
         Else return as BE. Fires for static AND traced cols
         (canonical's `_add_be_dedup` can't fold traced cols either,
         so the uniqueness check is skipped optimistically for the
         traced case).

    2. Dedup fallback — unbatch into N slices and route through
       canonical's `_add_rule_canonical`. The ONLY reason to take
       this path is to give `_add_be_dedup` a chance to fold
       cols-collisions across slices (the static-cols uniqueness
       check inside tier 1 returned False). Verified empirically
       across the full sif2jax sweep: only 1/21 batched reduce_sum
       calls reaches this branch, and it's the PENALTY3
       `(200, 198, 198)` case where dedup does help. Any other
       reason to land here is a sign that a fast-path gate is too
       narrow — please audit before just extending this branch.
    """
    assert op.n_batch >= 1
    n_batch = op.n_batch
    axes_t = tuple(range(n_batch))

    # Normalize any static 2D-batch-uniform col to 1D so the fast
    # paths' ndim-based gates classify it correctly. Code smell: a
    # rule upstream emitted a `(*batch, nrows)` static col with
    # batch-axis duplicates instead of `(nrows,)` directly (origin
    # traced to `_transpose_col_full`'s broadcast-then-permute path,
    # see memory `project-2d-uniform-cols-origin`). Until those
    # rules are audited, collapse here. Operates on static cols
    # (np or concrete jax) — traced cols can't be checked.
    def _collapse_uniform(c):
        if not _is_static_col(c) or c.ndim != 1 + n_batch:
            return c
        if isinstance(c, np.ndarray):
            head = c.reshape(-1, c.shape[-1])
            if head.shape[0] <= 1 or np.all(head == head[0]):
                return head[0] if head.shape[0] else c
        else:  # concrete jax.Array
            head = c.reshape(-1, c.shape[-1])
            if head.shape[0] <= 1 or bool((head == head[0]).all()):
                return head[0] if head.shape[0] else c
        return c
    in_cols = tuple(_collapse_uniform(c) for c in op.in_cols)

    # 1a. All-identical bands: every in_cols entry is batch-shared.
    if all(isinstance(c, slice) or c.ndim == 1 for c in in_cols):
        new_data = op.data_broadcast.sum(axis=axes_t)
        return BEllpack(
            op.start_row, op.end_row,
            in_cols, new_data,
            op.out_size, op.in_size,
            batch_shape=(),
            transposed=op.transposed,
        )

    # 1b/c gate: every band is per-batch (ndim matches *batch + nrows).
    # Works for both static (np ndarray, concrete jax.Array) and
    # traced (DynamicJaxprTracer) cols — they all expose `.ndim`.
    B_total = int(np.prod(op.batch_shape))
    k_total = B_total * op.k
    all_per_batch = all(
        hasattr(c, "ndim") and c.ndim == 1 + n_batch
        for c in in_cols
    )

    # 1b. All-per-batch bands. Build the widened unbatched BE
    #     directly; if `k_total >= in_size` the widened BE would
    #     densify anyway → return `.todense()`. For T=True this
    #     scatters straight into the V-at-0 `(in, out)` canvas
    #     (canonical builds BE_F → todense → trailing transpose;
    #     we skip the transpose). Putting both sparse and dense
    #     widen behind the same emission also keeps any future
    #     scatter-add optimization in `_todense_unbatched` —
    #     applied uniformly.
    if all_per_batch:
        # Cols indexed by flattened batch (B_total, nrows). For static
        # np this is a view (no HLO). For traced jnp it's a reshape op.
        flat_cols = (in_cols if n_batch == 1
                     else tuple(c.reshape((B_total, op.nrows))
                                for c in in_cols))
        # Uniqueness gate: only meaningful for static cols (traced
        # cols can't be hashed, AND canonical's `_add_be_dedup` can't
        # collapse them either — so fire fast path optimistically).
        if all(_is_static_col(c) for c in flat_cols):
            seen: set[bytes] = set()
            all_unique = True
            for c in flat_cols:
                for b in range(B_total):
                    key = (c[b].tobytes() if isinstance(c[b], np.ndarray)
                           else bytes(np.asarray(c[b])))
                    if key in seen:
                        all_unique = False
                        break
                    seen.add(key)
                if not all_unique:
                    break
        else:
            all_unique = True
        if all_unique:
            # data: `(*batch, nrows, K) → (nrows, B_total * K)`.
            # Layout choice tracks col staticness. Hypothesis on
            # why: when cols are traced, both data and cols flow
            # as HLO ops into the downstream consumer (widened
            # BE's todense / further reduce / etc.) and XLA's
            # fusion of `(data layout + traced col slice ops)`
            # prefers the canonical-style `jnp.concatenate` form.
            # When cols are static, they're baked constants — data
            # strides don't interact with anything traced
            # downstream, so the single-primitive
            # `lax.reshape(dimensions=...)` wins (PENALTY3 ECF ON
            # -70µs, HILBERTB 3×). ECF-independent: the gate
            # depends only on col type, not on whether constants
            # are eagerly folded.
            if all(_is_static_col(c) for c in flat_cols):
                dims = (n_batch,) + tuple(range(n_batch)) + (n_batch + 1,)
                new_data = lax.reshape(
                    op.data_broadcast, (op.nrows, k_total),
                    dimensions=dims,
                )
            else:
                flat_data = (op.data_broadcast if n_batch == 1
                             else op.data_broadcast.reshape(
                                 (B_total, op.nrows, op.k)))
                new_data = jnp.concatenate(
                    [flat_data[b] for b in range(B_total)], axis=-1
                )
            new_in_cols = tuple(
                flat_cols[band][b]
                for b in range(B_total)
                for band in range(op.k)
            )
            widened = BEllpack(
                op.start_row, op.end_row,
                new_in_cols, new_data,
                op.out_size, op.in_size,
                batch_shape=(),
                transposed=op.transposed,
            )
            if k_total >= op.in_size:
                return widened.todense()
            return widened
        # Fall through to the dedup fallback below.

    # 2. Dedup fallback. The ONLY reason to reach here is so that
    #    `_add_be_dedup` (inside `_add_rule_canonical`) can fold
    #    cols-collisions across slices. Reachable in two cases:
    #    (a) all-per-batch + uniqueness check failed (collision
    #        confirmed at trace time);
    #    (b) mixed cols (some 1D-shared bands and some per-batch
    #        bands in the same op): would expand the 1D-shared
    #        bands B times after widening, so dedup is needed to
    #        fold them. Empirically (full sif2jax sweep) only (a)
    #        fires, and only on PENALTY3 `(200, 198, 198)` k=3.
    #    If you reach this branch via a new path AND dedup doesn't
    #    actually help, the fast-path gate above wants extending
    #    rather than routing through here.
    slices = list(_bellpack_unbatch(op))
    if len(slices) == 1:
        return slices[0]
    from lineaxpr._rules.add import (  # noqa: PLC0415
        _add_rule_canonical, _reorient_to_v_at_0,
    )
    from .base import replace_slots  # noqa: PLC0415
    first = slices[0]
    if first.transposed:
        common_v_axis = first.v_axis if all(
            s.v_axis == first.v_axis for s in slices[1:]
        ) else None
        flipped = [replace_slots(s, transposed=False) for s in slices]
        res = _add_rule_canonical(flipped, [True] * len(flipped), n)
        return _reorient_to_v_at_0(res, common_v_axis=common_v_axis)
    return _add_rule_canonical(slices, [True] * len(slices), n)


# ---------------------------------------------------------------------------
# reduce_sum_op registrations
# ---------------------------------------------------------------------------

@reduce_sum_op.register(BEllpack) # pyrefly: ignore [bad-argument-type]
def _(op, *, n, **params):
    raw_axes = tuple(params["axes"])
    axes = raw_axes
    # Translate V-augmented axes to structural axes (batch + out).
    # transposed=True: V at axis 0, structural axes shift down by 1.
    # transposed=False: V at axis -1, structural axes are 0..n_batch.
    if op.transposed:
        axes = tuple(a - 1 for a in axes)

    # BEllpack with leading batch dims.
    if op.n_batch > 0:
        axes_t = tuple(sorted(axes))
        # Full batch reduction.
        if axes_t == tuple(range(op.n_batch)):
            return _reduce_sum_batched_be(op, n)
        # Partial batch-axis reduction.
        if (axes_t and axes_t[-1] < op.n_batch
                and len(axes_t) < op.n_batch):
            reduced = set(axes_t)
            safe = True
            for c in op.in_cols:
                if isinstance(c, slice):
                    continue
                if c.ndim == 1:
                    continue
                for a in axes_t:
                    if a < c.ndim and c.shape[a] != 1:
                        safe = False
                        break
                if not safe:
                    break
            if safe:
                new_values = op.data_broadcast.sum(axis=axes_t)
                new_in_cols: list[ColArr] = []
                for c in op.in_cols:
                    if hasattr(c, "ndim") and c.ndim == 1:
                        new_in_cols.append(c)
                    elif isinstance(c, slice):
                        new_in_cols.append(c)  # pyrefly: ignore [bad-argument-type]
                    else:
                        new_in_cols.append(c.squeeze(axis=axes_t))
                new_batch = tuple(
                    s for i, s in enumerate(op.batch_shape) if i not in reduced
                )
                return BEllpack(
                    op.start_row, op.end_row,
                    tuple(new_in_cols), new_values,
                    op.out_size, op.in_size,
                    batch_shape=new_batch,
                    transposed=op.transposed,
                )
        # Out-axis-only reduction on single-batch-axis BEllpack.
        if (axes_t == (op.n_batch,) and op.n_batch == 1
                and op.start_row == 0 and op.end_row == op.out_size):
            from lineaxpr._rules.add import _densify_if_wider_than_dense  # noqa: PLC0415
            B = op.batch_shape[0]
            O = op.out_size
            K = op.k
            new_in_cols: list[ColArr] = []
            for r in range(O):
                for b in range(K):
                    c = op.in_cols[b]
                    if isinstance(c, slice):
                        rs = np.arange(c.start or 0, c.stop or O, c.step or 1)
                        new_in_cols.append(np.broadcast_to(
                            np.asarray(rs[r]), (B,)).copy())
                    elif isinstance(c, np.ndarray) and c.ndim == 1:
                        new_in_cols.append(np.broadcast_to(
                            c[r:r+1], (B,)).copy())
                    elif isinstance(c, np.ndarray) and c.ndim == 2:
                        new_in_cols.append(c[:, r])
                    else:
                        c_full = c if c.ndim >= 2 else jnp.broadcast_to(
                            c, op.batch_shape + (op.nrows,))
                        # pyrefly: ignore [bad-argument-type]
                        new_in_cols.append(c_full[:, r])
            def _col_key(c):
                if _is_static_col(c):
                    cn = c if isinstance(c, np.ndarray) else np.asarray(c)
                    return ("np", cn.shape, cn.tobytes())
                if isinstance(c, slice):
                    return ("slc", c.start, c.stop, c.step)
                return ("id", id(c))

            assigned = np.empty(len(new_in_cols), dtype=np.int64)
            group_cols: list = []
            key_to_group: dict = {}
            for i, c in enumerate(new_in_cols):
                k_ = _col_key(c)
                g = key_to_group.get(k_)
                if g is None:
                    g = len(group_cols)
                    key_to_group[k_] = g
                    group_cols.append(c)
                assigned[i] = g
            n_groups = len(group_cols)
            # Scalar-data fast path: every (b, r, band) holds the same
            # value v. After "summing", output cell (b, g) = v *
            # count[g] (rows_equal layout — batch-uniform), or just v
            # if no dedup. Skip materializing the (B, O*K) full data
            # tensor and the dedup scatter.
            if op.data.ndim == 0:
                if n_groups < len(new_in_cols):
                    count_np = np.bincount(assigned,
                                           minlength=n_groups).astype(np.int32)
                    # Concrete jnp array → ECF constant-folds the mul;
                    # without ECF stays as a small device buffer (no
                    # per-call host→device transfer).
                    count_arr = jnp.asarray(count_np)
                    scaled = op.data * count_arr  # (n_groups,)
                    new_data = scaled.reshape(1, n_groups)  # rows_equal
                    return _densify_if_wider_than_dense(BEllpack(
                        start_row=0, end_row=B,
                        in_cols=tuple(group_cols), data=new_data,
                        out_size=B, in_size=op.in_size,
                        transposed=op.transposed,
                    ), n)
                # No dedup: every band still holds scalar v. Keep 0-D.
                return _densify_if_wider_than_dense(BEllpack(
                    start_row=0, end_row=B,
                    in_cols=tuple(new_in_cols), data=op.data,
                    out_size=B, in_size=op.in_size,
                    transposed=op.transposed,
                ), n)
            new_values = op.data_broadcast.reshape(B, O * K)
            if n_groups < len(new_in_cols):
                dedup_values = jnp.zeros(
                    (B, n_groups), dtype=new_values.dtype
                ).at[:, assigned].add(new_values)
                return _densify_if_wider_than_dense(BEllpack(
                    start_row=0, end_row=B,
                    in_cols=tuple(group_cols), data=dedup_values,
                    out_size=B, in_size=op.in_size,
                    transposed=op.transposed,
                ), n)
            return _densify_if_wider_than_dense(BEllpack(
                start_row=0, end_row=B,
                in_cols=tuple(new_in_cols), data=new_values,
                out_size=B, in_size=op.in_size,
                transposed=op.transposed,
            ), n)

    # BEllpack row-sum (unbatched, axis 0): emit a BEllpack row-vector whose
    # bands hold per-col sums when static cols allow trace-time sparsity analysis.
    if tuple(axes) == (0,) and op.n_batch == 0:
        in_size = op.in_size
        per_band_cols = list(op.in_cols)
        if all(isinstance(c, np.ndarray) for c in per_band_cols):
            cols_flat = np.concatenate(per_band_cols)
            valid = cols_flat >= 0
            cols_valid = cols_flat[valid]
            uniq_cols, inverse = np.unique(cols_valid, return_inverse=True)
            n_groups = uniq_cols.shape[0]
            if 0 < n_groups < in_size:
                vals_flat = op.data_broadcast.T.reshape(-1)
                keep = np.nonzero(valid)[0]
                vals_keep = jnp.take(vals_flat, jnp.asarray(keep)) if keep.shape[0] < cols_flat.shape[0] else vals_flat
                summed = jnp.zeros((n_groups,), op.dtype).at[jnp.asarray(inverse)].add(vals_keep)
                if n_groups == 1:
                    return BEllpack(start_row=0, end_row=1,
                                   in_cols=(np.asarray([uniq_cols[0]], dtype=uniq_cols.dtype),),
                                   data=summed.reshape(1), out_size=1, in_size=in_size,
                                   transposed=op.transposed)
                return BEllpack(start_row=0, end_row=1,
                               in_cols=tuple(np.asarray([c], dtype=uniq_cols.dtype) for c in uniq_cols),
                               data=summed.reshape(1, n_groups), out_size=1, in_size=in_size,
                               transposed=op.transposed)
        cols_stacked = jnp.concatenate([jnp.asarray(c) for c in per_band_cols], axis=0)
        vals_stacked = op.data_broadcast.T.reshape(-1)
        mask = cols_stacked >= 0
        return jnp.zeros((in_size,), op.dtype).at[
            jnp.where(mask, cols_stacked, 0)].add(jnp.where(mask, vals_stacked, jnp.zeros((), op.dtype)))

    # Full structural reduction: all batch axes + out axis. Decompose
    # into "reduce batch via unbatch+add" then "reduce out via row-sum"
    # — both steps already have BE-preserving branches. Triggered by
    # FMINSURF-class chains where simultaneous batch+out reduction on
    # multi-batch BE doesn't match any single existing branch.
    if (op.n_batch > 0
            and tuple(sorted(axes)) == tuple(range(op.n_batch + 1))
            and op.start_row == 0 and op.end_row == op.out_size):
        unbatched = _reduce_sum_batched_be(op, n)
        # Reduce remaining out axis. The unbatched LinOp may be BE or
        # BCOO; dispatch accordingly. For BE we pass V-augmented axes
        # (axis 1 for T=True, axis 0 for T=False — the out axis).
        if isinstance(unbatched, BEllpack):
            out_axis = 1 if unbatched.transposed else 0
            return reduce_sum_op(unbatched, n=n, axes=(out_axis,))
        if isinstance(unbatched, sparse.BCOO):
            return sparse.bcoo_reduce_sum(unbatched, axes=(0,))
        if hasattr(unbatched, 'ndim') and unbatched.ndim >= 1:
            # pyrefly: ignore [bad-argument-type]
            return jnp.sum(unbatched, axis=0)
        return unbatched

    # Dense fallback. `op.todense()` is V-augmented (V at axis 0 for
    # T=True, axis -1 for T=False), so we sum the original RAW axes —
    # not the structurally-shifted `axes`.
    dense = op.todense()
    return jnp.sum(dense, axis=raw_axes)
