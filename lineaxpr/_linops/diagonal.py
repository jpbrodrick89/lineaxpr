"""ConstantDiagonal and Diagonal LinOp classes."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import sparse

from .ellpack import BEllpack

from .base import (
    broadcast_in_dim_op,
    gather_op,
    pad_op,
    reduce_sum_op,
    replace_slots,
    reshape_op,
    rev_op,
    scale_per_out_row,
    scale_scalar,
    scatter_add_op,
    slice_op,
    squeeze_op,
)
from .dense import _bid_with_extra_batch


class ConstantDiagonal:
    """Diagonal matrix with all entries equal to `value`.

    `data` is normalized to a 0-d `jax.Array` at construction. The
    normalization is load-bearing for Phase D's same-data dedup: the
    `BE.data is other.data` check downstream relies on the underlying
    array being a stable object across rule invocations (e.g. multiple
    `gather_op(CD)` calls on the same CD share their output BE's
    `.data` field, enabling `_add_be_dedup` to merge same-data
    different-cols BEs without band-widening).
    """

    __slots__ = ("n", "data", "is_one")

    def __init__(self, n: int, data: Any = 1.0, *, is_one: bool | None = None):
        self.n = n
        # `is_one` flags "data is statically 1.0" — propagates the
        # Identity-seed fast path through tracing where the `data`
        # field becomes a Tracer and can no longer be inspected. Auto-
        # detect for known-concrete input types; callers (e.g. the
        # `Identity()` factory below) may pass `is_one=True` explicitly
        # when they already wrapped a `1.0` with `jnp.asarray(..., dtype=)`.
        if is_one is None:
            if isinstance(data, float) and data == 1.0:
                is_one = True
            elif isinstance(data, int) and data == 1:
                is_one = True
            elif isinstance(data, np.ndarray) and data.shape == () and bool(data == 1.0):
                is_one = True
            else:
                is_one = False
        self.is_one = is_one
        # Intern once: subsequent `jnp.asarray(self.data)` calls are
        # no-ops, preserving Python `is` identity across rule emissions.
        self.data = data if isinstance(data, jax.Array) else jnp.asarray(data)

    @property
    def shape(self):
        return (self.n, self.n)

    @property
    def dtype(self):
        return jnp.asarray(self.data).dtype

    def todense(self):
        if self.is_one:
            return jnp.eye(self.n, dtype=self.dtype)
        return self.data * jnp.eye(self.n)

    def to_bcoo(self):
        return _diag_to_bcoo(self.n, jnp.full((self.n,), self.data))

    def transpose(self, axes: tuple[int, ...] | None = None):
        # Symmetric: any 2D perm preserves the matrix.
        return self

    def __neg__(self):
        # Negating drops the `is_one` tag: -1.0 isn't 1.0.
        return replace_slots(self, data=-self.data, is_one=False)


def Identity(n: int, dtype=None):
    """The n×n identity as a ConstantDiagonal(n, 1.0).

    The standard seed for `lineaxpr.sparsify` when extracting the full
    Jacobian of a linear function.
    """
    data = jnp.asarray(1.0, dtype=dtype) if dtype is not None else 1.0
    return ConstantDiagonal(n, data, is_one=True)


class Diagonal:
    """Diagonal matrix `diag(values)` for a length-n vector."""

    __slots__ = ("data",)

    def __init__(self, data):
        self.data = data

    @property
    def n(self):
        return self.data.shape[0]

    @property
    def shape(self):
        return (self.n, self.n)

    @property
    def dtype(self):
        return self.data.dtype

    def todense(self):
        # `where(eye_bool, v[:, None], 0)` — same shape family as
        # `jnp.diag`, but with an explicit column-broadcast. `jnp.diag`'s
        # own body passes `v` with shape `(n,)`, which NumPy/JAX
        # broadcasting aligns to `(1, n)` against the eye mask; that
        # collapses each row to a gather across `v` and is pathologically
        # slow (measured 117µs at n=200 vs 12µs here — 10×). The
        # `v[:, None]` column form avoids that.
        # Only competitively-relevant signal on the affected-problem
        # subset (Linux clean, 3 reps): TABLE8 materialize flips from
        # losing to jax.hessian-folded (178µs, v*eye) to beating it
        # (147µs, this). Other impl-dependent deltas are either low
        # signal (we're 3–60× behind asdex-bcoo), materialize-only
        # (dense path is rare in optimizer loops), or within noise.
        # Scatter was tested too: +212% regression on LIARWHD bcoo and
        # +90% on FLETBV3M family — don't consider.
        # See docs/BENCH_HARNESS_NOTES.md for why isolated macOS-native
        # numbers disagree; trust the clean Linux container.
        return jnp.where(
            jnp.eye(self.n, dtype=jnp.bool_),
            self.data[:, None],
            jnp.zeros((), self.data.dtype),
        )

    def to_bcoo(self):
        return _diag_to_bcoo(self.n, self.data)

    def transpose(self, axes: tuple[int, ...] | None = None):
        return self  # symmetric

    def __neg__(self):
        return replace_slots(self, data=-self.data)


def _diag_to_bcoo(n: int, values) -> sparse.BCOO:
    """Convert a length-n diagonal values array to an (n, n) BCOO."""
    idx = np.arange(n)
    indices = np.stack([idx, idx], axis=1)
    return sparse.BCOO((values, indices), shape=(n, n),  # pyrefly: ignore [bad-argument-type]
                       indices_sorted=True, unique_indices=True)


# ---- singledispatch registrations ----

@scale_scalar.register(ConstantDiagonal)
def _(op, s):
    return ConstantDiagonal(op.n, s * op.data)


@scale_scalar.register(Diagonal)
def _(op, s):
    return Diagonal(s * op.data)


@scale_per_out_row.register(ConstantDiagonal)
def _(op, v):
    return Diagonal(op.data * jnp.asarray(v))


@scale_per_out_row.register(Diagonal)
def _(op, v):
    return Diagonal(op.data * jnp.asarray(v))


# ---- unary structural op registrations ----

def _trailing_is_in_axis_noop(starts, limits, strides, in_size):
    """True when the trailing slice spec is a full no-op over `in_size`.

    Phase B: jaxpr params pass straight through (no `[:-1]` strip). When
    the trailing axis is a no-op slice covering the full `in_size`, it
    corresponds to the LinOp's implicit in-axis (e.g. vmap's V-axis at
    -1) and the structural branches operate on the leading out-axes.
    """
    return (len(starts) >= 2
            and int(starts[-1]) == 0
            and int(limits[-1]) == int(in_size)
            and int(strides[-1]) == 1)


@slice_op.register(ConstantDiagonal) # pyrefly: ignore [bad-argument-type]
def _(op, *, n, **params):
    starts = params["start_indices"]
    limits = params["limit_indices"]
    strides = params.get("strides") or (1,) * len(starts)
    if (len(starts) == 2
            and _trailing_is_in_axis_noop(starts, limits, strides, op.n)):
        s, e = starts[0], limits[0]
        stride = strides[0]
        cols = np.arange(s, e, stride)
        k_out = len(cols)
        # CD = c·I — every gathered diag entry is `c`. Emit data as a
        # 0-d scalar; downstream consumers broadcast via `data_broadcast`.
        return BEllpack(
            start_row=0, end_row=k_out,
            in_cols=(cols,), data=jnp.asarray(op.data),
            out_size=k_out, in_size=op.n,
        )
    # Axis-1-only slice: see Diagonal rule below for the V-at-0
    # derivation. CD = c·I, so the data array is just `c` broadcast
    # to the kept-column count.
    if (len(starts) == 2
            and starts[0] == 0 and limits[0] == op.n and strides[0] == 1):
        s_in, e_in = int(starts[1]), int(limits[1])
        stride_in = int(strides[1])
        n_cols = (e_in - s_in + stride_in - 1) // stride_in
        rows_for_cols = (s_in + np.arange(n_cols, dtype=np.intp)
                         * stride_in)
        return BEllpack(
            start_row=0, end_row=n_cols,
            in_cols=(rows_for_cols,), data=jnp.asarray(op.data),
            out_size=n_cols, in_size=op.n,
            transposed=True,
        )
    return lax.slice(op.todense(), **params)


@slice_op.register(Diagonal) # pyrefly: ignore [bad-argument-type]
def _(op, *, n, **params):
    starts = params["start_indices"]
    limits = params["limit_indices"]
    strides = params.get("strides") or (1,) * len(starts)
    if (len(starts) == 2
            and _trailing_is_in_axis_noop(starts, limits, strides, op.n)):
        s, e = starts[0], limits[0]
        stride = strides[0]
        cols = np.arange(s, e, stride)
        k_out = len(cols)
        return BEllpack(
            start_row=0, end_row=k_out,
            in_cols=(cols,), data=op.data[s:e:stride],
            out_size=k_out, in_size=op.n,
        )
    # Axis-1-only slice: by V-axis-detection, V was at axis 0 of the
    # input (vmap-rewrote a primal-axis slice on a V-at-0 Diagonal).
    # Output has shape (n, n_cols) with V at axis 0; emit a T=True
    # BEllpack (in_size=n=V_size, out_size=n_cols=primal). Each
    # primal-out column j has at most one non-zero, at row
    # in_cols[0][j] = s_in + j*stride_in (which sits in [0, n)).
    # No sentinels needed — every kept output column has a valid row.
    if (len(starts) == 2
            and starts[0] == 0 and limits[0] == op.n and strides[0] == 1):
        s_in, e_in = int(starts[1]), int(limits[1])
        stride_in = int(strides[1])
        n_cols = (e_in - s_in + stride_in - 1) // stride_in
        rows_for_cols = (s_in + np.arange(n_cols, dtype=np.intp)
                         * stride_in)
        data = op.data[s_in:e_in:stride_in]
        return BEllpack(
            start_row=0, end_row=n_cols,
            in_cols=(rows_for_cols,), data=data,
            out_size=n_cols, in_size=op.n,
            transposed=True,
        )
    return lax.slice(op.todense(), **params)


@squeeze_op.register(ConstantDiagonal) # pyrefly: ignore [bad-argument-type]
def _(op, *, n, **params):
    dimensions = params["dimensions"]
    if not dimensions:
        return op
    # For a 1×1 CD, axes 0 and 1 are interchangeable (both size 1);
    # squeeze either to a 1D row-vector BE.
    if op.n == 1 and dimensions in ((0,), (1,)):
        val = jnp.asarray(op.data).reshape(1)
        return BEllpack(
            start_row=0, end_row=1,
            in_cols=(np.asarray([0]),), data=val,
            out_size=1, in_size=1,
        )
    raise NotImplementedError(f"squeeze on diag with dims {dimensions}")


@squeeze_op.register(Diagonal) # pyrefly: ignore [bad-argument-type]
def _(op, *, n, **params):
    dimensions = params["dimensions"]
    if not dimensions:
        return op
    if op.n == 1 and dimensions in ((0,), (1,)):
        return BEllpack(
            start_row=0, end_row=1,
            in_cols=(np.asarray([0]),), data=op.data,
            out_size=1, in_size=1,
        )
    raise NotImplementedError(f"squeeze on diag with dims {dimensions}")


@rev_op.register(ConstantDiagonal) # pyrefly: ignore [bad-argument-type]
def _(op, *, n, **params):
    dimensions = params["dimensions"]
    # CD = a·I is symmetric, so reversing axis 0 (rows) and axis 1
    # (cols) both yield the same anti-diagonal. dim=(1,) arises under
    # vmap(in_axes=0) where vmap rewrites rev's primal-axis index.
    if dimensions in ((0,), (1,)):
        cols = np.arange(op.n - 1, -1, -1, dtype=np.int64)
        return BEllpack(start_row=0, end_row=op.n,
                        in_cols=(cols,),
                        data=jnp.asarray(op.data, dtype=op.dtype),
                        out_size=op.n, in_size=op.n)
    return op


@rev_op.register(Diagonal) # pyrefly: ignore [bad-argument-type]
def _(op, *, n, **params):
    dimensions = params["dimensions"]
    # Reversing rows of diag(v) gives the anti-diagonal with v[n-1-i]
    # at (i, n-1-i) — values reversed.
    # Reversing cols of diag(v) gives the anti-diagonal with v[i]
    # at (i, n-1-i) — values not reversed (original col is moved).
    if dimensions == (0,):
        cols = np.arange(op.n - 1, -1, -1, dtype=np.int64)
        return BEllpack(start_row=0, end_row=op.n,
                        in_cols=(cols,), data=op.data[::-1],
                        out_size=op.n, in_size=op.n)
    if dimensions == (1,):
        cols = np.arange(op.n - 1, -1, -1, dtype=np.int64)
        return BEllpack(start_row=0, end_row=op.n,
                        in_cols=(cols,), data=op.data,
                        out_size=op.n, in_size=op.n)
    return op


@reshape_op.register(ConstantDiagonal) # pyrefly: ignore [bad-argument-type]
def _(op, *, n, **params):
    # V-at-0 walk-frame: new_sizes[0] == op.n (V) and the trailing axes
    # factor to op.n. Empirically the only branch that fires for any
    # sweep problem (a previous V-at-(-1) branch — `prod(new_sizes[:-1])
    # == op.n` — was dead code on the full sweep, removed). Emit a
    # T=True BE so V stays at axis 0; verified equivalent to the
    # build-BE_F-then-transpose construction.
    full = params["new_sizes"]
    if (len(full) >= 2 and full[0] == op.n
            and int(np.prod(full[1:])) == op.n):
        structural = full[1:]
        batch_shape = structural[:-1]
        nrows = structural[-1]
        flat_idx = np.arange(op.n).reshape(structural)
        return BEllpack(
            start_row=0, end_row=nrows,
            in_cols=(flat_idx,), data=jnp.asarray(op.data),
            out_size=nrows, in_size=op.n,
            batch_shape=batch_shape,
            transposed=True,
        )
    return lax.reshape(op.todense(), params["new_sizes"],
                       dimensions=params.get("dimensions"),
                       out_sharding=params.get("sharding"))


@reshape_op.register(Diagonal) # pyrefly: ignore [bad-argument-type]
def _(op, *, n, **params):
    new_sizes = params["new_sizes"][:-1]
    if len(new_sizes) >= 2 and int(np.prod(new_sizes)) == op.n:
        batch_shape = new_sizes[:-1]
        nrows = new_sizes[-1]
        flat_idx = np.arange(op.n).reshape(new_sizes)
        data = op.data.reshape(new_sizes)
        return BEllpack(
            start_row=0, end_row=nrows,
            in_cols=(flat_idx,), data=data,
            out_size=nrows, in_size=op.n,
            batch_shape=batch_shape,
        )
    return lax.reshape(op.todense(), params["new_sizes"],
                       dimensions=params.get("dimensions"),
                       out_sharding=params.get("sharding"))


def _is_inside_vmap_bcast(shape, bd, op_n):
    """Detect inside-vmap broadcast: V slot is at the front of the output.

    CD/Diagonal are symmetric so transpose is a no-op (no `transposed`
    flag), but inside-vmap params still indicate V at output axis 0
    (mapped from input axis 0). When that pattern matches, densify
    rather than running the V-at-back structural branches below.
    """
    return bool(bd) and bd[0] == 0 and len(shape) >= 1 and shape[0] == op_n


@broadcast_in_dim_op.register(ConstantDiagonal) # pyrefly: ignore [bad-argument-type]
def _(op, *, n, **params):
    full_shape = tuple(params["shape"])
    full_bd = tuple(params["broadcast_dimensions"])
    inside_vmap = _is_inside_vmap_bcast(full_shape, full_bd, op.n)
    # V is at output axis 0 (transposed-style) when `_is_inside_vmap_bcast`,
    # else at output axis -1. Strip the V axis to get the structural frame.
    # See comment in the `Diagonal` rule below for the V-at-0 derivation.
    if inside_vmap:
        shape = full_shape[1:]
        broadcast_dimensions = tuple(int(d) - 1 for d in full_bd[1:])
        out_transposed = True
    else:
        shape = full_shape[:-1]
        broadcast_dimensions = full_bd[:-1]
        out_transposed = False
    # Diagonal (aval `(n,)`) broadcast to `(*pre, n, *post)` where all
    # non-n axes are size-1.
    if (len(broadcast_dimensions) == 1
            and shape[broadcast_dimensions[0]] == op.n
            and all(s == 1 for i, s in enumerate(shape)
                    if i != broadcast_dimensions[0])):
        bcast_axis = broadcast_dimensions[0]
        leading_singletons = tuple(shape[:bcast_axis])
        trailing_singletons = tuple(shape[bcast_axis + 1:])
        # CD = c·I → every entry of the broadcast diag is `c`. Store
        # data as a 0-d scalar; data_broadcast handles the per-`(r, b)`
        # view at consumer sites.
        scalar = jnp.asarray(op.data)
        if not trailing_singletons:
            cols = (np.arange(op.n),)
            return BEllpack(
                start_row=0, end_row=op.n,
                in_cols=cols, data=scalar,
                out_size=op.n, in_size=op.n,
                batch_shape=leading_singletons,
                transposed=out_transposed,
            )
        cols_2d = np.arange(op.n).reshape(
            (1,) * len(leading_singletons) + (op.n,)
            + (1,) * (len(trailing_singletons) - 1)
        )
        new_batch = leading_singletons + (op.n,) + trailing_singletons[:-1]
        cols_full = np.broadcast_to(cols_2d, new_batch).copy()
        return BEllpack(
            start_row=0, end_row=1,
            in_cols=(cols_full[..., None],), data=scalar,
            out_size=1, in_size=op.n,
            batch_shape=new_batch,
            transposed=out_transposed,
        )
    # Diagonal broadcast with non-singleton trailing axes — the
    # reduce_sum-adjoint pattern in reverse-mode AD (e.g. jacrev /
    # hessian of `sum(f(y, k), axis=k)`). Bid output[v, j, ..., k] =
    # c·δ(v, j) replicated across the trailing k axis. Emit a BE with
    # `batch_shape=(*leading, n)`, `out_size=K`, `nrows=K`, and
    # `in_cols[0]` a `(n, K)` stride-0 view of `np.arange(n)[:, None]`
    # — each batch j has constant col j across all K rows. The
    # downstream consumers (mul / reduce_sum / etc.) operate on the
    # BE structurally instead of seeing the materialised `(n, n, K)`
    # tensor. Restricted to the simple single-trailing-axis case for
    # now (the multi-axis generalisation needs care with cols layout).
    if (len(broadcast_dimensions) == 1
            and shape[broadcast_dimensions[0]] == op.n
            and broadcast_dimensions[0] == len(shape) - 2
            and all(s == 1 for s in shape[:broadcast_dimensions[0]])):
        K = int(shape[-1])
        leading_singletons = tuple(shape[:broadcast_dimensions[0]])
        scalar = jnp.asarray(op.data)
        cols_2d = np.broadcast_to(
            np.arange(op.n)[:, None], (op.n, K)
        )  # stride-0 view, no allocation
        return BEllpack(
            start_row=0, end_row=K,
            in_cols=(cols_2d,), data=scalar,
            out_size=K, in_size=op.n,
            batch_shape=leading_singletons + (op.n,),
            transposed=out_transposed,
        )
    if inside_vmap:
        # V-at-0 fallback: structural BE didn't match, but we know V
        # is at output axis 0. Densify on the original full params
        # rather than calling `_bid_with_extra_batch` (which assumes
        # V-at-(-1) and would re-add V at the wrong place).
        return lax.broadcast_in_dim(op.todense(), full_shape, full_bd)
    return _bid_with_extra_batch(op.todense(), shape, broadcast_dimensions, n)


@broadcast_in_dim_op.register(Diagonal) # pyrefly: ignore [bad-argument-type]
def _(op, *, n, **params):
    full_shape = tuple(params["shape"])
    full_bd = tuple(params["broadcast_dimensions"])
    inside_vmap = _is_inside_vmap_bcast(full_shape, full_bd, op.n)
    if inside_vmap:
        # V is at output axis 0 ("transposed" layout): bd[0]=0 maps
        # input V to output axis 0. Strip axis 0 from shape and the
        # first (V-mapping) entry from bd; remaining bd entries
        # mapped to output axes >=1 shift down by 1. The structural
        # check then runs on the V-stripped frame, and we emit a BE
        # with `transposed=True` so V lands back at axis 0 of the
        # output.
        shape = full_shape[1:]
        broadcast_dimensions = tuple(int(d) - 1 for d in full_bd[1:])
        out_transposed = True
    else:
        shape = full_shape[:-1]
        broadcast_dimensions = full_bd[:-1]
        out_transposed = False
    if (len(broadcast_dimensions) == 1
            and shape[broadcast_dimensions[0]] == op.n
            and all(s == 1 for i, s in enumerate(shape)
                    if i != broadcast_dimensions[0])):
        bcast_axis = broadcast_dimensions[0]
        leading_singletons = tuple(shape[:bcast_axis])
        trailing_singletons = tuple(shape[bcast_axis + 1:])
        v = op.data
        if not trailing_singletons:
            cols = (np.arange(op.n),)
            new_values = jnp.broadcast_to(
                v.reshape((1,) * len(leading_singletons) + (op.n,)),
                leading_singletons + (op.n,),
            )
            return BEllpack(
                start_row=0, end_row=op.n,
                in_cols=cols, data=new_values,
                out_size=op.n, in_size=op.n,
                batch_shape=leading_singletons,
                transposed=out_transposed,
            )
        cols_2d = np.arange(op.n).reshape(
            (1,) * len(leading_singletons) + (op.n,)
            + (1,) * (len(trailing_singletons) - 1)
        )
        new_batch = leading_singletons + (op.n,) + trailing_singletons[:-1]
        cols_full = np.broadcast_to(cols_2d, new_batch).copy()
        new_values = jnp.broadcast_to(
            v.reshape((1,) * len(leading_singletons) + (op.n,)
                       + (1,) * (len(trailing_singletons) - 1)),
            new_batch,
        ).reshape(new_batch + (1,))
        return BEllpack(
            start_row=0, end_row=1,
            in_cols=(cols_full[..., None],), data=new_values,
            out_size=1, in_size=op.n,
            batch_shape=new_batch,
            transposed=out_transposed,
        )
    if inside_vmap:
        return lax.broadcast_in_dim(op.todense(), full_shape, full_bd)
    return _bid_with_extra_batch(op.todense(), shape, broadcast_dimensions, n)


@reduce_sum_op.register(ConstantDiagonal)
def _(op, *, n, **params):
    """ConstantDiagonal = data * I. reduce_sum over either single axis is
    `data * ones(n)`; reduce_sum over both is `data * n`. Avoids
    `op.todense()` materialising an (n, n) intermediate only to sum back."""
    axes = tuple(params["axes"])
    if axes in ((0,), (1,)):
        return jnp.full((n,), op.data, dtype=op.dtype)
    if set(axes) == {0, 1}:
        return jnp.asarray(op.data) * n
    raise ValueError(f"reduce_sum_op(ConstantDiagonal): unsupported axes={axes}")


@reduce_sum_op.register(Diagonal)
def _(op, *, n, **params):
    """Diagonal = sum_i data[i] * e_i e_i^T. reduce_sum over either single
    axis returns `data` directly; reduce_sum over both returns `sum(data)`.
    Avoids `op.todense()` materialising an (n, n) intermediate."""
    axes = tuple(params["axes"])
    if axes in ((0,), (1,)):
        return op.data
    if set(axes) == {0, 1}:
        return jnp.sum(op.data)
    raise ValueError(f"reduce_sum_op(Diagonal): unsupported axes={axes}")


@gather_op.register(ConstantDiagonal) # pyrefly: ignore [bad-argument-type]
def _(op, *, n, start_indices, **params):
    dnums = params["dimension_numbers"]
    point_gather_kept = (
        dnums.offset_dims == (1,)
        and dnums.collapsed_slice_dims == ()
        and dnums.start_index_map == (0,)
        and params["slice_sizes"] == (1,)
    )
    # V-augmented gather (post jax.vmap, V at axis 0): operand has
    # shape (V=n, primal_out=n); the gather collapses axis 1 (primal)
    # and preserves V as offset_dims=(0,). The output BE is the same
    # row-select but transposed=True to match the V-at-0 layout.
    sl = params["slice_sizes"]
    point_gather_v_collapsed_T = (
        dnums.offset_dims == (0,)
        and dnums.collapsed_slice_dims == (1,)
        and dnums.start_index_map == (1,)
        and len(sl) == 2 and sl[0] == op.n and sl[1] == 1
    )
    row_idx = start_indices[..., 0]
    batch_shape = tuple(row_idx.shape[:-1])
    N = row_idx.shape[-1]
    # CD = c·I — every gathered entry is `c`; data is a 0-d scalar
    # (scalar layout in BE). Consumers broadcast via `data_broadcast`.
    scalar = jnp.asarray(op.data)
    if point_gather_kept:
        return BEllpack(
            start_row=0, end_row=1,
            in_cols=(row_idx[..., None],),
            data=scalar,
            out_size=1, in_size=op.n,
            batch_shape=batch_shape + (N,),
        )
    return BEllpack(
        start_row=0, end_row=N,
        in_cols=(row_idx,),
        data=scalar,
        out_size=N, in_size=op.n,
        batch_shape=batch_shape,
        transposed=point_gather_v_collapsed_T,
    )


@gather_op.register(Diagonal) # pyrefly: ignore [bad-argument-type]
def _(op, *, n, start_indices, **params):
    dnums = params["dimension_numbers"]
    point_gather_kept = (
        dnums.offset_dims == (1,)
        and dnums.collapsed_slice_dims == ()
        and dnums.start_index_map == (0,)
        and params["slice_sizes"] == (1,)
    )
    # V-augmented gather (V at axis 0); see ConstantDiagonal rule above.
    sl = params["slice_sizes"]
    point_gather_v_collapsed_T = (
        dnums.offset_dims == (0,)
        and dnums.collapsed_slice_dims == (1,)
        and dnums.start_index_map == (1,)
        and len(sl) == 2 and sl[0] == op.n and sl[1] == 1
    )
    row_idx = start_indices[..., 0]
    batch_shape = tuple(row_idx.shape[:-1])
    N = row_idx.shape[-1]
    vals = jnp.take(op.data, row_idx)
    if point_gather_kept:
        return BEllpack(
            start_row=0, end_row=1,
            in_cols=(row_idx[..., None],),
            data=vals[..., None],
            out_size=1, in_size=op.n,
            batch_shape=batch_shape + (N,),
        )
    return BEllpack(
        start_row=0, end_row=N,
        in_cols=(row_idx,),
        data=vals,
        out_size=N, in_size=op.n,
        batch_shape=batch_shape,
        transposed=point_gather_v_collapsed_T,
    )


@pad_op.register(ConstantDiagonal)
@pad_op.register(Diagonal)
def _(op, *, n, padding_value, **params) -> jax.Array:
    return lax.pad(op.todense(), padding_value, **params)


def _diag_scatter_simple_1d_bcoo(values, n, out_size, scatter_indices):
    """Emit a `(n, out_size)` BCOO for the simple 1D-scatter pattern:
    each row k of the diagonal updates contributes one entry to the
    output at column `scatter_indices[k]`, with value `values[k]`.

    `values` is the per-row scalar value: for `Diagonal` it's
    `updates.data`; for `ConstantDiagonal` it's `broadcast_to(value, (n,))`.
    """
    out_idx = scatter_indices[..., 0].reshape(-1).astype(jnp.int32)
    rows = np.arange(n, dtype=jnp.int32)
    bcoo_indices = np.stack([rows, out_idx], axis=1)
    return sparse.BCOO((values, bcoo_indices), shape=(n, out_size),  # pyrefly: ignore [bad-argument-type]
                       indices_sorted=True, unique_indices=True)


def _simple_1d_scatter_out_size(dnums, operand, n_updates, n):
    """Return `out_size` if dnums + operand match the simple 1D-scatter
    pattern (vmapped scatter_scalar with V matching the diagonal LinOp's
    n), else None.

    Accepts both unbatched (1D operand, sd=(0,)) and vmap-shifted
    (`(n, out_size)` operand, sd=(1,)) forms — they describe the same
    per-V-row scatter."""
    if n_updates != n:
        return None
    uw = dnums.update_window_dims
    iw = dnums.inserted_window_dims
    sd = dnums.scatter_dims_to_operand_dims
    if uw == () and iw == (0,) and sd == (0,) and operand.ndim == 1:
        return operand.shape[0]
    if uw == (0,) and iw == (1,) and sd == (1,) and operand.ndim == 2:
        return operand.shape[1]
    return None


@scatter_add_op.register(ConstantDiagonal) # pyrefly: ignore [bad-argument-type]
def _(updates, *, n, operand, scatter_indices, **params):
    # ConstantDiagonal as scatter updates: typically the seed Identity
    # flowing through jacrev of indexing primitives (e.g.
    # `f(x) = x[indices]`). Each output row k contributes `updates.data`
    # (a scalar) at the scattered column — emit a `(n, out_size)` BCOO
    # directly with n entries.
    dnums = params.get("dimension_numbers")
    out_size = _simple_1d_scatter_out_size(dnums, operand, updates.n, n)
    if out_size is not None:
        values = jnp.broadcast_to(jnp.asarray(updates.data), (n,))
        return _diag_scatter_simple_1d_bcoo(values, n, out_size, scatter_indices)
    raise NotImplementedError(
        f"scatter_add of a ConstantDiagonal with dimension numbers {dnums} "
        f"is not supported. If you require this, please raise a github issue "
        f"at https://github.com/jpbrodrick89/lineaxpr/issues detailing your "
        f"use case."
    )


@scatter_add_op.register(Diagonal) # pyrefly: ignore [bad-argument-type]
def _(updates, *, n, operand, scatter_indices, **params):
    # Diagonal as scatter updates: each output row k contributes
    # `updates.data[k]` at the scattered column. Same structure as
    # ConstantDiagonal but per-row values.
    dnums = params.get("dimension_numbers")
    out_size = _simple_1d_scatter_out_size(dnums, operand, updates.n, n)
    if out_size is not None:
        return _diag_scatter_simple_1d_bcoo(
            updates.data, n, out_size, scatter_indices)
    raise NotImplementedError(
        f"scatter_add of a Diagonal with dimension numbers {dnums} is not "
        f"supported. If you require this, please raise a github issue at "
        f"https://github.com/jpbrodrick89/lineaxpr/issues detailing your use "
        f"case."
    )
