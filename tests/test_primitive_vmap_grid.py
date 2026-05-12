"""Per-primitive `sparsify`-vs-dense Jacobian tests parameterised over
vmap (in_axes, out_axes) ∈ {-1, 0, 1}² and seed kind.

The column-independence invariant (Phase B): the walker is a
sparsify-style transform tracking the Jacobian, which acts on each
COLUMN of a 2D operand independently. With `vmap(in=±1, out=±1)`
(batch at last axis), the walker's output should match dense vmap
for any non-transposed LinOp seed.

`(in=0, *)` cells are NOT design targets — under `in_axes=0`, vmap
batches over rows, which is incompatible with the column-independent
walker — but in practice many primitives' rules handle them
transparently. Each test specifies its own passing set; cells outside
the set xfail(strict=False).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.experimental import sparse

from lineaxpr import Identity, sparsify
from lineaxpr._linops.ellpack import BEllpack


# Design target: `materialize` (and therefore `jacfwd` / `jacrev` /
# `hessian`) uses `vmap(in_axes=-1, out_axes=-1)`. The grid covers
# `in_ax ∈ {-1, 1}, out_ax = -1`. `out_ax != -1` would force vmap to
# insert a closing transpose that crosses V with a primal-out absorbed
# into the BE batch axis (BE struct can't natively represent that;
# would require a multi-primal-out refactor). `in_ax=0` is the legacy
# in-place layout, also not a design target. Both excluded rather
# than xfail'd to avoid hiding regressions in unrelated cells.
_AXES_IN = (-1, 1)
_AXES_OUT = (-1,)


def _grid(out_axes=_AXES_OUT, passing=None):
    """Build the parameter grid for `in_ax ∈ {-1, 1}, out_ax = -1`."""
    del passing  # legacy arg kept for callers; all cells are passing now
    cells = []
    for seed_kind in ("Identity", "BEllpack"):
        for in_ax in _AXES_IN:
            for out_ax in out_axes:
                pid = f"{seed_kind}-{in_ax}-{out_ax}"
                cells.append(pytest.param(seed_kind, in_ax, out_ax, id=pid))
    return cells


GRID = _grid()
REDUCE_SUM_GRID = _grid()

# Legacy aliases — all the same grid now.
GRIDGRID = GRID
REDUCE_SUM_GRIDGRID = REDUCE_SUM_GRID
GRID_IDENTITY_EXT = GRID


def _bcast_grid(out_axes=_AXES_OUT, passing=None):
    """Bcast+prim composition grid (same axes as `_grid`)."""
    del passing
    return _grid(out_axes=out_axes)


BCAST_GRID = _bcast_grid()
BCAST_REDUCE_SUM_GRID = _bcast_grid()
BCAST_GRID_IDENTITY_EXT = BCAST_GRID
BCAST_REDUCE_SUM_GRID_IDENTITY_EXT = _bcast_grid()
BCAST_GRID_IDENTITY_ONLY = _bcast_grid()


def _densify(linop):
    if hasattr(linop, "todense"):
        return np.asarray(linop.todense())
    return np.asarray(linop)


def _make_seed(seed_kind: str, n: int, dtype):
    if seed_kind == "Identity":
        seed_linop = Identity(n, dtype=dtype)
        return seed_linop, np.asarray(seed_linop.todense())
    if seed_kind == "BEllpack":
        # Asymmetric single-band: M[i, (i+1) % n] = i + 1. No row equals
        # its column index, so any row/col confusion is detectable.
        cols = np.array([(i + 1) % n for i in range(n)], dtype=np.int64)
        data = jnp.asarray(np.arange(1, n + 1), dtype=dtype)
        be = BEllpack(start_row=0, end_row=n, in_cols=(cols,),
                      data=data, out_size=n, in_size=n)
        return be, np.asarray(be.todense())
    raise ValueError(f"unknown seed_kind: {seed_kind}")


def _seed_variants(seed_linop, seed_kind, n, dtype):
    """Yield `(variant_name, seed)` pairs that represent the *same*
    logical matrix in different LinOp forms. `sparsify(lin_fn)` applied
    to each should produce equivalent outputs.

    Invariants tested:
    - Any seed: native form vs `seed.to_bcoo()`.
    - Identity seed only: also Diagonal(ones) and BE_T-with-identity-pattern
      (alternative structural reps of the identity matrix)."""
    from lineaxpr._linops.diagonal import Diagonal
    yield "native", seed_linop
    yield "bcoo", seed_linop.to_bcoo()
    if seed_kind == "Identity":
        yield "Diagonal", Diagonal(jnp.ones(n, dtype=dtype))
        # BE representation of identity. T=False matches the test grid's
        # `vmap(in_axes ∈ {-1, 1})` convention (V at axis -1). For
        # symmetric matrices like identity, T=True and T=False encode the
        # same dense matrix, but the V-axis convention must match what
        # downstream rules expect.
        cols = np.arange(n, dtype=np.int64)
        data = jnp.ones(n, dtype=dtype)
        yield "BE_F", BEllpack(
            start_row=0, end_row=n, in_cols=(cols,), data=data,
            out_size=n, in_size=n, transposed=False)


def _check(prim_name, partial_prim, y, seed_kind, in_ax, out_ax):
    n = y.size
    seed_linop, seed_dense = _make_seed(seed_kind, n, y.dtype)
    lin_fn = jax.linearize(partial_prim, y)[1]
    vmapped = jax.vmap(lin_fn, in_axes=in_ax, out_axes=out_ax)
    ref = np.asarray(vmapped(jnp.asarray(seed_dense)))

    # Run sparsify on each equivalent seed representation and check:
    #   1. dense output matches the dense vmap reference.
    #   2. cross-variant format/nse equality where the variants
    #      produced the same output type.
    variant_outs: dict[str, object] = {}
    for variant_name, variant_seed in _seed_variants(
            seed_linop, seed_kind, n, y.dtype):
        out = sparsify(vmapped)(variant_seed)
        variant_outs[variant_name] = out
        np.testing.assert_allclose(
            _densify(out), ref, atol=1e-10, rtol=1e-10,
            err_msg=(f"{prim_name} seed={seed_kind} variant={variant_name} "
                     f"(in={in_ax}, out={out_ax})"),
        )

    items = list(variant_outs.items())
    for i, (n1, o1) in enumerate(items):
        for n2, o2 in items[i + 1:]:
            if type(o1) is not type(o2):
                continue
            ctx = (f"{prim_name} seed={seed_kind} (in={in_ax}, out={out_ax}): "
                   f"{n1} vs {n2}")
            if isinstance(o1, sparse.BCOO):
                assert o1.nse == o2.nse, (
                    f"{ctx} BCOO nse {o1.nse} vs {o2.nse}")
            elif isinstance(o1, BEllpack):
                assert (o1.out_size, o1.in_size, o1.k, o1.transposed) == (
                    o2.out_size, o2.in_size, o2.k, o2.transposed), (
                    f"{ctx} BE shape/k/transposed mismatch")


# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed_kind,in_ax,out_ax", GRIDGRID)
def test_identity(seed_kind, in_ax, out_ax):
    n = 6
    y = jnp.linspace(0.1, 1.0, n)
    _check("identity", lambda x: x, y, seed_kind, in_ax, out_ax)


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", GRIDGRID)
def test_slice(seed_kind, in_ax, out_ax):
    n = 6
    partial_prim = functools.partial(
        lax.slice, start_indices=(1,), limit_indices=(5,), strides=(1,),
    )
    y = jnp.linspace(0.1, 1.0, n)
    _check("slice", partial_prim, y, seed_kind, in_ax, out_ax)


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", GRIDGRID)
def test_pad(seed_kind, in_ax, out_ax):
    n = 6
    partial_prim = functools.partial(
        lax.pad, padding_value=0.0, padding_config=((2, 2, 0),),
    )
    y = jnp.linspace(0.1, 1.0, n)
    _check("pad", partial_prim, y, seed_kind, in_ax, out_ax)


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", GRIDGRID)
def test_reshape(seed_kind, in_ax, out_ax):
    n = 6
    y = jnp.linspace(0.1, 1.0, n)
    _check("reshape", lambda x: x.reshape(2, 3), y, seed_kind, in_ax, out_ax)


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", GRIDGRID)
def test_rev(seed_kind, in_ax, out_ax):
    n = 6
    y = jnp.linspace(0.1, 1.0, n)
    _check("rev", lambda x: lax.rev(x, dimensions=(0,)), y, seed_kind, in_ax, out_ax)


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", REDUCE_SUM_GRIDGRID)
def test_reduce_sum(seed_kind, in_ax, out_ax):
    n = 6
    y = jnp.linspace(0.1, 1.0, n)
    _check("reduce_sum", lambda x: jnp.sum(x), y, seed_kind, in_ax, out_ax)


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", GRIDGRID)
def test_squeeze(seed_kind, in_ax, out_ax):
    n = 6
    y = jnp.linspace(0.1, 1.0, n)
    _check("squeeze",
           lambda x: jnp.squeeze(x.reshape(n, 1), axis=1),
           y, seed_kind, in_ax, out_ax)


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", GRIDGRID)
def test_concatenate(seed_kind, in_ax, out_ax):
    n = 6
    y = jnp.linspace(0.1, 1.0, n)
    _check("concatenate",
           lambda x: jnp.concatenate([x[:3], x[3:]]),
           y, seed_kind, in_ax, out_ax)


# ---------------------------------------------------------------------------
# Scatter-add via `arr.at[...].add(...)` — patterns plausible from
# user-written linear functions. The BE scatter_add handler's input
# space depends on which dnums forms JAX emits and what updates type
# flows in. Findings (probed empirically):
#
#   pattern                           dnums (post-vmap)         status
#   ────────────────────────────────  ────────────────────────  ───────
#   arr.at[idx].add(x[idx2])          uw=(0,)  iw=(1,) sd=(1,)  handled
#   arr.at[perm].add(x)               uw=(0,)  iw=(1,) sd=(1,)  handled
#   arr.at[::k].add(x)                uw=(0,)  iw=(1,) sd=(1,)  handled
#   arr.at[i:j].add(x[:k])            uw=(0,1) iw=()  sd=(1,)   handled
#   arr.at[idx_2d].add(x[perms_2d])   uw=(0,)  iw=(1,) sd=(1,)  handled
#                                     (n_batch>=1 updates path)
#   arr.at[idx].add(rows) on (n,W)    uw=(0,2) iw=(1,) sd=(1,)  NotImpl
#   arr.at[idx[:,None]]…size-1 kept   (JAX squeezes to above)   —
#   nested vmap inside lin_fn         uw=(0,1) iw=(2,) sd=(2,)  NotImpl
#
# All handled forms route through `_be_scatter_remap_to_bcoo` (single
# unbatched BE) or its per-slice version (batched BE, n_batch>=1,
# e.g. from 2D-indexed gather-then-scatter chains). out_idx_flat is
# synthesised per slice: gather from scatter_indices for the scalar
# forms; `start + arange(K)` for the kept-window single-shot form.

@pytest.mark.parametrize("seed_kind,in_ax,out_ax", GRIDGRID)
def test_scatter_at_idx_scalar(seed_kind, in_ax, out_ax):
    """`arr.at[idx].add(x[idx2])` — vmapped scatter_scalar with BE_T(k=1)
    updates. The dominant pattern in the sif2jax sweep (CMPC/DUAL class)."""
    n = 6
    y = jnp.linspace(0.1, 1.0, n)
    out_idx = jnp.array([1, 3, 5])
    in_idx = jnp.array([0, 2, 4])
    _check("scatter_at_idx_scalar",
           lambda x: jnp.zeros(n).at[out_idx].add(x[in_idx]),
           y, seed_kind, in_ax, out_ax)


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", GRIDGRID)
def test_scatter_at_perm_idx(seed_kind, in_ax, out_ax):
    """`arr.at[perm].add(x)` — full permutation; same dnums as
    `test_scatter_at_idx_scalar` (vmapped scatter_scalar)."""
    n = 12
    k = 6
    y = jnp.linspace(0.1, 1.0, k)
    perm = np.array([6, 4, 2, 1, 3, 5])
    _check("scatter_at_perm_idx",
           lambda x: jnp.zeros(n).at[perm].add(x),
           y, seed_kind, in_ax, out_ax)


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", GRIDGRID)
def test_scatter_at_stride(seed_kind, in_ax, out_ax):
    """`arr.at[::k].add(x)` — strided slice; lowers to scatter_add with
    same vmapped scatter_scalar dnums as the index-array form."""
    n = 12
    k = 6
    y = jnp.linspace(0.1, 1.0, k)
    _check("scatter_at_stride",
           lambda x: jnp.zeros(n).at[::2].add(x),
           y, seed_kind, in_ax, out_ax)


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", GRIDGRID)
def test_scatter_at_2d_gather_2d_idx(seed_kind, in_ax, out_ax):
    """`jnp.zeros(N).at[idx_2d].add(x[perms_2d])` — 2D-indexed gather
    feeding a 2D-indexed scatter. The gather produces BE_T updates with
    `n_batch=1`, exercising the per-slice BCOO concat fallback in the
    BE handler (the n_batch>=1 path). Same dnums as scatter_scalar
    (`uw=(0,) iw=(1,) sd=(1,)`) — the difference is the batched
    updates form.

    Pre-refactor this went through the now-removed `_add_chain`
    static-BE-pieces path. The pattern also fires through Hessian
    extraction; see `test_mixed_flag_be_add_via_scatter_dup` for the
    Hessian-equivalent."""
    n = 6
    y = jnp.linspace(0.1, 1.0, n)
    perms_2d = np.array([[0, 1, 2], [3, 4, 5]])
    out_idx_2d = np.array([[1, 2, 3], [4, 5, 6]])
    _check("scatter_at_2d_gather_2d_idx",
           lambda x: jnp.zeros(8).at[out_idx_2d].add(x[perms_2d]),
           y, seed_kind, in_ax, out_ax)


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", GRIDGRID)
def test_scatter_at_unique_perm(seed_kind, in_ax, out_ax):
    """`arr.at[perm].add(x[in_idx], unique_indices=True)` — perm is a
    full permutation of [0, n) and the user opts in via
    `unique_indices=True`. With BE updates from the upstream gather,
    the BE scatter handler routes through `_be_build_via_scatter`
    (scatter-set, no argsort)."""
    n = 6
    y = jnp.linspace(0.1, 1.0, n)
    out_perm = np.array([4, 2, 1, 0, 3, 5])
    in_idx = jnp.array([5, 0, 3, 2, 1, 4])
    _check("scatter_at_unique_perm",
           lambda x: jnp.zeros(n).at[out_perm].add(
               x[in_idx], unique_indices=True),
           y, seed_kind, in_ax, out_ax)


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", GRIDGRID)
def test_scatter_at_static_slice(seed_kind, in_ax, out_ax):
    """`arr.at[i:j].add(x[:k])` — static slice. JAX lowers via scatter_add
    with kept-window single-shot dnums (uw=(0,) iw=() sd=(0,)); vmap
    shifts to uw=(0,1) iw=() sd=(1,). Handler synthesises
    `out_idx = start + arange(K)` and routes through the standard
    `_be_scatter_remap_to_bcoo` path."""
    n = 6
    y = jnp.linspace(0.1, 1.0, n)
    _check("scatter_at_static_slice",
           lambda x: jnp.zeros(n).at[1:4].add(x[:3]),
           y, seed_kind, in_ax, out_ax)


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", GRIDGRID)
@pytest.mark.xfail(strict=True, reason=(
    "Multi-element kept-window scatter (uw=(0,2) iw=(1,) sd=(1,)) is "
    "not implemented in the BE handler — fires NotImplementedError. "
    "Aspirational target; see ellpack_indexing.py."
))
def test_scatter_at_idx_2d_kept(seed_kind, in_ax, out_ax):
    """`arr.at[idx].add(rows)` with operand shape `(n, W)` and rows
    shape `(K, W)` — a kept window of size W>1 along axis 1. Under
    vmap this produces uw=(0, 2) iw=(1,) sd=(1,) which the BE handler
    does not currently accept (would need real multi-element kept
    structural emit, not the trivial `arange` synthesis used for
    single-shot kept)."""
    n = 6
    y = jnp.linspace(0.1, 1.0, n)
    out_idx = jnp.array([1, 3, 5])
    _check("scatter_at_idx_2d_kept",
           lambda x: jnp.zeros((n, 2)).at[out_idx].add(x[:6].reshape(3, 2)).flatten(),
           y, seed_kind, in_ax, out_ax)


# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed_kind,in_ax,out_ax", GRIDGRID)
def test_broadcast_in_dim_leading_size2(seed_kind, in_ax, out_ax):
    """1D → 2D leading-axis size-2 expansion. Vmap'd: 2D → 3D."""
    n = 6
    y = jnp.linspace(0.1, 1.0, n)
    _check("broadcast_in_dim_leading_size2",
           lambda x: jnp.broadcast_to(x[None, :], (2, n)),
           y, seed_kind, in_ax, out_ax)


@pytest.mark.parametrize(
    "seed_kind,in_ax,out_ax",
    # All cells pass except the asymmetric-BE seed under
    # `in_ax=0, out_ax=-1`: the rewritten chain ends in a transpose
    # `perm=(1, 2, 0)` that places V at a mid (batch-crossing)
    # position, which BE's structural representation can't hold —
    # under in_ax=0 with transposed=False seed the BE convention's V
    # axis disagrees with vmap's. The other in_ax=0 cells happen to
    # avoid the cross-V transpose.
    _grid(passing={
        "Identity": GRID,
        "BEllpack": GRID,
    }),
)
def test_broadcast_in_dim_leading_size1(seed_kind, in_ax, out_ax):
    """1D → 2D leading-axis size-1 (`x[None, :]`). Vmap'd: 2D → 3D.
    Mirrors sweep's `bd=(1,)` closure pattern but on a traced operand."""
    n = 6
    y = jnp.linspace(0.1, 1.0, n)
    _check("broadcast_in_dim_leading_size1",
           lambda x: x[None, :],
           y, seed_kind, in_ax, out_ax)


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", GRID_IDENTITY_EXT)
def test_broadcast_in_dim_trailing_size1(seed_kind, in_ax, out_ax):
    """1D → 2D trailing-axis size-1 (`x[:, None]`). Vmap'd: 2D → 3D.
    Mirrors sweep's `bd=(0,)` traced pattern (BENNETT5LS, TRIGON1, etc.)."""
    n = 6
    y = jnp.linspace(0.1, 1.0, n)
    _check("broadcast_in_dim_trailing_size1",
           lambda x: x[:, None],
           y, seed_kind, in_ax, out_ax)


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", GRID_IDENTITY_EXT)
def test_broadcast_in_dim_trailing_size3(seed_kind, in_ax, out_ax):
    """1D → 2D trailing-axis broadcast to size 3. Vmap'd: 2D → 3D."""
    n = 6
    y = jnp.linspace(0.1, 1.0, n)
    _check("broadcast_in_dim_trailing_size3",
           lambda x: jnp.broadcast_to(x[:, None], (n, 3)),
           y, seed_kind, in_ax, out_ax)


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", GRIDGRID)
def test_dot_general_matvec(seed_kind, in_ax, out_ax):
    n = 6
    M = jnp.asarray(np.arange(n * n).reshape(n, n).astype(np.float64))
    y = jnp.linspace(0.1, 1.0, n)
    _check("dot_general", lambda x: M @ x, y, seed_kind, in_ax, out_ax)


# ---------------------------------------------------------------------------
# broadcast_in_dim composed with each downstream primitive.
#
# Tracks failure modes for the eventual full removal of the dispatch-op
# `[:-1]` walk-frame strip. Each test pre-broadcasts the operand (so the
# downstream primitive's operand has a non-trivial broadcast in its
# lineage) and then applies the primitive. xfails are expected today —
# the strip-friendly broadcast_in_dim_op output is shape-compatible with
# walk-frame dispatch ops, but a fully strip-free convention will need
# every downstream prim's dispatch to handle the new operand shape too.
# ---------------------------------------------------------------------------


def _bcast_then(prim_fn):
    """Return a fn that broadcasts `x` to (n, 3) trailing then applies prim_fn.

    Squeeze brings the result back to 1D in the size-3 broadcast axis being
    summed by the trailing prim — keeps composition shape-compatible with
    the 1D-input primitives in the grid.
    """
    def f(x):
        x2 = jnp.broadcast_to(x[:, None], (x.shape[0], 3))
        return prim_fn(x2.sum(axis=1))
    return f


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", BCAST_GRID_IDENTITY_EXT)
def test_bcast_then_slice(seed_kind, in_ax, out_ax):
    n = 6
    y = jnp.linspace(0.1, 1.0, n)
    _check("bcast+slice",
           _bcast_then(lambda x: lax.slice(x, (1,), (5,), (1,))),
           y, seed_kind, in_ax, out_ax)


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", BCAST_GRID_IDENTITY_EXT)
def test_bcast_then_pad(seed_kind, in_ax, out_ax):
    n = 6
    y = jnp.linspace(0.1, 1.0, n)
    _check("bcast+pad",
           _bcast_then(lambda x: lax.pad(x, 0.0, ((2, 2, 0),))),
           y, seed_kind, in_ax, out_ax)


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", BCAST_GRID_IDENTITY_EXT)
def test_bcast_then_reshape(seed_kind, in_ax, out_ax):
    n = 6
    y = jnp.linspace(0.1, 1.0, n)
    _check("bcast+reshape",
           _bcast_then(lambda x: x.reshape(2, 3)),
           y, seed_kind, in_ax, out_ax)


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", BCAST_GRID_IDENTITY_EXT)
def test_bcast_then_rev(seed_kind, in_ax, out_ax):
    n = 6
    y = jnp.linspace(0.1, 1.0, n)
    _check("bcast+rev",
           _bcast_then(lambda x: lax.rev(x, dimensions=(0,))),
           y, seed_kind, in_ax, out_ax)


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", BCAST_REDUCE_SUM_GRID_IDENTITY_EXT)
def test_bcast_then_reduce_sum(seed_kind, in_ax, out_ax):
    n = 6
    y = jnp.linspace(0.1, 1.0, n)
    _check("bcast+reduce_sum",
           _bcast_then(lambda x: jnp.sum(x)),
           y, seed_kind, in_ax, out_ax)


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", BCAST_GRID_IDENTITY_EXT)
def test_bcast_then_concatenate(seed_kind, in_ax, out_ax):
    n = 6
    y = jnp.linspace(0.1, 1.0, n)
    _check("bcast+concatenate",
           _bcast_then(lambda x: jnp.concatenate([x[:3], x[3:]])),
           y, seed_kind, in_ax, out_ax)


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", BCAST_GRID_IDENTITY_ONLY)
def test_bcast_then_dot_general(seed_kind, in_ax, out_ax):
    n = 6
    M = jnp.asarray(np.arange(n * n).reshape(n, n).astype(np.float64))
    y = jnp.linspace(0.1, 1.0, n)
    _check("bcast+dot_general",
           _bcast_then(lambda x: M @ x),
           y, seed_kind, in_ax, out_ax)


# ---------------------------------------------------------------------------
# Outer-product-with-closure-row regression (HATFLDFL pattern)
#
# The linearized hvp of `f(x) = sum(power(x[i], T))` (T a length-k
# closure vector) emits `mul(broadcast_in_dim(traced_1D, bd=(0,)),
# broadcast_in_dim(closure_T, bd=(1,)))` — a (V, 1)*(1, k) outer-product
# pattern. The mul rule's dense fallback once special-cased
# `scale.shape[-1] == dense.shape[-2]` and inserted a trailing axis,
# silently dropping the (1, k) closure row's broadcast. That collapsed
# accumulated contributions and produced an asymmetric, off-by-2x
# Hessian for HATFLDFL/HATFLDFLS.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", GRID_IDENTITY_EXT)
def test_outer_with_closure_row(seed_kind, in_ax, out_ax):
    """Linearized form: dx[i] -> dx[:, None] * c[None, :] — 1D in,
    2D out with a closure row vector. Exercises the mul rule path
    that accidentally collapsed the row broadcast."""
    n = 6
    c = jnp.asarray(np.arange(1, 4, dtype=np.float64))  # closure (3,)
    y = jnp.linspace(0.5, 1.0, n)
    _check("outer_with_closure_row",
           lambda x: x[:, None] * c[None, :],
           y, seed_kind, in_ax, out_ax)


# ---------------------------------------------------------------------------
# select_n closure-zero alignment regression (BENNETT5LS pattern)
#
# `f(b) = sum((b[1] + c) ** b[2])` with c a length-k closure (k != n)
# linearizes (via grad → jvp) to a chain that emits select_n with mixed
# operand layouts: traced cases come through with V at axis 0 (from a
# transposed-BE → densify path), closure cases get expanded with a
# zero V tensor. The select_n rule used to expand closures with V at
# axis -1 unconditionally, then squeezed leading axes regardless of
# size, which sliced-not-squeezed when shape[0] > 1 — yielding a
# mismatched (V, k) vs (k, V) pair that broadcast_shapes rejected.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", GRIDGRID)
def test_pow_with_closure(seed_kind, in_ax, out_ax):
    """Linearised-grad of `sum((b[1] + c) ** b[2])` for a length-k>n
    closure c. Exercises select_n's mixed-V-position case densification."""
    n = 6
    c = jnp.linspace(0.1, 1.0, 4)  # k != n
    y = jnp.linspace(0.4, 0.9, n)
    g = jax.grad(lambda b: jnp.sum((b[1] + c) ** b[2]))
    _check("pow_with_closure", g, y, seed_kind, in_ax, out_ax)


# ---------------------------------------------------------------------------
# scale_scalar/scale_per_out_row preserve-transposed regression
# (LEVYMONT5 pattern)
#
# `scale_scalar` and `scale_per_out_row` on BEllpack constructed the
# new BE without forwarding `transposed=op.transposed`, so a transposed
# BE passing through the mul rule's scalar-like path silently became
# untransposed. Downstream pad/add then saw an axis-swapped BE and
# crashed with `(1, 3) vs (2, 2)`-style shape mismatches.
#
# MWE: `f(x) = x[0]**2 + sum(x[:-1]**2)` — produces a chain
# `slice → transpose(boundary flip) → squeeze → mul scalar` where the
# scalar mul drops the flag.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", GRIDGRID)
def test_scalar_plus_sliced_sq(seed_kind, in_ax, out_ax):
    """Linearised-grad of `x[0]**2 + sum(x[:-1]**2)`. Hits scale_scalar
    on a transposed BE; bug was the result coming back untransposed."""
    n = 6
    y = jnp.linspace(0.4, 0.9, n)
    g = jax.grad(lambda x: x[0] ** 2 + jnp.sum(x[:-1] ** 2))
    _check("scalar_plus_sliced_sq", g, y, seed_kind, in_ax, out_ax)


# ---------------------------------------------------------------------------
# Concatenate-with-closure-zero V-position alignment regression
# (BROYDN7D pattern)
#
# `f(y) = sum(concat([zeros(1), y[:-1]])**2)` chains a closure-zero
# concatenated with a traced slice. When the traced operand is a
# transposed-BE → densify chain (V at 0), the concat rule's closure
# zero path used to insert V at -1, producing operands like (1, V) and
# (V, k) that lax.concatenate refused to combine.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", GRIDGRID)
def test_concat_zero_with_slice(seed_kind, in_ax, out_ax):
    """Linearised-grad of `sum(concat([zeros(1), y[:-1]])**2)`.
    Hits concat's dense fallback with mixed-V-position operands."""
    n = 6
    y = jnp.linspace(0.4, 0.9, n)
    g = jax.grad(lambda y: jnp.sum(jnp.concatenate(
        [jnp.zeros(1, dtype=y.dtype), y[:-1]]) ** 2))
    _check("concat_zero_with_slice", g, y, seed_kind, in_ax, out_ax)


# ---------------------------------------------------------------------------
# select_n preserve-transposed regression (BROYDN7D pattern)
#
# `_select_n_rule`'s structural fast path constructed the output BE
# without forwarding `transposed=first.transposed`. Inside-vmap chains
# that hit select_n via the abs(x)**p sign-branch jvp would emerge
# untransposed even though all operands were transposed=True, leading
# to downstream pad/add operating on the wrong axis (V vs out swap).
#
# MWE: `f(y) = sum(abs(y[:half] + y[half:])**2)` — `abs` introduces
# select_n; the structural path's flag-drop produced a (3, 9)-shape
# pad output where jaxpr expected (6, 6).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", GRIDGRID)
def test_abs_split_sum(seed_kind, in_ax, out_ax):
    """Linearised-grad of `sum(abs(y[:half] + y[half:])**2)`.
    Hits select_n's structural path on transposed BEs; bug was the
    result coming back untransposed."""
    n = 6
    half = n // 2
    y = jnp.linspace(0.4, 0.9, n)
    g = jax.grad(lambda y: jnp.sum(jnp.abs(y[:half] + y[half:]) ** 2))
    _check("abs_split_sum", g, y, seed_kind, in_ax, out_ax)


# ---------------------------------------------------------------------------
# select_n V-at-0 dense-fallback regression (SBRYBND boundary pattern)
#
# `_select_n_rule`'s dense fallback inferred V position from the
# traced operand's dense shape — `shape[0]==n, shape[-1]!=n` ⇒ V-at-0.
# When the traced operand was a square `(n, n)` dense ndarray (built
# upstream via broadcast_in_dim+pad of a (V,) vector), the heuristic
# was undecided and defaulted to V-at-(-1), but the rest of the chain
# was V-at-0. The closure-zero case got built with V at the wrong
# axis, scrambling the `select_n` output.
#
# MWE: `f(y) = (y[2] + where(mask, slice(pad(-y**2)), slice(pad(-y**3)))[2])**2`.
# The mixed-mask `where` propagates traced gradient through the
# linearised-grad chain into a square `(n, n)` ndarray going into a
# downstream `select_n` dense fallback.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed_kind,in_ax,out_ax",
                         GRID)
def test_where_padded_slices_v_at_0(seed_kind, in_ax, out_ax):
    """Linearised-grad of a single residual depending on `where(mask,
    slice(pad(g(y))), slice(pad(h(y))))[2]**2`. Exercises the
    `select_n` dense fallback under V-at-0 with a square traced shape."""
    n = 5
    lb = 2
    y = jnp.linspace(0.5, 2.0, n)

    def g(y):
        nl_sq = -y ** 2
        nl_cb = -y ** 3
        nl_sq_padded = jnp.concatenate([jnp.zeros(lb, y.dtype), nl_sq])
        nl_cb_padded = jnp.concatenate([jnp.zeros(lb, y.dtype), nl_cb])
        mask = jnp.arange(n) < lb
        nsq = nl_sq_padded[1 : 1 + n]
        ncb = nl_cb_padded[1 : 1 + n]
        return jnp.array(
            (y[2] + jnp.where(mask, nsq, ncb)[2]) ** 2
        )
    grad_g = jax.grad(g)
    _check("where_padded_slices_v_at_0", grad_g, y, seed_kind, in_ax, out_ax)


# ---------------------------------------------------------------------------
# SBRYBND-class minimum trigger: pad+slice+where + Identity-add + quadratic.
#
# `f(y) = sum((y + where(mask, pad+slice(g1(y)), pad+slice(g2(y))))^2)`
# where `g1`, `g2` are different linear functions of `y`. The
# residual `res = y + where(...)` is linear in `y` (so the analytical
# Hessian collapses to `2 * J^T J`), yet the structural BE+BE
# same-cols select_n path in `_select_n_rule` produces a merged BE
# that downstream `linearize(grad(f))`'s _where1 (the where backward)
# splits incorrectly — H[1,1] off by 12 at n=4.
#
# Each ingredient is necessary: removing the `y +` term, the
# pad/slice (so where takes Diagonal cases directly), the `sum²` outer,
# OR making both branches identical fixes the result. See
# `docs/RESEARCH_NOTES.md` (and the `project_sbrybnd_select_n_bug`
# memory) for the full reduction.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", GRID)
def test_grad_where_padded_slices_sumsq(seed_kind, in_ax, out_ax):
    """`jax.grad` of a SBRYBND-class sum-of-squares over a where with
    pad+slice cases on each branch. Triggers the structural BE+BE
    select_n correctness bug at the boundary row of `mask`."""
    n = 4
    y = jnp.linspace(0.5, 1.5, n)

    def f(y):
        sq_region = jnp.arange(n) < 2
        nb1 = jnp.concatenate([jnp.zeros(1, y.dtype), -y])[:n]
        nb2 = jnp.concatenate([jnp.zeros(1, y.dtype), 2 * y])[:n]
        res = y + jnp.where(sq_region, nb1, nb2)
        return jnp.sum(res ** 2)
    grad_f = jax.grad(f)
    _check("grad_where_padded_slices_sumsq", grad_f, y, seed_kind, in_ax, out_ax)


# ---------------------------------------------------------------------------
# Gather pass-through regression (HADAMALS / `jnp.diagonal`-class)
#
# The dense gather rule did Phase-A walk-frame indexing tricks
# (`op[row_idx]`, `op[row_idx][..., None, :]`) that only matched the
# 1D-primal point-gather patterns. `jnp.diagonal` of a reshape emits a
# multi-axis gather (`offset_dims=(0,), collapsed_slice_dims=(1, 2),
# slice_sizes=(V, 1, 1)`) under vmap — none of the special-cases
# matched, falling through to a wrong `op[row_idx]` that lost the
# 2D-index → flat-output mapping.
#
# Fix: just call `lax.gather(op, start_indices, **params)` directly
# under Phase B (jaxpr params already correctly index the operand).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed_kind,in_ax,out_ax",
                         GRID)
def test_diagonal_of_reshape(seed_kind, in_ax, out_ax):
    """Linearised-grad of `sum(diagonal(y.reshape(n,n))**2)`.
    Hits the dense gather rule with `lax.platform_dependent`-emitted
    `slice_sizes=(V, 1, 1)` pattern that the old special-cases missed."""
    n = 4
    y = jnp.linspace(0.4, 0.9, n * n)
    g = jax.grad(lambda y: jnp.sum(jnp.diagonal(y.reshape(n, n)) ** 2))
    _check("diagonal_of_reshape", g, y, seed_kind, in_ax, out_ax)


# ---------------------------------------------------------------------------
# Arrowhead-pattern row-vector broadcast regression
#
# `f(x) = 0.5*sum(x**2) + x[0]*sum(x[1:])` (n=3) emits a chain
# `slice → reduce_sum → mul → broadcast_in_dim` where the
# broadcast_in_dim takes a row-vector BE (out_size=1) of shape (1, 3)
# and applies `bd=(0,) shape=(3, 1)` — V at output axis 0, NOT at -1.
# The walker's `[:-1]` strip removed the wrong slot (the new singleton
# primal instead of V), structural "tile to N rows" branch fired, and
# produced shape (3, 3) where jaxpr expected (3, 1).
#
# Sticking-plaster fix: detect this row-vector + V-at-output-front
# pattern and densify. Loses any structural sparsity for this case
# (acceptable; broadcast was already losing sparsity broadly).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed_kind,in_ax,out_ax", GRIDGRID)
def test_arrowhead_pattern(seed_kind, in_ax, out_ax):
    """Linearised-grad of arrowhead Hessian.
    Hits the row-vector BE broadcast where V is at output axis 0."""
    n = 6
    y = jnp.linspace(0.4, 0.9, n)
    g = jax.grad(lambda x: 0.5 * jnp.sum(x**2) + x[0] * jnp.sum(x[1:]))
    _check("arrowhead", g, y, seed_kind, in_ax, out_ax)
