"""add_p rule and its structural helper functions."""

from __future__ import annotations

import os
from functools import singledispatch
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import sparse

from .._linops import (
    BEllpack,
    ColArr,
    ConstantDiagonal,
    Diagonal,
    _bcoo_concat,
    _is_static_col,
    replace_slots,
)
from .promote import promote_formats

# ---------------------------------------------------------------------------
# Tuneable constants (configurable at runtime via env or direct assignment)
# ---------------------------------------------------------------------------

# Cap on `K_total = sum(v.k for v in operands)` for `_add_rule`'s
# partial-match band-dedup scan. Above the cap the scan is skipped and
# the rule falls through to naive band-widening.
#
# Configurable via the `LINEAXPR_BELLPACK_DEDUP_LIMIT` env var, or by
# assigning to `lineaxpr._transform.BELLPACK_DEDUP_LIMIT` at runtime.
#
# Default 200: empirically captures all observed wins across FREUROTH /
# CRAGGLVY / WOODS / CHAINWOO / SROSENBR (K_total ≤ 20), DRCAV1LQ/2LQ
# (K_total up to 39), and NONMSQRT (K_total up to 141). Since the
# dedup uses a hash-based grouping (O(K) at trace time via
# `col.tobytes()` keys), compile-time cost scales linearly in K even
# at large limits — no reason to go lower for a tight budget.
BELLPACK_DEDUP_LIMIT = int(
    os.environ.get("LINEAXPR_BELLPACK_DEDUP_LIMIT", "200")
)

# Minimum K_total to use the 2-operand two-gather reorder path instead of the
# per-band accumulation loop.  For small K the per-band loop emits K cheap
# lax.slice ops that XLA fuses efficiently; the two-gather approach emits 2
# real gather kernels + concat whose overhead dominates at K < threshold.
# Empirical breakeven: regressions confirmed at K≤10 (NONCVXU2/UN K=6,
# BROYDN3DLS K=2-4, EDENSCH K=3-4, LUKSAN12LS K=3-8, BDQRTIC K=6-10);
# wins at K≥15 (DRCAV1LQ/2LQ), K≥72 (NONMSQRT).  Gap between BDQRTIC's
# max K=10 and DRCAV's min K=15 gives clean margin; 12 sits in the middle.
BELLPACK_DEDUP_VECTORISED_MIN = int(
    os.environ.get("LINEAXPR_BELLPACK_DEDUP_VECTORISED_MIN", "12")
)


# ---------------------------------------------------------------------------
# Shared structural helpers (also used by _scatter_add_rule and
# _reduce_sum_rule in materialize.py)
# ---------------------------------------------------------------------------

def _cols_equal(a, b) -> bool:
    """Structural equality test for BEllpack ColArr.

    Recognises three cases:
      * Two `np.ndarray`s: value-equal via `np.array_equal`.
      * Two concrete `jax.Array`s (not Tracers): cast to numpy and
        value-equal. ECF-folded constants land here.
      * Two `jax.core.Tracer`s: same Python object (`is`). Conservative;
        same object guarantees runtime values match.

    Historical context (parked → re-enabled): extending this to
    concrete jax.Array previously caused a 2× regression on NCXU2-class
    chains under `EAGER_CONSTANT_FOLDING=1`. The mechanism:
    `same_cols` dedup collapses operands into a single data-sum →
    cleaner jaxpr → XLA fuses the entire cos-chain INCLUDING the
    downstream `slice_sizes=(1, 1)` gather on the cols_equal `(n, 1)`
    data into one giant kernel. The single-kernel pattern can't
    parallelise the gather's read of d_s from upstream cos output,
    serialising what would otherwise be 4-5 small parallel fusions.

    Fixed by the companion change in `_be_build_from_order_stack`'s
    B=1/dup=1 fast path: for `cols_equal` updates, squeeze the
    trailing 1-axis BEFORE the gather so JAX emits a 1D
    `slice_sizes=(1,)` gather (which XLA keeps in its own fusion)
    rather than a 2D `(1, 1)` gather (which XLA folds into the
    upstream fusion). With that fix, ext-ON is uniformly competitive
    or faster than ext-OFF.
    """
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return a.shape == b.shape and np.array_equal(a, b)
    a_traced = isinstance(a, jax.core.Tracer)
    b_traced = isinstance(b, jax.core.Tracer)
    if a_traced and b_traced:
        return a is b
    if not a_traced and not b_traced:
        a_np = a if isinstance(a, np.ndarray) else np.asarray(a)
        b_np = b if isinstance(b, np.ndarray) else np.asarray(b)
        return a_np.shape == b_np.shape and np.array_equal(a_np, b_np)
    return False


def _broadcast_common_batch(batch_shapes):
    """Return the broadcast shape of a list of batch_shape tuples, or
    None if they're not broadcast-compatible.

    Standard numpy-style right-aligned broadcast: dims of 1 expand to
    match larger; mismatched non-1 dims fail. Mirrors the semantics of
    the `_mul_rule` batch-expand path (ac3c7a6).
    """
    if not batch_shapes:
        return ()
    max_ndim = max(len(s) for s in batch_shapes)
    padded = [(1,) * (max_ndim - len(s)) + s for s in batch_shapes]
    result = []
    for dims in zip(*padded):
        non_one = [d for d in dims if d != 1]
        if not non_one:
            result.append(1)
        elif all(d == non_one[0] for d in non_one):
            result.append(non_one[0])
        else:
            return None
    return tuple(result)


def _broadcast_be_to_batch(be, target_batch_shape):
    """Broadcast a BEllpack's batch_shape to `target_batch_shape`.

    Returns None if the shapes aren't broadcast-compatible. Only
    handles the simple case where every dim of `be.batch_shape` is
    either equal to the corresponding target dim or is 1.
    """
    if be.batch_shape == target_batch_shape:
        return be
    nb = len(target_batch_shape)
    if len(be.batch_shape) != nb:
        return None
    if not all(s == t or s == 1 for s, t in
               zip(be.batch_shape, target_batch_shape)):
        return None
    # Scalar (0-d) data covers any batch shape by definition — keep
    # it 0-d. Otherwise broadcast up to the logical
    # `(*target_batch, nrows, k)`.
    if be.data.ndim == 0:
        new_values = be.data
    else:
        new_values = jnp.broadcast_to(
            be.data_broadcast, target_batch_shape + (be.nrows, be.k))
    # Broadcast cols.
    new_in_cols: list[ColArr] = []
    for c in be.in_cols:
        if not hasattr(c, "ndim") or c.ndim == 1:
            new_in_cols.append(c)
        elif isinstance(c, np.ndarray):
            new_in_cols.append(
                # pyrefly: ignore [bad-argument-type]
                np.broadcast_to(c, target_batch_shape + (be.nrows,))
            )
        else:
            new_in_cols.append(
                jnp.broadcast_to(c, target_batch_shape + (be.nrows,))
            )
    return BEllpack(
        start_row=be.start_row, end_row=be.end_row,
        in_cols=tuple(new_in_cols), data=new_values,
        out_size=be.out_size, in_size=be.in_size,
        batch_shape=target_batch_shape,
    )


def _bcoo_move_v_to_front(bc):
    """BCOO with V at axis -1 → BCOO with V at axis 0, n_batch=0.

    BCOO.transpose forbids permuting batch axes with non-batch axes,
    so the natural `(ndim-1, 0, ..., ndim-2)` permutation we'd need to
    bring V from the trailing axis to the leading axis is unsupported
    for batched BCOOs. We bypass the restriction by flattening the
    batch axes into the index columns and emitting an unbatched
    (n_batch=0) BCOO at the V-at-0 layout.

    Only handles n_dense=0 BCOOs. Returns None on other forms so the
    caller can fall back to densify-and-transpose.
    """
    if not isinstance(bc, sparse.BCOO):
        return None
    if bc.n_dense != 0:
        return None
    n_batch = bc.n_batch
    sh = tuple(bc.shape)
    V = sh[-1]
    sparse_shape = sh[n_batch:]            # includes V at -1
    n_sparse = len(sparse_shape)
    batch_shape = sh[:n_batch]
    B = int(np.prod(batch_shape)) if batch_shape else 1
    nse_per = bc.data.shape[-1]
    # Flatten batch and per-batch nse together.
    flat_data = bc.data.reshape(B * nse_per)
    flat_indices = bc.indices.reshape(B * nse_per, n_sparse)
    if batch_shape:
        # Build per-row batch index columns from a meshgrid.
        grids = np.indices(batch_shape).reshape(n_batch, B)
        batch_cols = np.repeat(grids, nse_per, axis=1).T  # (B*nse, n_batch)
        batch_cols = jnp.asarray(batch_cols, dtype=flat_indices.dtype)
    else:
        batch_cols = jnp.zeros((B * nse_per, 0), dtype=flat_indices.dtype)
    v_col = flat_indices[:, -1:]                # (rows, 1)
    sparse_other = flat_indices[:, :-1]         # (rows, n_sparse - 1)
    new_indices = jnp.concatenate(
        [v_col, batch_cols, sparse_other], axis=1)
    new_shape = (V,) + batch_shape + sparse_shape[:-1]
    return sparse.BCOO((flat_data, new_indices), shape=new_shape)


def _densify_if_wider_than_dense(op, n):
    """Densify a BEllpack whose k >= in_size — no storage win over dense.

    When k >= in_size, the BE stores one band per input column (or more),
    and `values.shape = (*batch, out, k)` already equals dense storage
    `(*batch, out, in_size)`. Any downstream rule that needs to compute
    on it pays BE's bookkeeping overhead for no sparsity benefit. This
    helper is called at emission points in rules that can grow k
    unboundedly (reduce_sum out-axis, add band-widening) to prevent BE
    from carrying effectively-dense state through the rest of the walk.
    """
    if isinstance(op, BEllpack) and op.k >= op.in_size:
        return op.todense()
    return op


def _slice_be_rows(ep, lo, hi):
    """Slice a BEllpack to absolute row range [lo, hi) within its out_size."""
    rel_lo = lo - ep.start_row
    rel_hi = hi - ep.start_row
    new_in_cols = tuple(
        c[rel_lo:rel_hi] if c.ndim == 1 else c[..., rel_lo:rel_hi]
        for c in ep.in_cols
    )
    # Row-uniform layouts (scalar / rows_equal) carry one value per
    # row already — slicing rows is a no-op on storage. cols_equal /
    # full need the actual slice on the nrows axis.
    kind = ep._data_layout_kind()
    if kind in ("scalar", "rows_equal"):
        new_values = ep.data
    else:
        sl = (slice(None),) * ep.n_batch + (slice(rel_lo, rel_hi), slice(None))
        new_values = ep.data[sl]
    return BEllpack(lo, hi, new_in_cols, new_values,
                   ep.out_size, ep.in_size, batch_shape=ep.batch_shape)


# ---------------------------------------------------------------------------
# _add_rule sub-path helpers
# ---------------------------------------------------------------------------

def _add_be_dedup(vals, first, n):
    """Partial-match band dedup for all-BEllpack same-range operands.

    Three layers:

    1. **Same-data merge** (Phase D): if every operand shares the
       exact same `BE.data` field (Python identity) AND that data is
       in a layout that doesn't depend on `k` (scalar 0-d or
       cols_equal `(nrows, 1)`), the merged BE just concatenates
       `in_cols` and keeps the shared data. No band-widen, no
       group dedup. Triggered by NCXU2's `y + y[i1] + y[i2]`-style
       J_g indicator chains where multiple `gather_op(CD)` calls
       inherit the CD's interned 0-d data Tracer.
    2. **Column-key dedup**: bands grouped by `in_cols` equality;
       same-col bands sum.
    3. Fallback band-widen handled in the caller.

    Returns a BEllpack if any dedup applies, otherwise None.
    """
    # Phase D same-data merge. Since all operands share the data
    # tensor (Python `is`), they have the same shape too. We only
    # fire when that shape is independent of `k`:
    #   scalar `()` or `(1, 1)` — covers any output k;
    #   cols_equal `(*batch, nrows, 1)` — covers any output k.
    # rows_equal `(1, k_old)` and full `(nrows, k_old)` would need
    # k_old == sum_k, which doesn't apply when merging distinct
    # operands.
    shared = vals[0].data
    if all(v.data is shared for v in vals[1:]):
        first_kind = vals[0]._data_layout_kind()
        if first_kind in ("scalar", "cols_equal"):
            new_in_cols = tuple(c for v in vals for c in v.in_cols)
            return BEllpack(
                first.start_row, first.end_row,
                new_in_cols, shared,
                first.out_size, first.in_size,
                batch_shape=first.batch_shape,
                transposed=first.transposed,
            )

    K_total = sum(v.k for v in vals)

    # Sentinel-tolerant grouping: bands merge when their cols agree at
    # every position OR at least one is `-1` there. Merged cols carries
    # the union of non-sentinel values. Data sum is correct under the
    # sentinel-data-zero invariant (sentinel positions hold 0, so the
    # contribution from a sentinel band is the partner's value).
    nrows = first.nrows
    all_bands = [c for v in vals for c in v.in_cols]
    group_cols, inverse = _sentinel_merge_groups(all_bands, nrows)

    new_k = len(group_cols)
    if new_k >= K_total:
        return None  # no dedup possible

    # Invariant: each operand's bands are pairwise non-mergeable. With
    # disjoint-merge enabled, the only way two bands of the same operand
    # end up in one group is via a bridge band from another operand
    # that overlap-merges with both — which means the producer of that
    # operand left structurally-mergeable bands that should have been
    # consolidated upstream (via `_dedup_be_cols_equal` or the
    # producing rule's own merge pass).
    # Invariant: each operand's bands are pairwise non-mergeable
    # (sentinel-tolerant). If two of an operand's bands collapse into
    # one group here, the producer didn't call `_dedup_be_cols_equal`
    # before handing the BE to add. The vectorised path below assumes
    # this 1:1 band-per-group-per-operand mapping.
    band_offset = 0
    for vi, v in enumerate(vals):
        within = inverse[band_offset:band_offset + v.k]
        if len(set(within.tolist())) != v.k:
            cols_dump = []
            for c in v.in_cols:
                if isinstance(c, np.ndarray):
                    cols_dump.append(c.tolist())
                elif isinstance(c, slice):
                    cols_dump.append(f"slice({c.start},{c.stop},{c.step})")
                else:
                    cols_dump.append(f"traced({getattr(c, 'shape', '?')})")
            raise AssertionError(
                f"_add_be_dedup: operand[{vi}] has internally-mergeable "
                f"bands. BE shape={v.shape}, k={v.k}, T={v.transposed}, "
                f"nrows={v.nrows}.\n"
                f"  inverse(within)={within.tolist()}\n"
                + "\n".join(f"  [{b}] = {cols_dump[b]}" for b in range(v.k))
            )
        band_offset += v.k

    if len(vals) == 2 and K_total >= BELLPACK_DEDUP_VECTORISED_MIN:
        # Two-gather reorder: gather each operand in [dups | uniq] band
        # order, add the dup slices, concat. dups2 is sorted to match
        # dups1's group order (static np.argsort, zero runtime cost) so
        # v1r[..., i] and v2r[..., i] always correspond to the same group.
        v1, v2 = vals
        inv1 = inverse[:v1.k]
        inv2 = inverse[v1.k:]
        dup_set = set(inv1.tolist()) & set(inv2.tolist())
        dups1 = np.where(np.isin(inv1, list(dup_set)))[0]
        dups2 = np.where(np.isin(inv2, list(dup_set)))[0]
        uniq1 = np.where(~np.isin(inv1, list(dup_set)))[0]
        uniq2 = np.where(~np.isin(inv2, list(dup_set)))[0]
        n_d = len(dups1)
        if n_d == len(dups2):
            dups1_groups = inv1[dups1]
            g_to_pos = {int(g): i for i, g in enumerate(dups1_groups.tolist())}
            dups2_aligned = dups2[np.argsort(
                [g_to_pos[int(inv2[d])] for d in dups2])]
            order1 = np.concatenate([dups1, uniq1])
            order2 = np.concatenate([dups2_aligned, uniq2])
            s1 = bool(np.all(np.diff(order1) >= 0)) if len(order1) > 1 else True
            s2 = bool(np.all(np.diff(order2) >= 0)) if len(order2) > 1 else True
            def _ov(v):
                return v.data_broadcast
            v1r = _ov(v1).at[..., order1].get(
                unique_indices=True, indices_are_sorted=s1)
            v2r = _ov(v2).at[..., order2].get(
                unique_indices=True, indices_are_sorted=s2)
            combined = jnp.concatenate(
                [v1r[..., :n_d] + v2r[..., :n_d],
                 v1r[..., n_d:], v2r[..., n_d:]], axis=-1)
            new_group_cols = [group_cols[int(gi)] for gi in
                             np.concatenate([dups1_groups,
                                             inv1[uniq1],
                                             inv2[uniq2]])]
            new_values = combined
            return _densify_if_wider_than_dense(BEllpack(
                first.start_row, first.end_row,
                tuple(new_group_cols), new_values,
                first.out_size, first.in_size,
                batch_shape=first.batch_shape,
            ), n)
        # n_d != len(dups2): a dup group appears multiple times in one
        # operand; fall through to per-band accumulation loop.

    # N-operand (or n_d mismatch) fallback: per-band accumulation via
    # `jnp.split` + `jnp.concatenate`. Each band retains its trailing
    # 1-wide dim, so we accumulate (..., 1) tensors and concat at the
    # end — no `squeeze`/`broadcast_in_dim` cycle from slice+stack.
    # On NCXU2-class benches this halves the post-walk jaxpr eqn count
    # (115 → 66) and is performance-equivalent within noise.
    all_parts: list = []
    for v in vals:
        kind = v._data_layout_kind()
        if kind in ("scalar", "cols_equal"):
            # Data is band-uniform — every band of this operand holds
            # the same `(*batch, nrows, 1)` (cols_equal) or 0-d
            # (scalar) tensor. Reuse `v.data` directly k times instead
            # of broadcasting to full `(*batch, nrows, k)` and
            # splitting into k identical chunks. Each `all_parts`
            # entry must be band-shape-compatible — scalar / cols_equal
            # both broadcast against the other operand's parts at
            # accumulation time.
            for _ in range(v.k):
                all_parts.append(v.data)
        elif v.k == 1:
            all_parts.append(v.data)
        elif kind == "rows_equal":
            # rows_equal `(*batch, 1, k)` — bands differ but rows
            # uniform; split along the band axis directly (no
            # broadcast to full).
            all_parts.extend(jnp.split(v.data, v.k, axis=-1))
        else:
            # full layout — already (*batch, nrows, k); split as-is.
            all_parts.extend(jnp.split(v.data, v.k, axis=-1))
    group_values: list = [None] * new_k  # type: ignore[assignment]
    for i, part in enumerate(all_parts):
        g = int(inverse[i])
        if group_values[g] is None:
            group_values[g] = part
        else:
            group_values[g] = group_values[g] + part
    if len(group_values) > 1:
        # Multi-group concat → result is `(*batch, nrows, new_k)` full.
        # Each `part` may still be in a compressed shape (0-d scalar or
        # `(*batch, nrows, 1)`) from the no-broadcast path above;
        # promote to the canonical row-shape before concat so they line
        # up along the band axis.
        target = first.batch_shape + (first.nrows, 1)
        promoted = [
            g if hasattr(g, 'shape') and g.shape == target
            else jnp.broadcast_to(g, target)
            for g in group_values
        ]
        new_values = jnp.concatenate(promoted, axis=-1)
    else:
        # Single group — preserve the compressed shape we built up.
        new_values = group_values[0]
    return _densify_if_wider_than_dense(BEllpack(
        first.start_row, first.end_row,
        tuple(group_cols), new_values,
        first.out_size, first.in_size,
        batch_shape=first.batch_shape,
    ), n)


def _col_key(c):
    """Hash key for `BEllpack.in_cols` entries — `tobytes`-equality for
    static (np / concrete-jax) cols, slice tuple for slices, `id(...)`
    for traced (won't group, but doesn't false-merge either)."""
    if _is_static_col(c):
        cn = c if isinstance(c, np.ndarray) else np.asarray(c)
        return ("np", cn.shape, cn.tobytes())
    if isinstance(c, slice):
        return ("slc", c.start, c.stop, c.step)
    return ("id", id(c))


def _resolve_cols_for_merge(c, nrows):
    """Resolve a BE in_cols entry to an int64 np array of length nrows.
    Returns None if traced (can't sentinel-merge)."""
    if isinstance(c, np.ndarray):
        return c.astype(np.int64)
    if isinstance(c, slice):
        return np.arange(c.start or 0, c.stop or nrows, c.step or 1,
                         dtype=np.int64)
    return None


def _sentinel_merge_groups(band_cols, nrows):
    """Greedy sentinel-tolerant grouping. Two bands are mergeable when
    at every position either they agree or at least one is `-1`.
    Merged cols = union of non-sentinel values; merged data = sum
    (relies on the sentinel-data-zero invariant).

    Returns (group_cols, inverse): `group_cols[g]` is the merged cols
    array (or original traced col) representing group `g`; `inverse[i]`
    is the group index that band `i` was placed in.

    Traced cols (jnp.ndarray) can't be compared at trace time; each
    traced col gets a fresh group, falling back to the old exact-`is`
    semantics (won't false-merge, won't over-merge).

    Complexity O(K² · nrows) at trace time. K = number of bands; for
    LSQ-class workloads K is small (≤30) and nrows is moderate, so
    this is well under a millisecond.
    """
    group_cols: list = []
    group_resolved: list = []   # np.int64 arrays (or None for traced groups)
    inverse = np.empty(len(band_cols), dtype=np.intp)
    for i, c in enumerate(band_cols):
        ci = _resolve_cols_for_merge(c, nrows)
        if ci is None:
            # Traced col — match by Python identity only (old _col_key id semantics).
            placed_g = None
            for g, gc in enumerate(group_cols):
                if gc is c:
                    placed_g = g
                    break
            if placed_g is None:
                placed_g = len(group_cols)
                group_cols.append(c)
                group_resolved.append(None)
            inverse[i] = placed_g
            continue
        # Static col — try to place in an existing static group.
        # Mergeable iff no conflicting position (every position either
        # agrees on a value or at least one is sentinel). Covers both
        # overlap-with-agreement and fully-disjoint cases. Relies on
        # the sentinel-data-zero invariant (producers always zero data
        # at sentinel positions).
        placed_g = None
        for g, gc_res in enumerate(group_resolved):
            if gc_res is None or gc_res.shape != ci.shape:
                continue
            both_nz = (ci >= 0) & (gc_res >= 0)
            if not (both_nz & (ci != gc_res)).any():
                merged = np.where(ci >= 0, ci, gc_res)
                group_resolved[g] = merged
                group_cols[g] = merged
                placed_g = g
                break
        if placed_g is None:
            placed_g = len(group_cols)
            group_cols.append(ci)
            group_resolved.append(ci)
        inverse[i] = placed_g

    # Consolidation pass: greedy placement may leave two groups that
    # only became mergeable after later bands filled in their
    # sentinels. Iterate pairwise merges until stable so the output's
    # groups are pairwise non-mergeable (the invariant downstream
    # `_add_be_dedup` calls rely on).
    changed = True
    while changed:
        changed = False
        for g1 in range(len(group_resolved)):
            if group_resolved[g1] is None:
                continue
            for g2 in range(g1 + 1, len(group_resolved)):
                if group_resolved[g2] is None:
                    continue
                a, b = group_resolved[g1], group_resolved[g2]
                if a.shape != b.shape:
                    continue
                both_nz = (a >= 0) & (b >= 0)
                if not (both_nz & (a != b)).any():
                    merged = np.where(a >= 0, a, b)
                    group_resolved[g1] = merged
                    group_cols[g1] = merged
                    group_resolved[g2] = None
                    group_cols[g2] = None
                    inverse[inverse == g2] = g1
                    changed = True
                    break
            if changed:
                break

    # Compact groups by removing None entries; remap inverse.
    if any(gc is None for gc in group_cols):
        old_to_new: dict = {}
        new_group_cols: list = []
        for old_g, gc in enumerate(group_cols):
            if gc is None:
                continue
            old_to_new[old_g] = len(new_group_cols)
            new_group_cols.append(gc)
        inverse = np.array(
            [old_to_new[int(g)] for g in inverse], dtype=np.intp)
        group_cols = new_group_cols

    return group_cols, inverse


def _dedup_be_cols_equal(be):
    """Consolidate bands of `be` whose full col-arrays are identical
    AND drop any band whose cols are entirely sentinel (`-1`).

    BE-validity (bands pairwise distinct at full row range, no all-
    sentinel bands) can be violated transiently after a slice: two
    bands of the source BE that differed only outside the sliced
    range become full-col-equal on the slice, and a band whose
    nonzero entries were all in the sliced-out rows becomes
    all-sentinel after slicing. Producing rules elsewhere call this
    on slice output so downstream consumers see a clean BE.

    Cheap: one `_col_key` hash per band and one `all(-1)` check via
    a single `tobytes`-comparison-friendly path; only mutates `data`
    when at least one group is non-trivial or a band is dropped.
    Returns the input unchanged when all bands are kept distinct.
    """
    if be.k == 0:
        return be
    # Identify all-sentinel bands. Static cols (np.ndarray / slice)
    # can be checked at trace time; traced cols can't, so they're
    # always kept.
    def _all_sentinel(c):
        if isinstance(c, np.ndarray):
            return bool((c < 0).all())
        if isinstance(c, slice):
            return False  # slices encode `[start, stop)`, never sentinel
        return False  # traced col — assume non-sentinel
    keep_mask = [not _all_sentinel(c) for c in be.in_cols]

    if be.k == 1:
        if keep_mask[0]:
            return be
        # Single all-sentinel band → empty BE. Replace with a
        # `(nrows, 0)` data tensor and an empty in_cols.
        empty_data = jnp.zeros(
            be.batch_shape + (be.nrows, 0), dtype=be.dtype)
        return BEllpack(
            be.start_row, be.end_row,
            (), empty_data,
            be.out_size, be.in_size,
            batch_shape=be.batch_shape,
            transposed=be.transposed,
        )

    # Sentinel-tolerant grouping over kept bands. Dropped (all-sentinel)
    # bands skip the group accounting entirely.
    kept_bands = [c for b, c in enumerate(be.in_cols) if keep_mask[b]]
    kept_indices = [b for b in range(be.k) if keep_mask[b]]
    group_cols_list, kept_inverse = _sentinel_merge_groups(
        kept_bands, be.nrows)
    band_to_group = np.full(be.k, -1, dtype=np.intp)
    for kept_pos, b in enumerate(kept_indices):
        band_to_group[b] = kept_inverse[kept_pos]
    new_k = len(group_cols_list)
    if new_k == be.k:
        return be  # no dedup AND no sentinel drops — bands distinct
    if new_k == 0:
        # All bands were all-sentinel; same shape as the k=1 drop case.
        empty_data = jnp.zeros(
            be.batch_shape + (be.nrows, 0), dtype=be.dtype)
        return BEllpack(
            be.start_row, be.end_row,
            (), empty_data,
            be.out_size, be.in_size,
            batch_shape=be.batch_shape,
            transposed=be.transposed,
        )

    # Group-summed data; cols are the merged (union-of-non-sentinel)
    # arrays from `_sentinel_merge_groups`.
    group_cols = group_cols_list
    group_data: list = [None] * new_k
    data_full = be.data_broadcast  # `(*batch, nrows, k)`
    for b in range(be.k):
        g = int(band_to_group[b])
        if g < 0:  # dropped (all-sentinel)
            continue
        slot = data_full[..., b:b + 1]
        if group_data[g] is None:
            group_data[g] = slot
        else:
            group_data[g] = group_data[g] + slot
    new_data = (jnp.concatenate(group_data, axis=-1)
                if len(group_data) > 1 else group_data[0])
    return BEllpack(
        be.start_row, be.end_row,
        tuple(group_cols), new_data,
        be.out_size, be.in_size,
        batch_shape=be.batch_shape,
        transposed=be.transposed,
    )

def _pad_be_bands(p, k_target):
    """Right-pad an unbatched BEllpack to `k_target` bands with -1
    sentinel cols and zero values. Caller guarantees `p.k <= k_target`."""
    if p.k == k_target:
        return p
    extra_k = k_target - p.k
    extra_cols = tuple(
        np.full(p.nrows, -1, dtype=np.intp) for _ in range(extra_k)
    )
    extra_vals = jnp.zeros((p.nrows, extra_k), dtype=p.data.dtype)
    base = p.data_broadcast
    return BEllpack(
        p.start_row, p.end_row,
        p.in_cols + extra_cols,
        jnp.concatenate([base, extra_vals], axis=1),
        p.out_size, p.in_size,
    )


def _be_row_disjoint_union(pieces, n):
    """N-ary row-disjoint union of unbatched BEllpacks sharing
    `(k, out_size, in_size)` and `batch_shape == ()`. Sorts by
    `start_row` and concatenates along the row axis. Caller is
    responsible for the row ranges being pairwise disjoint and
    union-contiguous.

    Output k equals input k — this path cannot widen bands. If any
    piece arrived with `k >= in_size`, BE has already lost its storage
    advantage and an upstream rule should have densified; raise so the
    caller can trace back to that emission site rather than papering
    over it with a densify here.
    """
    sorted_pieces = sorted(pieces, key=lambda v: v.start_row)
    first = sorted_pieces[0]
    k = first.k
    if k >= first.in_size:
        raise AssertionError(
            f"_be_row_disjoint_union: k={k} >= in_size={first.in_size}. "
            f"A BE piece reached the row-union path already wider than "
            f"dense — fix the upstream rule that emitted it instead of "
            f"silently densifying here."
        )
    parts = [v.data_broadcast for v in sorted_pieces]
    new_values = jnp.concatenate(parts, axis=0)
    new_in_cols: list[ColArr] = []
    for b in range(k):
        band_rows = [v.in_cols[b] for v in sorted_pieces]
        if all(isinstance(c, np.ndarray) for c in band_rows):
            new_in_cols.append(np.concatenate(band_rows, axis=0))
        else:
            # pyrefly: ignore [bad-argument-type]
            new_in_cols.append(jnp.concatenate(
                [jnp.asarray(c) for c in band_rows], axis=0))
    return BEllpack(
        sorted_pieces[0].start_row, sorted_pieces[-1].end_row,
        tuple(new_in_cols), new_values,
        first.out_size, first.in_size,
    )


def _be_row_disjoint_union_with_gap(a, b, n):
    """Row-disjoint union of exactly two BEllpacks `a`, `b` whose row
    ranges may have a gap between them. Inserts an all-sentinel-col
    zero-data filler piece for the gap, then calls
    `_be_row_disjoint_union` on the three abutting pieces.

    Used by `_add_rule_canonical`'s row-disjoint branch (add is binary
    so `vals` is always length 2). CYCLIC3LS-class boundary
    contributions arrive at rows `[1, 2)` and `[n-1, n)`; without this
    path they'd promote to BCOO and accumulate dups across every
    downstream `add_any`.
    """
    assert isinstance(a, BEllpack) and isinstance(b, BEllpack)
    lo, hi = (a, b) if a.start_row <= b.start_row else (b, a)
    gap = hi.start_row - lo.end_row
    assert gap >= 0, (
        f"_be_row_disjoint_union_with_gap: overlapping ranges "
        f"[{lo.start_row},{lo.end_row}) and "
        f"[{hi.start_row},{hi.end_row})."
    )
    if gap == 0:
        return _be_row_disjoint_union([lo, hi], n)
    k = lo.k
    filler = BEllpack(
        start_row=lo.end_row, end_row=hi.start_row,
        in_cols=tuple(np.full(gap, -1, dtype=np.int64) for _ in range(k)),
        data=jnp.zeros((gap, k), dtype=lo.dtype),
        out_size=lo.out_size, in_size=lo.in_size,
    )
    return _be_row_disjoint_union([lo, filler, hi], n)


def _add_be_overlap_merge(ep1, ep2, n):
    """Overlap-merge for exactly two unbatched BEllpacks with partially
    overlapping row ranges. Slices both to the overlap, recurses to
    apply dedup, then row-disjoint-unions head/overlap/tail after
    k-padding with -1 sentinel columns.

    Returns a BEllpack if dedup reduces k in the overlap; otherwise None.
    """
    lo = max(ep1.start_row, ep2.start_row)
    hi = min(ep1.end_row, ep2.end_row)
    if lo >= hi:
        return None  # no overlap
    # Slice ep1, ep2 to overlap range and consolidate any bands that
    # became cols-equal on the slice (e.g. two bands of the source BE
    # whose cols-arrays only differ outside the overlap rows).
    # Cheap full-col hash dedup — does NOT do per-row dedup.
    ov1 = _dedup_be_cols_equal(_slice_be_rows(ep1, lo, hi))
    ov2 = _dedup_be_cols_equal(_slice_be_rows(ep2, lo, hi))
    merged_ov = _add_rule([ov1, ov2], [True, True], n)
    # Bail only when the recursive add no longer produced a BE
    # (e.g. it densified internally to ndarray) — we can't disjoint-
    # union a dense block with sentinel-padded BE pieces. The earlier
    # `merged_ov.k < ov1.k + ov2.k` gate was overly restrictive: it
    # bailed when no per-band dedup happened, dumping the whole
    # add to BCOO concat even when the widened k stayed well below
    # in_size. BROYDN3DLS hit this — adjacent residuals'
    # contributions arrive as BE_T k=5 over [0,10) + BE_T k=3 over
    # [1,9), no col-key overlap, merged k=8 < in_size=10. The BCOO
    # fallback at this scale carried 11 add_any chains worth of
    # duplicate concatenation through to the final output.
    # `_densify_if_wider_than_dense` already handles the "wider
    # than dense" case downstream, so no separate guard needed here.
    if not isinstance(merged_ov, BEllpack):
        return None
    # Since `lo = max(ep1.start_row, ep2.start_row)`, at most one
    # operand can start before `lo` (the other equals it). Same for
    # tail. Assert and bind explicitly.
    assert not (ep1.start_row < lo and ep2.start_row < lo)
    assert not (ep1.end_row > hi and ep2.end_row > hi)

    if ep1.start_row < lo:
        head = _slice_be_rows(ep1, ep1.start_row, lo)
    elif ep2.start_row < lo:
        head = _slice_be_rows(ep2, ep2.start_row, lo)
    else:
        head = None

    if ep1.end_row > hi:
        tail = _slice_be_rows(ep1, hi, ep1.end_row)
    elif ep2.end_row > hi:
        tail = _slice_be_rows(ep2, hi, ep2.end_row)
    else:
        tail = None

    # Head/tail pieces inherit the source operand's full band count,
    # but their cols may become internally cols-equal on the slice
    # (rows where bands differed got sliced away). `_dedup_be_cols_equal`
    # collapses those — BROYDN3DLS-class: v0.b0 and v0.b6 are
    # non-mergeable in v0 (conflict at boundary row 1) but cell-
    # coincident at every tail row → tail.k drops from 7 to 5 after
    # dedup. Slot indices stay aligned across pieces because
    # `_sentinel_merge_groups` is first-occurrence-deterministic:
    # same source band order in head / overlap / tail → same group
    # ordering → consistent slot semantics.
    #
    # Gate dedup on `piece.k > running k_max` — when a piece can't
    # reduce k_max, deduping it just reorders bands relative to other
    # pieces, which empirically inflates nse on a subset of problems
    # (BROYDN7D: +4997 nse under unconditional dedup vs 0 under gated).
    if head is not None and head.k > merged_ov.k:
        head = _dedup_be_cols_equal(head)
    head_kmax = max(merged_ov.k, head.k if head is not None else 0)
    if tail is not None and tail.k > head_kmax:
        tail = _dedup_be_cols_equal(tail)

    pieces = [p for p in (head, merged_ov, tail) if p is not None]
    k_max = max(p.k for p in pieces)
    pieces = [_pad_be_bands(p, k_max) if p.k < k_max else p
              for p in pieces]
    return _be_row_disjoint_union(pieces, n)


# ---------------------------------------------------------------------------
# _add_rule
# ---------------------------------------------------------------------------

def _add_rule(invals, traced, n, **params):
    """Handle `lax.add_p`: sum two operands.

    JAX's `lax.add_p` is binary. Closures may appear (e.g. when
    sparsify is used directly on a function with a real `+ const`),
    in which case the closure participates as a normal operand —
    promote will densify if needed. Linearize-derived jaxprs don't
    produce add_p with closures (constants get folded out of the
    tangent function), so the "real const" path is the direct-
    sparsify case.
    """
    del traced, params
    a, b = invals  # add_p is strictly binary
    pa, pb = promote_formats((a, b), n)
    return _add_consistent(pa, pb, n)


def _add_jaxvals_rule(invals, traced, n, **params):
    """Handle `add_jaxvals_p` (a.k.a. `add_any` — the printed jaxpr
    name; same primitive). AD's tangent add: closures are zero
    tangents by AD construction (a constant in the original function
    has zero tangent in the linearized function we walk). Drop them
    and return the other operand directly. If both operands are
    traced, fall through to the general add path.
    """
    a, b = invals  # add_jaxvals_p is strictly binary
    ta, tb = traced
    if not ta:
        return b  # a is zero tangent
    if not tb:
        return a  # b is zero tangent
    return _add_rule(invals, traced, n, **params)


def _add_chain(operands, n):
    """Sum N traced operands by chaining binary `_add_rule` calls.

    Callers (BE-unbatch reductions, scatter-add piece reductions,
    overlap-merge piece adds) start with homogeneous BE inputs, but
    intermediate results can change type — e.g. the A.1 widened-
    densify path takes BE+BE → ndarray when band-widening would
    densify anyway. Subsequent iterations then need promote to
    handle the new type, so we route through `_add_rule` (which
    re-promotes each pair) rather than `_add_consistent` directly.
    """
    if not operands:
        return None
    if len(operands) == 1:
        return operands[0]
    result = operands[0]
    for op in operands[1:]:
        result = _add_rule([result, op], [True, True], n)
    return result


@singledispatch
def _add_consistent(a, b, n) -> Any:
    """Default — `promote_formats` should have produced a same-typed
    pair. If we land here, promote has a gap. Raise loudly so we know
    to extend promote rather than silently falling through."""
    raise NotImplementedError(
        f"_add_consistent: no registration for ({type(a).__name__}, "
        f"{type(b).__name__}). `promote_formats` should produce a "
        f"same-typed pair — extend promote to cover this case, or add "
        f"a registration."
    )


@_add_consistent.register(BEllpack)
def _(a, b, n):
    """Both operands BEllpack at the same flag (`promote_formats`
    enforced). Asserts to surface promotion gaps loudly."""
    assert isinstance(b, BEllpack), (
        f"_add_consistent[BEllpack]: partner type {type(b).__name__} "
        f"— promote_formats should have unified to BE."
    )

    # V-axis-middle fast path: both BE with same v_axis (set, i.e. middle),
    # same shape, same in_cols, same row range. Merge by summing data
    # directly. Used by EIGEN-class chains where two parallel BEs
    # converge at v_axis=middle before a final transpose.
    if (a.v_axis is not None and a.v_axis == b.v_axis
            and a.transposed == b.transposed
            and a.shape == b.shape
            and (a.start_row, a.end_row) == (b.start_row, b.end_row)
            and len(a.in_cols) == len(b.in_cols)
            and all(_cols_equal(ca, cb)
                    for ca, cb in zip(a.in_cols, b.in_cols))):
        # Same shape, same cols, same range → summing data preserves
        # whatever physical layout the operands share (or broadcasts
        # naturally to the wider layout).
        return replace_slots(a, data=a.data + b.data)  # compression-preserving

    if a.transposed:
        # Pre-densify shortcut (A.1): when both T=True BEs would band-
        # widen past `k >= in_size` (e.g. PENALTY3's 200-way reduce_sum
        # add), build the widened BE_T directly + densify in one step
        # to skip flip/recurse/reorient's trailing transpose.
        traced_be = [a, b]
        same_range_T = all(
            v.start_row == a.start_row
            and v.end_row == a.end_row
            and v.out_size == a.out_size
            and v.in_size == a.in_size
            and v.batch_shape == a.batch_shape
            and v.v_axis is None
            for v in traced_be
        )
        if same_range_T:
            K_total = sum(v.k for v in traced_be)
            # Only shortcut when even after dedup the result would
            # densify — count unique col keys; if unique_K >= in_size
            # then dedup can't bring it below the densify threshold.
            # (If dedup could rescue sparsity, fall through so the
            # canonical path takes that branch — see HS38/EGGCRATE,
            # which have many duplicate cols across operands.)
            if K_total >= a.in_size:
                unique_keys = set()
                for v in traced_be:
                    for c in v.in_cols:
                        unique_keys.add(_col_key(c))
                if len(unique_keys) >= a.in_size:
                    band_axis = a.n_batch + 1
                    parts = [v.data_broadcast for v in traced_be]
                    new_values = jnp.concatenate(parts, axis=band_axis)
                    widened = BEllpack(
                        a.start_row, a.end_row,
                        tuple(c for v in traced_be for c in v.in_cols),
                        new_values,
                        a.out_size, a.in_size,
                        batch_shape=a.batch_shape,
                        transposed=True,
                    )
                    return widened.todense()
        # A.2: flip both to canonical (free flag flip), recurse, re-orient
        # result back to V-at-0. If both share the same v_axis (None or
        # set), restore it so band-widening preserves the V-at-middle
        # invariant.
        common_v_axis = a.v_axis if a.v_axis == b.v_axis else None
        a_f = replace_slots(a, transposed=False)
        b_f = replace_slots(b, transposed=False)
        res = _add_rule_canonical([a_f, b_f], [True, True], n)
        return _reorient_to_v_at_0(res, common_v_axis=common_v_axis)

    # Both BE_F: route to canonical body.
    return _add_rule_canonical([a, b], [True, True], n)


@_add_consistent.register(sparse.BCOO)
def _(a, b, n):
    """Both operands BCOO at the same shape (`promote_formats`
    to_bcoo'd everything when any operand was BCOO and shapes matched)."""
    assert isinstance(b, sparse.BCOO), (
        f"_add_consistent[BCOO]: partner type {type(b).__name__} "
        f"— promote_formats should have unified to BCOO."
    )
    assert a.shape == b.shape, (
        f"_add_consistent[BCOO]: shape mismatch {a.shape} vs {b.shape} "
        f"— promote_formats should have unified shapes."
    )
    return _bcoo_concat([a, b], shape=tuple(a.shape))


def _reorient_to_v_at_0(res, common_v_axis=None):
    """Re-orient an `_add_rule_canonical` result (canonical V-at-(-1)
    frame) back to V-at-0. For BEllpack: flag-flip. For BCOO/dense ≥2D:
    transpose so the trailing V axis lands at axis 0."""
    if isinstance(res, BEllpack):
        return replace_slots(res, transposed=True, v_axis=common_v_axis)
    if isinstance(res, sparse.BCOO):
        if res.ndim == 2:
            return res.transpose(axes=(1, 0))
        if res.ndim >= 3:
            moved = _bcoo_move_v_to_front(res)
            if moved is not None:
                return moved
            perm = (res.ndim - 1,) + tuple(range(res.ndim - 1))
            return jnp.transpose(res.todense(), perm)
        return res
    if hasattr(res, "ndim") and res.ndim >= 2:
        perm = (res.ndim - 1,) + tuple(range(res.ndim - 1))
        return jnp.transpose(res, perm)
    return res


@_add_consistent.register(Diagonal)
def _(a, b, n):
    """Both operands Diagonal at the same n."""
    assert isinstance(b, Diagonal), (
        f"_add_consistent[Diagonal]: partner type {type(b).__name__} "
        f"— promote_formats should have unified to Diagonal."
    )
    assert a.n == b.n
    return Diagonal(a.data + b.data)


@_add_consistent.register(ConstantDiagonal)
def _(a, b, n):
    """Both operands ConstantDiagonal at the same n. Result CD if both
    have scalar data, otherwise Diagonal."""
    assert isinstance(b, ConstantDiagonal), (
        f"_add_consistent[ConstantDiagonal]: partner type "
        f"{type(b).__name__} — promote_formats should have unified."
    )
    assert a.n == b.n
    return ConstantDiagonal(a.n, a.data + b.data)


from jax._src.interpreters.partial_eval import DynamicJaxprTracer


@_add_consistent.register(jax.Array)
@_add_consistent.register(DynamicJaxprTracer)
def _(a, b, n):
    """Both operands dense ndarray (or jit tracer). Plain addition."""
    assert hasattr(b, 'shape'), (
        f"_add_consistent[dense]: partner type {type(b).__name__} "
        f"has no shape — promote should have densified."
    )
    return a + b


def _add_rule_canonical(invals, traced, n):
    """BE_F + BE_F add (called from `_add_consistent.register(BEllpack)`'s
    BE_F branch). All traced operands are unbatched-or-batched BEllpack
    at `transposed=False`. Handles:

    * batch broadcast (same non-batch fields, broadcast-compatible
      batch_shapes);
    * same-range band-widen (with same-cols fast path + partial-cols
      dedup);
    * row-disjoint contiguous union;
    * pairwise overlap-merge.

    Cross-type cases (CD/Diag/BE/BCOO mix, dense fallback, 1D linear-
    form) are handled upstream by `promote_formats` and the per-type
    `_add_consistent` registrations. Anything reaching this body is
    expected to be all-BE_F."""
    vals = [v for v, t in zip(invals, traced) if t]
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]

    # All-BEllpack at this point — promote unifies cross-type cases.
    assert all(isinstance(v, BEllpack) for v in vals), (
        f"_add_rule_canonical: expected all-BE, got "
        f"{[type(v).__name__ for v in vals]}"
    )
    # Batch-broadcast path: when BE operands share everything except
    # batch_shape AND batch shapes are numpy-broadcast-compatible
    # (e.g. `(1,)` vs `(4643,)`), expand size-1 axes to the common
    # shape and recurse. Mirrors `_mul_rule`'s batch-expand — same
    # sparsity-preservation rationale. Unblocks DMN15103LS etc.
    # where upstream produces BE with batch=(1,) broadcasting
    # against BE with batch=(4643,).
    first = vals[0]
    same_non_batch = all(
        v.start_row == first.start_row
        and v.end_row == first.end_row
        and v.out_size == first.out_size
        and v.in_size == first.in_size
        for v in vals[1:]
    )
    if same_non_batch and not all(v.batch_shape == first.batch_shape
                                  for v in vals[1:]):
        target_batch = _broadcast_common_batch([v.batch_shape for v in vals])
        if target_batch is not None:
            broadcast_vals = [_broadcast_be_to_batch(v, target_batch)
                              for v in vals]
            if all(bv is not None for bv in broadcast_vals):
                return _add_rule(broadcast_vals, traced, n)
    same_range = all(
        v.start_row == first.start_row
        and v.end_row == first.end_row
        and v.out_size == first.out_size
        and v.in_size == first.in_size
        and v.batch_shape == first.batch_shape
        for v in vals[1:]
    )
    if same_range:
        n_batch = first.n_batch
        band_axis = n_batch + 1
        # Same-cols fast path: if every BEllpack has identical in_cols
        # tuples (band for band), sum the values tensors directly
        # (works uniformly for 1D k=1 and 2D k>=2 layouts).
        same_cols = all(
            len(v.in_cols) == len(first.in_cols)
            and all(_cols_equal(c1, c2)
                    for c1, c2 in zip(v.in_cols, first.in_cols))
            for v in vals[1:]
        )
        if same_cols:
            summed_values = vals[0].data
            for v in vals[1:]:
                summed_values = summed_values + v.data
            return BEllpack(first.start_row, first.end_row,
                           first.in_cols, summed_values,
                           first.out_size, first.in_size,
                           batch_shape=first.batch_shape)
        # Partial-match dedup: generalizes same_cols to group bands
        # across operands by cols-equality. Bands in the same group
        # sum their values and emit ONE band instead of len(group).
        # Strict superset of the same_cols fast path (when every band
        # matches band-for-band, identical behavior). O(K) hash-based
        # via `col.tobytes()` keys — runs unconditionally.
        result = _add_be_dedup(vals, first, n)
        if result is not None:
            return result
        # Different cols (or dedup found no reduction): widen bands.
        # Logical `data` is `(*batch, nrows, k)`; broadcast any
        # compressed layouts before concatenating along the band axis.
        # This admits per-row col duplicates (two bands from different
        # operands may point to the same primal index at the same row);
        # the docstring of `BEllpack` permits this — `todense`'s
        # `at[...].add` sums conflicts. We don't dedup per-row here
        # for compile-cost reasons. The downstream `_add_be_overlap_
        # merge` calls `_dedup_be_cols_equal` after slicing so any
        # full-col duplicates exposed by the slice (or all-sentinel
        # bands from row-restricted operands) get consolidated, and
        # bails to BCOO concat if the slice's cross-operand dedup
        # would underflow `_pad_be_bands` (i.e. the BE has per-row
        # duplicates the widen accepts and can't reconcile here).
        parts = [v.data_broadcast for v in vals]
        new_values = jnp.concatenate(parts, axis=band_axis) if len(parts) > 1 else parts[0]
        return _densify_if_wider_than_dense(BEllpack(
            first.start_row, first.end_row,
            tuple(c for v in vals for c in v.in_cols), new_values,
            first.out_size, first.in_size,
            batch_shape=first.batch_shape), n)

    # Row-disjoint union: all-BE with same k / out_size / in_size /
    # batch_shape=(), row ranges pairwise non-overlapping. Two regimes:
    # - Abutting pieces (COATING-class `reduce_sum → pad` chains) go
    #   straight through `_be_row_disjoint_union`.
    # - With a gap between pieces (CYCLIC3LS-class boundary
    #   contributions at rows 0/1 and n-2/n-1) the binary-add case
    #   inserts an all-sentinel zero-data filler via
    #   `_be_row_disjoint_union_with_gap`. Keeps the result a single
    #   contiguous BE so downstream adds stay structural, avoiding the
    #   BCOO concat chain that otherwise inflates nse ~1.8× across
    #   every subsequent `add_any`.
    if (first.batch_shape == ()
            and all(v.batch_shape == () and v.out_size == first.out_size
                    and v.in_size == first.in_size and v.k == first.k
                    for v in vals)):
        sorted_vals = sorted(vals, key=lambda v: v.start_row)
        disjoint = all(
            sorted_vals[i].end_row <= sorted_vals[i + 1].start_row
            for i in range(len(sorted_vals) - 1)
        )
        if disjoint:
            abut = all(
                sorted_vals[i].end_row == sorted_vals[i + 1].start_row
                for i in range(len(sorted_vals) - 1)
            )
            if abut:
                return _be_row_disjoint_union(sorted_vals, n)
            if len(sorted_vals) == 2:
                return _be_row_disjoint_union_with_gap(
                    sorted_vals[0], sorted_vals[1], n)

    # Overlap merge for exactly two unbatched BEllpacks with non-trivial
    # overlapping (non-same, non-disjoint) row ranges.
    # Targets BROYDN3DLS / LEVYMONT class.
    if len(vals) == 2 and all(v.batch_shape == () for v in vals):
        ep1, ep2 = vals[0], vals[1]
        if ep1.out_size == ep2.out_size and ep1.in_size == ep2.in_size:
            result = _add_be_overlap_merge(ep1, ep2, n)
            if result is not None:
                return result

    # Fallback: BE+BE at matching shape that didn't match any
    # structural path (e.g. mismatched batch, different ranges that
    # neither row-disjoint-abut nor overlap-merge handled). Promote
    # both to BCOO and concat. Loses BE structure but keeps sparsity.
    if all(v.shape == vals[0].shape for v in vals):
        bcoo_vals = [v.to_bcoo() for v in vals]
        return _bcoo_concat(bcoo_vals, shape=vals[0].shape)

    # No path matched — shapes differ AND batch-broadcast didn't
    # bring them to a common shape. Raise so we can audit how this
    # was reached (theoretically possible via incompatible batches
    # like (3,) vs (5,) that `_broadcast_common_batch` rejected, but
    # not seen in practice).
    raise NotImplementedError(
        "_add_rule_canonical: no path matched for BE_F operands at "
        "mismatched shapes:\n"
        + "\n".join(
            f"  shape={v.shape} k={v.k} batch={v.batch_shape} "
            f"rng=[{v.start_row},{v.end_row})"
            for v in vals)
    )
