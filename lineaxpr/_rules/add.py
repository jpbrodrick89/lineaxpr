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

_COLS_EQ_CONCRETE = os.environ.get("LINEAXPR_COLS_EQ_CONCRETE", "0") == "1"


def _cols_equal(a, b) -> bool:
    """Structural equality test for BEllpack ColArr.

    Default: np.ndarray-only direct compare.
    Extended (LINEAXPR_COLS_EQ_CONCRETE=1): also compares concrete
    jax.Array (e.g. ECF-folded constants) via `np.asarray`. Tracers
    always return False (can't compare at trace time).
    """
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return a.shape == b.shape and np.array_equal(a, b)
    if _COLS_EQ_CONCRETE:
        def _to_np(x):
            if isinstance(x, np.ndarray):
                return x
            if not isinstance(x, jax.core.Tracer):
                return np.asarray(x)
            return None
        na = _to_np(a); nb = _to_np(b)
        if na is None or nb is None:
            return False
        return na.shape == nb.shape and np.array_equal(na, nb)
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
    # Broadcast values (always 2D via .data; _normalize_data
    # squeezes for k=1 storage).
    new_values = jnp.broadcast_to(
        be.data, target_batch_shape + (be.nrows, be.k))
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
    # data is always (*batch, nrows, k); slice the nrows axis at n_batch.
    sl = (slice(None),) * ep.n_batch + (slice(rel_lo, rel_hi), slice(None))
    new_values = ep.data[sl]
    return BEllpack(lo, hi, new_in_cols, new_values,
                   ep.out_size, ep.in_size, batch_shape=ep.batch_shape)


# ---------------------------------------------------------------------------
# _add_rule sub-path helpers
# ---------------------------------------------------------------------------

def _add_be_dedup(vals, first, n):
    """Partial-match band dedup for all-BEllpack same-range operands.

    Groups bands across operands by column equality; sums values within
    each group to emit one band per unique column pattern. For the
    2-operand case with K_total >= BELLPACK_DEDUP_VECTORISED_MIN, uses
    a two-gather reorder (2 HLO gathers vs K_total lax.slice ops).

    Returns a BEllpack if dedup reduces K, otherwise None (caller falls
    through to band-widen).
    """
    K_total = sum(v.k for v in vals)

    def _col_key(c):
        if isinstance(c, np.ndarray):
            return ("np", c.shape, c.tobytes())
        if isinstance(c, slice):
            return ("slc", c.start, c.stop, c.step)
        return ("id", id(c))  # traced — won't group

    group_cols: list = []
    key_to_group: dict = {}
    inverse = np.empty(K_total, dtype=np.intp)
    band_idx = 0
    for v in vals:
        for b in range(v.k):
            c = v.in_cols[b]
            k_ = _col_key(c)
            g = key_to_group.get(k_)
            if g is None:
                g = len(group_cols)
                key_to_group[k_] = g
                group_cols.append(c)
            inverse[band_idx] = g
            band_idx += 1

    new_k = len(group_cols)
    if new_k >= K_total:
        return None  # no dedup possible

    # PERFECT-PERM fast path, env LINEAXPR_PERFECT_PERM=1.
    # N=2, v1.k==v2.k, same group set → one gather + one add.
    if os.environ.get("LINEAXPR_PERFECT_PERM", "0") == "1" and len(vals) == 2:
        v1, v2 = vals
        inv1 = inverse[:v1.k]; inv2 = inverse[v1.k:]
        if (v1.k == v2.k
                and len(set(inv1.tolist())) == v1.k
                and set(inv1.tolist()) == set(inv2.tolist())):
            pos1 = {int(g): i for i, g in enumerate(inv1.tolist())}
            perm = np.empty(v1.k, dtype=np.intp)
            for j, g in enumerate(inv2.tolist()):
                perm[pos1[int(g)]] = j
            v2_reordered = v2.data.at[..., perm].get(unique_indices=True)
            new_data = v1.data + v2_reordered
            return _densify_if_wider_than_dense(BEllpack(
                first.start_row, first.end_row,
                v1.in_cols, new_data,
                first.out_size, first.in_size,
                batch_shape=first.batch_shape,
            ), n)

    # ─── Experimental variants (env LINEAXPR_VARIANT) ───────────────────
    _VARIANT = os.environ.get("LINEAXPR_VARIANT", "")

    # (A) per_band-loop using jnp.split rather than slice loop.
    if _VARIANT == "split_perband":
        # Split each operand's data into k 1-band pieces via jnp.split.
        # Accumulate per-group, concat at the end (no stack/broadcast).
        all_parts: list = []
        for v in vals:
            if v.k == 1:
                all_parts.append(v.data)
            else:
                all_parts.extend(jnp.split(v.data, v.k, axis=-1))
        gv: list = [None] * new_k
        for i, part in enumerate(all_parts):
            g = int(inverse[i])
            gv[g] = part if gv[g] is None else gv[g] + part
        new_values = jnp.concatenate(gv, axis=-1) if len(gv) > 1 else gv[0]
        return _densify_if_wider_than_dense(BEllpack(
            first.start_row, first.end_row,
            tuple(group_cols), new_values,
            first.out_size, first.in_size,
            batch_shape=first.batch_shape,
        ), n)

    # (B) Boundary split — 4 patterns (n_d≥1 with dups CONTIGUOUS on a
    # side in both operands). Express as split+add+concat (zero gather).
    # Patterns: (d1_end+d2_start), (d1_start+d2_end), (d1_start+d2_start),
    # (d1_end+d2_end). Group alignment: when n_d>1 the dup pairing depends
    # on inv1/inv2; for safety we only fire when dups are CONTIGUOUS AND
    # ALIGNED in group order.
    if _VARIANT in ("boundary_split", "boundary_split4", "boundary_gather") and len(vals) == 2:
        v1, v2 = vals
        inv1 = inverse[:v1.k]; inv2 = inverse[v1.k:]
        dup_set = set(inv1.tolist()) & set(inv2.tolist())
        dups1 = np.where(np.isin(inv1, list(dup_set)))[0]
        dups2 = np.where(np.isin(inv2, list(dup_set)))[0]
        uniq1 = np.where(~np.isin(inv1, list(dup_set)))[0]
        uniq2 = np.where(~np.isin(inv2, list(dup_set)))[0]
        n_d = len(dups1)

        def _is_contig(arr):
            return len(arr) >= 1 and bool(np.all(np.diff(arr) == 1))

        def _at_end(arr, k):
            return len(arr) >= 1 and int(arr[-1]) == k - 1 and _is_contig(arr)

        def _at_start(arr):
            return len(arr) >= 1 and int(arr[0]) == 0 and _is_contig(arr)

        groups_aligned = (n_d == len(dups2)
                          and list(inv1[dups1]) == list(inv2[dups2]))

        c1_end = _at_end(dups1, v1.k)
        c1_start = _at_start(dups1)
        c2_end = _at_end(dups2, v2.k)
        c2_start = _at_start(dups2)

        # 4-pattern dispatch: split positions per pattern.
        # In each, we want: dup1 + dup2 element-wise, then concat with uniques.
        # Output order: uniq1 (in_cols order from v1), shared (group_cols order),
        #               uniq2 (in_cols order from v2). This matches
        #               group_cols' encounter order.
        def _build(parts, dup_cols_in_order):
            new_values = (jnp.concatenate(parts, axis=-1)
                          if len(parts) > 1 else parts[0])
            new_group_cols = ([v1.in_cols[i] for i in uniq1]
                              + dup_cols_in_order
                              + [v2.in_cols[i] for i in uniq2])
            return _densify_if_wider_than_dense(BEllpack(
                first.start_row, first.end_row,
                tuple(new_group_cols), new_values,
                first.out_size, first.in_size,
                batch_shape=first.batch_shape,
            ), n)

        # Determine dup_cols by aligned-group order (v1's bands).
        if groups_aligned and n_d >= 1:
            dup_cols = [v1.in_cols[int(i)] for i in dups1]
            if c1_end and c2_start:  # (a)
                uniq1_arr, dup1_arr = jnp.split(v1.data, [v1.k - n_d], axis=-1)
                dup2_arr, uniq2_arr = jnp.split(v2.data, [n_d], axis=-1)
                parts = []
                if uniq1.size: parts.append(uniq1_arr)
                parts.append(dup1_arr + dup2_arr)
                if uniq2.size: parts.append(uniq2_arr)
                return _build(parts, dup_cols)
            if _VARIANT in ("boundary_split4", "boundary_gather"):
                if c1_start and c2_end:  # (b) mirrored
                    dup1_arr, uniq1_arr = jnp.split(v1.data, [n_d], axis=-1)
                    uniq2_arr, dup2_arr = jnp.split(v2.data, [v2.k - n_d], axis=-1)
                    parts = []
                    if uniq1.size: parts.append(uniq1_arr)
                    parts.append(dup1_arr + dup2_arr)
                    if uniq2.size: parts.append(uniq2_arr)
                    return _build(parts, dup_cols)
                if c1_start and c2_start:  # (c)
                    dup1_arr, uniq1_arr = jnp.split(v1.data, [n_d], axis=-1)
                    dup2_arr, uniq2_arr = jnp.split(v2.data, [n_d], axis=-1)
                    parts = []
                    if uniq1.size: parts.append(uniq1_arr)
                    parts.append(dup1_arr + dup2_arr)
                    if uniq2.size: parts.append(uniq2_arr)
                    return _build(parts, dup_cols)
                if c1_end and c2_end:  # (d)
                    uniq1_arr, dup1_arr = jnp.split(v1.data, [v1.k - n_d], axis=-1)
                    uniq2_arr, dup2_arr = jnp.split(v2.data, [v2.k - n_d], axis=-1)
                    parts = []
                    if uniq1.size: parts.append(uniq1_arr)
                    parts.append(dup1_arr + dup2_arr)
                    if uniq2.size: parts.append(uniq2_arr)
                    return _build(parts, dup_cols)
            # (boundary_gather extra): if ONE operand has dups contiguous
            # on a side, gather the other to align, then boundary_split.
            if _VARIANT == "boundary_gather" and n_d == len(dups2):
                # Try gather-v2-to-start: keeps v1 untouched at end.
                if c1_end and not c2_start:
                    # need dups2 at start, then uniq2: gather order
                    g_order = np.concatenate([dups2, uniq2]).astype(np.intp)
                    v2_g = v2.data.take(g_order, axis=-1)
                    uniq1_arr, dup1_arr = jnp.split(v1.data, [v1.k - n_d], axis=-1)
                    dup2_arr, uniq2_arr = jnp.split(v2_g, [n_d], axis=-1)
                    parts = []
                    if uniq1.size: parts.append(uniq1_arr)
                    parts.append(dup1_arr + dup2_arr)
                    if uniq2.size: parts.append(uniq2_arr)
                    return _build(parts, dup_cols)
                # gather-v1-to-end keep v2 at start
                if c2_start and not c1_end:
                    g_order = np.concatenate([uniq1, dups1]).astype(np.intp)
                    v1_g = v1.data.take(g_order, axis=-1)
                    uniq1_arr, dup1_arr = jnp.split(v1_g, [v1.k - n_d], axis=-1)
                    dup2_arr, uniq2_arr = jnp.split(v2.data, [n_d], axis=-1)
                    parts = []
                    if uniq1.size: parts.append(uniq1_arr)
                    parts.append(dup1_arr + dup2_arr)
                    if uniq2.size: parts.append(uniq2_arr)
                    return _build(parts, dup_cols)
        # otherwise fall through to per_band

    # (C-bin) single_gather (N=2): one concat + one gather (in [dups1,
    # dups2_aligned, uniq1, uniq2] order) + one elementwise add on the
    # 2n_d-wide slice + one final concat. The spike version. Distinct
    # from gather_perband which slices/sums per-group.
    if _VARIANT == "single_gather" and len(vals) == 2:
        v1, v2 = vals
        inv1 = inverse[:v1.k]; inv2 = inverse[v1.k:]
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
            all_data = jnp.concatenate([v1.data, v2.data], axis=-1)
            full_order = np.concatenate([
                dups1, dups2_aligned + v1.k, uniq1, uniq2 + v1.k])
            gathered = all_data.take(full_order, axis=-1)
            summed = gathered[..., :n_d] + gathered[..., n_d:2 * n_d]
            uniq_part = gathered[..., 2 * n_d:]
            new_values = jnp.concatenate([summed, uniq_part], axis=-1)
            new_group_cols = [group_cols[int(gi)] for gi in
                             np.concatenate([dups1_groups,
                                             inv1[uniq1], inv2[uniq2]])]
            return _densify_if_wider_than_dense(BEllpack(
                first.start_row, first.end_row,
                tuple(new_group_cols), new_values,
                first.out_size, first.in_size,
                batch_shape=first.batch_shape,
            ), n)

    # (C) gather-optimised per_band: use a single gather to reorder bands
    # into [groups_ordered] (each group's bands contiguous), then per-group
    # slice + elementwise sum + concat. Idea: gather is the only "real"
    # data movement; the rest are views.
    if _VARIANT == "gather_perband" and len(vals) == 2:
        v1, v2 = vals
        band_idx_per_group: list = [[] for _ in range(new_k)]
        for i, g in enumerate(inverse.tolist()):
            band_idx_per_group[int(g)].append(i)
        full_order = np.concatenate(
            [np.asarray(bs, dtype=np.intp) for bs in band_idx_per_group])
        all_data = jnp.concatenate([v.data for v in vals], axis=-1)
        gathered = all_data.take(full_order, axis=-1)
        group_sizes = [len(bs) for bs in band_idx_per_group]
        parts = []
        offset = 0
        for sz in group_sizes:
            chunk = gathered[..., offset:offset + sz]
            if sz > 1:
                chunk = chunk.sum(axis=-1, keepdims=True)
            parts.append(chunk)
            offset += sz
        new_values = jnp.concatenate(parts, axis=-1) if len(parts) > 1 else parts[0]
        return _densify_if_wider_than_dense(BEllpack(
            first.start_row, first.end_row,
            tuple(group_cols), new_values,
            first.out_size, first.in_size,
            batch_shape=first.batch_shape,
        ), n)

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
                return v.data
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

    # N-operand (or n_d mismatch) fallback: per-band accumulation.
    group_values: list = [None] * new_k  # type: ignore[assignment]
    band_idx = 0
    for v in vals:
        for b in range(v.k):
            vals_b = v.data[..., b]
            g = int(inverse[band_idx])
            if group_values[g] is None:
                group_values[g] = vals_b
            else:
                group_values[g] = group_values[g] + vals_b
            band_idx += 1
    new_values = jnp.stack(group_values, axis=-1)
    return _densify_if_wider_than_dense(BEllpack(
        first.start_row, first.end_row,
        tuple(group_cols), new_values,
        first.out_size, first.in_size,
        batch_shape=first.batch_shape,
    ), n)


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
    ov1 = _slice_be_rows(ep1, lo, hi)
    ov2 = _slice_be_rows(ep2, lo, hi)
    merged_ov = _add_rule([ov1, ov2], [True, True], n)
    if not (isinstance(merged_ov, BEllpack) and merged_ov.k < ov1.k + ov2.k):
        return None
    pieces = []
    if ep1.start_row < lo:
        pieces.append(_slice_be_rows(ep1, ep1.start_row, lo))
    if ep2.start_row < lo:
        pieces.append(_slice_be_rows(ep2, ep2.start_row, lo))
    pieces.append(merged_ov)
    if ep1.end_row > hi:
        pieces.append(_slice_be_rows(ep1, hi, ep1.end_row))
    if ep2.end_row > hi:
        pieces.append(_slice_be_rows(ep2, hi, ep2.end_row))
    k_max = max(p.k for p in pieces)
    padded = []
    for p in pieces:
        if p.k < k_max:
            extra_k = k_max - p.k
            extra_cols = tuple(
                np.full(p.nrows, -1, dtype=np.intp) for _ in range(extra_k)
            )
            extra_vals = jnp.zeros((p.nrows, extra_k), dtype=p.data.dtype)
            base = p.data
            padded.append(BEllpack(
                p.start_row, p.end_row,
                p.in_cols + extra_cols,
                jnp.concatenate([base, extra_vals], axis=1),
                p.out_size, p.in_size))
        else:
            padded.append(p)
    return _add_chain(padded, n)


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
        return replace_slots(a, data=a.data + b.data)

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
                def _col_key(c):
                    if isinstance(c, np.ndarray):
                        return ("np", c.shape, c.tobytes())
                    if isinstance(c, slice):
                        return ("slc", c.start, c.stop, c.step)
                    return ("id", id(c))
                unique_keys = set()
                for v in traced_be:
                    for c in v.in_cols:
                        unique_keys.add(_col_key(c))
                if len(unique_keys) >= a.in_size:
                    band_axis = a.n_batch + 1
                    parts = [v.data for v in traced_be]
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
        # Values shape for n_batch=0 is (nrows,) for k=1 or (nrows, k)
        # for k>=2; concat along the band axis (axis=1 i.e. the k dim).
        # For batched values (n_batch>0) the band axis is n_batch+1.
        parts = [v.data for v in vals]
        new_values = jnp.concatenate(parts, axis=band_axis) if len(parts) > 1 else parts[0]
        return _densify_if_wider_than_dense(BEllpack(
            first.start_row, first.end_row,
            tuple(c for v in vals for c in v.in_cols), new_values,
            first.out_size, first.in_size,
            batch_shape=first.batch_shape), n)

    # Row-disjoint union: all-BE with same k / out_size / in_size /
    # batch_shape=(), row ranges pairwise non-overlapping and union
    # contiguous. Produced by `reduce_sum → pad` chains (COATING-
    # class) — each operand is a sparse row-vector at a different
    # position. Concatenate per-row values and cols along the row
    # axis to emit one BE spanning the union range without a BCOO
    # promote per operand.
    if (first.batch_shape == ()
            and all(v.batch_shape == () and v.out_size == first.out_size
                    and v.in_size == first.in_size and v.k == first.k
                    for v in vals)):
        sorted_vals = sorted(vals, key=lambda v: v.start_row)
        abut = all(
            sorted_vals[i].end_row == sorted_vals[i + 1].start_row
            for i in range(len(sorted_vals) - 1)
        )
        if abut:
            k_new = first.k
            parts = [v.data for v in sorted_vals]
            new_values = jnp.concatenate(parts, axis=0)
            new_in_cols: list[ColArr] = []
            for b in range(k_new):
                band_rows = [v.in_cols[b]
                             for v in sorted_vals]
                if all(isinstance(c, np.ndarray) for c in band_rows):
                    new_in_cols.append(np.concatenate(band_rows, axis=0))
                else:
                    # pyrefly: ignore [bad-argument-type]
                    new_in_cols.append(jnp.concatenate(
                        [jnp.asarray(c) for c in band_rows], axis=0))
            return _densify_if_wider_than_dense(BEllpack(
                sorted_vals[0].start_row, sorted_vals[-1].end_row,
                tuple(new_in_cols), new_values,
                first.out_size, first.in_size,
            ), n)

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
