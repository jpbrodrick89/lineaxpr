"""Sum-of-squares pre-pass: detect `f(y) = sum(r(y)**2)` (or equivalent)
and short-circuit `hessian(f)` to the J^T J fast path.

Math: for `f = sum_i r_i(y)^2`, the Hessian decomposes as

    H[a,b] = 2 (J^T J)[a,b] + 2 sum_i r_i * d2r_i/dy_a dy_b

The Gauss-Newton term `J^T J` is computed structurally when the
walker exposes `J` as a `transposed=True` BEllpack (most CUTEst LS
problems have banded residual gradients):

  * `_gram_bellpack_from_walker_linop`: produces a BEllpack output
    when `k_gram < n` — the typical banded Hessian case (LUKSAN-class,
    BROYDN3DLS, DRCAV1LQ, ...). The combined `_add_rule(BE, BE)` then
    stays structural through the residual-term combine.
  * `_gram_bcoo_from_walker_linop`: BCOO-with-duplicates fallback
    when the BE output would be wider than dense (BDQRTIC's globally-
    coupled last column gives one dense Hessian row → `k_gram = n`,
    BE has no advantage; BCOO scatter is still much cheaper than the
    dense `m × n²` matmul that materialises an `(m, n)` J intermediate).
  * Dense `dot_general` fallback for the residue (ArrayImpl walker
    outputs e.g. DMN15103LS, MISRA1DLS — walker already densified).

The residual-times-Hessian term is recovered exactly via

    Σ_i r_i * d2r_i/dy_a dy_b = Hessian_y[ dot(r(y), stop_gradient(r(y))) ]

since freezing one factor leaves the function linear in `r` and its
Hessian is precisely the residual-second-derivative sum we want.

Without this decomposition lineaxpr walks `linearize(grad(sum(r^2)))`
which carries `n`-wide vmap'd intermediates that AD's chain rule
hides the J^T J structure within. With it, both halves are computed
in their natural form.

Pattern templates currently detected (each with its scalar output as
the jaxpr's single outvar):

    - `reduce_sum(integer_pow(r, 2))`
    - `reduce_sum(mul(r, r))`   (same var on both sides)
    - `dot_general(r, r)` with full contraction (scalar output)

Pattern mismatch (no LS form, nested under non-linear `G`, multiple
additive LS terms, or weighted variants) → caller falls back to the
regular walker.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import sparse
from jax.extend import core as jcore


def sniff_sumsq(closed_jaxpr) -> jcore.Var | None:
    """Return the residual var `r` if the jaxpr's scalar output is one
    of the recognized sum-of-squares forms. None otherwise."""
    jaxpr = closed_jaxpr.jaxpr
    if len(jaxpr.outvars) != 1:
        return None
    out = jaxpr.outvars[0]
    if not isinstance(out, jcore.Var) or out.aval.shape != ():  # pyrefly: ignore [missing-attribute]
        return None
    def_map = {ov: eqn for eqn in jaxpr.eqns for ov in eqn.outvars}
    defn = def_map.get(out)
    if defn is None:
        return None

    # Pattern A: reduce_sum(integer_pow(r, 2)) or reduce_sum(mul(r, r))
    if defn.primitive is lax.reduce_sum_p and len(defn.invars) == 1:
        inner = defn.invars[0]
        if not isinstance(inner, jcore.Var):
            return None
        inner_def = def_map.get(inner)
        if inner_def is None:
            return None
        if (inner_def.primitive is lax.integer_pow_p
                and inner_def.params.get('y') == 2):
            return inner_def.invars[0]
        if (inner_def.primitive is lax.mul_p
                and inner_def.invars[0] is inner_def.invars[1]):
            return inner_def.invars[0]

    # Pattern B: dot_general(r, r) full contraction (scalar output)
    if defn.primitive is lax.dot_general_p:
        a, b = defn.invars
        if a is b and isinstance(a, jcore.Var):
            (lhs_c, rhs_c), _ = defn.params['dimension_numbers']
            if (len(lhs_c) == a.aval.ndim  # pyrefly: ignore [missing-attribute]
                    and len(rhs_c) == a.aval.ndim):  # pyrefly: ignore [missing-attribute]
                return a

    return None


def extract_residual_jaxpr(closed_jaxpr, r_var) -> jcore.ClosedJaxpr:
    """Build a ClosedJaxpr that returns `r_var` instead of the original
    scalar loss. Backward DCE walk keeps only eqns reaching `r_var`."""
    jaxpr = closed_jaxpr.jaxpr
    live = {r_var}
    kept_rev = []
    for eqn in reversed(jaxpr.eqns):
        if any(ov in live for ov in eqn.outvars):
            for iv in eqn.invars:
                if isinstance(iv, jcore.Var):
                    live.add(iv)
            kept_rev.append(eqn)
    kept = list(reversed(kept_rev))
    new_jaxpr = jaxpr.replace(eqns=kept, outvars=[r_var])
    return jcore.ClosedJaxpr(new_jaxpr, closed_jaxpr.consts)


def _resolve_static_cols(cols_tuple, m):
    """Resolve a BE `in_cols` tuple to `list[np.ndarray]` of length-m
    int64 arrays. Returns None if any entry is traced (jnp.ndarray) —
    the slot planner can't handle dynamic-shape grouping."""
    resolved: list = []
    for c in cols_tuple:
        if isinstance(c, slice):
            resolved.append(
                np.arange(c.start or 0, c.stop or m, c.step or 1,
                          dtype=np.int64))
        elif isinstance(c, np.ndarray):
            resolved.append(c.astype(np.int64))
        else:
            return None
    return resolved


def _be_be_slot_plan(cols_i_list, cols_j_list, n_i, n_j, m):
    """Plan an output BE_T's slot assignment for a product whose source
    contributions are indexed by `(m_idx, b1, b2)` and land at output
    cell `(out_j, out_i) = (cols_j_list[b2][m_idx], cols_i_list[b1][m_idx])`.

    This is the structural core shared by `J^T @ J` (Gram) and any
    future BE_F @ BE_T composition — `cols_i_list` and `cols_j_list`
    are passed separately so they need not be the same tuple.

    Args:
      cols_i_list, cols_j_list: tuples of `slice | np.ndarray` (each
        of length `m`) — sources of `out_i` and `out_j` respectively.
        Already-resolved by `_resolve_static_cols`.
      n_i: size of the inner (V-)axis of the output BE_T. Output BE
        stores cols as values in `[0, n_i)`.
      n_j: size of the leading (rows-after-T) axis of the output BE_T.
      m: contraction axis size.

    Returns `(k_gram, src_target, cols_be, parking)` or None if planning
    declines (k_gram == 0 — no valid pairs — or k_gram >= n_j — BE
    storage no better than dense).

      k_gram:    number of output bands.
      src_target: int64 array shape `(m, k_i, k_j)` mapping each source
        to its flat output index in `[0, parking]`. Invalid sources
        (sentinel cols) route to `parking = n_j * k_gram` so they can be
        sliced off after segment_sum.
      cols_be: int64 `(k_gram, n_j)` array; `cols_be[b][j]` is the
        `i`-value stored at slot `b` of out-row `j` (-1 sentinel for
        unfilled slots).
      parking: `n_j * k_gram`, the flat-index of the parking bucket.
    """
    k_i = len(cols_i_list)
    k_j = len(cols_j_list)

    cols_i = np.stack(cols_i_list, axis=-1)                # (m, k_i)
    cols_j = np.stack(cols_j_list, axis=-1)                # (m, k_j)

    # Per-source (m_idx, b1, b2) → (out_i, out_j). Use C-order flat
    # layout so callers' `outer.reshape(-1)` over `(m, k_i, k_j)`
    # matches our `src_target.reshape(-1)`.
    src_i = np.broadcast_to(cols_i[:, :, None],
                            (m, k_i, k_j)).reshape(-1)
    src_j = np.broadcast_to(cols_j[:, None, :],
                            (m, k_i, k_j)).reshape(-1)
    src_valid = (src_i >= 0) & (src_j >= 0)

    # Sort by `(j, i)` to group sources by out-col `j`. Use a packed
    # key for `np.unique`'s stable lex ordering.
    pair_key = (src_j.astype(np.int64) * n_i
                + src_i.astype(np.int64))
    pair_key = np.where(src_valid, pair_key, -1)
    unique_keys, inverse = np.unique(pair_key, return_inverse=True)
    # Strip the -1 sentinel bucket if it exists (sources that were
    # invalid get mapped to a parking slot at the end of `seg_ids`).
    sentinel_present = unique_keys.size > 0 and unique_keys[0] == -1
    if sentinel_present:
        keep_keys = unique_keys[1:]
        inverse = inverse - 1                              # invalid → -1 → parking
    else:
        keep_keys = unique_keys
    num_unique = keep_keys.size
    if num_unique == 0:
        return None

    unique_j = (keep_keys // n_i).astype(np.int64)
    unique_i = (keep_keys % n_i).astype(np.int64)

    # Δ-based slot assignment: assign output bands by `Δ = i - j` rather
    # than by per-j ordinal of i. For shift / strided / block-strided /
    # cyclic-shift cols patterns this produces output bands whose cols
    # arrays are clean arithmetic progressions of `arange(n_j)`. In
    # particular the Δ=0 band's cols are exactly `arange(n_j)` at every
    # j where Δ=0 has a valid source — `tobytes`-equal to H_res's
    # diagonal band, so the downstream `_add_be_dedup(BE_gn, BE_res)`
    # matches them via the column-key hash instead of appending a
    # redundant n-entry band. Per-j ordinal assignment scattered the
    # diagonal across slot positions and broke that match (BROYDN3DLS
    # @ n=5000: 29994 → 24994 structural minimum).
    delta = (unique_i - unique_j).astype(np.int64)
    unique_deltas, delta_inverse = np.unique(delta, return_inverse=True)
    unique_slot = delta_inverse.astype(np.int64)
    k_gram = int(unique_deltas.size)
    if k_gram == 0 or k_gram >= n_j:
        # k_gram >= n_j means BE storage is no smaller than dense.
        return None

    cols_be = np.full((k_gram, n_j), -1, dtype=np.int64)
    cols_be[unique_slot, unique_j] = unique_i

    parking = n_j * k_gram
    target_for_unique = (unique_j * k_gram + unique_slot)  # (num_unique,)
    src_target = np.where(
        inverse >= 0,
        target_for_unique[np.clip(inverse, 0, num_unique - 1)],
        parking,
    ).reshape(m, k_i, k_j)

    return k_gram, src_target, cols_be, parking


def _gram_bellpack_from_walker_linop(linop, n: int):
    """Compute `J^T @ J` as a T=True BEllpack when the walker's raw
    LinOp has exploitable band structure. Returns None for layouts
    we don't handle structurally (caller falls back to dense matmul).

    The walker's raw output for `jacfwd(r)` is `J^T` — a LinOp of
    shape `(n, m)` where each "row" along the trailing m-axis
    represents a residual's gradient w.r.t. `y`. For a T=True
    unbatched BEllpack with `k` bands and `m` residual rows:

      L[v, m] = Σ_{b: in_cols[b][m] == v} data[m, b]

    So  L @ L^T [i, j] = Σ_m L[i, m] L[j, m]
                       = Σ_{m, b1, b2: cols[b1][m]==i, cols[b2][m]==j}
                           data[m, b1] data[m, b2]

    Output as a T=True BE with shape `(n, n)`, `k_gram` bands. We
    group source `(m, b1, b2)` triples by `j = cols[b2][m]` (the
    out-col index of T=True BE storage); within each `j`, unique
    `i = cols[b1][m]` values get slots. `k_gram = max_j |{unique i for j}|`.

    Requirements & gates:
    - All `in_cols` must be static (`np.ndarray` or `slice`) so the
      slot assignment can be computed at trace time. Traced cols
      bail out to None.
    - `k_gram` must be smaller than `n` (else the BE storage of
      `(n, k_gram)` data + `k_gram * n` cols is no smaller than a
      dense `(n, n)`).
    - The output matches H_res's T=True flag (raw walker linop on
      `lin_in_r` for typical sum-of-squares problems), so the
      downstream `_add_rule` dispatches BE+BE structurally without
      a flag-promote densification.

    Structural plumbing (static-cols resolution, pair grouping, slot
    assignment, parking-slot trick) lives in `_be_be_slot_plan`; this
    function is the Gram-specific wrapper that supplies the same cols
    list twice and the outer-product runtime kernel.
    """
    from .._linops import BEllpack
    if not (isinstance(linop, BEllpack)
            and linop.transposed
            and linop.n_batch == 0
            and linop.v_axis is None
            and linop.in_size == n):
        return None
    m = linop.out_size
    k = linop.k
    # k²·m source entries — if their dense (n²) target can't shrink
    # below dense the BE has no advantage. Quick rejection before the
    # static-cols work.
    if k * k * m > n * n:
        return None

    resolved = _resolve_static_cols(linop.in_cols, m)
    if resolved is None:
        return None

    from .add import _dedup_be_cols_equal

    # Primary path: per-(b1, b2)-pair emission. Each pair contributes
    # one output band whose cols at row j equal J's `cols[b1]` value at
    # the m that maps cols[b2][m] = j. Sentinel-tolerant
    # `_dedup_be_cols_equal` consolidates pairs whose cols are compatible
    # (same value at overlapping non-sentinel positions, or disjoint
    # non-sentinel positions), yielding output bands aligned with input
    # J's cols family. This is the structural alignment H_res's bands
    # come from when J's residuals are block-strided / shift-pattern —
    # downstream `_add_be_dedup(BE_gn, BE_res)` then matches without
    # band-widening.
    # `_gram_per_pair` runs sentinel-tolerant grouping inside and emits
    # a pre-deduped BE — no need for a downstream `_dedup_be_cols_equal`
    # pass on its output.
    out = _gram_per_pair(linop, resolved, n)
    if out is not None:
        return out

    # Fallback: Δ-based slot assignment via `_be_be_slot_plan` when
    # per-pair has within-pair col collisions (a `(b1, b2)` pair where
    # multiple m's map to the same j but with different cols[b1][m]
    # values — happens on patterns where J's bands aren't all-disjoint
    # within each m-block). The Δ-based path dedups (j, i) pairs first,
    # then slot-assigns by Δ = i - j.
    plan = _be_be_slot_plan(resolved, resolved, n_i=n, n_j=n, m=m)
    if plan is None:
        return None
    k_gram, src_target, cols_be, parking = plan

    # Runtime: scatter the outer-product values into the (n*k_gram + 1)
    # buckets, then slice off the parking bucket.
    outer = linop.data[:, :, None] * linop.data[:, None, :]  # (m, k, k)
    seg_ids = jnp.asarray(src_target.reshape(-1))
    flat_vals = outer.reshape(-1)
    aggregated = jax.ops.segment_sum(
        flat_vals, seg_ids, num_segments=parking + 1)
    data_be = aggregated[:parking].reshape(n, k_gram)

    return _dedup_be_cols_equal(BEllpack(
        start_row=0, end_row=n,
        in_cols=tuple(cols_be[b] for b in range(k_gram)),
        data=data_be,
        out_size=n, in_size=n,
        batch_shape=(),
        transposed=True,
    ))


def _gram_per_pair(linop, resolved, n):
    """Emit J^T J as a BE by:
      1. Computing per-(b1, b2)-pair output cols at trace time (k²
         candidates, length-n int64 arrays each).
      2. Sentinel-tolerant grouping over those cols to determine the
         final output band count `new_k` and `group_inverse[b1*k+b2]`.
      3. Running a SINGLE `segment_sum` whose bucket assignment uses
         `group_inverse` directly — sources from pairs in the same
         group land in the same output band cell. No post-hoc dedup
         pass needed.

    The runtime scatter is still element-wise (m·k² product entries
    into `new_k·n + 1` buckets), but the bucket array is now sized at
    the deduped band count instead of the raw per-pair count, and we
    avoid the second `segment_sum` along the band axis that
    `_dedup_be_cols_equal` would have done.

    Returns None on within-pair col collisions (multiple m's map to
    the same j with different cols[b1][m] values for some pair — can't
    represent as one band). Caller falls back to Δ-based.
    """
    from .._linops import BEllpack
    from .add import _sentinel_merge_groups
    m = linop.out_size
    k = linop.k
    cols = np.stack(resolved, axis=-1)                     # (m, k) int64

    # Build per-(b1, b2) output cols and check for within-pair
    # collisions. Loop runs at trace time over k² pairs; each pair's
    # work is O(m) np ops.
    raw_band_cols: list = []
    for b1 in range(k):
        for b2 in range(k):
            c1 = cols[:, b1]
            c2 = cols[:, b2]
            mask = (c1 >= 0) & (c2 >= 0) & (c1 < n) & (c2 < n)
            band_col = np.full(n, -1, dtype=np.int64)
            if not mask.any():
                raw_band_cols.append(band_col)
                continue
            valid_m_idx = np.where(mask)[0]
            j_vals = c2[valid_m_idx]
            i_vals = c1[valid_m_idx]
            if j_vals.size > 1:
                sort_idx = np.argsort(j_vals, kind="stable")
                j_sorted = j_vals[sort_idx]
                i_sorted = i_vals[sort_idx]
                same_j = j_sorted[1:] == j_sorted[:-1]
                i_diff = i_sorted[1:] != i_sorted[:-1]
                if (same_j & i_diff).any():
                    return None  # within-pair collision → bail
            band_col[j_vals] = i_vals
            raw_band_cols.append(band_col)

    # Sentinel-tolerant grouping. Pairs whose implied cols are compatible
    # (overlap-agree or sentinel-disjoint) share a final group.
    group_cols, pair_inverse = _sentinel_merge_groups(raw_band_cols, n)
    new_k = len(group_cols)
    if new_k == 0 or new_k >= n:
        return None  # nothing to emit, or storage would exceed dense

    # Drop all-sentinel groups (no contribution; would just pollute nse).
    keep_mask = np.array([
        not (isinstance(g, np.ndarray) and bool((g < 0).all()))
        for g in group_cols
    ], dtype=bool)
    if not keep_mask.all():
        old_to_new = np.full(new_k, -1, dtype=np.intp)
        old_to_new[keep_mask] = np.arange(int(keep_mask.sum()))
        pair_inverse = old_to_new[pair_inverse]
        group_cols = [g for g, k_ in zip(group_cols, keep_mask) if k_]
        new_k = len(group_cols)
        if new_k == 0:
            return None

    # Source-to-bucket mapping. Each source (b1, b2, m) lands at bucket
    # `group_inverse[b1*k+b2] * n + cols[b2][m]` when valid.
    b1_grid = np.broadcast_to(
        np.arange(k)[:, None, None], (k, k, m))
    b2_grid = np.broadcast_to(
        np.arange(k)[None, :, None], (k, k, m))
    m_grid = np.broadcast_to(
        np.arange(m)[None, None, :], (k, k, m))
    src_i = cols[m_grid, b1_grid]
    src_j = cols[m_grid, b2_grid]
    valid = (src_i >= 0) & (src_j >= 0) & (src_i < n) & (src_j < n)

    pair_idx = b1_grid * k + b2_grid                       # (k, k, m)
    src_group = pair_inverse[pair_idx]                     # (k, k, m)
    valid = valid & (src_group >= 0)                       # drop sources in dropped groups

    parking = new_k * n
    src_target = np.where(valid, src_group * n + src_j, parking)

    # Runtime: full outer product (m·k² peak — tiny for LSQ-class
    # workloads) → single segment_sum into `new_k·n + 1` buckets.
    outer = linop.data[:, :, None] * linop.data[:, None, :]
    products = outer.transpose(1, 2, 0).reshape(-1)        # (k * k * m,)
    seg_ids = jnp.asarray(src_target.reshape(-1))
    aggregated = jax.ops.segment_sum(
        products, seg_ids, num_segments=parking + 1)
    data_be = aggregated[:parking].reshape(new_k, n).T     # (n, new_k)

    return BEllpack(
        start_row=0, end_row=n,
        in_cols=tuple(group_cols),
        data=data_be,
        out_size=n, in_size=n,
        batch_shape=(),
        transposed=True,
    )


def _gram_bcoo_from_walker_linop(linop, n: int):
    """BCOO-with-duplicates fallback for `_gram_bellpack_*` when the
    BE output would have `k_gram >= n` (storage no better than dense).

    Emits `k²·m` outer-product entries with raw duplicates — downstream
    `_add_rule(BE, BCOO)` densifies anyway, but `BCOO.todense()` via
    `at[...].add` is still cheaper than the dense `m × n²` matmul on
    problems where the walker output is BE (the matmul materialises a
    `(m, n)` J intermediate; we scatter `(m, k, k)` directly into the
    `(n, n)` output). Targeted at problems whose Hessian has a globally-
    coupled column (e.g. BDQRTIC's `y_{n-1}` participates in every
    residual) so the gram has at least one dense row — those problems
    fail the BE gate but still benefit from skipping the dense matmul.
    """
    from .._linops import BEllpack
    if not (isinstance(linop, BEllpack)
            and linop.transposed
            and linop.n_batch == 0
            and linop.v_axis is None
            and linop.in_size == n):
        return None
    m = linop.out_size
    k = linop.k
    if k * k * m > n * n:
        return None

    resolved: list = []
    all_static = True
    for c in linop.in_cols:
        if isinstance(c, slice):
            resolved.append(
                np.arange(c.start or 0, c.stop or m, c.step or 1,
                          dtype=np.int64))
        elif isinstance(c, np.ndarray):
            resolved.append(c.astype(np.int64))
        else:
            all_static = False
            resolved.append(jnp.asarray(c, dtype=jnp.int64))

    outer = linop.data[:, :, None] * linop.data[:, None, :]  # (m, k, k)

    if all_static:
        cols_np = np.stack(resolved, axis=-1)
        rows_np = np.broadcast_to(cols_np[:, :, None], (m, k, k))
        cols2_np = np.broadcast_to(cols_np[:, None, :], (m, k, k))
        valid_np = (rows_np >= 0) & (cols2_np >= 0)
        # Mask invalid entries to (0, 0) — value is already zero per the
        # outer-product, but stitching here keeps indices in-range.
        rows_np = np.where(valid_np, rows_np, 0)
        cols2_np = np.where(valid_np, cols2_np, 0)
        outer = jnp.where(jnp.asarray(valid_np), outer, 0.0)
        indices = jnp.asarray(
            np.stack([rows_np.reshape(-1), cols2_np.reshape(-1)],
                     axis=-1))
        return sparse.BCOO(
            (outer.reshape(-1), indices), shape=(n, n))

    # Traced cols path
    cols_mk = jnp.stack([jnp.asarray(c) for c in resolved], axis=-1)
    rows = jnp.broadcast_to(cols_mk[:, :, None], (m, k, k))
    cols = jnp.broadcast_to(cols_mk[:, None, :], (m, k, k))
    valid = (rows >= 0) & (cols >= 0)
    rows = jnp.where(valid, rows, 0)
    cols = jnp.where(valid, cols, 0)
    outer = jnp.where(valid, outer, 0.0)
    indices = jnp.stack([rows.reshape(-1), cols.reshape(-1)], axis=-1)
    return sparse.BCOO(
        (outer.reshape(-1), indices), shape=(n, n))


def lsq_hessian_path(f, y, *, format: str = "dense"):
    """Compute Hessian via J^T J + residual-term decomposition.

    Caller must have verified that `sniff_sumsq(make_jaxpr(f)(y))`
    returns non-None.

    Args:
      f: scalar-valued function `R^n -> R` whose jaxpr matches an
        LS pattern at its output.
      y: linearization point.
      format: 'dense' or 'bcoo'. Matches `materialize`'s contract.

    Returns the Hessian. For 'bcoo' the result may collapse to dense
    via `materialize`'s smart-densify when the J^T J piece saturates.
    """
    # Import locally to avoid cycles with `_transform`.
    from .._transform import sparsify as _sparsify
    from .._linops import Identity
    from .add import _add_rule

    f_jaxpr = jax.make_jaxpr(f)(y)
    r_var = sniff_sumsq(f_jaxpr)
    assert r_var is not None, "lsq_hessian_path called without LS pattern"
    r_jaxpr = extract_residual_jaxpr(f_jaxpr, r_var)
    r_fn_raw = jcore.jaxpr_as_fun(r_jaxpr)

    def r_fn(yy):
        out = r_fn_raw(yy)
        # `jaxpr_as_fun` returns a list of length 1 for single-output.
        return out[0] if isinstance(out, (list, tuple)) else out

    # Flatten the residual axis so `J^T J` is unambiguously a `(n, n)`
    # matmul regardless of `r`'s output shape. Without this, a residual
    # with shape `(m1, m2)` (e.g. MSQRTALS: r is (32, 32)) yields
    # `J = jacfwd(r)(y)` of shape `(m1, m2, n)` and `J.T @ J` becomes
    # `(n, m2, m1) @ (m1, m2, n)` — incompatible batch axes.
    def r_flat(yy):
        return r_fn(yy).reshape(-1)

    # GN: 2 J^T J. Try the structural BE-Gram path before falling
    # back to a dense GEMM. Grabbing the walker's raw output (a
    # T=True BE for residuals with banded gradients — most CUTEst
    # LS problems) lets us scatter `k²·m` outer-product values into
    # a BCOO and densify at the (n, n) boundary, replacing an
    # `m × n²` dense matmul with an `O(k²·m)` scatter. On BDQRTIC@
    # n=5000 this is ~50× compute + saves the 400 MB dense-J buffer.
    #
    # `J_linop` is the walker's `J^T` (shape `(n, m)`): walking
    # `jax.vmap(lin, in_axes=-1, out_axes=0)` against `Identity(n)`
    # produces `J^T` directly. The `transpose()` to user-facing `J`
    # only happens at `materialize`'s boundary — we skip it because
    # both `J^T J = J_linop @ J_linop.T` (dense path) and the
    # structural Gram operate on `J_linop` directly.
    n = y.size
    _, lin = jax.linearize(r_flat, y)
    J_linop = _sparsify(
        jax.vmap(lin, in_axes=-1, out_axes=0))(
        Identity(n, dtype=y.dtype))
    # LSQ-helpfulness gate.
    #
    # The split-into-`J^T J + residual` beats the pre-LSQ walker in
    # two regimes:
    #
    #   (a) `J=ArrayImpl` — the walker has densified `J` internally,
    #       so the explicit dense-GEMM `J^T J` plus a separate walk
    #       of `lin_in_r` is far cheaper than walking the full chain
    #       (DMN15103LS: 20ms -> 1.7ms).
    #
    #   (b) `J=BE` AND BE Gram succeeds AND `H_res` is also BE — the
    #       structural BE Gram emits a BE, and `_add_rule(BE, BE)`
    #       fuses overlapping band positions for free. Recovers
    #       BROYDN3DLS-class wins (29994 vs pre-LSQ 54992 = 1.83x
    #       nse reduction).
    #
    # Otherwise (J=BCOO, BE Gram declines, H_res is BCOO) the
    # split-and-combine produces more BCOO duplicates than the
    # unified walker pass. Fall back.
    from .._linops.base import LinOpProtocol
    from .._linops.base import scale_scalar as _scale_scalar
    from .._linops import BEllpack

    if isinstance(J_linop, sparse.BCOO):
        # BCOO J — no structural Gram path; pre-LSQ wins.
        return None

    import os as _os
    _LSQ_J_K_THRESHOLD = int(
        _os.environ.get('LINEAXPR_LSQ_J_K_THRESHOLD', '7'))
    if (isinstance(J_linop, BEllpack)
            and J_linop.k < _LSQ_J_K_THRESHOLD):
        # Low-k J=BE: pre-LSQ uniformly faster AND lower-or-equal nse
        # vs LSQ-decompose-plus-recombine. Measured across 8 J=BE
        # k=3..4 problems (BROYDN3DLS, CYCLIC3LS, LUKSAN13-17/21LS):
        # LSQ-on runtime is 0.38–0.96x of pre-LSQ; LSQ-off nse is
        # equal or better on 6 of 8 (post recent dedup improvements,
        # all 8 are at structural minimum under pre-LSQ).
        #
        # High-k J=BE (e.g. DRCAV1LQ/2LQ k=13, Gram k=41): pre-LSQ's
        # walker accumulates many cell-coincidence duplicates from the
        # k² pairwise band products. LSQ's structural Gram catches
        # these. DRCAV at n=4489: pre-LSQ 709128 nse @ 1483µs vs LSQ
        # 407169 nse @ 1281µs — wins on both axes.
        return None

    H_gn_be = _gram_bellpack_from_walker_linop(J_linop, n)
    if H_gn_be is None and isinstance(J_linop, LinOpProtocol):
        # BE Gram declined (k_gram >= n: dense Hessian rows from a
        # globally-coupled J column, e.g. BDQRTIC's `y_{n-1}`).
        # The BCOO-with-duplicates fallback would just lose vs the
        # pre-LSQ walker for these.
        return None
    if H_gn_be is not None:
        # BE Gram — best case. `_add_rule(BE_T, BE_T)` below combines
        # structurally with the typical T=True diagonal-ish H_res.
        H_gn = _scale_scalar(H_gn_be, 2.0)
    elif (H_gn_bcoo := _gram_bcoo_from_walker_linop(J_linop, n)) is not None:
        # BE Gram declined (k_gram >= n — Hessian has at least one
        # dense row, e.g. BDQRTIC's `y_{n-1}` global coupling). Fall
        # to BCOO-with-duplicates: faster than dense matmul because
        # we scatter `k²·m` outer-product entries directly rather
        # than materialise the `(m, n)` dense J intermediate.
        H_gn = 2.0 * H_gn_bcoo
    else:
        # Dense fallback — densify the walker output we already have
        # rather than re-walking via `_jacfwd`. For ArrayImpl walker
        # outputs (DMN15103LS, DMN15102LS, MISRA1DLS) this IS J^T
        # already, shape (n, m). Use `lax.dot_general` with explicit
        # contracting axes rather than `J_t @ J_t.T`: the latter
        # wraps a `lax.transpose` around one operand that can change
        # XLA's layout choice (DMN15103LS measured 30% slower with
        # `@` than with explicit contraction); the former tells XLA
        # exactly which axes contract without forcing a view rewrite.
        J_t = J_linop.todense() if hasattr(J_linop, 'todense') else J_linop
        # J_t is (n, m). J^T @ J contracts m of J^T (axis 1 of J_t)
        # with m of J (axis 0 of J_t.T = axis 1 of J_t). So both
        # operands contract on axis 1.
        H_gn = 2.0 * jax.lax.dot_general(
            J_t, J_t, dimension_numbers=(((1,), (1,)), ((), ())))

    # Residual: 2 * Σ_i r_i * ∂²r_i/∂y∂y. Computed via
    # `H_y[ dot(r(y), stop_grad(r(y))) ]`: freezing one factor leaves
    # the function linear in r, whose Hessian is the residual-second-
    # derivative sum exactly (no spurious J^T J contribution since the
    # frozen factor has zero derivative).
    r_eval_flat = r_flat(y)
    def lin_in_r(yy):
        return jnp.dot(r_flat(yy), jax.lax.stop_gradient(r_eval_flat))
    # Residual term — prefer the lineaxpr walker (cheap when the
    # per-residual `∂²r_i/∂y∂y` are sparse, e.g. DMN15103LS's banded
    # residuals collapse to BE+identity for a ~14× win over upstream
    # `jax.hessian` here). Fall back to upstream when the walker hits
    # a latent rule bug on `lin_in_r` — synthetic function the user
    # never wrote, so a fallback here doesn't shadow a real user-facing
    # walker issue. MISRA1DLS triggers a broadcast_in_dim ndarray
    # fallback on a traced (2, 2) operand whose n-axis position the
    # dispatcher can't recover from the value alone; fixing that
    # cleanly requires the walker to track n-axis position per traced
    # var (deferred — see TODO). Trace-time exception caught at the
    # outer jit's first `.lower()`, so no runtime overhead in either
    # branch.
    # Residual term: skip `materialize`'s boundary (which converts to
    # BCOO/dense) and grab the raw walker LinOp. This keeps Diagonal /
    # BEllpack forms intact so `_add_rule` can dispatch structurally
    # against H_gn (also raw) — matching produces a sparse-preserving
    # combined Hessian rather than densifying twice.
    try:
        _, lin_r = jax.linearize(jax.grad(lin_in_r), y)
        H_res_raw = _sparsify(
            jax.vmap(lin_r, in_axes=-1, out_axes=0))(
            Identity(n, dtype=y.dtype))
    except Exception:
        H_res_raw = None
    if H_res_raw is None:
        H_res = 2.0 * jax.hessian(lin_in_r)(y)
    else:
        # Gate (b): when H_gn is BE but H_res is BCOO, the BE+BCOO
        # combine via `_add_rule` densifies and concatenates indices —
        # net result has duplicates that the pre-LSQ unified walker
        # didn't produce. Bail to pre-LSQ. (LUKSAN13/15/16/17 and
        # COATING fall here: their `lin_in_r` walk drops to BCOO at
        # a `pad(interior=1)` eqn early in the chain.)
        # BE+BCOO combine gate: removed. Was protective for J=BE
        # low-k (LUKSAN13/15/16/17, COATING) where the H_gn+H_res
        # concat produced more dups than pre-LSQ. Those cases are now
        # gated upstream by the J.k threshold; problems that reach
        # this point (J.k >= 7) benefit from running the full LSQ
        # combine even when H_res is BCOO (DRCAV1LQ/2LQ class).
        try:
            H_res = _scale_scalar(H_res_raw, 2.0)
        except NotImplementedError:
            H_res = 2.0 * H_res_raw  # ndarray fallback

    # Combine via the lineaxpr add rule so mixed forms (BCOO + dense,
    # BCOO + BCOO, dense + dense) promote and dispatch consistently.
    # For BDQRTIC-class problems where both halves are BCOO this
    # preserves end-to-end sparsity — matching the pre-LSQ-commit
    # `nse_manifest` entries that the legacy LSQ path used to wipe out
    # by densifying H_gn.
    H = _add_rule([H_gn, H_res], [True, True], n)

    # Boundary: match `materialize`'s smart-densify contract.
    # - format='dense': always return ndarray
    # - format='bcoo' : keep BCOO unless nse >= prod(shape) (strictly
    #   worse than dense; same gate `materialize` applies)
    if format == 'dense':
        if hasattr(H, 'todense'):
            H = H.todense()
        return H
    # format == 'bcoo'
    if isinstance(H, sparse.BCOO):
        if H.nse >= int(np.prod(H.shape)):
            return H.todense()
        return H
    if hasattr(H, 'to_bcoo'):
        return H.to_bcoo()
    return H
