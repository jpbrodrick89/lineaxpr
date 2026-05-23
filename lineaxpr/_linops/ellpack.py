"""BEllpack LinOp class and conversion helpers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import sparse

# ColArr: a column-index array — either a static numpy array (trace-time
# constant, allows compile-time sentinel filtering) or a traced JAX array.
ColArr = np.ndarray | jax.Array


def _is_static_col(c) -> bool:
    """True iff `c` carries trace-time-known values.

    Matches np.ndarray AND concrete (non-Tracer) jax.Array. The two share
    enough of the Array API (shape, indexing, comparisons, .all/.any,
    .reshape, .ndim) that most "static fast path" branches can operate on
    either without forcing host-device conversion. Use this in preference
    to `isinstance(c, np.ndarray)` for "do we know this at trace time?"
    questions. Reserve the bare np.ndarray check for sites that genuinely
    need np-only API (e.g. `.tobytes()` for dedup hashing).
    """
    if isinstance(c, np.ndarray):
        return True
    if isinstance(c, jax.Array) and not isinstance(c, jax.core.Tracer):
        return True
    return False

from .base import (
    pad_op,
    replace_slots,
    rev_op,
    scale_per_out_row,
    scale_scalar,
    slice_op,
    squeeze_op,
)


class BEllpack:
    """Batched multi-band sparse operator with a contiguous row range.

    Represents the `(*batch_shape, out_size, in_size)` tensor where
    each batch slice is an Ellpack matrix. Rows in `[start_row, end_row)`
    each hold up to k entries (one per band); rows outside are zero.
    When `batch_shape == ()`, this is a plain Ellpack matrix.

    Shape convention mirrors `jax.experimental.sparse.BCOO`:
    `shape = (*batch_shape, *sparse_shape)` with `n_sparse = 2`, and
    `n_batch = len(batch_shape)`.

    Storage:
      - `in_cols`: tuple of length k. Each entry is a ColArr —
        static `np.ndarray` or traced `jnp.ndarray`. For unbatched
        (`batch_shape == ()`) the cols are 1D `(nrows,)`. For batched,
        cols may be `(*batch_shape, nrows)` (per-batch varying cols) or
        still 1D (shared cols across batches). `-1` entries are
        sentinels: that slot contributes 0 and is filtered at
        CSR/BCOO conversion.
      - `values`: a single `jnp.ndarray` of shape
        `(*batch_shape, nrows, k)` — the trailing `k` axis is present
        for every `k`, including `k == 1`. Confirmed empirically
        (2026-05-12) that the prior hybrid layout's perf concern
        (a `(n, 1)` broadcast op for k=1 chains) no longer
        materialises on JAX 0.10.0; uniform 2D storage simplifies
        every consumer.

    Duplicate `(row, col)` entries across bands are allowed; they sum
    at densification (`.at[...].add`) and are left unsummed in BCOO
    output (downstream `segment_sum` dedups).
    """

    __slots__ = ("start_row", "end_row", "in_cols", "data",
                 "out_size", "in_size", "batch_shape", "transposed",
                 "v_axis", "_has_sentinel")

    start_row: int
    end_row: int
    in_cols: tuple[ColArr, ...]
    data: jax.Array
    out_size: int
    in_size: int
    batch_shape: tuple[int, ...]
    transposed: bool
    # Optional override for V's position in the LinOp's logical shape.
    # When None, V is at axis 0 (transposed=True) or axis -1 (transposed=False)
    # — the canonical layout. When set to a middle axis, V lands at that
    # position in `.shape`. Only used transiently by EIGEN-class chains
    # where a JAXPR transpose moves V to middle between two operands of
    # an add_any. Most rules treat v_axis is None as the only valid case;
    # `to_bcoo()` raises NotImplementedError for v_axis-at-middle since
    # BCOO has no v_axis tracking.
    v_axis: int | None

    def __init__(self, start_row: int, end_row: int,
                 in_cols: tuple[ColArr, ...] | list[ColArr],
                 data: jax.Array,
                 out_size: int, in_size: int,
                 batch_shape: tuple[int, ...] = (),
                 transposed: bool = False,
                 v_axis: int | None = None,
                 has_sentinel: bool | None = None):
        self.start_row = int(start_row)
        self.end_row = int(end_row)
        self.in_cols = tuple(in_cols)
        self.batch_shape = tuple(int(d) for d in batch_shape)
        self.data = _normalize_data(
            data, len(self.in_cols), self.batch_shape,
            self.end_row - self.start_row,
        )
        self.out_size = int(out_size)
        self.in_size = int(in_size)
        self.transposed = bool(transposed)
        self.v_axis = None if v_axis is None else int(v_axis)
        self._has_sentinel = (
            None if has_sentinel is None else bool(has_sentinel)
        )

    @property
    def nrows(self):
        return self.end_row - self.start_row

    @property
    def k(self):
        return len(self.in_cols)

    @property
    def n_batch(self):
        return len(self.batch_shape)

    @property
    def n_sparse(self):
        return 2  # out_size + in_size are both sparse dims

    @property
    def shape(self):
        if self.v_axis is not None:
            # V (=in_size) at the explicit v_axis position; non-V axes
            # are (*batch_shape, out_size) in their original order.
            non_v = (*self.batch_shape, self.out_size)
            return non_v[:self.v_axis] + (self.in_size,) + non_v[self.v_axis:]
        if self.transposed:
            # V (=in_size) at axis 0, batch_shape and out_size following.
            return (self.in_size, *self.batch_shape, self.out_size)
        return (*self.batch_shape, self.out_size, self.in_size)

    @property
    def n(self):
        return self.in_size

    def is_singleton_row(self) -> bool:
        """Structural "1-row unbatched BE" predicate: a single output row
        at the canonical position. Common after `squeeze` of a size-1 out
        axis (the squeeze is a no-op — we keep the BE in 2D form to
        preserve sparsity); also produced by `slice` to a width-1 range.

        Doesn't gate on `transposed`: the transpose flag is orthogonal,
        and call sites that need a specific orientation should AND with
        `op.transposed` / `not op.transposed` themselves.

        Replaces the 4-condition predicate
        `out_size == 1 and start_row == 0 and end_row == 1 and n_batch == 0`
        scattered across the codebase.
        """
        return (self.n_batch == 0
                and self.out_size == 1
                and self.start_row == 0
                and self.end_row == 1)

    def tile_singleton_row(self, target_rows: int) -> "BEllpack":
        """Broadcast a singleton-row BE along the out axis to `target_rows`.

        Semantically equivalent to `lax.broadcast_in_dim` expanding a
        size-1 axis: every output row is a copy of the original row
        (same `in_cols` pattern, `data` repeated). Preserves the
        `transposed` flag so `BE_T (n, 1)` becomes `BE_T (n, n)` without
        the caller needing a flag-flip-flop dance.

        Caller is responsible for ensuring `is_singleton_row()` holds —
        we assert.
        """
        assert self.is_singleton_row()
        # Tile preserves "every row identical". Keep storage compressed:
        # the original `(1, k)` / `(1, 1)` / `()` data already encodes
        # that semantic, and once `nrows` grows beyond 1 the layout
        # classifier reclassifies (was 'full' for nrows=1, becomes
        # 'rows_equal' for nrows>1 since tail (1, k) no longer matches
        # (target_rows, k)) — `data_broadcast` then lazy-expands at
        # consumer sites instead of materialising here.
        new_values = self.data
        new_in_cols: list[ColArr] = []
        for c in self.in_cols:
            if isinstance(c, np.ndarray):
                new_in_cols.append(np.broadcast_to(c, (target_rows,)).copy())
            else:
                # pyrefly: ignore [bad-argument-type]
                new_in_cols.append(jnp.broadcast_to(jnp.asarray(c), (target_rows,)))
        return BEllpack(
            start_row=0, end_row=target_rows,
            in_cols=tuple(new_in_cols), data=new_values,
            out_size=target_rows, in_size=self.in_size,
            transposed=self.transposed,
        )

    @property
    def has_sentinel(self) -> bool:
        cached = self._has_sentinel
        if cached is not None:
            return cached
        for c in self.in_cols:
            if isinstance(c, np.ndarray):
                if (c < 0).any():
                    self._has_sentinel = True
                    return True
            elif isinstance(c, jax.Array) and not isinstance(c, jax.core.Tracer):
                if bool((c < 0).any()):
                    self._has_sentinel = True
                    return True
            else:
                self._has_sentinel = True
                return True
        self._has_sentinel = False
        return False

    @property
    def nse(self):
        """Number of structural entries per batch element (= nrows * k)."""
        return self.nrows * self.k

    @property
    def dtype(self):
        return self.data.dtype

    def _data_layout_kind(self) -> str:
        """Classify `self.data`'s physical shape vs the logical
        `(*batch, nrows, k)`. Returns one of:

        - `'full'`     — `(*batch, nrows, k)`, every `(r, b)` distinct.
        - `'rows_equal'` — `(*batch, 1, k)`, every row identical.
        - `'cols_equal'` — `(*batch, nrows, 1)`, every col (band) identical.
        - `'scalar'`   — `(*batch, 1, 1)` or `()`, single value for all
                         `(r, b)` (broadcastable scalar).
        """
        if self.data.ndim == 0:
            return "scalar"
        nb = self.n_batch
        tail = self.data.shape[nb:]
        if tail == (self.nrows, self.k):
            return "full"
        if tail == (1, self.k):
            return "rows_equal"
        if tail == (self.nrows, 1):
            return "cols_equal"
        if tail == (1, 1):
            return "scalar"
        raise AssertionError(
            f"unexpected BEllpack data shape {self.data.shape} for "
            f"batch_shape={self.batch_shape}, nrows={self.nrows}, k={self.k}"
        )

    @property
    def data_broadcast(self):
        """Return `self.data` broadcast up to the canonical logical layout
        `(*batch, nrows, k)`. A no-op when `data` is already full-shaped.

        Use this in any arithmetic/scatter site that needs the full per-
        `(r, b)` view; let the underlying `data` field stay compressed
        when callers don't need the broadcast (cheaper to negate,
        scale-scalar, transpose, etc., when the redundant axis is
        absent).
        """
        target = self.batch_shape + (self.nrows, self.k)
        if self.data.shape == target:
            return self.data
        return jnp.broadcast_to(self.data, target)

    def todense(self):
        # K=1 retains the old single-scatter form (already optimal — no
        # per-band loop to begin with). K>=2 fuses all bands' cols and
        # values into one scatter-add via (nrows, k) index arrays, per
        # the "never loop over arrays" rule (CLAUDE.md). Cols stack is
        # static (tuple iteration at trace time), values is passed
        # whole (no per-band slicing).
        #
        # `transposed=True` scatters directly into a V-at-0 canvas
        # (`(in_size, *batch, out_size)`), avoiding a real-data
        # `lax.transpose` of a `(*batch, out, in)` tensor afterwards.
        # Same data, swapped (row, col) → (col, row) index pair on the
        # scatter target.
        canonical = (self._todense_batched() if self.n_batch > 0
                     else self._todense_unbatched())
        if self.v_axis is None:
            return canonical
        # Move V from canonical position (0 if transposed else -1) to v_axis.
        v_canonical = 0 if self.transposed else canonical.ndim - 1
        if v_canonical == self.v_axis:
            return canonical
        return jnp.moveaxis(canonical, v_canonical, self.v_axis)

    def _todense_unbatched(self):
        rows_1d = np.arange(self.start_row, self.end_row)
        # Fast path: band-uniform identity-cover BE. Each band j carries
        # a single constant col-per-row, the k bands cover every column
        # of `in_size` with a permutation, and the row range is the full
        # `[0, out_size)` extent. In that case the `(nrows, k)` `data`
        # tensor *is* the dense `(out_size, in_size)` matrix (modulo a
        # static column permutation when bands aren't in identity
        # order). Emit a structural reshape / take instead of the
        # scatter-add path — the most common shape coming out of fully-
        # dense jacobian extraction (e.g. DMN-class problems).
        if (self.start_row == 0
                and self.end_row == self.out_size
                and self.k == self.in_size
                and all(isinstance(c, np.ndarray) and c.shape == (self.nrows,)
                        for c in self.in_cols)
                and all(bool((c == c[0]).all()) and int(c[0]) >= 0
                        for c in self.in_cols)):
            band_cols = np.array([int(c[0]) for c in self.in_cols])
            if len(set(band_cols.tolist())) == self.k:  # permutation
                data_full = self.data_broadcast  # (out, k)
                if (band_cols == np.arange(self.k)).all():
                    dense = data_full
                else:
                    inv_perm = np.argsort(band_cols)
                    dense = data_full[:, inv_perm]
                return dense.T if self.transposed else dense
        if self.transposed:
            dense = jnp.zeros((self.in_size, self.out_size), self.dtype)
        else:
            dense = jnp.zeros((self.out_size, self.in_size), self.dtype)
        k = self.k
        # Broadcast compressed-data layouts up to `(nrows, k)` so the
        # scatter sees one value per `(r, b)` slot. No-op when data is
        # already full-shaped.
        data_full = self.data_broadcast
        if k == 1:
            # Single-band fast path: avoid the (nrows, 1) cols_nk stack
            # that the k>=2 path constructs. Data is (nrows, 1) — flatten
            # to 1D for the single scatter.
            cols_b = self.in_cols[0]
            data_1d = data_full[..., 0]
            # `(cols_b >= 0).all()` runs via Array-API for both np and
            # concrete-jax cols (returns a 0-d scalar); `bool(...)` is a
            # cheap 0-d D→H. `dense.at[]` accepts concrete-jax indices
            # — JAX embeds them as Literals, so the indices-are-sorted
            # /unique-indices hints still produce a baked-constant idx.
            if _is_static_col(cols_b) and bool((cols_b >= 0).all()):
                idx = ((cols_b, rows_1d) if self.transposed
                       else (rows_1d, cols_b))
                return dense.at[idx].add(
                    data_1d, unique_indices=True, indices_are_sorted=True)
            mask = cols_b >= 0
            safe_cols = jnp.where(mask, cols_b, 0)
            safe_vals = jnp.where(mask, data_1d, jnp.zeros((), self.dtype))
            idx = ((safe_cols, rows_1d) if self.transposed
                   else (rows_1d, safe_cols))
            return dense.at[idx].add(
                safe_vals, unique_indices=True, indices_are_sorted=True)
        resolved = list(self.in_cols)
        all_np = all(isinstance(c, np.ndarray) for c in resolved)
        if all_np:
            cols_nk = np.stack(resolved, axis=-1)  # (nrows, k), static
            static_ok = bool((cols_nk >= 0).all())
        else:
            cols_nk = jnp.stack([jnp.asarray(c) for c in resolved], axis=-1)
            static_ok = False
        rows_nk = np.broadcast_to(rows_1d[:, None], (self.nrows, k))
        if static_ok:
            # Pre-flatten + pre-stack the (col, row) pairs into a single
            # `(nrows*k, 2)` static np array, then use raw `lax.scatter`-
            # style fancy indexing. This forces XLA to bake the index
            # array as a single constant rather than emitting a runtime
            # `concatenate` of two parameter arrays — saves the 192-elt
            # concat HLO op for batched-stack-of-slices chains
            # (LUKSAN17LS-class).
            cols_flat = cols_nk.reshape(-1)
            rows_flat = rows_nk.reshape(-1)
            data_flat = data_full.reshape(-1)
            # Note: data is in (nrows, k) layout — flatten matches
            # cols_nk's flatten (row-major over nrows then k).
            if self.transposed:
                return dense.at[cols_flat, rows_flat].add(data_flat)
            return dense.at[rows_flat, cols_flat].add(data_flat)
        mask = cols_nk >= 0
        safe_cols = jnp.where(mask, cols_nk, 0)
        safe_vals = jnp.where(mask, data_full, jnp.zeros((), self.dtype))
        idx = ((safe_cols, rows_nk) if self.transposed
               else (rows_nk, safe_cols))
        return dense.at[idx].add(safe_vals)

    def _todense_batched(self):
        # T=False canvas: (*batch, out, in). T=True canvas:
        # (in, *batch, out) so the trailing transpose is unnecessary.
        # Fast path: batched BE with 1D shared static cols (no
        # per-batch variation) and full-row coverage. Replace the
        # scatter into a `(*batch, in, out)`-sized zeros canvas with a
        # static `(in, nrows)` indicator-mask multiply broadcast over
        # the batch axes. Avoids materialising a `(*batch, nrows, k)`
        # index tensor (which can be huge — e.g. 80MB for
        # DMN15102LS-class hessian intermediates where the scatter
        # forced XLA constant-folding > 1s) and replaces O(nse) scatter
        # with a fused stride-0 broadcast-multiply.
        #
        # Mask `M_band[v, r] = (in_cols[band][r] == v)` is static
        # (`in_size * nrows` bools, e.g. 66*33 = 2178 — tiny). For each
        # band: contribution = M_band.T-or-shape-aligned × data[..., band].
        # Sum across bands gives the dense canvas. Triggered by the
        # DMN15102LS hessian path's batched BE intermediates with k=1/2
        # and 1D static cols from primal slicing (y[0::2] / y[1::2]).
        if (self.start_row == 0
                and self.end_row == self.out_size
                and all(isinstance(c, np.ndarray) and c.ndim == 1
                        and c.shape == (self.nrows,) and bool((c >= 0).all())
                        for c in self.in_cols)):
            # Guardrail: the per-band fold below was tuned for k=1/2 which
            # is what the slow sweep exercises. For wider k the inline
            # `k` mul+add ops on `(in, *batch, out)` canvases would dominate
            # — a `dot_general` over the band axis (sum-over-k as a real
            # contraction hitting the vectorised GEMM kernel) would be the
            # right thing. Raise rather than silently degrade so a future
            # problem hitting wide-k surfaces here for explicit fast-path
            # treatment.
            if self.k > 2:
                raise NotImplementedError(
                    f"_todense_batched fast path: k={self.k} > 2 with "
                    f"1D-shared-static cols. The per-band fold scales "
                    f"poorly; add a dot_general-based path for wide-k. "
                    f"(in={self.in_size}, out={self.out_size}, "
                    f"batch={self.batch_shape}, T={self.transposed})"
                )
            in_size = self.in_size
            nrows = self.nrows
            v_idx = np.arange(in_size)
            # Per-band static (in_size, nrows) indicator mask. The Python
            # `for band` loop below is a *trace-time* loop over the k
            # tuple — each iteration emits one mul + one add HLO op, so
            # the compiled program is `k` inlined adds, not a Python-level
            # runtime loop. Vectorising via stack+sum produces a single
            # `(k, in_size, *batch, nrows)` intermediate (k× the output
            # size) that measured ~12% slower than the per-band fold —
            # XLA fuses the k=1/2 inline-add chain better than the
            # reduce_sum over a tiny stacked axis.
            masks = [
                (c[None, :] == v_idx[:, None]).astype(self.dtype)
                for c in self.in_cols
            ]
            data_full = self.data_broadcast  # (*batch, nrows, k)
            n_batch = self.n_batch
            assert self.k >= 1
            if self.transposed:
                mask_b_shape = (in_size,) + (1,) * n_batch + (nrows,)
                accum = (jnp.asarray(masks[0].reshape(mask_b_shape))
                         * data_full[..., 0][None, ...])
                for band in range(1, self.k):
                    mb = jnp.asarray(masks[band].reshape(mask_b_shape))
                    db = data_full[..., band][None, ...]
                    accum = accum + mb * db
                return accum
            mask_b_shape = (1,) * n_batch + (nrows, in_size)
            accum = (jnp.asarray(masks[0].T.reshape(mask_b_shape))
                     * data_full[..., 0][..., None])
            for band in range(1, self.k):
                mb = jnp.asarray(masks[band].T.reshape(mask_b_shape))
                db = data_full[..., band][..., None]
                accum = accum + mb * db
            return accum
        if self.transposed:
            out = jnp.zeros(
                (self.in_size,) + self.batch_shape + (self.out_size,),
                self.dtype)
        else:
            out = jnp.zeros(
                self.batch_shape + (self.out_size, self.in_size),
                self.dtype)
        k = self.k
        batch_grids = np.meshgrid(
            *[np.arange(d) for d in self.batch_shape],
            np.arange(self.nrows), indexing="ij",
        )
        batch_idx_arrays = batch_grids[:-1]
        row_idx = batch_grids[-1] + self.start_row
        nb_shape = self.batch_shape + (self.nrows,)
        # See _todense_unbatched: broadcast compressed data to full
        # `(*batch, nrows, k)` once for the scatter site.
        data_full = self.data_broadcast
        if k == 1:
            cols_b = self.in_cols[0]
            data_nb = data_full[..., 0]  # (*batch, nrows)
            # Polymorphic broadcast: np-broadcast for np, jnp-broadcast
            # for concrete-jax (both are strided views, no allocation).
            # Keeps `cols_nd` static-flavoured for the `.all()` check
            # and the downstream fancy index.
            if _is_static_col(cols_b) and cols_b.ndim == 1:
                lib = np if isinstance(cols_b, np.ndarray) else jnp
                cols_nd = lib.broadcast_to(cols_b, nb_shape)
            else:
                cols_nd = jnp.asarray(cols_b)
            if _is_static_col(cols_nd) and bool((cols_nd >= 0).all()):
                if self.transposed:
                    idx = (cols_nd,) + tuple(batch_idx_arrays) + (row_idx,)
                else:
                    idx = tuple(batch_idx_arrays) + (row_idx, cols_nd)
                return out.at[idx].add(
                    data_nb, unique_indices=True, indices_are_sorted=True)
            mask = cols_nd >= 0
            safe_cols = jnp.where(mask, cols_nd, 0)
            safe_vals = jnp.where(mask, data_nb, jnp.zeros((), self.dtype))
            if self.transposed:
                idx = (safe_cols,) + tuple(batch_idx_arrays) + (row_idx,)
            else:
                idx = tuple(batch_idx_arrays) + (row_idx, safe_cols)
            return out.at[idx].add(
                safe_vals, unique_indices=True, indices_are_sorted=True)
        resolved = list(self.in_cols)
        all_np = all(isinstance(c, np.ndarray) for c in resolved)
        if all_np:
            cols_per_band: list[ColArr] = []
            for c in resolved:
                if c.ndim == 1:
                    cols_per_band.append(np.broadcast_to(c, nb_shape))
                else:
                    cols_per_band.append(c)
            cols_ndk = np.stack(cols_per_band, axis=-1)
            static_ok = bool((cols_ndk >= 0).all())
        else:
            cols_per_band = []
            for c in resolved:
                ca = jnp.asarray(c)
                if ca.ndim == 1:
                    ca = jnp.broadcast_to(ca, nb_shape)
                cols_per_band.append(ca)
            cols_ndk = jnp.stack(cols_per_band, axis=-1)
            static_ok = False
        def _expand(ix):
            return np.broadcast_to(ix[..., None], nb_shape + (k,))
        batch_idx_k = tuple(_expand(a) for a in batch_idx_arrays)
        row_idx_k = _expand(row_idx)
        if static_ok:
            if self.transposed:
                idx = (cols_ndk,) + batch_idx_k + (row_idx_k,)
            else:
                idx = batch_idx_k + (row_idx_k, cols_ndk)
            return out.at[idx].add(data_full)
        mask = cols_ndk >= 0
        safe_cols = jnp.where(mask, cols_ndk, 0)
        safe_vals = jnp.where(mask, data_full, jnp.zeros((), self.dtype))
        if self.transposed:
            idx = (safe_cols,) + batch_idx_k + (row_idx_k,)
        else:
            idx = batch_idx_k + (row_idx_k, safe_cols)
        return out.at[idx].add(safe_vals)

    def __neg__(self):
        return replace_slots(self, data=-self.data)

    def to_bcoo(self):
        # Delegated to `_ellpack_to_bcoo` (which is flag-aware). Both
        # helpers produce BCOOs at the LOGICAL view — see the
        # `_ellpack_to_bcoo` docstring for details.
        if self.v_axis is not None:
            # BCOO has no v_axis tracking — densifying-then-rebuilding
            # would be possible but pre-vmap main shows none of the 6
            # EIGEN-class problems hit this path. Raise so any unexpected
            # caller surfaces.
            raise NotImplementedError(
                f"BEllpack.to_bcoo() with v_axis={self.v_axis} (middle V); "
                f"densify via .todense() instead"
            )
        return _ellpack_to_bcoo(self)

    def pad_rows(self, before: int, after: int):
        """Pad along the out_size axis. Negative before/after truncates."""
        new_out_size = self.out_size + before + after
        new_start = self.start_row + before
        new_end = self.end_row + before
        # Clip the row range to [0, new_out_size), slicing bands/values in sync.
        trim_top = max(0, -new_start)
        trim_bottom = max(0, new_end - new_out_size)
        if trim_top == 0 and trim_bottom == 0:
            return BEllpack(new_start, new_end, self.in_cols, self.data,
                           new_out_size, self.in_size,
                           batch_shape=self.batch_shape,
                           transposed=self.transposed)
        nrows_old = self.nrows
        lo = trim_top
        hi = nrows_old - trim_bottom
        if hi <= lo:
            empty_cols = tuple(np.empty(0, dtype=np.int64) for _ in self.in_cols)
            empty_vals = jnp.empty((0, self.k), self.dtype)
            return BEllpack(0, 0, empty_cols, empty_vals,
                           new_out_size, self.in_size,
                           batch_shape=self.batch_shape,
                           transposed=self.transposed)
        new_in_cols = tuple(_slice_col(c, lo, hi) for c in self.in_cols)
        # Slice values along the nrows axis (after batch dims).
        # Row-uniform layouts (scalar / rows_equal) carry one value
        # per row already — slicing rows just changes the BE's row
        # range and leaves the stored tensor untouched.
        kind = self._data_layout_kind()
        if kind in ("scalar", "rows_equal"):
            new_values = self.data
        elif self.n_batch == 0:
            new_values = self.data[lo:hi]
        else:
            new_values = self.data[
                (slice(None),) * self.n_batch + (slice(lo, hi),)
            ]
        return BEllpack(new_start + lo, new_end - trim_bottom,
                       new_in_cols, new_values,
                       new_out_size, self.in_size,
                       batch_shape=self.batch_shape,
                       transposed=self.transposed)

    def transpose(self, axes: tuple[int, ...] | None = None):
        """Permute the BE's axes.

        Accepts three forms:

        - `axes is None`: full V-augmented axis reverse, matching
          `numpy.transpose` semantics — equivalent to passing
          `tuple(range(ndim))[::-1]`. For a 2D unbatched BE this is the
          matrix transpose `(1, 0)` (a flag flip).
        - `axes` of length `n_batch + 1`: structural perm over
          `(*batch_shape, out_size)` — V stays at its tail position.
        - `axes` of length `n_batch + 2`: full V-augmented perm. If V's
          original position (axis 0 for transposed=True, axis -1 for
          transposed=False) ends up unmoved, this reduces to the
          structural form. The 2D unbatched cross-V swap `(1, 0)` flips
          `transposed` for free. Other cross-V perms (V swapped with a
          non-primal axis on rank > 2) are unsupported and raise — BE's
          structural representation can't natively place V mid-batch.
        """
        nb = self.n_batch
        permutation = (tuple(int(p) for p in axes) if axes is not None
                       else tuple(range(nb + 2))[::-1])
        # Identity perm — return self.
        if permutation == tuple(range(len(permutation))):
            return self
        # Full V-augmented perm: classify what happens to V.
        if len(permutation) == nb + 2:
            v_axis_in = 0 if self.transposed else nb + 1
            v_axis_out = permutation.index(v_axis_in)
            # Output transposed flag is determined by where V ends up:
            # axis 0 → transposed=True, axis nb+1 (tail) → transposed=False.
            # Anything in between means V crossed a batch axis and isn't
            # structurally representable.
            if v_axis_out == 0:
                new_transposed = True
            elif v_axis_out == nb + 1:
                new_transposed = False
            else:
                raise NotImplementedError(
                    f"BEllpack.transpose: V ends up at axis {v_axis_out} "
                    f"of {nb + 2} under perm {permutation} (transposed="
                    f"{self.transposed}). V must land on either axis 0 "
                    f"or axis {nb + 1}; intermediate positions cross a "
                    f"batch axis and aren't structurally representable."
                )
            # Strip V from the perm and re-index, leaving a structural
            # perm over `(*batch, out_size)`.
            permutation = tuple(p for p in permutation if p != v_axis_in)
            permutation = tuple(p - 1 if p > v_axis_in else p
                                for p in permutation)
            # Apply the structural perm via the recursive code below,
            # then update the flag.
            structural = self.transpose(permutation)
            return replace_slots(structural, transposed=new_transposed)
        assert len(permutation) == nb + 1
        old_sizes = self.batch_shape + (self.out_size,)
        new_sizes = tuple(old_sizes[p] for p in permutation)
        new_batch_shape = new_sizes[:-1]
        new_out_size = new_sizes[-1]

        # Fast path: out axis stays last — permute batch axes only,
        # preserving the compressed row range.
        if permutation[-1] == nb:
            batch_perm = permutation[:-1]
            # data is always (*batch, nrows, k); permute batch axes,
            # keep (nrows, k) trailing.
            val_perm = batch_perm + (nb, nb + 1)
            # Scalar layout (0-d data) has no batch/nrows/k axes to
            # permute — transpose is a no-op. Non-scalar layouts
            # (rows_equal / cols_equal / full) all carry batch axes,
            # so the structural permute preserves them.
            if self.data.ndim == 0:
                new_values = self.data
            else:
                new_values = jnp.transpose(self.data, val_perm)
            new_in_cols = tuple(
                _transpose_col_batch(c, batch_perm) for c in self.in_cols
            )
            return BEllpack(self.start_row, self.end_row, new_in_cols,
                           new_values, new_out_size, self.in_size,
                           batch_shape=new_batch_shape,
                           transposed=self.transposed)

        # General case: out axis moves. Pad the compressed row axis to
        # full out_size, then apply the full permutation to values and
        # each resolved col band. New row range is [0, new_out_size).
        out_size = self.out_size
        pad_before = self.start_row
        pad_after = out_size - self.end_row
        # data is always (*batch, nrows, k); pad nrows axis, transpose
        # over the structural axes plus the trailing k axis.
        val_pad = [(0, 0)] * nb + [(pad_before, pad_after), (0, 0)]
        values_full = jnp.pad(self.data_broadcast, val_pad)
        new_values = jnp.transpose(values_full, permutation + (nb + 1,))

        new_in_cols = tuple(
            _transpose_col_full(c, self.batch_shape, self.start_row,
                                self.end_row, out_size, permutation)
            for c in self.in_cols
        )
        return BEllpack(0, new_out_size, new_in_cols, new_values,
                       new_out_size, self.in_size,
                       batch_shape=new_batch_shape,
                       transposed=self.transposed)


def _transpose_col_batch(col, batch_perm):
    """Permute only the batch axes of a ColArr. Shared 1D cols are unaffected."""
    if col.ndim == 1:
        return col
    nb = col.ndim - 1
    axes = tuple(batch_perm) + (nb,)
    if isinstance(col, np.ndarray):
        return np.transpose(col, axes)
    return jnp.transpose(col, axes)


def _transpose_col_full(col, batch_shape, start_row, end_row, out_size,
                        permutation):
    """Resolve a ColArr to `(*batch_shape, out_size)` with -1 sentinels
    outside `[start_row, end_row)`, then apply `permutation` across the
    combined `(*batch, out)` axes.
    """
    nb = len(batch_shape)
    pad_before = start_row
    pad_after = out_size - end_row
    if col.ndim == 1:
        # Shared across batches. Pad row axis first, then broadcast.
        if pad_before or pad_after:
            if isinstance(col, np.ndarray):
                col = np.pad(col, (pad_before, pad_after), constant_values=-1)
            else:
                col = jnp.pad(col, (pad_before, pad_after),
                              constant_values=-1)
        if nb:
            if isinstance(col, np.ndarray):
                col = np.broadcast_to(col, batch_shape + (out_size,))
            else:
                col = jnp.broadcast_to(col, batch_shape + (out_size,))
        if isinstance(col, np.ndarray):
            return np.transpose(col, permutation)
        return jnp.transpose(col, permutation)
    # Per-batch `(*batch, nrows)` cols — pad row axis, then permute.
    pad_spec = [(0, 0)] * nb + [(pad_before, pad_after)]
    if isinstance(col, np.ndarray):
        padded = np.pad(col, pad_spec, constant_values=-1)
        return np.transpose(padded, permutation)
    padded = jnp.pad(col, pad_spec, constant_values=-1)
    return jnp.transpose(padded, permutation)


def _normalize_data(data, k: int, batch_shape=(), nrows=None):
    """Coerce a user-supplied `data` into one of BEllpack's accepted
    physical layouts. Logical view is always `(*batch_shape, nrows, k)`;
    physical storage may compress redundant axes:

      - full        `(*batch, nrows, k)` — every `(r, b)` distinct.
      - rows_equal  `(*batch, 1, k)`     — every row identical.
      - cols_equal  `(*batch, nrows, 1)` — every col (band) identical.
      - scalar      `(*batch, 1, 1)` or `()` — single value for all `(r, b)`.

    Compressed forms are stored as-is; consumers needing the full view
    call `BEllpack.data_broadcast` (one `jnp.broadcast_to`).

    Accepts:
      - `jnp.ndarray` of any of the four physical shapes above.
      - 1D `(nrows,)` for unbatched k=1 — auto-expanded to `(nrows, 1)`.
      - `(*batch, nrows)` for batched k=1 — auto-expanded with a
        trailing 1.
      - Tuple of k 1D-along-nrows arrays — stacked on the last axis.
    """
    n_batch = len(batch_shape)
    if isinstance(data, tuple):
        assert len(data) == k, f"k={k} but got {len(data)} bands"
        # Each band has shape (*batch_shape, nrows) → stack on last axis.
        return jnp.stack([jnp.asarray(d) for d in data], axis=-1)
    arr = jnp.asarray(data)
    if arr.ndim == 0:
        return arr  # scalar layout
    # Auto-expand the legacy 1D-for-k=1 form so existing test fixtures
    # and rule outputs that still produce un-axis-extended data keep
    # working without ceremony.
    if k == 1 and arr.ndim == n_batch + 1:
        arr = arr[..., None]
    assert arr.ndim == n_batch + 2, (
        f"k={k} with batch_shape={batch_shape} needs `(*batch, nrows, k)` "
        f"or a compressed variant; got shape {arr.shape}"
    )
    if nrows is not None:
        valid_tails = {(nrows, k), (1, k), (nrows, 1), (1, 1)}
        tail = arr.shape[n_batch:]
        assert tail in valid_tails, (
            f"BEllpack data tail shape {tail} not one of "
            f"{sorted(valid_tails)} for batch={batch_shape}, "
            f"nrows={nrows}, k={k}"
        )
    else:
        assert arr.shape[-1] in (k, 1), (
            f"BEllpack data trailing dim must be `k` ({k}) or 1; "
            f"got shape {arr.shape}"
        )
    return arr


def _slice_col(col, lo, hi):
    """Slice a ColArr along its row axis (the last axis for batched cols)."""
    # Per-batch cols shape (*batch_shape, nrows) — slice the nrows axis.
    if col.ndim > 1:
        return col[..., lo:hi]
    return col[lo:hi]


def _bcoo_swap_last_two_sparse_axes(bcoo: sparse.BCOO) -> sparse.BCOO:
    """Swap the last two (sparse) axes of a BCOO. Cheap — reorders the
    last two index columns, leaves data and n_batch alone."""
    n_batch = bcoo.n_batch
    perm = tuple(range(n_batch)) + (n_batch + 1, n_batch)
    return bcoo.transpose(axes=perm)


def _bcoo_to_fully_sparse(bcoo: sparse.BCOO) -> sparse.BCOO:
    """Promote a batched BCOO (`n_batch > 0`) to a fully-sparse BCOO
    (`n_batch=0`) at the same `.shape` and `.todense()` view.

    Inlines the per-batch index positions into the indices tensor,
    flattening `data` accordingly. Same nse, just rearranged so that
    every axis is sparse — required as a precursor to a transpose
    that crosses the batch/sparse boundary (`bcoo.transpose` rejects
    permutations that mix batch with sparse axes).
    """
    if bcoo.n_batch == 0:
        return bcoo
    nb = bcoo.n_batch
    batch_shape = tuple(bcoo.shape[:nb])
    nse_per_batch = bcoo.indices.shape[-2]
    batch_size = int(np.prod(batch_shape)) if batch_shape else 1

    # Build per-batch index arrays via meshgrid.
    if batch_shape:
        batch_axes = np.unravel_index(
            np.arange(batch_size, dtype=np.int64), batch_shape,
        )  # tuple of `nb` 1D arrays of length batch_size
    else:
        batch_axes = ()

    # Broadcast each batch-axis index to (batch_size, nse_per_batch).
    # Build with numpy when possible — keeps indices static at trace
    # time so XLA constant-folds the BCOO index array (no runtime
    # concat). Falls through to jnp only if `bcoo.indices` is traced.
    indices_static = isinstance(bcoo.indices, np.ndarray)
    if batch_axes:
        if indices_static:
            new_batch_indices = np.stack(
                [np.broadcast_to(idx[:, None], (batch_size, nse_per_batch))
                 for idx in batch_axes],
                axis=-1,
            )
        else:
            new_batch_indices = jnp.stack(
                [jnp.broadcast_to(jnp.asarray(idx)[:, None],
                                  (batch_size, nse_per_batch))
                 for idx in batch_axes],
                axis=-1,
            )
    else:
        zero_shape = (batch_size, nse_per_batch, 0)
        new_batch_indices = (np.zeros(zero_shape, dtype=bcoo.indices.dtype)
                             if indices_static
                             else jnp.zeros(zero_shape,
                                            dtype=bcoo.indices.dtype))

    # Flatten the original sparse indices to (batch_size,
    # nse_per_batch, n_sparse).
    flat_sparse = bcoo.indices.reshape(batch_size, nse_per_batch, -1)
    if indices_static and isinstance(flat_sparse, np.ndarray):
        new_indices = np.concatenate(
            [new_batch_indices.astype(flat_sparse.dtype), flat_sparse],
            axis=-1,
        ).reshape(batch_size * nse_per_batch, -1)
    else:
        new_indices = jnp.concatenate(
            [jnp.asarray(new_batch_indices).astype(flat_sparse.dtype),
             flat_sparse],
            axis=-1,
        ).reshape(batch_size * nse_per_batch, -1)
    new_data = bcoo.data.reshape(batch_size * nse_per_batch)

    return sparse.BCOO(
        (new_data, new_indices),  # pyrefly: ignore [bad-argument-type]
        shape=bcoo.shape,
        indices_sorted=False, unique_indices=False,
    )


def _bcoo_rotate_in_to_front(bcoo: sparse.BCOO, n_batch: int) -> sparse.BCOO:
    """Rotate a BCOO at shape `(*batch, out, in)` to `(in, *batch, out)`.

    Used by `_ellpack_to_bcoo_batched` for `transposed=True` BEs:
    canonical-shape BCOO `(*batch, out, in)` needs to land at the
    LOGICAL `(in, *batch, out)` shape. The permutation crosses the
    batch/sparse boundary, so go via fully-sparse first.
    """
    if n_batch == 0:
        # Unbatched: just swap last two sparse axes (cheap).
        return _bcoo_swap_last_two_sparse_axes(bcoo)
    flat = _bcoo_to_fully_sparse(bcoo)
    # Original axes: 0..nb-1 (batch), nb (out), nb+1 (in).
    # Target: in (nb+1) → 0; batch (0..nb-1) → 1..nb; out (nb) → nb+1.
    perm = (n_batch + 1,) + tuple(range(n_batch)) + (n_batch,)
    return flat.transpose(axes=perm)


def canonicalize(op):
    """Defensive guard for rules that aren't yet transposed-flag-aware.

    For a `transposed=True` BEllpack, returns its dense view (loses
    sparsity but stays correct). Pass-through for everything else.
    Rules that don't yet inspect `op.transposed` should call this on
    every BEllpack input so they never see a transposed=True operand
    in a code path that interprets jaxpr axes as canonical.

    Per-rule conversion replaces `op = canonicalize(op)` with proper
    flag handling. Until every rule is converted, this guard ensures
    that introducing `transposed=True` in any producer doesn't break
    correctness anywhere downstream.
    """
    if isinstance(op, BEllpack) and op.transposed:
        return op.todense()
    return op


def _ellpack_to_bcoo(e: "BEllpack") -> sparse.BCOO:
    """Flatten BEllpack to BCOO at the LOGICAL view (respects
    `transposed`).

    Unbatched (n_batch == 0):
      k=1: values is 1D, indices stack rows + band 0's cols. One HLO op
      total for the happy path.
      k>=2: values is (nrows, k); flatten band-by-band (all of band 0,
      then band 1, ...).

    Batched (n_batch > 0):
      Produces a batched `sparse.BCOO` with `n_batch = len(batch_shape)`
      (so `data.shape == (*batch, nse)`, `indices.shape == (*batch, nse,
      2)`). Per-batch cols are used directly; 1D shared cols are
      broadcast to `(*batch, nrows)`. `-1` sentinels keep their
      position in `indices` with col set to 0 and value set to 0,
      since batched BCOO can't have variable `nse` across batches.

    Flag handling: a `transposed=True` BEllpack is flipped to canonical
    (free flag flip — same data, T=False interpretation), the canonical
    BCOO is built, then rotated so `in_size` lands at axis 0 (matching
    the LOGICAL `(in, *batch, out)` shape). Unbatched: a cheap
    last-two-swap. Batched: goes via `_bcoo_to_fully_sparse` first
    because the rotation crosses the batch/sparse boundary. Identical
    behaviour to `BEllpack.to_bcoo`. Mixing the two helpers is safe —
    both produce BCOOs at the LOGICAL view regardless of the BE's flag.
    """
    if e.n_batch > 0:
        return _ellpack_to_bcoo_batched(e)
    # Unbatched. For T=True we build BCOO indices with cols first
    # (V-axis at output 0), shape `e.shape = (in, out)`. Same data
    # tensor as T=False; only the index column order differs. Avoids
    # the prior `canonical → _bcoo_swap_last_two_sparse_axes` round-
    # trip whose `bcoo.transpose` emits an HLO index-permute op.
    rows_1d = np.arange(e.start_row, e.end_row)
    k = e.k
    # BCOO has no compressed-data form — broadcast once up front so
    # every downstream flatten/index path sees one value per (r, b).
    e_data = e.data_broadcast

    def _stack(rows, cols, axis):
        # T=True wants cols first (V at axis 0 of BCOO indices); T=False
        # wants rows first (V at axis -1 of BCOO indices).
        if e.transposed:
            return (np.stack if isinstance(rows, np.ndarray)
                    else jnp.stack)([cols, rows], axis=axis)
        return (np.stack if isinstance(rows, np.ndarray)
                else jnp.stack)([rows, cols], axis=axis)

    # Concrete jax.Arrays → np at trace time so the static-cols fast
    # path can handle them. D→H once per col on GPU; on CPU free.
    # Moved above the k=1 split so both `k=1` and `k>=2` paths share
    # the conversion (the k>=2 path's own pre-conversion at the
    # `per_band_cols` initialisation below now becomes a no-op for
    # already-np cols).
    in_cols_np = tuple(
        np.asarray(c) if (not isinstance(c, np.ndarray)
                          and not isinstance(c, jax.core.Tracer)
                          and hasattr(c, "__array__"))
        else c
        for c in e.in_cols
    )

    # k=1 fast path — single band; flatten the trailing 1 from data.
    if k == 1:
        cols_b = in_cols_np[0]
        data_1d = e_data[..., 0]
        if isinstance(cols_b, np.ndarray):
            if (cols_b >= 0).all():
                indices = _stack(rows_1d, cols_b, axis=1)
                # pyrefly: ignore [bad-argument-type]
                return sparse.BCOO((data_1d, indices), shape=e.shape,
                                   indices_sorted=not e.transposed,
                                   unique_indices=True)
            keep = np.nonzero(cols_b >= 0)[0]
            indices = _stack(rows_1d[keep], cols_b[keep], axis=1)
            # pyrefly: ignore [bad-argument-type]
            return sparse.BCOO((jnp.take(data_1d, keep), indices),
                               shape=e.shape,
                               indices_sorted=not e.transposed,
                               unique_indices=True)
        # Traced cols.
        cols_j = jnp.asarray(cols_b)
        if not e.has_sentinel:
            indices = _stack(jnp.asarray(rows_1d), cols_j, axis=1)
            # pyrefly: ignore [bad-argument-type]
            return sparse.BCOO((data_1d, indices), shape=e.shape,
                               indices_sorted=not e.transposed,
                               unique_indices=True)
        mask = cols_j >= 0
        cols_safe = jnp.where(mask, cols_j, 0)
        vals_safe = jnp.where(mask, data_1d, jnp.zeros((), e.dtype))
        indices = _stack(jnp.asarray(rows_1d), cols_safe, axis=1)
        # pyrefly: ignore [bad-argument-type]
        return sparse.BCOO((vals_safe, indices), shape=e.shape,
                           indices_sorted=not e.transposed,
                           unique_indices=True)

    # k>=2 path — values is (nrows, k). Dispatch by cols-type and k:
    #   * Static cols: always vectorize. Indices are built in pure np
    #     (single compile-time constant through BCOO; the downstream
    #     `_bcoo_concat` np.concatenate path preserves foldability);
    #     values are a single `.T.reshape(-1)` op regardless of K.
    #   * Traced cols: dispatch by k. Small k (k ≤ threshold, NONCVX-
    #     class): loop form — K per-band jnp.where + K-input concat
    #     stays at top level where XLA SIMD-parallelizes (measured 4×
    #     on NONCVX k=3 nrows=5000; confirmed same failure mode at
    #     small nrows when the K-input pattern gets fusion-trapped).
    #     Large k (SPARSINE k=6, LUKSAN k=4-6, NONMSQRT k=71): vec
    #     form — per-op dispatch cost of K jnp.wheres dominates at
    #     large K; single-shot stack+reshape wins. The boundary was
    #     chosen to match the empirical split: NONCVX k=3 is the only
    #     known case needing loop; SPARSINE k=6 and up want vec.
    _BE_TO_BCOO_LOOP_K_THRESHOLD = 3
    per_band_cols = list(in_cols_np)
    any_traced_cols = any(not isinstance(c, np.ndarray) for c in per_band_cols)
    if not any_traced_cols:
        # Static cols: always vectorize (any K, any nrows).
        rows_flat = np.concatenate([rows_1d] * k)
        cols_flat = np.concatenate(per_band_cols)
        vals_flat = e_data.T.reshape(-1)
        mask = cols_flat >= 0
        if mask.all():
            indices = _stack(rows_flat, cols_flat, axis=1)
            # pyrefly: ignore [bad-argument-type]
            return sparse.BCOO((vals_flat, indices), shape=e.shape)
        keep = np.nonzero(mask)[0]
        indices = _stack(rows_flat[keep], cols_flat[keep], axis=1)
        # pyrefly: ignore [bad-argument-type]
        return sparse.BCOO((jnp.take(vals_flat, keep), indices),
                           shape=e.shape)
    # Traced cols — gate by k.
    # Sentinel-free fast path: producer guarantees no `-1` cols. Keep
    # the per-band K-input concat shape (which XLA SIMD-parallelises
    # 4× on NONCVX-class) — only the `jnp.where` masks drop out.
    if not e.has_sentinel and k <= _BE_TO_BCOO_LOOP_K_THRESHOLD:
        rows_parts, cols_parts, vals_parts = [], [], []
        for b in range(k):
            rows_parts.append(jnp.asarray(rows_1d))
            cols_parts.append(jnp.asarray(per_band_cols[b]))
            vals_parts.append(e_data[:, b])
        rows_flat = jnp.concatenate(rows_parts)
        cols_flat = jnp.concatenate(cols_parts)
        vals_flat = jnp.concatenate(vals_parts)
        indices = _stack(rows_flat, cols_flat, axis=1)
        # pyrefly: ignore [bad-argument-type]
        return sparse.BCOO((vals_flat, indices), shape=e.shape)
    if not e.has_sentinel:
        # Large-k sentinel-free: single-shot stack+reshape (matches the
        # masked vec path's structure, just no `jnp.where`).
        rows_flat_np = np.concatenate([rows_1d] * k)
        cols_flat = jnp.concatenate(
            [jnp.asarray(c) for c in per_band_cols]
        )
        vals_flat = e_data.T.reshape(-1)
        indices = _stack(jnp.asarray(rows_flat_np), cols_flat, axis=1)
        # pyrefly: ignore [bad-argument-type]
        return sparse.BCOO((vals_flat, indices), shape=e.shape)
    if k <= _BE_TO_BCOO_LOOP_K_THRESHOLD:
        # Loop form (old): K per-band jnp.where + K-input concat.
        rows_parts, cols_parts, vals_parts = [], [], []
        for b in range(k):
            cols_j = jnp.asarray(per_band_cols[b])
            mask = cols_j >= 0
            rows_parts.append(jnp.asarray(rows_1d))
            cols_parts.append(jnp.where(mask, cols_j, 0))
            vals_parts.append(jnp.where(mask, e_data[:, b],
                                        jnp.zeros((), e.dtype)))
        rows_flat = jnp.concatenate(rows_parts)
        cols_flat = jnp.concatenate(cols_parts)
        vals_flat = jnp.concatenate(vals_parts)
        indices = _stack(rows_flat, cols_flat, axis=1)
        # pyrefly: ignore [bad-argument-type]
        return sparse.BCOO((vals_flat, indices), shape=e.shape)
    # Vectorized for small nrows (traced cols). `per_band_cols` is
    # already a list of K 1D arrays (mixed np/jnp); `jnp.concatenate`
    # handles the mix and goes straight to band-major flat — no
    # intermediate stack+reshape.
    rows_flat_np = np.concatenate([rows_1d] * k)
    cols_flat = jnp.concatenate(per_band_cols)             # band-major
    vals_flat = e_data.T.reshape(-1)                     # band-major
    mask = cols_flat >= 0
    cols_safe = jnp.where(mask, cols_flat, 0)
    vals_safe = jnp.where(mask, vals_flat, jnp.zeros((), e.dtype))
    indices = _stack(jnp.asarray(rows_flat_np), cols_safe, axis=1)
    # pyrefly: ignore [bad-argument-type]
    return sparse.BCOO((vals_safe, indices), shape=e.shape)


def _ellpack_to_bcoo_batched(e: "BEllpack") -> sparse.BCOO:
    """Convert a batched BEllpack to a batched `sparse.BCOO` of shape
    `(*batch_shape, out_size, in_size)` with `n_batch = len(batch_shape)`.

    Sentinel pruning: batched BCOO requires uniform nse per batch, so a
    slot can only be dropped when enough batches have a sentinel there.
    Static-cols path applies the **min-shared-sentinel prune**: stable-
    argsort puts non-sentinels first within each batch, take the first
    `uniform_nse = nrows*k - min(sentinels_per_batch)` slots per batch.
    Residual sentinels in batches whose count exceeds the minimum stay
    as `(col=0, value=0)` masked entries. Traced-cols path keeps all
    `nrows * k` slots with sentinel masking.

    Previously this helper flattened to an unbatched 2D BCOO
    `(prod_batch * out, in)` — semantically a 3D→2D collapse. That
    hid that the walker should have unbatched at its final reshape,
    and broke downstream rules (e.g. `_transpose_rule`) that key off
    LinOp rank. The walker's final `reshape (*output, n) → (total, n)`
    step (`_reshape_rule` batched-BE → unbatched-BE at line 1293 and
    batched-BCOO → unbatched-BCOO at line 1411) is what now
    collapses batch rank at the correct point.
    """
    if e.n_batch == 0:
        return _ellpack_to_bcoo(e)
    # Broadcast compressed-data layouts up to the canonical
    # `(*batch, nrows, k)` once; all downstream `moveaxis/reshape`
    # call sites need one value per `(r, b)`.
    e_data = e.data_broadcast
    if e.transposed:
        # Direct fast path for static all-np cols: build the V-at-0
        # fully-sparse BCOO indices directly in numpy. Avoids the
        # `canonical-BCOO → rotate` round-trip whose intermediate
        # BCOO coerces np indices to traced (under jit), which then
        # forces a runtime `concatenate` of indices in HLO. With
        # static np indices the whole BCOO indices array becomes a
        # baked HLO constant — matches main's behaviour.
        # Pre-convert concrete jax.Array cols to np (D→H once per col
        # on GPU) — unlocks the static fast path when cols arrive as
        # concrete-jax from upstream rules. Mirrors the same trick
        # applied to the unbatched path at this file's `~line 920`.
        e_in_cols_np = tuple(
            np.asarray(c) if (_is_static_col(c)
                              and not isinstance(c, np.ndarray))
            else c
            for c in e.in_cols
        )
        all_static_T = all(isinstance(c, np.ndarray) for c in e_in_cols_np)
        if all_static_T:
            B = e.batch_shape
            nrows_T = e.end_row - e.start_row
            k = e.k
            rows_1d = np.arange(e.start_row, e.end_row)
            # Broadcast each band's cols to (*B, nrows) and stack
            # band-major into (*B, nrows*k).
            per_band_full = [
                np.broadcast_to(c, B + (nrows_T,)) if c.ndim == 1 else c
                for c in e_in_cols_np
            ]
            cols_bb = np.concatenate(per_band_full, axis=-1)
            rows_bb = np.broadcast_to(
                np.concatenate([rows_1d] * k) if k > 1 else rows_1d,
                B + (nrows_T * k,),
            )
            sentinel_mask = cols_bb < 0
            safe_cols = np.where(sentinel_mask, 0, cols_bb)
            # Per-batch indices via meshgrid.
            nb = len(B)
            batch_grids = np.meshgrid(
                *[np.arange(d) for d in B],
                np.arange(nrows_T * k), indexing="ij",
            )
            batch_idx_arrays = batch_grids[:-1]  # (*B, nrows*k) per batch axis
            # Assemble (*B, nrows*k, 1+nb+1) indices: (col, *batch, row).
            # Then flatten to (nse, n_dims). Stays np.ndarray throughout.
            cols_idx = safe_cols
            row_idx = rows_bb
            stacks = [cols_idx] + list(batch_idx_arrays) + [row_idx]
            indices_nd = np.stack(stacks, axis=-1)  # (*B, nrows*k, 2+nb)
            nse_total = int(np.prod(B)) * nrows_T * k
            indices = indices_nd.reshape(nse_total, 2 + nb)
            # Values band-major to match cols (data is (*B, nrows, k)
            # uniformly; move k after batch and flatten with nrows).
            vals_bb = jnp.moveaxis(e_data, -1, nb).reshape(
                B + (nrows_T * k,)
            )
            safe_vals = jnp.where(
                sentinel_mask, jnp.zeros((), e.dtype), vals_bb,
            ).reshape(nse_total)
            return sparse.BCOO(
                (safe_vals, indices),  # pyrefly: ignore [bad-argument-type]
                shape=(e.in_size,) + B + (e.out_size,),
                indices_sorted=False, unique_indices=False,
            )
        # Fallback: canonical-BCOO + rotate (traced indices).
        canonical = replace_slots(e, transposed=False)
        bcoo = _ellpack_to_bcoo_batched(canonical)
        return _bcoo_rotate_in_to_front(bcoo, n_batch=len(B := e.batch_shape))
    B = e.batch_shape
    nrows = e.nrows
    k = e.k
    rows_1d = np.arange(e.start_row, e.end_row)

    per_band = [
        np.asarray(c) if (_is_static_col(c)
                          and not isinstance(c, np.ndarray))
        else c
        for c in e.in_cols
    ]
    all_static = all(isinstance(c, np.ndarray) for c in per_band)
    # (debug hook removed; see git blame if you need to re-instrument)

    if all_static:
        # Broadcast each band's cols to `(*B, nrows)` and concatenate
        # band-major into `(*B, nrows * k)`. Per-batch sentinel patterns
        # are now visible at trace time.
        per_band_full = [
            np.broadcast_to(c, B + (nrows,)) if c.ndim == 1 else c
            for c in per_band
        ]
        cols_bb = np.concatenate(per_band_full, axis=-1)  # (*B, nrows * k)
        rows_bb = np.broadcast_to(
            np.concatenate([rows_1d] * k) if k > 1 else rows_1d,
            B + (nrows * k,),
        )
        sentinel_mask = cols_bb < 0
        # Uniform-nse pruning: drop the **same number** of sentinels from
        # every batch, equal to the minimum sentinel count across
        # batches. Positions dropped within a batch are the first
        # `min_sentinels` sentinel slots in band-major flat order.
        # Remaining sentinels (in batches that had more than the
        # minimum) stay as `(col=0, value=0)` masked entries. This
        # preserves the batched-BCOO uniform-per-batch-nse invariant
        # while recovering most of the prune savings the flat
        # `_ellpack_to_bcoo_batched` gets for free.
        sentinel_count_per_batch = sentinel_mask.reshape(
            -1, nrows * k
        ).sum(axis=-1)
        min_sentinels = (int(sentinel_count_per_batch.min())
                         if sentinel_count_per_batch.size else 0)
        uniform_nse = nrows * k - min_sentinels
        if min_sentinels == 0:
            # No prune possible — every batch has at least one slot we
            # can't drop uniformly.
            safe_cols = np.where(sentinel_mask, 0, cols_bb)
            # Values in band-major order to match `cols_bb`.
            nb = len(B)
            vals_bb = jnp.moveaxis(e_data, -1, nb).reshape(
                B + (nrows * k,)
            )
            safe_vals = jnp.where(
                sentinel_mask, jnp.zeros((), e.dtype), vals_bb,
            )
            # Indices stay np: keeps them static at trace time so XLA
            # constant-folds (no runtime index concatenate).
            indices = np.stack([rows_bb, safe_cols], axis=-1)
            return sparse.BCOO(
                (safe_vals, indices),  # pyrefly: ignore [bad-argument-type]
                shape=B + (e.out_size, e.in_size),
                indices_sorted=False, unique_indices=False,
            )
        # Build per-batch `keep` indices: stable argsort puts False (non-
        # sentinels) before True (sentinels); take the first
        # `uniform_nse` slots so every batch drops exactly
        # `min_sentinels` sentinel positions.
        order = np.argsort(sentinel_mask, axis=-1, kind="stable")
        keep = order[..., :uniform_nse]  # (*B, uniform_nse)
        cols_pruned = np.take_along_axis(cols_bb, keep, axis=-1)
        rows_pruned = np.take_along_axis(rows_bb, keep, axis=-1)
        # Residual sentinels (for batches that had more than the min)
        # stay in `cols_pruned` as `-1`; mask them to `(col=0, value=0)`.
        residual_mask = cols_pruned < 0
        safe_cols_pruned = np.where(residual_mask, 0, cols_pruned)
        nb = len(B)
        vals_bb = jnp.moveaxis(e.data, -1, nb).reshape(
            B + (nrows * k,)
        )
        vals_pruned = jnp.take_along_axis(
            vals_bb, jnp.asarray(keep), axis=-1,
        )
        safe_vals = jnp.where(
            residual_mask, jnp.zeros((), e.dtype), vals_pruned,
        )
        # Indices stay np: keeps them static at trace time so XLA
        # constant-folds (no runtime index concatenate).
        indices = np.stack([rows_pruned, safe_cols_pruned], axis=-1)
        return sparse.BCOO(
            (safe_vals, indices),  # pyrefly: ignore [bad-argument-type]
            shape=B + (e.out_size, e.in_size),
            indices_sorted=False, unique_indices=False,
        )

    # Traced-cols fallback: can't analyze sentinels at trace time —
    # keep all `nrows * k` slots, mask sentinels to `(col=0, value=0)`.
    rows_broad = np.broadcast_to(rows_1d, B + (nrows,))
    nse = nrows * k

    def resolve_to_batch(col):
        if isinstance(col, np.ndarray):
            if col.ndim == 1:
                return jnp.asarray(np.broadcast_to(col, B + (nrows,)))
            return jnp.asarray(col)
        if col.ndim == 1:
            return jnp.broadcast_to(col, B + (nrows,))
        return col

    per_band_bcast = [resolve_to_batch(c) for c in per_band]
    cols_stacked = jnp.stack(per_band_bcast, axis=-1)
    rows_stacked = jnp.broadcast_to(
        jnp.asarray(rows_broad)[..., None], cols_stacked.shape
    )
    mask = cols_stacked >= 0
    safe_cols = jnp.where(mask, cols_stacked, 0)
    safe_vals = jnp.where(mask, e_data, jnp.zeros((), e.dtype))
    indices = jnp.stack(
        [rows_stacked.reshape(B + (nse,)),
         safe_cols.reshape(B + (nse,))],
        axis=-1,
    )
    data = safe_vals.reshape(B + (nse,))

    return sparse.BCOO(
        (data, indices),
        shape=B + (e.out_size, e.in_size),
        indices_sorted=False, unique_indices=False,
    )


# ---- singledispatch registrations ----

@scale_scalar.register(BEllpack)
def _(op, s):
    return BEllpack(op.start_row, op.end_row, op.in_cols,
                   s * op.data, op.out_size, op.in_size,
                   batch_shape=op.batch_shape, transposed=op.transposed)


@scale_per_out_row.register(BEllpack)
def _(op, v):
    v_arr = jnp.asarray(v)
    # For batched BEllpack, `v` comes from a closure at the output
    # aval's shape (`*batch_shape, out_size`); slice the trailing
    # axis to the active row range. For unbatched, same shape
    # convention (v_arr is 1D).
    if op.n_batch > 0:
        v_slice = v_arr[..., op.start_row:op.end_row]
    elif v_arr.shape[0] == op.nrows:
        v_slice = v_arr
    else:
        v_slice = v_arr[op.start_row:op.end_row]
    # Logical data is `(*batch, nrows, k)`; broadcast `v_slice`
    # `(*batch, nrows)` with a trailing 1 so the elementwise mul
    # works against any compressed layout (scalar / rows_equal /
    # cols_equal / full). Scalar/cols_equal inputs preserve their
    # k-axis compression in the result; rows_equal × v_slice
    # promotes to full (rows now differ).
    scaled = v_slice[..., None] * op.data
    return BEllpack(op.start_row, op.end_row, op.in_cols,
                   scaled, op.out_size, op.in_size,
                   batch_shape=op.batch_shape, transposed=op.transposed)


# ---- unary structural op registrations for BEllpack ----

@slice_op.register(BEllpack) # pyrefly: ignore [bad-argument-type]
def _(op, *, n, **params):
    starts = params["start_indices"]
    limits = params["limit_indices"]
    strides = params.get("strides") or (1,) * len(starts)
    # V (in_size) is at axis 0 for transposed=True, axis -1 otherwise.
    # The "in_axis_noop" check confirms the slice doesn't touch V; the
    # primal_out (= structural row axis) sits at the opposite end.
    v_axis = 0 if op.transposed else len(starts) - 1
    primal_axis = len(starts) - 1 if op.transposed else 0
    in_axis_noop = (
        len(starts) >= 2
        and starts[v_axis] == 0
        and limits[v_axis] == op.in_size
        and strides[v_axis] == 1
    )

    # Unit-stride 1D primal slice on unbatched BEllpack.
    # Slicing along the primal axis can newly expose full-col
    # duplicate bands (two bands whose col-arrays differed only in
    # the sliced-out rows) and/or all-sentinel bands (a band whose
    # nonzero entries were entirely in the sliced-out rows). The
    # downstream `_add_be_dedup` would catch the first case only as
    # an accidental within-operand grouping (breaking the BE-validity
    # invariant), so consolidate here at source.
    if (len(starts) == 2 and in_axis_noop
            and strides[primal_axis] == 1 and op.n_batch == 0):
        s, e = starts[primal_axis], limits[primal_axis]
        sliced = op.pad_rows(-s, -(op.out_size - e))
        from .._rules.add import _dedup_be_cols_equal  # avoid cycle
        return _dedup_be_cols_equal(sliced)

    # N-D unit-stride slice on batched BEllpack. For T=False the
    # layout is `(*batch, out, in)` (batch at front, out at -2, in at
    # -1); for T=True it's `(in, *batch, out)` (in at 0, batch in the
    # middle, out at -1). Pick the batch/out indices accordingly.
    if (op.n_batch > 0
            and in_axis_noop
            and len(starts) == op.n_batch + 2
            and all(strides[i] == 1
                    for i in range(len(starts)) if i != v_axis)):
        if op.transposed:
            # axis 0 = in (no-op), axes 1..n_batch = batch, axis -1 = out
            batch_starts = starts[1:1 + op.n_batch]
            batch_limits = limits[1:1 + op.n_batch]
            out_start, out_limit = int(starts[-1]), int(limits[-1])
        else:
            # axes 0..n_batch-1 = batch, axis -2 = out, axis -1 = in (no-op)
            batch_starts = starts[:op.n_batch]
            batch_limits = limits[:op.n_batch]
            out_start, out_limit = int(starts[-2]), int(limits[-2])
        batch_slicer = tuple(slice(int(s), int(e))
                             for s, e in zip(batch_starts, batch_limits))
        # Slice the leading batch dims; row/col axes (and the k axis)
        # untouched. Scalar-layout data has no batch axes, so the slice
        # is a no-op; rows_equal / cols_equal / full all carry the
        # batch axes that the slice indexes.
        if op.data.ndim == 0:
            new_values = op.data
        else:
            tail = (slice(None),) * (op.data.ndim - op.n_batch)
            new_values = op.data[batch_slicer + tail]
        new_in_cols: list[ColArr] = []
        for c in op.in_cols:
            if hasattr(c, "ndim") and c.ndim > 1:
                new_in_cols.append(c[batch_slicer + (slice(None),)])
            else:
                new_in_cols.append(c)
        new_batch = tuple(b.stop - b.start for b in batch_slicer)
        sliced = BEllpack(
            op.start_row, op.end_row,
            tuple(new_in_cols), new_values,
            op.out_size, op.in_size,
            batch_shape=new_batch, transposed=op.transposed,
        )
        return sliced.pad_rows(-out_start, -(op.out_size - out_limit))

    return lax.slice(op.todense(), **params)


@pad_op.register(BEllpack)  # pyrefly: ignore [bad-argument-type]
def _(op, *, n, padding_value, **params):
    config = tuple(params["padding_config"])
    # V (in_size) sits at axis -1 for transposed=False, axis 0 for
    # transposed=True. Padding the V axis is unsupported here; we only
    # accept configs where the V axis pad is a noop.
    v_axis = 0 if op.transposed else len(config) - 1
    primal_axis = len(config) - 1 if op.transposed else 0  # for unbatched
    in_axis_noop = (
        len(config) >= 2 and tuple(config[v_axis]) == (0, 0, 0)
    )

    # 1D primal no-interior pad on unbatched BEllpack.
    if len(config) == 2 and in_axis_noop and op.n_batch == 0:
        before, after, interior = config[primal_axis]
        if int(interior) == 0:
            return op.pad_rows(int(before), int(after))

    # N-D zero-interior pad on batched BEllpack.
    non_v_axes = tuple(i for i in range(len(config)) if i != v_axis)
    if (op.n_batch > 0
            and in_axis_noop
            and len(config) == op.n_batch + 2
            and all(int(config[i][2]) == 0 for i in non_v_axes)):
        if op.transposed:
            # config layout = (V, *batch, out)
            batch_pads = tuple((int(c[0]), int(c[1])) for c in config[1:-1])
            out_before, out_after = int(config[-1][0]), int(config[-1][1])
        else:
            # config layout = (*batch, out, V)
            batch_pads = tuple((int(c[0]), int(c[1])) for c in config[:-2])
            out_before, out_after = int(config[-2][0]), int(config[-2][1])
        new_batch_shape = tuple(
            b + s + a for (b, a), s in zip(batch_pads, op.batch_shape)
        )
        # Scalar-layout (0-d) data has no batch axes. Promote it to
        # `(*batch, 1, 1)` (still "scalar" layout per `_data_layout_kind`)
        # so the batch-pad indexes a real axis; padded batch slots get
        # zero values, which is the semantic the structural pad expects
        # (new batch positions don't contribute to the linop).
        if op.data.ndim == 0:
            shaped = jnp.broadcast_to(op.data, op.batch_shape + (1, 1))
            new_values = jnp.pad(shaped, batch_pads + ((0, 0), (0, 0)))
        else:
            tail_pad = ((0, 0),) * (op.data.ndim - op.n_batch)
            new_values = jnp.pad(op.data, batch_pads + tail_pad)
        new_in_cols: list[ColArr] = []
        for c in op.in_cols:
            if hasattr(c, "ndim") and c.ndim > 1:
                pad_cfg = batch_pads + ((0, 0),)
                if isinstance(c, np.ndarray):
                    new_in_cols.append(np.pad(c, pad_cfg, constant_values=-1))
                else:
                    new_in_cols.append(jnp.pad(c, pad_cfg, constant_values=-1))
            else:
                new_in_cols.append(c)
        padded_batch = BEllpack(
            op.start_row, op.end_row,
            tuple(new_in_cols), new_values,
            op.out_size, op.in_size,
            batch_shape=new_batch_shape,
            transposed=op.transposed,
        )
        return padded_batch.pad_rows(out_before, out_after)

    # Interior padding — interleave `interior` sentinel rows between
    # each pair of data rows; `before` / `after` stay implicit-zero
    # outside [start_row, end_row). Preserves BE structure end-to-end so
    # downstream `_add_be_dedup` can keep merging; the old path
    # densified to BCOO here and caused +26–165% nse inflation on
    # LUKSAN12-17LS et al (stride>1 residual indexing).
    #
    # Sentinel data must be zero; that's the invariant the BE-merge
    # rules rely on. `lax.pad` with a zero padding value gives us that
    # for free on the data tensor; in_cols sentinels are filled with -1.
    if len(config) == 2 and in_axis_noop and op.n_batch == 0:
        before, after, interior = config[primal_axis]
        before, after, interior = int(before), int(after), int(interior)
        if interior > 0:
            old_nrows = op.nrows
            if old_nrows == 0:
                return op.pad_rows(before, after)
            step = interior + 1
            new_nrows = step * old_nrows - interior
            # Row-uniform layouts (scalar / rows_equal) carry one value
            # broadcast across rows; that invariant breaks when new
            # sentinel rows must carry zero. Promote to full first.
            kind = op._data_layout_kind()
            if kind in ("scalar", "rows_equal"):
                base_data = jnp.broadcast_to(op.data, (old_nrows, op.k))
            else:
                base_data = op.data
            data_pad_cfg = ((0, 0, interior),) + ((0, 0, 0),) * (base_data.ndim - 1)
            new_data = lax.pad(
                base_data, jnp.zeros((), op.dtype), data_pad_cfg)
            new_in_cols: list[ColArr] = []
            for c in op.in_cols:
                if isinstance(c, np.ndarray):
                    new_c = np.full(new_nrows, -1, dtype=c.dtype)
                    new_c[0::step] = c
                    new_in_cols.append(new_c)
                elif isinstance(c, slice):
                    resolved = np.arange(
                        c.start or 0, c.stop or old_nrows, c.step or 1,
                        dtype=np.int64)
                    new_c = np.full(new_nrows, -1, dtype=np.int64)
                    new_c[0::step] = resolved
                    new_in_cols.append(new_c)
                else:
                    new_in_cols.append(
                        lax.pad(c, jnp.asarray(-1, dtype=c.dtype),
                                ((0, 0, interior),)))
            new_start = before + op.start_row * step
            new_out_size = (op.out_size + before + after
                            + interior * max(op.out_size - 1, 0))
            return BEllpack(
                new_start, new_start + new_nrows,
                tuple(new_in_cols), new_data,
                new_out_size, op.in_size,
                batch_shape=(),
                transposed=op.transposed,
            )

    # Dense fallback.
    return lax.pad(op.todense(), padding_value, **params)


@squeeze_op.register(BEllpack) # pyrefly: ignore [bad-argument-type]
def _(op, *, n, **params):
    dimensions = params["dimensions"]
    # Unbatched 1-row BE: squeeze of the size-1 out axis is a no-op.
    # The out axis sits at position 0 for transposed=False (shape (1, n))
    # and at position 1 for transposed=True (shape (n, 1)). Returning
    # the BE unchanged lets downstream rules consume the structural
    # form rather than a dense (n,) vector.
    out_axis = (op.n_batch + 1) if op.transposed else op.n_batch
    if op.is_singleton_row() and dimensions == (out_axis,):
        return op
    # T=True: shape (V, *batch, 1). Squeezing the trailing size-1 out
    # axis (`n_batch + 1`) collapses batch into out, producing
    # BE_T(in=V, batch=(), out=prod(batch)).
    if (op.transposed and op.n_batch >= 1
            and op.out_size == 1
            and op.start_row == 0 and op.end_row == 1
            and dimensions == (op.n_batch + 1,)):
        B = int(np.prod(op.batch_shape))
        # Scalar (0-d) data: every (batch, row, band) entry shares one
        # value. After collapsing batch into out the result is still
        # all-equal — keep scalar layout.
        if op.data.ndim == 0:
            new_values = op.data
        else:
            new_values = op.data.reshape(B, op.k)
        new_in_cols: list[ColArr] = []
        ok = True
        for c in op.in_cols:
            if isinstance(c, np.ndarray):
                if c.ndim == op.n_batch + 1:
                    new_in_cols.append(c.reshape(B))
                elif c.ndim == 1 and c.shape[0] == B:
                    new_in_cols.append(c)
                else:
                    ok = False; break
            elif isinstance(c, slice):
                rs = np.arange(c.start or 0, c.stop or 1, c.step or 1)
                if len(rs) == 1:
                    new_in_cols.append(np.broadcast_to(rs, (B,)).copy())
                else:
                    ok = False; break
            else:
                ok = False; break
        if ok:
            return BEllpack(
                start_row=0, end_row=B,
                in_cols=tuple(new_in_cols), data=new_values,
                out_size=B, in_size=op.in_size,
                transposed=True,
            )
    if (op.n_batch >= 1
            and op.out_size == 1
            and op.start_row == 0 and op.end_row == 1
            and dimensions == (op.n_batch,)):
        B = int(np.prod(op.batch_shape))
        # See the T=True branch above for the scalar-layout rationale.
        if op.data.ndim == 0:
            new_values = op.data
        else:
            new_values = op.data.reshape(B, op.k)
        new_in_cols: list[ColArr] = []
        ok = True
        for c in op.in_cols:
            if isinstance(c, slice):
                rs = np.arange(c.start or 0, c.stop or 1, c.step or 1)
                if len(rs) == 1:
                    new_in_cols.append(np.broadcast_to(rs, (B,)).copy())
                else:
                    ok = False; break
            elif isinstance(c, np.ndarray):
                if c.ndim == op.n_batch + 1:
                    new_in_cols.append(c.reshape(B))
                elif c.ndim == 1 and c.shape[0] == 1:
                    new_in_cols.append(np.broadcast_to(c, (B,)).copy())
                elif c.ndim == 1 and c.shape[0] == B:
                    new_in_cols.append(c)
                else:
                    ok = False; break
            else:
                ok = False; break
        if ok:
            return BEllpack(
                start_row=0, end_row=B,
                in_cols=tuple(new_in_cols), data=new_values,
                out_size=B, in_size=op.in_size,
            )
    # Squeeze a size-1 batch axis (LUKSAN17LS-class: stack-of-windows
    # produces BE_T(V, 1, s) k=1 from `slice(BE_T(V, 4, s), batch_dim=1)`,
    # then `squeeze` removes the size-1 batch axis to reach a 2D BE
    # with batch=()). Reshape data + in_cols to drop the batch axis.
    # Works for any squeezable batch axis (i.e. size-1).
    if (op.n_batch >= 1
            and len(dimensions) == 1
            and isinstance(dimensions[0], int)):
        # Translate JAXPR dim to op's batch-axis index.
        d = int(dimensions[0])
        # T=True: shape (V, *batch, out). Batch axes are 1..n_batch.
        # T=False: shape (*batch, out, V). Batch axes are 0..n_batch-1.
        batch_axis_in_shape = (d - 1) if op.transposed else d
        if (0 <= batch_axis_in_shape < op.n_batch
                and op.batch_shape[batch_axis_in_shape] == 1):
            new_batch = (op.batch_shape[:batch_axis_in_shape]
                         + op.batch_shape[batch_axis_in_shape + 1:])
            # Drop the size-1 axis from data. data shape is
            # (*batch, nrows, [k]); the squeezed axis is at
            # position `batch_axis_in_shape` of data.
            data_axis = batch_axis_in_shape
            # Scalar layout has no axes to squeeze (0-d stays 0-d
            # regardless of which batch axis the rule drops). Other
            # layouts carry the batch axes, so the squeeze applies
            # directly without broadcasting up first.
            if op.data.ndim == 0:
                new_data = op.data
            else:
                new_data = jnp.squeeze(op.data, axis=data_axis)
            new_in_cols: list[ColArr] = []
            ok = True
            for c in op.in_cols:
                if isinstance(c, slice):
                    new_in_cols.append(c)  # pyrefly: ignore [bad-argument-type]
                elif isinstance(c, np.ndarray):
                    if c.ndim == 1:
                        new_in_cols.append(c)
                    elif c.ndim == op.n_batch + 1:
                        # Per-batch cols (*batch, nrows). Drop the size-1
                        # axis at `batch_axis_in_shape`.
                        new_in_cols.append(np.squeeze(c, axis=batch_axis_in_shape))
                    else:
                        ok = False; break
                elif hasattr(c, "ndim"):
                    if c.ndim == 1:
                        new_in_cols.append(c)
                    elif c.ndim == op.n_batch + 1:
                        new_in_cols.append(jnp.squeeze(c, axis=batch_axis_in_shape))
                    else:
                        ok = False; break
                else:
                    ok = False; break
            if ok:
                return BEllpack(
                    start_row=op.start_row, end_row=op.end_row,
                    in_cols=tuple(new_in_cols), data=new_data,
                    out_size=op.out_size, in_size=op.in_size,
                    batch_shape=new_batch,
                    transposed=op.transposed,
                )
    # Densify (sparse → (out_size, in_size)) then squeeze.
    return lax.squeeze(op.todense(), dimensions)


@rev_op.register(BEllpack) # pyrefly: ignore [bad-argument-type]
def _(op, *, n, **params):
    dimensions = params["dimensions"]
    # Unbatched reverse along out axis.
    if op.n_batch == 0 and dimensions == (0,):
        new_start = op.out_size - op.end_row
        new_end = op.out_size - op.start_row
        # Row-uniform layouts (scalar / rows_equal): reversing rows
        # changes nothing in the stored tensor. Per-row layouts
        # (cols_equal / full) need a real flip on axis 0.
        kind = op._data_layout_kind()
        if kind in ("scalar", "rows_equal"):
            new_values = op.data
        else:
            new_values = jnp.flip(op.data, axis=0)
        new_in_cols: list[ColArr] = []
        for c in op.in_cols:
            if isinstance(c, np.ndarray):
                new_in_cols.append(c[::-1].copy())
            else:
                new_in_cols.append(jnp.flip(c, axis=0))  # pyrefly: ignore [bad-argument-type]
        return BEllpack(
            start_row=new_start, end_row=new_end,
            in_cols=tuple(new_in_cols), data=new_values,
            out_size=op.out_size, in_size=op.in_size,
        )
    dense = op.todense()
    return lax.rev(dense, dimensions)


def _bellpack_unbatch(bep):
    """Split a BEllpack with n_batch >= 1 into a tuple of unbatched BEllpacks.

    For n_batch == 1 the split is direct. For n_batch > 1 we flatten the
    batch axes first: values `(*batch, nrows, k) -> (prod_batch, nrows, k)`;
    N-D cols `(*batch, nrows, ...)` similarly collapse. 1-D shared cols
    and slices stay as-is. Each emitted slice shares
    `(start_row, end_row, out_size, in_size)`.
    """
    assert bep.n_batch >= 1, "use only when n_batch > 0"
    if bep.n_batch > 1:
        prod_B = int(np.prod(bep.batch_shape))
        # Scalar layout: 0-d data is independent of batch rank, so the
        # flatten is a no-op. Other layouts (rows_equal / cols_equal /
        # full) all carry the n_batch leading axes that the reshape
        # collapses; preserve their trailing-dim compression by
        # reshaping the raw data.
        if bep.data.ndim == 0:
            flat_values = bep.data
        else:
            trailing = bep.data.shape[bep.n_batch:]
            flat_values = bep.data.reshape((prod_B,) + trailing)
        flat_cols: list[ColArr] = []
        for c in bep.in_cols:
            if c.ndim == 1:
                flat_cols.append(c)
            else:
                flat_cols.append(c.reshape((prod_B,) + c.shape[bep.n_batch:]))
        bep = BEllpack(
            start_row=bep.start_row, end_row=bep.end_row,
            in_cols=tuple(flat_cols), data=flat_values,
            out_size=bep.out_size, in_size=bep.in_size,
            batch_shape=(prod_B,),
            transposed=bep.transposed,
        )
    B = bep.batch_shape[0]
    # Scalar layout: every unbatched slice keeps the same 0-d value.
    # All other layouts have the leading batch axis present, so
    # `bep.data[b]` peels the slice while preserving any
    # row/col-axis compression.
    data_is_scalar = bep.data.ndim == 0
    result = []
    for b in range(B):
        in_cols_b = tuple(c[b] if hasattr(c, "ndim") and c.ndim >= 2 else c
                          for c in bep.in_cols)
        values_b = bep.data if data_is_scalar else bep.data[b]
        result.append(BEllpack(
            start_row=bep.start_row, end_row=bep.end_row,
            in_cols=in_cols_b, data=values_b,
            out_size=bep.out_size, in_size=bep.in_size,
            batch_shape=(),
            transposed=bep.transposed,
        ))
    return tuple(result)
