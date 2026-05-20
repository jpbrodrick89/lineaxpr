"""Sum-of-squares pre-pass: detect `f(y) = sum(r(y)**2)` (or equivalent)
and short-circuit `hessian(f)` to the J^T J fast path.

Math: for `f = sum_i r_i(y)^2`, the Hessian decomposes as

    H[a,b] = 2 (J^T J)[a,b] + 2 sum_i r_i * d2r_i/dy_a dy_b

The Gauss-Newton term `J^T J` is a single dense GEMM over the
`(m, n)` Jacobian `J = dr/dy`. The residual-times-Hessian term is
recovered exactly via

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


def _gram_bcoo_from_walker_linop(linop, n: int) -> sparse.BCOO | None:
    """Compute `J^T @ J` as a BCOO when the walker's raw LinOp has
    exploitable band structure. Returns None for layouts we don't
    handle structurally (caller falls back to dense `J.T @ J`).

    The walker's raw output for `jacfwd(r)` is "J^T" — a LinOp of
    shape `(n, m)` where each "row" along the trailing m-axis
    represents a residual's gradient w.r.t. y. For a T=True
    unbatched BEllpack with `k` bands and m residual rows:

      L[v, m] = Σ_{b: in_cols[b][m] == v} data[m, b]

    So  L @ L^T [v1, v2] = Σ_m L[v1, m] L[v2, m]
                        = Σ_{b1, b2} Σ_m
                            (cols[b1][m]==v1) (cols[b2][m]==v2)
                            data[m, b1] data[m, b2]

    Emitted as a BCOO with `k * k * m` entries (one per `(m, b1, b2)`
    triple) scattered at `(cols[b1][m], cols[b2][m])`. Duplicates are
    left for `bcoo.todense()`'s `at[...].add` to sum at the boundary
    — segment_sum dedup at this stage would force a global sort over
    k²·m index pairs, which dominates the scatter cost for tight bands.

    Cost gate: when `k * k * m > n * n`, the BCOO duplicate set is at
    least as wide as the dense Hessian — densifying via plain matmul
    is no worse and avoids the index-pair scatter overhead. Return
    None in that regime.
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
        return None  # densify is cheaper

    # Resolve cols to (m,) int arrays (static np or traced jnp).
    resolved: list = []
    for c in linop.in_cols:
        if isinstance(c, slice):
            resolved.append(
                np.arange(c.start or 0, c.stop or m, c.step or 1,
                          dtype=np.int64))
        elif isinstance(c, np.ndarray):
            resolved.append(c.astype(np.int64))
        else:
            resolved.append(jnp.asarray(c, dtype=jnp.int64))
    # Stack to (m, k). jnp.asarray on a static np.ndarray returns
    # a traced array under jit but keeps the values constant in HLO.
    cols_mk = jnp.stack([jnp.asarray(c) for c in resolved], axis=-1)

    # (m, k, k) values + index pairs. The `broadcast_to` for rows /
    # cols emits no data — XLA holds the (m, k) index array once and
    # uses it twice via index arithmetic during the BCOO build.
    outer = linop.data[:, :, None] * linop.data[:, None, :]
    rows = jnp.broadcast_to(cols_mk[:, :, None], (m, k, k))
    cols = jnp.broadcast_to(cols_mk[:, None, :], (m, k, k))

    # Sentinel `-1` cols (BE's "no entry in this band slot" marker)
    # mask out — zero the value and pin the index to a valid slot.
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
    from .._transform import bcoo_hessian as _bcoo_hessian
    from .._transform import sparsify as _sparsify
    from .._linops import Identity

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
    H_gn_bcoo = _gram_bcoo_from_walker_linop(J_linop, n)
    if H_gn_bcoo is not None:
        # Densify at the boundary — the residual term below is dense
        # and we need to add them. Future cycle: keep H_gn BCOO if
        # H_res can also stay sparse.
        H_gn = 2.0 * H_gn_bcoo.todense()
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
    try:
        H_res_lx = _bcoo_hessian(lin_in_r)(y)
        if hasattr(H_res_lx, 'todense'):
            H_res_lx = H_res_lx.todense()
        H_res = 2.0 * H_res_lx
    except Exception:
        H_res = 2.0 * jax.hessian(lin_in_r)(y)

    H = H_gn + H_res
    if format == 'bcoo':
        # GN term `J^T J` is dense in general (its sparsity depends on
        # J's column-overlap structure, which for typical LS problems
        # collapses to fully dense). `materialize`'s smart-densify path
        # returns dense ndarray when nse >= n*n, so the LS-fast-path
        # output matches that contract by returning dense here too.
        # Callers expecting BCOO from `bcoo_hessian` get the same
        # densified result they'd have got from the legacy path.
        pass
    return H
