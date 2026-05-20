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
from jax import lax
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
    from .._transform import jacfwd as _jacfwd, bcoo_hessian as _bcoo_hessian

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

    # GN: 2 J^T J — `lineaxpr.jacfwd` exploits the slice-derived BE
    # structural propagation post-`6e02121`.
    J = _jacfwd(r_flat)(y)
    H_gn = 2.0 * (J.T @ J)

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
