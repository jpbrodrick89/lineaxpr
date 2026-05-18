"""Pre-walk pass that rewrites matmul-able reduce_sum patterns to dot_general.

Motivation: jax's grad+linearize chain decomposes user-level matmul-like
contractions into elementwise `mul + reduce_sum` patterns that XLA does not
re-recognise as `dot_general`. Inside lineaxpr's walker we can detect specific
patterns and emit `dot_general` explicitly.

Strategy: for each `reduce_sum` eqn that contracts a single axis `m`, recurse
through the operand expression and split it into:

  - `matmul_terms`: a list of `dot_general` results, each already reduced.
  - `residual`: a single var of the operand's full shape that didn't match a
    matmul pattern (or None).

At the top level, the matmul terms are summed and a single `reduce_sum` is
emitted on the residual (if non-None). Non-matmul summands are merged into
one residual rather than separately reduced — keeps the post-rewrite op count
small even when the chain mixes matmul and non-matmul terms.

Patterns recognised:

  - `reduce_sum(mul(bid_K(A), bid_V(B)))` → `dot_general(A, B)`
  - `reduce_sum(div(bid_K(A), bid_V(B)))` → `dot_general(A, reciprocal(B))`
  - `reduce_sum(neg(x))` → `neg(reduce_sum(x))` (distributed)
  - `reduce_sum(add_any(x, y))` → `reduce_sum(x) + reduce_sum(y)` (distributed,
    with the matmul-terms-extracted form)
  - `reduce_sum(mul(stride0_factor, m_dep))` → `squeeze(stride0_factor) *
    reduce_sum(m_dep)` (factor out reduce-axis-independent terms)

Only commits the rewrite for a given reduce_sum if at least one `dot_general`
was emitted. Guards against regressions where pure distribution would emit
more reduce_sums without a compensating matmul win.

Bit-equivalent output (modulo fp associativity from re-ordering sums). For
DMN15102LS-class hessians, captures the `J^T @ J` Gauss-Newton term hidden
inside the reduce_sum chains.

This module is a *medium-term* workaround. The architecturally correct fix
is a lazy-add LinOp form that preserves the matmul opportunity through
intermediate accumulations. Until that lands, this pre-pass handles
DMN-class problems and the validated patterns above.
"""

from __future__ import annotations

import jax
from jax import lax
from jax.extend import core as jcore

try:
    from jax._src.ad_util import add_jaxvals_p as _add_any_p
except ImportError:  # pragma: no cover
    _add_any_p = None


# ---------------------------------------------------------------------------
# Helpers: def-map, bid introspection, factor gathering
# ---------------------------------------------------------------------------


def _build_def_map(jaxpr: jcore.Jaxpr) -> dict[jcore.Var, jcore.JaxprEqn]:
    return {ov: eqn for eqn in jaxpr.eqns for ov in eqn.outvars}


def _bid_info(var, def_map):
    """Return (operand_var, broadcast_dimensions, out_shape) if `var` is a bid output.

    Follows chained bids to find the deepest non-bid operand and combines
    the broadcast_dimensions: e.g.,
      `A:(5, 7) → bid bd=(0,1) → (5, 7, 1) → bid bd=(0,1,2) → (5, 7, 4)`
    resolves to `(A, bd=(0, 1), out_shape=(5, 7, 4))` — axis 2 of the
    final output is "added" relative to A even though neither single bid
    on its own added an axis without a corresponding pre-bid size-1.
    """
    if not isinstance(var, jcore.Var):
        return None
    defn = def_map.get(var)
    if defn is None or defn.primitive is not lax.broadcast_in_dim_p:
        return None
    op_var = defn.invars[0]
    bd = defn.params['broadcast_dimensions']
    out_shape = defn.params['shape']
    # Recursively unwrap if op_var is itself a bid.
    deeper = _bid_info(op_var, def_map)
    if deeper is None:
        return op_var, bd, out_shape
    deeper_op, deeper_bd, _deeper_out_shape = deeper
    # Compose: deeper_bd maps deeper_op axes to op_var axes; bd maps
    # op_var axes to out_shape axes. Combined bd[i] = bd[deeper_bd[i]].
    combined_bd = tuple(bd[deeper_bd[i]] for i in range(len(deeper_bd)))
    return deeper_op, combined_bd, out_shape


def _gather_mul_factors(var, def_map):
    """Flatten a nested mul tree into a list of leaf-factor vars."""
    if not isinstance(var, jcore.Var):
        return [var]
    defn = def_map.get(var)
    if defn is None or defn.primitive is not lax.mul_p:
        return [var]
    return _gather_mul_factors(defn.invars[0], def_map) + _gather_mul_factors(defn.invars[1], def_map)


def _value_stride0_in_mul(factor_var, mul_ndim, def_map):
    """Stride-0 axes for the factor in the mul output frame (both implicit
    broadcast and bid-added axes)."""
    if not isinstance(factor_var, jcore.Var):
        return set(range(mul_ndim))  # literal scalar is stride-0 everywhere
    f_shape = factor_var.aval.shape  # pyrefly: ignore [missing-attribute]
    offset = mul_ndim - len(f_shape)
    info = _bid_info(factor_var, def_map)
    bid_bd = None if info is None else set(info[1])
    result = set()
    for i in range(mul_ndim):
        if i < offset:
            result.add(i)
            continue
        i_in_factor = i - offset
        if f_shape[i_in_factor] == 1:
            result.add(i)
            continue
        if bid_bd is not None and i_in_factor not in bid_bd:
            result.add(i)
    return result


# ---------------------------------------------------------------------------
# Builder + emit helpers
# ---------------------------------------------------------------------------


class _Builder:
    def __init__(self):
        self.new_eqns: list[jcore.JaxprEqn] = []
        self.matmul_count = 0

    def new_var(self, aval) -> jcore.Var:
        return jcore.Var(aval)

    def emit(self, primitive, invars, outvar, params, effects=None):
        eqn = jcore.new_jaxpr_eqn(
            invars=list(invars), outvars=[outvar],
            primitive=primitive, params=params,
            effects=set() if effects is None else effects,
        )
        self.new_eqns.append(eqn)
        return outvar


def _emit_reduce_sum(var, axis, out_aval, builder):
    out = builder.new_var(out_aval)
    builder.emit(
        lax.reduce_sum_p, [var], out,
        {'axes': (axis,), 'out_sharding': None},
    )
    return out


def _emit_neg(var, builder):
    out = builder.new_var(var.aval)
    builder.emit(lax.neg_p, [var], out, {})
    return out


def _emit_add(a, b, builder):
    prim = _add_any_p if _add_any_p is not None else lax.add_p
    out = builder.new_var(a.aval)
    builder.emit(prim, [a, b], out, {})
    return out


def _emit_mul(a, b, builder, out_aval=None):
    if out_aval is None:
        import jax.numpy as _jnp
        out_shape = tuple(_jnp.broadcast_shapes(a.aval.shape, b.aval.shape))
        out_aval = jax.core.ShapedArray(out_shape, a.aval.dtype)
    out = builder.new_var(out_aval)
    builder.emit(lax.mul_p, [a, b], out, {})
    return out


def _emit_reciprocal(var, builder):
    """Emit `1 / var` via integer_pow[y=-1]."""
    out = builder.new_var(var.aval)
    builder.emit(lax.integer_pow_p, [var], out, {'y': -1})
    return out


def _emit_squeeze_axis(f, axis_in_factor, def_map, builder):
    """Remove the size-1 axis at position `axis_in_factor` from `f`. If `f`
    is a bid output that *added* this axis (stride-0 via bid), return the
    pre-bid operand directly. Otherwise reshape (works whether axis is
    explicitly size 1 or has been collapsed by a downstream consumer)."""
    info = _bid_info(f, def_map)
    if info is not None:
        _, bd, _ = info
        if axis_in_factor not in bd:
            return info[0]
    f_shape = f.aval.shape
    new_shape = f_shape[:axis_in_factor] + f_shape[axis_in_factor + 1:]
    out = builder.new_var(jax.core.ShapedArray(new_shape, f.aval.dtype))
    builder.emit(
        lax.reshape_p, [f], out,
        {'new_sizes': tuple(new_shape), 'dimensions': None, 'sharding': None},
    )
    return out


# ---------------------------------------------------------------------------
# Matmul leaf detection
# ---------------------------------------------------------------------------


def _try_dot_two_factors(
        a_factor_var, b_factor_var, axis, mul_shape, def_map, builder, out_aval,
        b_as_reciprocal: bool = False):
    """If `a` and `b` are bids forming a matmul over `axis` of `mul_shape`,
    emit `dot_general(a_op, b_op)` (or `dot_general(a_op, reciprocal(b_op))`
    when `b_as_reciprocal=True`) and return the result var. Otherwise None.

    Picks operand ordering `(a, b)` or `(b, a)` so the dot's output axes
    match the original reduce_sum's natural axis order. For interleaved
    patterns that swap can't cover, raises `NotImplementedError` rather
    than silently producing a transposed result — the transpose-fallback
    branch has never fired in the validation suite and any future hit
    deserves explicit attention.
    """
    a_info = _bid_info(a_factor_var, def_map)
    b_info = _bid_info(b_factor_var, def_map)
    if a_info is None or b_info is None:
        return None
    a_op, a_bd, _ = a_info
    b_op, b_bd, _ = b_info
    ndim = len(mul_shape)

    a_stride0 = _value_stride0_in_mul(a_factor_var, ndim, def_map)
    b_stride0 = _value_stride0_in_mul(b_factor_var, ndim, def_map)
    if axis in a_stride0 or axis in b_stride0:
        return None
    non_reduce = set(range(ndim)) - {axis}
    if a_stride0 | b_stride0 != non_reduce:
        return None
    if a_stride0 & b_stride0:
        return None

    a_factor_offset = ndim - a_factor_var.aval.ndim
    b_factor_offset = ndim - b_factor_var.aval.ndim
    a_axis_in_factor = axis - a_factor_offset
    b_axis_in_factor = axis - b_factor_offset
    if a_axis_in_factor < 0 or a_axis_in_factor not in a_bd:
        return None
    if b_axis_in_factor < 0 or b_axis_in_factor not in b_bd:
        return None
    a_red_in_op = a_bd.index(a_axis_in_factor)
    b_red_in_op = b_bd.index(b_axis_in_factor)

    # Operand ordering: dot_general(a, b)'s output is (a non-contracting,
    # b non-contracting) in their respective natural orders. To match the
    # original reduce_sum's natural axis order, either (a, b) or (b, a)
    # works for 3-axis muls. For 4+ axis interleaved patterns where
    # neither suffices, fall through to a transpose — but raise rather
    # than silently emit one since we've never hit this case.
    a_contribs = [ax for ax in a_bd if ax != a_axis_in_factor]
    b_contribs = [ax for ax in b_bd if ax != b_axis_in_factor]
    desired_mul_axes = sorted(non_reduce)
    dot_axes_ab = a_contribs + b_contribs
    dot_axes_ba = b_contribs + a_contribs
    if dot_axes_ab == desired_mul_axes:
        lhs_op, rhs_op = a_op, b_op
        lhs_red, rhs_red = a_red_in_op, b_red_in_op
    elif dot_axes_ba == desired_mul_axes:
        lhs_op, rhs_op = b_op, a_op
        lhs_red, rhs_red = b_red_in_op, a_red_in_op
    else:
        raise NotImplementedError(
            f"matmul_rewrite: dot_general output requires a real transpose "
            f"(a_contribs={a_contribs}, b_contribs={b_contribs}, "
            f"desired={desired_mul_axes}). This branch has never fired in "
            f"validation — please investigate and add a focused test case."
        )

    # When b is being treated as a reciprocal (div rewrite), apply
    # reciprocal to the b operand BEFORE the dot. The reciprocal is
    # applied to the operand we pick as rhs (whether a_op or b_op).
    if b_as_reciprocal:
        # We need the reciprocal applied to the var that originally was b.
        # If we swapped to dot(b, a), rhs_op is a_op (originally a, not b)
        # — so the reciprocal goes on lhs_op.
        if (lhs_op, rhs_op) == (b_op, a_op):
            lhs_op = _emit_reciprocal(lhs_op, builder)
        else:
            rhs_op = _emit_reciprocal(rhs_op, builder)

    lhs_non_c = [i for i in range(lhs_op.aval.ndim) if i != lhs_red]
    rhs_non_c = [i for i in range(rhs_op.aval.ndim) if i != rhs_red]
    dot_out_shape = (tuple(lhs_op.aval.shape[i] for i in lhs_non_c)
                     + tuple(rhs_op.aval.shape[i] for i in rhs_non_c))
    if tuple(dot_out_shape) != tuple(out_aval.shape):
        return None

    # Cost guard: only emit dot_general when the contracting axis is
    # strictly larger than every output axis — i.e. the matmul is
    # genuinely "tall" relative to its output. For square/fat shapes
    # (m <= max(output)) measurement shows mul+reduce_sum either ties
    # or beats GEMM (XLA fuses the mul+reduce well when the
    # intermediate (V, m, K) is small enough to tile). Skipping the
    # rewrite there avoids the kernel-launch overhead of dot_general
    # without losing the genuine GEMM wins on tall matmuls.
    #
    # Observed: PENALTY3 (m=200, out=(200, 200)) +42% slower with dot,
    # SPIN2LS (m=50, out=(102, 50)) +52% slower — both have m <=
    # max(output). DMN15102LS (m=4643, out=(66, 33)) 17x faster — m
    # >> max(output).
    contract_size = int(lhs_op.aval.shape[lhs_red])
    out_max = max(dot_out_shape) if dot_out_shape else 1
    if contract_size <= out_max:
        return None

    out = builder.new_var(out_aval)
    builder.emit(
        lax.dot_general_p, [lhs_op, rhs_op], out,
        {'dimension_numbers': (((lhs_red,), (rhs_red,)), ((), ())),
         'precision': None,
         'preferred_element_type': out_aval.dtype,
         'out_sharding': None},
    )
    builder.matmul_count += 1
    return out


# ---------------------------------------------------------------------------
# Recursive split: (matmul_terms, residual)
# ---------------------------------------------------------------------------


def _reduce_var_split(var, axis: int, def_map, builder):
    """Recurse through the operand expression of a reduce_sum(axis).

    Returns `(matmul_terms, residual)`:
    - `matmul_terms`: list of vars, each with shape `var.aval.shape` minus
      `axis` — these are already-reduced dot_general results.
    - `residual`: a var of shape `var.aval.shape` (NOT reduced) that
      represents the non-matmul portion of the expression, or None if
      the whole thing was matmul-able.

    Caller is responsible for `sum(matmul_terms) + reduce_sum(residual, axis)`.
    """
    if not isinstance(var, jcore.Var):
        return [], var
    defn = def_map.get(var)
    if defn is None:
        return [], var

    p = defn.primitive

    if p is lax.neg_p:
        inner_mm, inner_rem = _reduce_var_split(defn.invars[0], axis, def_map, builder)
        neg_mm = [_emit_neg(m, builder) for m in inner_mm]
        neg_rem = _emit_neg(inner_rem, builder) if inner_rem is not None else None
        return neg_mm, neg_rem

    if p is _add_any_p or p is lax.add_p:
        a_mm, a_rem = _reduce_var_split(defn.invars[0], axis, def_map, builder)
        b_mm, b_rem = _reduce_var_split(defn.invars[1], axis, def_map, builder)
        combined_mm = a_mm + b_mm
        if a_rem is not None and b_rem is not None:
            combined_rem = _emit_add(a_rem, b_rem, builder)
        else:
            combined_rem = a_rem if a_rem is not None else b_rem
        return combined_mm, combined_rem

    if p is lax.mul_p:
        return _split_mul(var, axis, def_map, builder)

    if p is lax.div_p:
        return _split_div(var, axis, def_map, builder)

    # Other primitives: leaf — entire var is residual.
    return [], var


def _split_mul(var, axis: int, def_map, builder):
    """Handle reduce_sum_split for a mul tree. Tries matmul detection on
    pairs of m-dependent factors; if successful, the matmul term is returned
    and the residual is None (or the rebuilt-mul-with-rem if a sub-recursion
    found additional matmuls)."""
    factors = _gather_mul_factors(var, def_map)
    mul_shape = var.aval.shape  # pyrefly: ignore [missing-attribute]
    mul_ndim = len(mul_shape)

    stride0_factors = []
    m_dep_factors = []
    for f in factors:
        if not isinstance(f, jcore.Var):
            m_dep_factors.append(f)
            continue
        f_s0 = _value_stride0_in_mul(f, mul_ndim, def_map)
        if axis in f_s0:
            stride0_factors.append(f)
        else:
            m_dep_factors.append(f)

    # Try matmul on a pair of m_dep factors.
    if len(m_dep_factors) >= 2:
        dot_out_aval = jax.core.ShapedArray(
            mul_shape[:axis] + mul_shape[axis + 1:], var.aval.dtype)
        for i in range(len(m_dep_factors)):
            for j in range(i + 1, len(m_dep_factors)):
                cand = _try_dot_two_factors(
                    m_dep_factors[i], m_dep_factors[j], axis, mul_shape,
                    def_map, builder, dot_out_aval)
                if cand is None:
                    continue
                leftover = (m_dep_factors[:i] + m_dep_factors[i+1:j]
                            + m_dep_factors[j+1:])
                if leftover:
                    # Can't safely extract — leftover m_dep would multiply
                    # the dot result post-reduce, breaking semantics.
                    return [], var
                # Multiply the dot by any squeezed stride-0 factors.
                result = cand
                for f in stride0_factors:
                    sq = _squeeze_stride0(f, axis, mul_ndim, def_map, builder)
                    result = _emit_mul(sq, result, builder)
                return [result], None

    # No matmul at this level. If exactly one m_dep factor and stride-0
    # factors exist, recurse on the m_dep (it may contain a matmul deeper).
    if len(m_dep_factors) == 1 and stride0_factors:
        inner_mm, inner_rem = _reduce_var_split(m_dep_factors[0], axis, def_map, builder)
        if inner_mm:
            # Extracted matmuls from the m_dep factor — multiply each by
            # squeezed stride-0 factors. Leave a residual of the FULL mul
            # (with m_dep replaced by inner_rem) so the post-reduce of the
            # residual produces the correct value.
            new_mm = []
            for m in inner_mm:
                result = m
                for f in stride0_factors:
                    sq = _squeeze_stride0(f, axis, mul_ndim, def_map, builder)
                    result = _emit_mul(sq, result, builder)
                new_mm.append(result)
            if inner_rem is None:
                return new_mm, None
            # Rebuild mul with stride0_factors and inner_rem
            rem_full = inner_rem
            for f in stride0_factors:
                rem_full = _emit_mul(f, rem_full, builder, out_aval=var.aval)
            return new_mm, rem_full

    return [], var


def _split_div(var, axis: int, def_map, builder):
    """Handle reduce_sum_split for a div node. Treats `div(a, b)` as
    `mul(a, reciprocal(b))` for matmul detection. Only rewrites the div
    if a matmul actually fires — divs whose operands aren't bids stay as
    divs and end up in the residual."""
    defn = def_map[var]
    a, b = defn.invars

    # Check matmul precondition WITHOUT emitting reciprocal yet.
    # `_try_dot_two_factors` returns None if not matmul-able.
    mul_shape = var.aval.shape  # pyrefly: ignore [missing-attribute]
    dot_out_aval = jax.core.ShapedArray(
        mul_shape[:axis] + mul_shape[axis + 1:], var.aval.dtype)
    cand = _try_dot_two_factors(
        a, b, axis, mul_shape, def_map, builder, dot_out_aval,
        b_as_reciprocal=True)
    if cand is None:
        return [], var
    return [cand], None


def _squeeze_stride0(f, axis: int, mul_ndim: int, def_map, builder):
    """Squeeze axis `axis` from a stride-0 factor `f` (mul-frame index).
    Returns the smaller var that can be multiplied against the post-reduce
    result."""
    f_shape = f.aval.shape
    offset = mul_ndim - len(f_shape)
    axis_in_factor = axis - offset
    if axis_in_factor < 0:
        return f
    return _emit_squeeze_axis(f, axis_in_factor, def_map, builder)


# ---------------------------------------------------------------------------
# Top-level entry
# ---------------------------------------------------------------------------


def _process_reduce(reduce_eqn, def_map, builder):
    axes = reduce_eqn.params['axes']
    if len(axes) != 1:
        return None
    axis = int(axes[0])
    in_var = reduce_eqn.invars[0]
    out_aval = reduce_eqn.outvars[0].aval

    saved_eqns = list(builder.new_eqns)
    saved_count = builder.matmul_count
    matmul_terms, residual = _reduce_var_split(in_var, axis, def_map, builder)
    if not matmul_terms:
        # No matmul found — discard any work the recursion did.
        builder.new_eqns = saved_eqns
        builder.matmul_count = saved_count
        return None

    # Build the final result: sum(matmul_terms) + reduce_sum(residual, axis).
    if residual is not None:
        reduced = _emit_reduce_sum(residual, axis, out_aval, builder)
        all_terms = list(matmul_terms) + [reduced]
    else:
        all_terms = list(matmul_terms)

    result = all_terms[0]
    for t in all_terms[1:]:
        result = _emit_add(result, t, builder)
    return result


def rewrite_matmul_patterns(jaxpr: jcore.Jaxpr) -> jcore.Jaxpr:
    """Pre-walk: rewrite reduce_sum chains that contain matmul-able
    sub-expressions to use dot_general for those parts."""
    def_map = _build_def_map(jaxpr)
    builder = _Builder()
    remap: dict[jcore.Var, jcore.Var] = {}
    final_eqns: list[jcore.JaxprEqn] = []

    for eqn in jaxpr.eqns:
        if eqn.primitive is not lax.reduce_sum_p:
            final_eqns.append(eqn)
            continue
        builder.new_eqns = []
        replacement = _process_reduce(eqn, def_map, builder)
        if replacement is None:
            final_eqns.append(eqn)
        else:
            final_eqns.extend(builder.new_eqns)
            remap[eqn.outvars[0]] = replacement

    if not remap:
        return jaxpr

    def sub(atom):
        if isinstance(atom, jcore.Var) and atom in remap:
            return remap[atom]
        return atom

    rewritten_eqns: list[jcore.JaxprEqn] = []
    for eqn in final_eqns:
        new_invars = [sub(a) for a in eqn.invars]
        if all(a is b for a, b in zip(new_invars, eqn.invars)):
            rewritten_eqns.append(eqn)
        else:
            rewritten_eqns.append(eqn.replace(invars=new_invars))

    new_outvars = [sub(v) for v in jaxpr.outvars]

    # Dead-code elimination: when we remap a reduce_sum's output, the
    # upstream eqns producing the unused intermediate values become
    # orphaned. Walk backwards, keep only eqns whose outvars are still
    # needed. (Important for test invariants that check primitive counts
    # — XLA would DCE these anyway, but the jaxpr itself retains them
    # otherwise.)
    live = set()
    for v in new_outvars:
        if isinstance(v, jcore.Var):
            live.add(v)
    kept_rev = []
    for eqn in reversed(rewritten_eqns):
        if any(ov in live for ov in eqn.outvars):
            for iv in eqn.invars:
                if isinstance(iv, jcore.Var):
                    live.add(iv)
            kept_rev.append(eqn)
    kept = list(reversed(kept_rev))

    return jaxpr.replace(eqns=kept, outvars=new_outvars)
