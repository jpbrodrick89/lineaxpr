"""Pre-walk pass that rewrites matmul-able reduce_sum patterns to dot_general.

Motivation: jax's grad+linearize chain decomposes user-level matmul-like
contractions into elementwise `mul + reduce_sum` patterns that XLA does not
re-recognise as `dot_general`. Inside the walker we can detect specific
patterns and emit `dot_general` explicitly.

Strategy: for each `reduce_sum` eqn that contracts a single axis `m`, walk
the operand expression. Distribute through `neg` and `add_any`; for `mul`
chains, gather all factors (flattening nested muls), partition into
`stride-0 on m` (factor out) and `m-dependent` (recurse), and when two
m-dependent factors have complementary stride-0 patterns, emit
`dot_general` for them. Use a single regular `reduce_sum` for any
remainder that can't be matmul-ed.

Only commit the rewrite if at least one `dot_general` was emitted — guards
against regressions where pure distribution would emit more reduce_sums
without compensating matmul wins.

For DMN15102LS-class hessians, this captures the `J^T @ J` Gauss-Newton
term hidden in the reduce_sum chains, closing the bulk of the gap to a
hand-coded analytical hessian.
"""

from __future__ import annotations

import jax
from jax import lax
from jax.extend import core as jcore

try:
    from jax._src.ad_util import add_jaxvals_p as _add_any_p
except ImportError:  # pragma: no cover
    _add_any_p = None


def _build_def_map(jaxpr: jcore.Jaxpr) -> dict[jcore.Var, jcore.JaxprEqn]:
    return {ov: eqn for eqn in jaxpr.eqns for ov in eqn.outvars}


def _bid_info(var, def_map):
    """Return (operand_var, broadcast_dimensions, out_shape) if `var` is a bid output."""
    if not isinstance(var, jcore.Var):
        return None
    defn = def_map.get(var)
    if defn is None or defn.primitive is not lax.broadcast_in_dim_p:
        return None
    return defn.invars[0], defn.params['broadcast_dimensions'], defn.params['shape']


def _stride0_axes_from_info(info):
    if info is None:
        return None
    _, bd, out_shape = info
    return set(range(len(out_shape))) - set(bd)


def _gather_mul_factors(var, def_map):
    """Flatten a nested mul tree into a list of leaf-factor vars."""
    if not isinstance(var, jcore.Var):
        return [var]
    defn = def_map.get(var)
    if defn is None or defn.primitive is not lax.mul_p:
        return [var]
    return _gather_mul_factors(defn.invars[0], def_map) + _gather_mul_factors(defn.invars[1], def_map)


class _Builder:
    def __init__(self):
        self.new_eqns: list[jcore.JaxprEqn] = []
        self._counter = 1000000  # avoid colliding with existing var ids
        self.matmul_count = 0

    def new_var(self, aval) -> jcore.Var:
        self._counter += 1
        return jcore.Var(aval)

    def emit(self, primitive, invars, outvar, params, effects=None):
        eqn = jcore.new_jaxpr_eqn(
            invars=list(invars), outvars=[outvar],
            primitive=primitive, params=params,
            effects=set() if effects is None else effects,
        )
        self.new_eqns.append(eqn)
        return outvar


def _emit_bid(operand_var, target_shape, bd, builder):
    out = builder.new_var(jax.core.ShapedArray(target_shape, operand_var.aval.dtype))
    builder.emit(
        lax.broadcast_in_dim_p, [operand_var], out,
        {'shape': tuple(target_shape), 'broadcast_dimensions': tuple(bd), 'sharding': None},
    )
    return out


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
    # `add_any` for non-shape-checking adds (matches jax's accumulator).
    prim = _add_any_p if _add_any_p is not None else lax.add_p
    out = builder.new_var(a.aval)
    builder.emit(prim, [a, b], out, {})
    return out


def _emit_mul(a, b, builder, out_aval=None):
    """Emit `mul(a, b)`. If `out_aval` is None, computes broadcast shape."""
    if out_aval is None:
        import jax.numpy as _jnp
        out_shape = tuple(_jnp.broadcast_shapes(a.aval.shape, b.aval.shape))
        out_aval = jax.core.ShapedArray(out_shape, a.aval.dtype)
    out = builder.new_var(out_aval)
    builder.emit(lax.mul_p, [a, b], out, {})
    return out


def _emit_squeeze_axis(f, axis_in_factor, def_map, builder):
    """Remove the size-1 axis at position `axis_in_factor` from `f`. If `f`
    is a bid output that ADDED this axis (stride-0 via bid), return the
    pre-bid operand directly to dodge a squeeze on a full-size value the
    walker's bid-suppression may have collapsed."""
    info = _bid_info(f, def_map)
    if info is not None:
        _, bd, _ = info
        if axis_in_factor not in bd:
            # The bid added this axis — use the pre-bid operand directly.
            return info[0]
    # Either not a bid output, or the bid carried this axis from the
    # pre-bid operand. Reshape (works whether axis is size 1 or
    # bid-suppression has already removed it).
    f_shape = f.aval.shape
    new_shape = f_shape[:axis_in_factor] + f_shape[axis_in_factor + 1:]
    out = builder.new_var(jax.core.ShapedArray(new_shape, f.aval.dtype))
    builder.emit(
        lax.reshape_p, [f], out,
        {'new_sizes': tuple(new_shape), 'dimensions': None, 'sharding': None},
    )
    return out


def _value_stride0_in_mul(factor_var, mul_ndim, def_map):
    """Stride-0 axes for the factor in the mul output frame, treating both:
    - implicit broadcast (factor shape size 1, or ndim < mul ndim), AND
    - bid-added axes (factor came from broadcast_in_dim whose bd doesn't
      cover this axis).
    """
    f_shape = factor_var.aval.shape
    offset = mul_ndim - len(f_shape)
    info = _bid_info(factor_var, def_map)
    bid_bd = None if info is None else set(info[1])
    result = set()
    for i in range(mul_ndim):
        if i < offset:
            result.add(i)  # factor doesn't have this axis at all
            continue
        i_in_factor = i - offset
        if f_shape[i_in_factor] == 1:
            result.add(i)
            continue
        if bid_bd is not None and i_in_factor not in bid_bd:
            result.add(i)
    return result


def _try_dot_two_factors(a_factor_var, b_factor_var, axis, mul_shape, def_map, builder, out_aval):
    """If `a_factor` and `b_factor` are bids forming a matmul over `axis` of
    `mul_shape`, emit dot_general and return the result var. Otherwise None.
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

    # Find the reduce axis in each pre-bid operand's frame.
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

    # Determine the mul-axis order of contributions from a and b. The
    # original reduce_sum's output has non-reduce axes in increasing mul
    # order; dot_general's output is (lhs non-contracting, rhs
    # non-contracting). We may need to swap operands and/or transpose
    # the dot's output to match the original axis order.
    a_contribs = [ax for ax in a_bd if ax != a_axis_in_factor]  # mul axes from a (sorted)
    b_contribs = [ax for ax in b_bd if ax != b_axis_in_factor]
    desired_mul_axes = sorted(non_reduce)  # what the original reduce_sum produces
    # dot_general(a, b) output mul-axes are `a_contribs + b_contribs`.
    # dot_general(b, a) would be `b_contribs + a_contribs`.
    # Pick whichever ordering equals desired, or fall back to transpose.
    dot_axes_ab = a_contribs + b_contribs
    dot_axes_ba = b_contribs + a_contribs
    if dot_axes_ab == desired_mul_axes:
        lhs_op, rhs_op = a_op, b_op
        lhs_red, rhs_red = a_red_in_op, b_red_in_op
        perm = None
    elif dot_axes_ba == desired_mul_axes:
        lhs_op, rhs_op = b_op, a_op
        lhs_red, rhs_red = b_red_in_op, a_red_in_op
        perm = None
    else:
        # General case: emit dot in (a, b) order, then transpose to match.
        lhs_op, rhs_op = a_op, b_op
        lhs_red, rhs_red = a_red_in_op, b_red_in_op
        # The dot produces axes in dot_axes_ab order. We need
        # desired_mul_axes order. Build the permutation.
        perm = tuple(dot_axes_ab.index(m) for m in desired_mul_axes)

    lhs_non_c = [i for i in range(lhs_op.aval.ndim) if i != lhs_red]
    rhs_non_c = [i for i in range(rhs_op.aval.ndim) if i != rhs_red]
    dot_out_shape = (tuple(lhs_op.aval.shape[i] for i in lhs_non_c)
                     + tuple(rhs_op.aval.shape[i] for i in rhs_non_c))
    if perm is not None:
        permuted_shape = tuple(dot_out_shape[p] for p in perm)
        if tuple(permuted_shape) != tuple(out_aval.shape):
            return None
    else:
        if tuple(dot_out_shape) != tuple(out_aval.shape):
            return None

    dot_aval = jax.core.ShapedArray(dot_out_shape, out_aval.dtype)
    dot_out = builder.new_var(dot_aval)
    builder.emit(
        lax.dot_general_p, [lhs_op, rhs_op], dot_out,
        {'dimension_numbers': (((lhs_red,), (rhs_red,)), ((), ())),
         'precision': None,
         'preferred_element_type': out_aval.dtype,
         'out_sharding': None},
    )
    builder.matmul_count += 1
    if perm is None:
        return dot_out
    # Apply transpose to reorder dot output axes to match desired.
    transposed = builder.new_var(out_aval)
    builder.emit(
        lax.transpose_p, [dot_out], transposed,
        {'permutation': perm},
    )
    return transposed


def _reduce_var(var, axis: int, out_aval, def_map, builder):
    """Emit ops that compute `reduce_sum(var, axis)`. Always returns a var
    whose shape is `var.aval.shape` with `axis` removed (which equals the
    requested `out_aval.shape`). Increments `builder.matmul_count` for
    every `dot_general` emitted along the way.

    NOTE: `out_aval.shape` must equal `var.aval.shape` with axis dropped.
    Callers recursing into sub-expressions must build a fresh `out_aval`
    matching the sub-expression's shape (not the outer reduce's).
    """
    if not isinstance(var, jcore.Var):
        return _emit_reduce_sum(var, axis, out_aval, builder)
    defn = def_map.get(var)
    if defn is None:
        # invar / constvar — emit a plain reduce_sum
        return _emit_reduce_sum(var, axis, out_aval, builder)

    p = defn.primitive
    if p is lax.neg_p:
        # neg preserves shape: recurse with same out_aval.
        inner = _reduce_var(defn.invars[0], axis, out_aval, def_map, builder)
        return _emit_neg(inner, builder)

    if p is _add_any_p or p is lax.add_p:
        # add_any/add preserves shape: both operands have same shape as
        # the result. recurse with same out_aval.
        a = _reduce_var(defn.invars[0], axis, out_aval, def_map, builder)
        b = _reduce_var(defn.invars[1], axis, out_aval, def_map, builder)
        return _emit_add(a, b, builder)

    if p is lax.mul_p:
        factors = _gather_mul_factors(var, def_map)
        mul_shape = var.aval.shape  # pyrefly: ignore [missing-attribute]
        mul_ndim = len(mul_shape)
        # Partition factors: a factor is "stride-0 on `axis` of the mul output"
        # if its shape has size 1 at the axis position (i.e. broadcast across
        # that axis to fill the mul output). When that holds, the factor
        # contributes a constant value across the reduction and can be
        # pulled outside the reduce_sum.
        stride0_factors = []
        m_dep_factors = []
        for f in factors:
            if not isinstance(f, jcore.Var):
                m_dep_factors.append(f)
                continue
            # Use the combined stride-0 check (size-1 OR bid-added axis).
            f_s0 = _value_stride0_in_mul(f, mul_ndim, def_map)
            if axis in f_s0:
                stride0_factors.append(f)
            else:
                m_dep_factors.append(f)

        # Detect a matmul among m_dep_factors: try each pair.
        dot_var = None
        leftover = []
        if len(m_dep_factors) >= 2:
            # Try each pair (i, j). For DMN's typical depth this is <= 4 factors.
            for i in range(len(m_dep_factors)):
                if dot_var is not None:
                    break
                for j in range(i + 1, len(m_dep_factors)):
                    # The dot output shape = mul_shape with axis dropped.
                    dot_out_aval = jax.core.ShapedArray(
                        mul_shape[:axis] + mul_shape[axis + 1:], out_aval.dtype)
                    candidate = _try_dot_two_factors(
                        m_dep_factors[i], m_dep_factors[j], axis, mul_shape,
                        def_map, builder, dot_out_aval)
                    if candidate is not None:
                        dot_var = candidate
                        leftover = (m_dep_factors[:i] + m_dep_factors[i+1:j]
                                    + m_dep_factors[j+1:])
                        break

        if dot_var is None:
            # No matmul at this level. If there's exactly one m_dep factor
            # and at least one stride-0 factor to pull out, recurse on the
            # m_dep factor (which may have nested matmul-able structure).
            if len(m_dep_factors) == 1 and stride0_factors:
                # Recurse on the m-dep factor; its post-reduce shape is
                # the factor's shape with `axis` dropped — NOT the
                # outer reduce's out_aval (which equals mul_shape minus
                # axis, possibly broader after broadcast).
                m_dep_var = m_dep_factors[0]
                inner_shape = (m_dep_var.aval.shape[:axis]
                               + m_dep_var.aval.shape[axis + 1:])
                inner_aval = jax.core.ShapedArray(inner_shape, out_aval.dtype)
                inner = _reduce_var(m_dep_var, axis, inner_aval, def_map, builder)
                result = inner
                for f in stride0_factors:
                    f_shape = f.aval.shape
                    offset = mul_ndim - len(f_shape)
                    axis_in_factor = axis - offset
                    if axis_in_factor < 0:
                        squeezed = f
                    else:
                        squeezed = _emit_squeeze_axis(f, axis_in_factor, def_map, builder)
                    result = _emit_mul(squeezed, result, builder)
                return result
            # Otherwise, emit a plain reduce_sum on the full mul.
            return _emit_reduce_sum(var, axis, out_aval, builder)

        # We found a matmul. Multiply by the squeezed stride-0 factors
        # (which factor out of the reduce). Any leftover m-dependent
        # factors prevent the rewrite (would be unsound — the dot consumed
        # two factors but the third is still m-dependent inside the sum).
        if leftover:
            return _emit_reduce_sum(var, axis, out_aval, builder)
        result = dot_var
        for f in stride0_factors:
            f_shape = f.aval.shape
            offset = mul_ndim - len(f_shape)
            axis_in_factor = axis - offset
            if axis_in_factor < 0:
                squeezed = f
            else:
                squeezed = _emit_squeeze_axis(f, axis_in_factor, def_map, builder)
            result = _emit_mul(squeezed, result, builder)
        return result

    # Fallback: emit a plain reduce_sum.
    return _emit_reduce_sum(var, axis, out_aval, builder)


def _process_reduce(reduce_eqn, def_map, builder):
    axes = reduce_eqn.params['axes']
    if len(axes) != 1:
        return None
    axis = int(axes[0])
    in_var = reduce_eqn.invars[0]
    # Save current state — we'll discard if no matmul is found.
    saved_eqns = list(builder.new_eqns)
    saved_count = builder.matmul_count
    result = _reduce_var(in_var, axis, reduce_eqn.outvars[0].aval, def_map, builder)
    if builder.matmul_count == saved_count:
        # No matmul emitted — discard the rewrite.
        builder.new_eqns = saved_eqns
        return None
    return result


def _rewrite_div_to_mul_reciprocal(jaxpr: jcore.Jaxpr) -> jcore.Jaxpr:
    """Pre-rewrite: replace each `div(a, b)` eqn with `mul(a, reciprocal(b))`.

    Algebraic identity, no numeric change beyond fp associativity. Done as
    a separate pre-pass before `rewrite_matmul_patterns` so the matmul
    detector only has to know about `mul` (not `div`).

    When `b` is itself a `broadcast_in_dim` output, the reciprocal is
    pushed inside the bid: `reciprocal(bid(b_op)) → bid(reciprocal(b_op))`.
    This preserves the bid structure that the matmul detector relies on:
    `mul(bid_K(X), bid_V(reciprocal(cq_op)))` is a clean matmul pattern,
    whereas `mul(bid_K(X), reciprocal(bid_V(cq)))` is not (the reciprocal
    breaks the direct bid info).
    """
    def_map = _build_def_map(jaxpr)
    new_eqns: list[jcore.JaxprEqn] = []
    for eqn in jaxpr.eqns:
        if eqn.primitive is not lax.div_p:
            new_eqns.append(eqn)
            continue
        a, b = eqn.invars
        # Determine where to compute the reciprocal: inside the bid if `b`
        # is a bid output (so the matmul detector sees a bid output as
        # the rhs factor), otherwise directly on `b`.
        b_info = _bid_info(b, def_map) if isinstance(b, jcore.Var) else None
        if b_info is not None:
            b_op, b_bd, b_out_shape = b_info
            recip_op_var = jcore.Var(b_op.aval)
            new_eqns.append(jcore.new_jaxpr_eqn(
                invars=[b_op], outvars=[recip_op_var],
                primitive=lax.integer_pow_p,
                params={'y': -1}, effects=set(),
            ))
            new_b_var = jcore.Var(eqn.invars[1].aval)
            new_eqns.append(jcore.new_jaxpr_eqn(
                invars=[recip_op_var], outvars=[new_b_var],
                primitive=lax.broadcast_in_dim_p,
                params={'shape': tuple(b_out_shape),
                        'broadcast_dimensions': tuple(b_bd),
                        'sharding': None},
                effects=set(),
            ))
        else:
            new_b_var = jcore.Var(eqn.invars[1].aval)
            new_eqns.append(jcore.new_jaxpr_eqn(
                invars=[b], outvars=[new_b_var],
                primitive=lax.integer_pow_p,
                params={'y': -1}, effects=set(),
            ))
        # Replace the div with a mul on (a, reciprocal_b).
        new_eqns.append(jcore.new_jaxpr_eqn(
            invars=[a, new_b_var], outvars=eqn.outvars,
            primitive=lax.mul_p, params={}, effects=set(),
        ))
    return jaxpr.replace(eqns=new_eqns)


def rewrite_matmul_patterns(jaxpr: jcore.Jaxpr) -> jcore.Jaxpr:
    """Pre-walk: rewrite reduce_sum chains that contain matmul-able sub-expressions
    to use dot_general for those parts."""
    # First rewrite div → mul(reciprocal) so the matmul detector handles them.
    jaxpr = _rewrite_div_to_mul_reciprocal(jaxpr)
    def_map = _build_def_map(jaxpr)
    builder = _Builder()
    remap: dict[jcore.Var, jcore.Var] = {}
    final_eqns: list[jcore.JaxprEqn] = []

    for eqn in jaxpr.eqns:
        if eqn.primitive is not lax.reduce_sum_p:
            final_eqns.append(eqn)
            continue
        # Process this reduce_sum: builder.new_eqns accumulates new eqns we
        # need to emit BEFORE this point.
        builder.new_eqns = []
        replacement = _process_reduce(eqn, def_map, builder)
        if replacement is None:
            # No rewrite — keep original
            final_eqns.append(eqn)
        else:
            # Splice in the new eqns followed by the rewrite result
            final_eqns.extend(builder.new_eqns)
            remap[eqn.outvars[0]] = replacement

    if not remap:
        return jaxpr

    # Substitute remap'd vars in downstream invars and final outvars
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
    return jaxpr.replace(eqns=rewritten_eqns, outvars=new_outvars)
