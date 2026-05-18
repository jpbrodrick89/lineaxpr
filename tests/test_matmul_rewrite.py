"""Focused unit tests for `lineaxpr._rules.matmul_rewrite`.

Covers:
- Basic matmul emission patterns.
- Partial rewrite (one matmul term + one non-matmul term → 1 dot + 1 reduce).
- Double rewrite (two matmul terms → 2 dots + 0 reduces).
- Selective `div` rewriting (only rewrite the divs participating in matmuls).
- Numeric equivalence vs the un-rewritten jaxpr on a few realistic shapes.

These tests build small jaxprs via `jax.make_jaxpr` of hand-written linear
functions (mimicking the linearize-grad output shape), run the rewriter,
and assert both (a) the structural count of `dot_general` / `reduce_sum`
ops in the output and (b) numeric equivalence with the original jaxpr.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend import core as jcore

from lineaxpr._rules.matmul_rewrite import rewrite_matmul_patterns


def _count_ops(jaxpr: jcore.Jaxpr) -> dict[str, int]:
    counts = {}
    for eqn in jaxpr.eqns:
        name = eqn.primitive.name
        counts[name] = counts.get(name, 0) + 1
    return counts


def _eval(jaxpr: jcore.Jaxpr, consts, *args):
    return jax.core.eval_jaxpr(jaxpr, consts, *args)


def _assert_numeric_equiv(orig_jaxpr, new_jaxpr, consts, *args, tol=1e-12):
    orig_out = _eval(orig_jaxpr, consts, *args)
    new_out = _eval(new_jaxpr, consts, *args)
    assert len(orig_out) == len(new_out)
    for o, n in zip(orig_out, new_out):
        err = float(jnp.max(jnp.abs(o - n)))
        rel = err / float(jnp.max(jnp.abs(o)) + 1e-30)
        assert rel < tol, f"rel_err={rel:.2e} > {tol}: orig={o}, new={n}"


# ---------------------------------------------------------------------------
# Basic patterns
# ---------------------------------------------------------------------------


def test_basic_dot_emission():
    """reduce_sum(mul(bid(A), bid(B))) → dot_general(A, B)."""
    V, m, K = 5, 7, 4

    def f(A, B):
        # bid A:(V, m) → (V, m, K) and B:(m, K) → (1, m, K), then mul + reduce_sum over m.
        a_bid = jnp.broadcast_to(A[:, :, None], (V, m, K))
        b_bid = jnp.broadcast_to(B[None, :, :], (1, m, K))
        return jnp.sum(a_bid * b_bid, axis=1)

    A = jnp.asarray(np.random.randn(V, m))
    B = jnp.asarray(np.random.randn(m, K))
    cj = jax.make_jaxpr(f)(A, B)
    new_jaxpr = rewrite_matmul_patterns(cj.jaxpr)

    counts = _count_ops(new_jaxpr)
    assert counts.get('dot_general', 0) == 1, f"expected 1 dot, got {counts}"
    assert counts.get('reduce_sum', 0) == 0, f"expected 0 reduce_sum, got {counts}"
    _assert_numeric_equiv(cj.jaxpr, new_jaxpr, cj.consts, A, B)


def test_distribute_neg():
    """reduce_sum(neg(mul(bid_a, bid_b))) → neg(dot_general(a, b))."""
    V, m, K = 5, 7, 4

    def f(A, B):
        a_bid = jnp.broadcast_to(A[:, :, None], (V, m, K))
        b_bid = jnp.broadcast_to(B[None, :, :], (1, m, K))
        return jnp.sum(-(a_bid * b_bid), axis=1)

    A = jnp.asarray(np.random.randn(V, m))
    B = jnp.asarray(np.random.randn(m, K))
    cj = jax.make_jaxpr(f)(A, B)
    new_jaxpr = rewrite_matmul_patterns(cj.jaxpr)

    counts = _count_ops(new_jaxpr)
    assert counts.get('dot_general', 0) == 1
    assert counts.get('reduce_sum', 0) == 0
    _assert_numeric_equiv(cj.jaxpr, new_jaxpr, cj.consts, A, B)


# ---------------------------------------------------------------------------
# Partial rewrite — one matmul + one non-matmul term
# ---------------------------------------------------------------------------


def test_partial_rewrite_one_dot_one_reduce_sum():
    """reduce_sum(a + bid(b)*bid(c) + d) →
       dot_general(b, c) + reduce_sum(a + d)

    Expect: 1 dot, 1 reduce_sum, several adds.
    """
    V, m, K = 5, 7, 4

    def f(A, b, c, d):
        a_term = A  # shape (V, m, K), no matmul potential
        b_bid = jnp.broadcast_to(b[:, :, None], (V, m, K))
        c_bid = jnp.broadcast_to(c[None, :, :], (1, m, K))
        d_term = d  # shape (V, m, K), no matmul potential
        return jnp.sum(a_term + b_bid * c_bid + d_term, axis=1)

    A_val = jnp.asarray(np.random.randn(V, m, K))
    b_val = jnp.asarray(np.random.randn(V, m))
    c_val = jnp.asarray(np.random.randn(m, K))
    d_val = jnp.asarray(np.random.randn(V, m, K))
    cj = jax.make_jaxpr(f)(A_val, b_val, c_val, d_val)
    new_jaxpr = rewrite_matmul_patterns(cj.jaxpr)

    counts = _count_ops(new_jaxpr)
    # One matmul extracted, one reduce_sum for the merged (a + d) residual.
    assert counts.get('dot_general', 0) == 1, f"expected 1 dot, got {counts}"
    assert counts.get('reduce_sum', 0) == 1, f"expected 1 reduce_sum, got {counts}"
    _assert_numeric_equiv(cj.jaxpr, new_jaxpr, cj.consts,
                          A_val, b_val, c_val, d_val, tol=1e-6)


# ---------------------------------------------------------------------------
# Double rewrite — two independent matmul terms
# ---------------------------------------------------------------------------


def test_double_rewrite_two_dots():
    """reduce_sum(bid(a)*bid(b) + bid(c)*bid(d)) → dot(a, b) + dot(c, d)

    Expect: 2 dots, 0 reduce_sums.
    """
    V, m, K = 5, 7, 4

    def f(a, b, c, d):
        ab = (jnp.broadcast_to(a[:, :, None], (V, m, K))
              * jnp.broadcast_to(b[None, :, :], (1, m, K)))
        cd = (jnp.broadcast_to(c[:, :, None], (V, m, K))
              * jnp.broadcast_to(d[None, :, :], (1, m, K)))
        return jnp.sum(ab + cd, axis=1)

    a_val = jnp.asarray(np.random.randn(V, m))
    b_val = jnp.asarray(np.random.randn(m, K))
    c_val = jnp.asarray(np.random.randn(V, m))
    d_val = jnp.asarray(np.random.randn(m, K))
    cj = jax.make_jaxpr(f)(a_val, b_val, c_val, d_val)
    new_jaxpr = rewrite_matmul_patterns(cj.jaxpr)

    counts = _count_ops(new_jaxpr)
    assert counts.get('dot_general', 0) == 2, f"expected 2 dots, got {counts}"
    assert counts.get('reduce_sum', 0) == 0, f"expected 0 reduce_sums, got {counts}"
    _assert_numeric_equiv(cj.jaxpr, new_jaxpr, cj.consts,
                          a_val, b_val, c_val, d_val, tol=1e-6)


# ---------------------------------------------------------------------------
# Selective div rewriting
# ---------------------------------------------------------------------------


def test_div_without_bids_unchanged():
    """reduce_sum(a / b) with no bids on either operand → no rewrite,
    div primitive stays."""
    m, K = 7, 4

    def f(a, b):
        return jnp.sum(a / b, axis=0)

    a = jnp.asarray(np.random.randn(m, K))
    b = jnp.asarray(np.random.randn(m, K))
    cj = jax.make_jaxpr(f)(a, b)
    new_jaxpr = rewrite_matmul_patterns(cj.jaxpr)

    orig_counts = _count_ops(cj.jaxpr)
    new_counts = _count_ops(new_jaxpr)
    # No matmul should be found — rewriter discards its changes.
    assert new_counts.get('dot_general', 0) == orig_counts.get('dot_general', 0)
    assert new_counts.get('reduce_sum', 0) == orig_counts.get('reduce_sum', 0)
    # `div` should remain — the rewriter only converts divs that participate
    # in matmuls. (If we ever change behaviour, the corresponding test
    # case below covers the rewritten path.)
    assert new_counts.get('div', 0) == orig_counts.get('div', 0)
    _assert_numeric_equiv(cj.jaxpr, new_jaxpr, cj.consts, a, b)


def test_div_with_two_bids_rewrites():
    """reduce_sum(bid(c) / bid(d)) → dot(c, 1/d)

    Expect: 1 dot, 1 integer_pow[-1] (reciprocal), 0 reduce_sums, 0 divs.
    """
    V, m, K = 5, 7, 4

    def f(c, d):
        c_bid = jnp.broadcast_to(c[:, :, None], (V, m, K))
        d_bid = jnp.broadcast_to(d[None, :, :], (1, m, K))
        return jnp.sum(c_bid / d_bid, axis=1)

    c = jnp.asarray(np.random.randn(V, m))
    d = jnp.asarray(np.random.randn(m, K)) + 1.5  # avoid zeros
    cj = jax.make_jaxpr(f)(c, d)
    new_jaxpr = rewrite_matmul_patterns(cj.jaxpr)

    counts = _count_ops(new_jaxpr)
    assert counts.get('dot_general', 0) == 1, f"expected 1 dot, got {counts}"
    assert counts.get('reduce_sum', 0) == 0, f"expected 0 reduce_sums, got {counts}"
    assert counts.get('div', 0) == 0, f"expected 0 divs, got {counts}"
    assert counts.get('integer_pow', 0) >= 1, \
        f"expected reciprocal (integer_pow), got {counts}"
    _assert_numeric_equiv(cj.jaxpr, new_jaxpr, cj.consts, c, d, tol=1e-6)


def test_div_inside_bid_left_alone():
    """reduce_sum(bid(b) * bid(c/d)) → dot(b, c/d)

    The inner div(c, d) is stopped at — it's just the pre-bid operand of
    the second bid factor. The matmul detector uses `c/d` directly as the
    rhs operand of dot_general.
    """
    V, m, K = 5, 7, 4

    def f(b, c, d):
        # c/d done BEFORE bid (pre-bid divs are leaves)
        cd = c / d  # shape (m, K)
        b_bid = jnp.broadcast_to(b[:, :, None], (V, m, K))
        cd_bid = jnp.broadcast_to(cd[None, :, :], (1, m, K))
        return jnp.sum(b_bid * cd_bid, axis=1)

    b = jnp.asarray(np.random.randn(V, m))
    c = jnp.asarray(np.random.randn(m, K))
    d = jnp.asarray(np.random.randn(m, K)) + 1.5
    cj = jax.make_jaxpr(f)(b, c, d)
    new_jaxpr = rewrite_matmul_patterns(cj.jaxpr)

    counts = _count_ops(new_jaxpr)
    assert counts.get('dot_general', 0) == 1, f"expected 1 dot, got {counts}"
    assert counts.get('reduce_sum', 0) == 0, f"expected 0 reduce_sums, got {counts}"
    # The c/d div should still be present — it's a leaf, not the div
    # the rewriter targets. Specifically the rewriter doesn't touch it.
    assert counts.get('div', 0) == 1, f"c/d div should remain, got {counts}"
    _assert_numeric_equiv(cj.jaxpr, new_jaxpr, cj.consts, b, c, d, tol=1e-6)


def test_mixed_div_some_rewritten():
    """reduce_sum(a/b + bid(c)/bid(d)) → reduce_sum(a/b) + dot(c, 1/d)

    Selective: the non-bid div stays in a regular reduce_sum, the bid'd
    div becomes a dot_general.
    """
    V, m, K = 5, 7, 4

    def f(a, b, c, d):
        # First term: a/b (no bids, full shape) — stays as a div.
        # Second term: bid(c) / bid(d) — div'd bids → dot.
        c_bid = jnp.broadcast_to(c[:, :, None], (V, m, K))
        d_bid = jnp.broadcast_to(d[None, :, :], (1, m, K))
        return jnp.sum(a / b + c_bid / d_bid, axis=1)

    a = jnp.asarray(np.random.randn(V, m, K))
    b = jnp.asarray(np.random.randn(V, m, K)) + 1.5
    c = jnp.asarray(np.random.randn(V, m))
    d = jnp.asarray(np.random.randn(m, K)) + 1.5
    cj = jax.make_jaxpr(f)(a, b, c, d)
    new_jaxpr = rewrite_matmul_patterns(cj.jaxpr)

    counts = _count_ops(new_jaxpr)
    assert counts.get('dot_general', 0) == 1, f"expected 1 dot, got {counts}"
    assert counts.get('reduce_sum', 0) == 1, f"expected 1 reduce_sum, got {counts}"
    # The non-bid div should remain in the residual.
    assert counts.get('div', 0) == 1, f"a/b div should remain, got {counts}"
    _assert_numeric_equiv(cj.jaxpr, new_jaxpr, cj.consts, a, b, c, d, tol=1e-6)


# ---------------------------------------------------------------------------
# Negative guard: no rewrite when no matmul pattern is present
# ---------------------------------------------------------------------------


def test_no_rewrite_when_no_matmul_pattern():
    """reduce_sum(mul(a, b)) where neither operand is a bid → no rewrite."""
    m, K = 7, 4

    def f(a, b):
        return jnp.sum(a * b, axis=0)  # shape (m, K) * (m, K) → reduce m

    a = jnp.asarray(np.random.randn(m, K))
    b = jnp.asarray(np.random.randn(m, K))
    cj = jax.make_jaxpr(f)(a, b)
    new_jaxpr = rewrite_matmul_patterns(cj.jaxpr)

    orig_counts = _count_ops(cj.jaxpr)
    new_counts = _count_ops(new_jaxpr)
    assert new_counts.get('dot_general', 0) == orig_counts.get('dot_general', 0)
    assert new_counts.get('reduce_sum', 0) == orig_counts.get('reduce_sum', 0)
    _assert_numeric_equiv(cj.jaxpr, new_jaxpr, cj.consts, a, b)


def test_no_rewrite_when_only_stride0_factors():
    """A mul of only stride-0 factors has no m_dep pair to matmul — no rewrite."""
    V, m, K = 5, 7, 4

    def f(a, b):
        # Both stride-0 on the reduce axis m (size 1 at axis 1).
        a_bid = jnp.broadcast_to(a[:, None, :], (V, m, K))  # m comes from broadcast
        b_bid = jnp.broadcast_to(b[None, None, :], (V, m, K))
        return jnp.sum(a_bid * b_bid, axis=1)

    a = jnp.asarray(np.random.randn(V, K))
    b = jnp.asarray(np.random.randn(K,))
    cj = jax.make_jaxpr(f)(a, b)
    new_jaxpr = rewrite_matmul_patterns(cj.jaxpr)

    counts = _count_ops(new_jaxpr)
    assert counts.get('dot_general', 0) == 0
    _assert_numeric_equiv(cj.jaxpr, new_jaxpr, cj.consts, a, b)


# ---------------------------------------------------------------------------
# Guard: swap-path covers the validated 3-axis-mul cases (no transposes)
# ---------------------------------------------------------------------------


def test_swap_path_no_transpose_emitted():
    """For 3-axis-mul cases (the ones our validation covers), the rewriter
    picks operand order via swap rather than emitting a real transpose."""
    V, m, K = 5, 7, 4

    # Pattern where a contributes mul axis 1 and b contributes mul axis 0
    # (i.e. b's content is "left" of a's in mul output frame). Requires
    # the swap path to produce a correct dot.
    def f(a, b):
        # a: (V, m), bid_K to (V, m, K) → contributes mul axis 0 (V).
        # b: (K, m), bid_V to (V, m, K) → swap of mul axis 0 & 2.
        a_bid = jnp.broadcast_to(a[:, :, None], (V, m, K))
        b_bid = jnp.broadcast_to(b.T[None, :, :], (1, m, K))  # broadcast (m, K) to (1, m, K)
        return jnp.sum(a_bid * b_bid, axis=1)

    a = jnp.asarray(np.random.randn(V, m))
    b = jnp.asarray(np.random.randn(K, m))
    cj = jax.make_jaxpr(f)(a, b)
    new_jaxpr = rewrite_matmul_patterns(cj.jaxpr)

    counts = _count_ops(new_jaxpr)
    # Must emit a dot for the matmul.
    assert counts.get('dot_general', 0) == 1
    # NO real transpose primitive emitted in the rewrite — the swap path
    # handles 3-axis-mul cases without needing one.
    # (The original jaxpr may have its own transpose ops; we just check
    # that we didn't ADD any beyond what was there.)
    orig_transposes = _count_ops(cj.jaxpr).get('transpose', 0)
    new_transposes = counts.get('transpose', 0)
    assert new_transposes <= orig_transposes, \
        f"rewriter emitted extra transpose(s): orig={orig_transposes}, new={new_transposes}"
    _assert_numeric_equiv(cj.jaxpr, new_jaxpr, cj.consts, a, b, tol=1e-6)
