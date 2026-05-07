"""Transform-level tests for `lineaxpr.sparsify`.

Unlike `test_materialize.py` (hand-rolled problems via the jax-like
public API), these tests exercise the primitive transform — custom
seeds, const-prop folding, nested jit, missing-primitive error format,
and multi-output error handling.

`sparsify` IS the thing under test here, so direct calls are correct;
higher-level tests should prefer `lineaxpr.jacfwd` / `hessian` / etc.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lineaxpr import (
    ConstantDiagonal,
    Diagonal,
    Identity,
    materialize_rules,
    sparsify,
)

def _to_dense(op):
    """Convert sparsify result to ndarray; handles plain arrays too."""
    return op.todense() if hasattr(op, "todense") else op



# ----------------------- identity seed vs reference ----------------------


@pytest.mark.parametrize("n", [4, 17, 64])
def test_identity_seed_matches_vmap_eye(n):
    def lin(x):
        return 2.0 * x + jnp.pad(x[:-1], (1, 0))

    seed = Identity(n, dtype=jnp.float64)
    # Phase B: sparsify matches dense vmap. Use (in=-1, out=-1) for
    # both — walker convention has in_axis at -1.
    linop = sparsify(jax.vmap(lin, in_axes=-1, out_axes=-1))(seed)
    ours = _to_dense(linop)
    ref = jax.vmap(lin, in_axes=-1, out_axes=-1)(jnp.eye(n))
    np.testing.assert_allclose(np.asarray(ours), np.asarray(ref), atol=1e-12)


# ----------------------- custom seeds ------------------------------------


def test_constant_diagonal_seed_scales_output():
    """Seeding with ConstantDiagonal(n, k) should produce k × output."""
    n = 8

    def lin(x):
        return 3.0 * x

    out_identity = _to_dense(sparsify(jax.vmap(lin, in_axes=-1, out_axes=-1))(Identity(n, dtype=jnp.float64)))
    out_scaled = _to_dense(sparsify(jax.vmap(lin, in_axes=-1, out_axes=-1))(ConstantDiagonal(n, data=2.0)))
    np.testing.assert_allclose(
        np.asarray(out_scaled), 2.0 * np.asarray(out_identity), atol=1e-12
    )


def test_diagonal_seed_scales_per_column():
    """Seeding with Diagonal(v) should produce output @ diag(v) = cols scaled."""
    n = 6
    v = jnp.asarray([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

    def lin(x):
        return jnp.cumsum(x)

    out_identity = _to_dense(sparsify(jax.vmap(lin, in_axes=-1, out_axes=-1))(Identity(n, dtype=jnp.float64)))
    out_diag = _to_dense(sparsify(jax.vmap(lin, in_axes=-1, out_axes=-1))(Diagonal(v)))
    # sparsify(lin)(Diagonal(v)) computes lin as applied to diag(v)'s columns:
    # column i of output is lin(v[i] * e_i) = v[i] * lin(e_i). So the
    # result is out_identity with each column j scaled by v[j].
    expected = np.asarray(out_identity) * np.asarray(v)[None, :]
    np.testing.assert_allclose(np.asarray(out_diag), expected, atol=1e-12)


# ----------------------- constant propagation ----------------------------


def test_constant_hessian_folds_to_literal():
    """For a constant-H problem (pure quadratic), the walk's const-prop
    path should produce a trace-time literal. Verify by tracing under jit
    and checking the output is returned (same values, same compile-time
    constant shape)."""
    rng = np.random.default_rng(0)
    A = rng.standard_normal((12, 12))
    A = A @ A.T  # symmetric constant

    def f(x):
        return 0.5 * x @ jnp.asarray(A) @ x

    @jax.jit
    def extract(y):
        _, hvp = jax.linearize(jax.grad(f), y)
        return _to_dense(sparsify(jax.vmap(hvp, in_axes=-1, out_axes=-1))(Identity(y.size, dtype=y.dtype)))

    y0 = jnp.zeros(12)
    H = extract(y0)
    np.testing.assert_allclose(np.asarray(H), A, atol=1e-10)


# ----------------------- nested jit --------------------------------------


def test_nested_jit_inside_linear_fn():
    """The linear fn body contains a nested @jax.jit — walker's _jit_rule
    should recurse into the inner jaxpr."""

    @jax.jit
    def scaled(x):
        return 2.5 * x

    def f(x):
        return 0.5 * jnp.sum(scaled(x) ** 2)

    y = jnp.zeros(20)
    _, hvp = jax.linearize(jax.grad(f), y)
    out = _to_dense(sparsify(jax.vmap(hvp, in_axes=-1, out_axes=-1))(Identity(20, dtype=y.dtype)))
    # Hessian is (2.5)^2 · I = 6.25 · I.
    np.testing.assert_allclose(np.asarray(out), 6.25 * np.eye(20), atol=1e-12)


# ----------------------- error messages ----------------------------------


def test_missing_primitive_error_format():
    """Missing-rule error should name the primitive and include the input
    LinOp forms so users can diagnose quickly."""
    # Trigger by temporarily removing a rule and invoking a fn that needs it.
    prim = None
    for p in materialize_rules:
        if p.name == "mul":
            prim = p
            break
    assert prim is not None, "could not find mul primitive in registry"

    saved = materialize_rules.pop(prim)
    try:
        with pytest.raises(NotImplementedError) as excinfo:
            sparsify(lambda x: 2.0 * x)(Identity(4, dtype=jnp.float64))
        msg = str(excinfo.value)
        assert "mul" in msg
        assert "ConstantDiagonal" in msg or "Identity" in msg or "forms" in msg
        assert "materialize_rules" in msg
    finally:
        materialize_rules[prim] = saved


# ----------------------- unsupported shape errors ------------------------


def test_multi_output_linear_fn_rejected():
    """Our walker seeds a single invar; multi-output linear fns are rejected."""
    def lin(x):
        return x, 2.0 * x

    with pytest.raises(NotImplementedError, match="multi-output"):
        sparsify(lin)(Identity(4, dtype=jnp.float64))


def test_seed_uses_shape_and_dtype():
    """_walk_with_seed reads seed.shape[-1] and seed.dtype, not primal_aval."""
    seed = Identity(4, dtype=jnp.float32)
    assert seed.shape[-1] == 4
    assert seed.dtype == jnp.float32
    # Verify sparsify actually uses these — result in_size matches.
    result = sparsify(lambda x: x)(seed)
    assert result.shape[-1] == 4


# ----------------------- shape-witness correctness -----------------------


def test_add_rule_absorbs_diagonal_into_ellpack():
    """Diagonal + BEllpack at matching square shape should stay BEllpack
    (promoted diagonals become an extra band), not fall through to BCOO."""
    from lineaxpr import BEllpack
    from lineaxpr._transform import _add_rule

    D = Diagonal(jnp.asarray([1.0, 2.0, 3.0]))
    E = BEllpack(0, 3, (np.array([1, 0, 2]),), jnp.asarray([5.0, 6.0, 7.0]), 3, 3)
    result = _add_rule([D, E], [True, True], n=3)
    assert isinstance(result, BEllpack), f"expected BEllpack, got {type(result)}"
    assert result.k == 2, f"expected k=2 (Diagonal + 1-band BEllpack), got k={result.k}"
    # Dense-equivalence check.
    expected = np.diag([1.0, 2.0, 3.0]) + np.asarray(E.todense())
    np.testing.assert_allclose(np.asarray(result.todense()), expected)


def test_add_rule_absorbs_constant_diagonal_into_ellpack():
    """ConstantDiagonal + Diagonal + BEllpack → BEllpack with CD and D bands
    merged (both carry `cols=arange(n)`) and E's two distinct bands preserved.
    The partial-match band dedup in `_add_rule` is a strict generalisation of
    the `same_cols` fast path — same dense output, fewer stored bands.

    Uses n=5 (not n=3) so the post-dedup `k=3 < in_size=5`, keeping the
    result as a structural BEllpack. At n=3 (k=in_size) the
    `_densify_if_wider_than_dense` helper would return dense — still
    correct but defeats this test's structural-emit verification.
    """
    from lineaxpr import BEllpack
    from lineaxpr._transform import _add_rule

    CD = ConstantDiagonal(5, 0.5)
    D = Diagonal(jnp.asarray([1.0, 2.0, 3.0, 4.0, 5.0]))
    E = BEllpack(0, 5,
                (np.array([1, 0, 2, 3, 4]), np.array([2, 2, 0, 1, 3])),
                jnp.asarray([[5.0, 50.0], [6.0, 60.0], [7.0, 70.0],
                             [8.0, 80.0], [9.0, 90.0]]),
                5, 5)
    # JAX add primitives are binary; chain two binary adds.
    intermediate = _add_rule([CD, D], [True, True], n=5)
    result = _add_rule([intermediate, E], [True, True], n=5)
    assert isinstance(result, BEllpack)
    # Dedup: CD and D both have cols=arange(5) → merge into 1 band with
    # values [1.5, 2.5, 3.5, 4.5, 5.5]. E's two cols are distinct → 2 bands.
    assert result.k == 3
    expected = (0.5 * np.eye(5)
                + np.diag([1.0, 2.0, 3.0, 4.0, 5.0])
                + np.asarray(E.todense()))
    np.testing.assert_allclose(np.asarray(result.todense()), expected)


# ----------------------- structural outer product -----------------------


def test_be_outer_product_vector_structural():
    """`_be_outer_product_vector(BE, M_free)` keeps the result a
    BEllpack whose old `out_size` becomes a new batch axis and whose
    new `out_size = M_free`. Per-(*new_batch) NSE is unchanged
    (`nrows * k`); sparsity ratio is preserved. Regression guard for
    the LUKSAN17LS-class second-`dot_general` densification.
    """
    from lineaxpr._linops import BEllpack
    from lineaxpr._rules.multilinear import _be_outer_product_vector

    # k=1 BE (Identity-like), no batch.
    be = BEllpack(
        start_row=0, end_row=4,
        in_cols=(np.arange(4),),
        data=jnp.arange(4.0) + 1,
        out_size=4, in_size=4,
        batch_shape=(),
        transposed=False,
    )
    M = jnp.array([10.0, 20.0, 30.0])
    out = _be_outer_product_vector(be, M)
    assert isinstance(out, BEllpack)
    assert out.out_size == 3                  # M_free becomes new out_size
    assert out.in_size == 4                   # in_size unchanged
    assert out.batch_shape == (4,)            # old out_size becomes batch axis
    assert out.k == 1                         # k unchanged → no NSE blow-up
    assert out.transposed is False
    # Per-(batch) NSE = nrows * k = 3 * 1 = 3; total NSE = 4 * 3 = 12.
    # Dense size = 4 * 3 * 4 = 48; sparsity ratio = 12/48 = 0.25 (matches
    # the 1/4 ratio of the original 4×4 Identity-like BE).

    # k=2 BE with batch — exercises the data[..., None, :] * M[:, None] branch.
    be2 = BEllpack(
        start_row=0, end_row=3,
        in_cols=(np.arange(3), np.arange(1, 4)),
        data=jnp.ones((2, 3, 2)),  # (batch=2, nrows=3, k=2)
        out_size=3, in_size=4,
        batch_shape=(2,),
        transposed=False,
    )
    out2 = _be_outer_product_vector(be2, M)
    assert isinstance(out2, BEllpack)
    assert out2.out_size == 3
    assert out2.in_size == 4
    assert out2.batch_shape == (2, 3)         # old batch (2,) + old out_size 3
    assert out2.k == 2


def test_seed_dtype_flows_to_trace():
    """The trace placeholder should use the seed's aval dtype."""
    captured = {}

    def lin(x):
        captured["dtype"] = x.dtype
        return x

    sparsify(lin)(Identity(4, dtype=jnp.float32))
    assert captured["dtype"] == jnp.float32
