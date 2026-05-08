"""Unit tests for LinOp classes in lineaxpr._base.

Each LinOp method is tested in isolation with synthetic inputs, so
regressions in class logic are caught without any jaxpr-walk confounds.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import sparse

from lineaxpr import ConstantDiagonal, Diagonal, BEllpack, Identity
from lineaxpr._linops import scale_per_out_row, scale_scalar, split_op


# ---------------------------- Identity / ConstantDiagonal -----------------


def test_identity_is_constant_diagonal_with_value_one():
    I = Identity(5)
    assert isinstance(I, ConstantDiagonal)
    assert I.n == 5
    assert float(jnp.asarray(I.data)) == 1.0


def test_identity_dtype_propagates():
    I = Identity(5, dtype=jnp.float32)
    assert I.shape[-1] == 5
    assert I.dtype == jnp.float32


def test_constant_diagonal_to_dense_identity():
    out = Identity(4).todense()
    np.testing.assert_array_equal(np.asarray(out), np.eye(4))


def test_constant_diagonal_to_dense_scaled():
    out = ConstantDiagonal(3, data=2.5).todense()
    np.testing.assert_array_equal(np.asarray(out), 2.5 * np.eye(3))


def test_constant_diagonal_to_bcoo_roundtrip():
    cd = ConstantDiagonal(4, data=3.0)
    b = cd.to_bcoo()
    assert isinstance(b, sparse.BCOO)
    assert b.shape == (4, 4)
    np.testing.assert_array_equal(np.asarray(b.todense()), cd.todense())


def test_constant_diagonal_negate():
    cd = -ConstantDiagonal(3, 2.0)
    np.testing.assert_array_equal(np.asarray(cd.todense()), -2.0 * np.eye(3))


def test_constant_diagonal_scale_scalar():
    cd = scale_scalar(ConstantDiagonal(3, 2.0), jnp.asarray(4.0))
    np.testing.assert_array_equal(np.asarray(cd.todense()), 8.0 * np.eye(3))


def test_constant_diagonal_scale_per_out_row():
    v = jnp.asarray([1.0, 2.0, 3.0])
    result = scale_per_out_row(ConstantDiagonal(3, data=2.0), v)
    assert isinstance(result, Diagonal)
    expected = np.diag([2.0, 4.0, 6.0])
    np.testing.assert_array_equal(np.asarray(result.todense()), expected)


def test_constant_diagonal_shape_and_dtype():
    cd = ConstantDiagonal(7, data=jnp.asarray(1.0, dtype=jnp.float64))
    assert cd.shape[-1] == 7
    assert cd.dtype == jnp.float64


# ---------------------------- Diagonal -----------------------------------


def test_diagonal_to_dense():
    values = jnp.asarray([1.0, 2.0, 3.0])
    out = Diagonal(values).todense()
    np.testing.assert_array_equal(np.asarray(out), np.diag([1.0, 2.0, 3.0]))


def test_diagonal_to_bcoo_roundtrip():
    values = jnp.asarray([1.0, 2.0, 3.0])
    d = Diagonal(values)
    b = d.to_bcoo()
    assert isinstance(b, sparse.BCOO)
    np.testing.assert_array_equal(np.asarray(b.todense()), d.todense())


def test_diagonal_negate():
    d = -Diagonal(jnp.asarray([1.0, -2.0, 3.0]))
    np.testing.assert_array_equal(
        np.asarray(d.todense()), np.diag([-1.0, 2.0, -3.0])
    )


def test_diagonal_scale_scalar():
    d = scale_scalar(Diagonal(jnp.asarray([1.0, 2.0])), jnp.asarray(3.0))
    np.testing.assert_array_equal(np.asarray(d.todense()), np.diag([3.0, 6.0]))


def test_diagonal_scale_per_out_row():
    d = scale_per_out_row(
        Diagonal(jnp.asarray([1.0, 2.0, 3.0])), jnp.asarray([2.0, 2.0, 2.0])
    )
    np.testing.assert_array_equal(np.asarray(d.todense()), np.diag([2.0, 4.0, 6.0]))


def test_diagonal_shape_and_dtype():
    d = Diagonal(jnp.asarray([1.0, 2.0], dtype=jnp.float32))
    assert d.shape[-1] == 2
    assert d.dtype == jnp.float32


# ---- split_op on (Constant)Diagonal --------------------------------------


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("sizes", [(2, 3), (1, 2, 2), (5,)])
def test_diagonal_split(axis, sizes):
    v = jnp.arange(1.0, sum(sizes) + 1.0)
    op = Diagonal(v)
    pieces = split_op(op, n=op.n, sizes=sizes, axis=axis)
    expected = np.split(np.asarray(op.todense()),
                        np.cumsum(sizes)[:-1], axis=axis)
    assert len(pieces) == len(sizes)
    for got, exp in zip(pieces, expected):
        np.testing.assert_array_equal(np.asarray(got.todense()), exp)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("sizes", [(2, 3), (1, 2, 2), (5,)])
def test_constant_diagonal_split(axis, sizes):
    op = ConstantDiagonal(sum(sizes), 2.5)
    pieces = split_op(op, n=op.n, sizes=sizes, axis=axis)
    expected = np.split(np.asarray(op.todense()),
                        np.cumsum(sizes)[:-1], axis=axis)
    assert len(pieces) == len(sizes)
    for got, exp in zip(pieces, expected):
        np.testing.assert_array_equal(np.asarray(got.todense()), exp)


def test_diagonal_split_unsupported_axis_raises():
    with pytest.raises(ValueError, match="out of range"):
        split_op(Diagonal(jnp.arange(4.0)), n=4, sizes=(2, 2), axis=2)


# ---------------------------- BEllpack ------------------------------------


def _simple_ellpack():
    """3×4 BEllpack, two bands, rows [0, 3).

    M[0,1]=5, M[0,2]=50; M[1,0]=6, M[1,3]=60; M[2,3]=7, M[2,2]=70.
    """
    return BEllpack(
        start_row=0,
        end_row=3,
        in_cols=(np.array([1, 0, 3]), np.array([2, 3, 2])),
        data=(jnp.asarray([5.0, 6.0, 7.0]),
                jnp.asarray([50.0, 60.0, 70.0])),
        out_size=3,
        in_size=4,
    )


def _ellpack_expected_dense():
    m = np.zeros((3, 4))
    m[0, 1] = 5.0; m[0, 2] = 50.0
    m[1, 0] = 6.0; m[1, 3] = 60.0
    m[2, 3] = 7.0; m[2, 2] = 70.0
    return m


def test_ellpack_basic_properties():
    e = _simple_ellpack()
    assert e.shape == (3, 4)
    assert e.nrows == 3
    assert e.k == 2
    assert e.nse == 6
    assert e.n == 4


def test_ellpack_to_dense():
    e = _simple_ellpack()
    np.testing.assert_array_equal(np.asarray(e.todense()), _ellpack_expected_dense())


def test_ellpack_to_bcoo_roundtrip():
    e = _simple_ellpack()
    b = e.to_bcoo()
    assert isinstance(b, sparse.BCOO)
    assert b.shape == (3, 4)
    np.testing.assert_array_equal(np.asarray(b.todense()), _ellpack_expected_dense())


def _simple_ellpack_transposed():
    """Same underlying data as `_simple_ellpack`, with transposed=True.
    Logically represents the (in, out) = (4, 3) view of the same matrix."""
    e = _simple_ellpack()
    return BEllpack(
        start_row=e.start_row, end_row=e.end_row,
        in_cols=e.in_cols, data=e.data,
        out_size=e.out_size, in_size=e.in_size,
        batch_shape=e.batch_shape, transposed=True,
    )


def test_ellpack_transposed_shape():
    et = _simple_ellpack_transposed()
    # Logical shape swaps last two axes: (3, 4) → (4, 3).
    assert et.shape == (4, 3)


def test_ellpack_transposed_todense_swaps_axes():
    et = _simple_ellpack_transposed()
    np.testing.assert_array_equal(
        np.asarray(et.todense()), _ellpack_expected_dense().T,
    )


def test_ellpack_transposed_to_bcoo_roundtrip():
    et = _simple_ellpack_transposed()
    b = et.to_bcoo()
    assert isinstance(b, sparse.BCOO)
    assert b.shape == (4, 3)
    np.testing.assert_array_equal(
        np.asarray(b.todense()), _ellpack_expected_dense().T,
    )


def test_ellpack_negate():
    e = -_simple_ellpack()
    np.testing.assert_array_equal(
        np.asarray(e.todense()), -_ellpack_expected_dense()
    )


def test_ellpack_scale_scalar():
    e = scale_scalar(_simple_ellpack(), jnp.asarray(2.0))
    np.testing.assert_array_equal(
        np.asarray(e.todense()), 2.0 * _ellpack_expected_dense()
    )


def test_ellpack_scale_per_out_row_nrows_length():
    e = _simple_ellpack()
    scaled = scale_per_out_row(e, jnp.asarray([10.0, 100.0, 1000.0]))
    expected = _ellpack_expected_dense() * np.array([[10.0], [100.0], [1000.0]])
    np.testing.assert_array_equal(np.asarray(scaled.todense()), expected)


def test_ellpack_scale_per_out_row_out_size_length():
    # BEllpack with start_row > 0 so out_size > nrows.
    e = BEllpack(
        start_row=1, end_row=3,
        in_cols=(np.array([0, 2]),),
        data=(jnp.asarray([5.0, 7.0]),),
        out_size=4, in_size=3,
    )
    # Scale vector is length out_size = 4; only entries at rows 1 and 2 hit.
    scaled = scale_per_out_row(e, jnp.asarray([1.0, 10.0, 100.0, 1000.0]))
    expected = np.zeros((4, 3))
    expected[1, 0] = 50.0
    expected[2, 2] = 700.0
    np.testing.assert_array_equal(np.asarray(scaled.todense()), expected)


def test_ellpack_pad_rows_positive():
    e = _simple_ellpack()
    padded = e.pad_rows(1, 2)  # out_size 3+1+2=6, rows shift by +1
    assert padded.shape == (6, 4)
    expected = np.zeros((6, 4))
    src = _ellpack_expected_dense()
    expected[1:4, :] = src
    np.testing.assert_array_equal(np.asarray(padded.todense()), expected)


def test_ellpack_pad_rows_negative_truncates_top():
    e = _simple_ellpack()
    # before=-1: row 0 falls out; rows 1,2 shift to 0,1. new out_size = 2.
    padded = e.pad_rows(-1, 0)
    assert padded.shape == (2, 4)
    expected = np.zeros((2, 4))
    expected[0, 0] = 6.0; expected[0, 3] = 60.0
    expected[1, 3] = 7.0; expected[1, 2] = 70.0
    np.testing.assert_array_equal(np.asarray(padded.todense()), expected)


def test_ellpack_pad_rows_negative_truncates_bottom():
    e = _simple_ellpack()
    # after=-2: new out_size = 1; only row 0 survives.
    padded = e.pad_rows(0, -2)
    assert padded.shape == (1, 4)
    expected = np.zeros((1, 4))
    expected[0, 1] = 5.0; expected[0, 2] = 50.0
    np.testing.assert_array_equal(np.asarray(padded.todense()), expected)


def test_ellpack_transpose_unbatched_identity():
    # Permutation (0,) is a no-op on an unbatched BEllpack.
    e = _simple_ellpack()
    t = e.transpose((0,))
    np.testing.assert_array_equal(
        np.asarray(t.todense()), _ellpack_expected_dense()
    )


def test_ellpack_transpose_batched_batch_only_permutation():
    # Two-batch-dim BEllpack, swap the two batch axes. Out axis stays last.
    B0, B1, O, N = 2, 3, 4, 5
    cols = np.array([0, 2, 3, 1])
    values = jnp.arange(B0 * B1 * O, dtype=jnp.float64).reshape(B0, B1, O) + 1.0
    ep = BEllpack(
        start_row=0, end_row=O,
        in_cols=(cols,), data=values,
        out_size=O, in_size=N,
        batch_shape=(B0, B1),
    )
    t = ep.transpose((1, 0, 2))
    assert t.shape == (B1, B0, O, N)
    expected = np.transpose(np.asarray(ep.todense()), (1, 0, 2, 3))
    np.testing.assert_array_equal(np.asarray(t.todense()), expected)


def test_ellpack_transpose_batched_out_to_batch_swap():
    # HADAMALS-shaped: swap (batch, out) with permutation=(1, 0).
    B, O, N = 3, 4, 5
    cols = np.array([0, 2, 3, 1])
    values = jnp.arange(B * O, dtype=jnp.float64).reshape(B, O) + 1.0
    ep = BEllpack(
        start_row=0, end_row=O,
        in_cols=(cols,), data=values,
        out_size=O, in_size=N,
        batch_shape=(B,),
    )
    t = ep.transpose((1, 0))
    assert t.shape == (O, B, N)
    expected = np.transpose(np.asarray(ep.todense()), (1, 0, 2))
    np.testing.assert_array_equal(np.asarray(t.todense()), expected)


def test_ellpack_transpose_compressed_row_range():
    # Transpose when start_row > 0 / end_row < out_size — padding kicks in.
    B, O, N = 2, 5, 4
    # Active rows [1, 4); rows 0 and 4 should be zero.
    cols = np.array([0, 1, 2])  # (nrows=3,) shared across batches
    values = jnp.arange(B * 3, dtype=jnp.float64).reshape(B, 3) + 1.0
    ep = BEllpack(
        start_row=1, end_row=4,
        in_cols=(cols,), data=values,
        out_size=O, in_size=N,
        batch_shape=(B,),
    )
    t = ep.transpose((1, 0))
    assert t.shape == (O, B, N)
    expected = np.transpose(np.asarray(ep.todense()), (1, 0, 2))
    np.testing.assert_array_equal(np.asarray(t.todense()), expected)


def test_ellpack_transpose_k2_out_swap():
    # k>=2 with out→batch swap; values shape (*batch, nrows, k).
    B, O, N = 2, 3, 6
    cols0 = np.array([0, 1, 2])
    cols1 = np.array([3, 4, 5])
    values = jnp.arange(B * O * 2, dtype=jnp.float64).reshape(B, O, 2) + 1.0
    ep = BEllpack(
        start_row=0, end_row=O,
        in_cols=(cols0, cols1), data=values,
        out_size=O, in_size=N,
        batch_shape=(B,),
    )
    t = ep.transpose((1, 0))
    assert t.shape == (O, B, N)
    expected = np.transpose(np.asarray(ep.todense()), (1, 0, 2))
    np.testing.assert_array_equal(np.asarray(t.todense()), expected)


def test_ellpack_transpose_per_batch_cols_out_swap():
    # Per-batch in_cols shape (*batch, nrows) → swap out with batch.
    B, O, N = 2, 3, 5
    cols_per_batch = np.array([[0, 1, 2], [2, 3, 4]])
    values = jnp.ones((B, O), dtype=jnp.float64) * jnp.asarray([[1.0], [10.0]])
    ep = BEllpack(
        start_row=0, end_row=O,
        in_cols=(cols_per_batch,), data=values,
        out_size=O, in_size=N,
        batch_shape=(B,),
    )
    t = ep.transpose((1, 0))
    assert t.shape == (O, B, N)
    expected = np.transpose(np.asarray(ep.todense()), (1, 0, 2))
    np.testing.assert_array_equal(np.asarray(t.todense()), expected)


def test_ellpack_minus_one_sentinel_masks_slot():
    e = BEllpack(
        start_row=0, end_row=3,
        in_cols=(np.array([0, 1, 2]), np.array([2, -1, 0])),
        data=(jnp.asarray([1.0, 2.0, 3.0]),
                jnp.asarray([10.0, 20.0, 30.0])),
        out_size=3, in_size=3,
    )
    expected = np.zeros((3, 3))
    expected[0, 0] = 1.0; expected[0, 2] = 10.0
    expected[1, 1] = 2.0  # sentinel drops the 20.0
    expected[2, 2] = 3.0; expected[2, 0] = 30.0
    np.testing.assert_array_equal(np.asarray(e.todense()), expected)
    np.testing.assert_array_equal(np.asarray(e.to_bcoo().todense()), expected)


def test_ellpack_intra_row_duplicate_cols_sum():
    # Two bands both hitting col 0 on row 0 — densify must sum.
    e = BEllpack(
        start_row=0, end_row=1,
        in_cols=(np.array([0]), np.array([0])),
        data=(jnp.asarray([3.0]), jnp.asarray([4.0])),
        out_size=1, in_size=2,
    )
    expected = np.zeros((1, 2))
    expected[0, 0] = 7.0
    np.testing.assert_array_equal(np.asarray(e.todense()), expected)


def test_ellpack_shape_and_dtype():
    e = _simple_ellpack()
    assert e.shape[-1] == 4
    assert e.dtype == jnp.float64


# ---------------------------- invariants ---------------------------------


@pytest.mark.parametrize(
    "op_factory",
    [
        lambda: Identity(5),
        lambda: ConstantDiagonal(5, 2.5),
        lambda: Diagonal(jnp.arange(5, dtype=jnp.float64)),
        lambda: _simple_ellpack(),
    ],
    ids=["Identity", "ConstantDiagonal", "Diagonal", "BEllpack"],
)
def test_to_bcoo_dense_agreement(op_factory):
    op = op_factory()
    dense = np.asarray(op.todense())
    bcoo = op.to_bcoo()
    np.testing.assert_array_equal(np.asarray(bcoo.todense()), dense)


@pytest.mark.parametrize(
    "op_factory",
    [
        lambda: ConstantDiagonal(5, 2.5),
        lambda: Diagonal(jnp.arange(5, dtype=jnp.float64) + 1.0),
        lambda: _simple_ellpack(),
    ],
    ids=["ConstantDiagonal", "Diagonal", "BEllpack"],
)
def test_negate_then_scale_minus_one_agree(op_factory):
    op = op_factory()
    neg_direct = (-op).todense()
    neg_via_scale = scale_scalar(op, jnp.asarray(-1.0)).todense()
    np.testing.assert_allclose(np.asarray(neg_direct), np.asarray(neg_via_scale))


# ---------------------------- batched BEllpack → BCOO ----------------------


def test_batched_ellpack_to_bcoo_k1_shared_cols():
    """Shared 1D in_cols, k=1. `.to_bcoo()` preserves batch rank
    (n_batch = len(batch_shape), shape = (*batch, out, in))."""
    B, O, N = 3, 4, 6
    cols = np.array([0, 2, 3, 1])
    values = jnp.arange(B * O, dtype=jnp.float64).reshape(B, O) + 1.0
    ep = BEllpack(
        start_row=0, end_row=O,
        in_cols=(cols,), data=values,
        out_size=O, in_size=N,
        batch_shape=(B,),
    )
    bcoo = ep.to_bcoo()
    assert bcoo.shape == (B, O, N)
    assert bcoo.n_batch == 1
    np.testing.assert_allclose(
        np.asarray(bcoo.todense()), np.asarray(ep.todense()),
    )


def test_batched_ellpack_to_bcoo_k1_per_batch_cols():
    """Per-batch in_cols (shape (*B, nrows)), k=1."""
    B, O, N = 2, 3, 5
    cols_per_batch = np.array([[0, 1, 2], [2, 3, 4]])
    values = jnp.ones((B, O), dtype=jnp.float64) * jnp.asarray([[1.0], [10.0]])
    ep = BEllpack(
        start_row=0, end_row=O,
        in_cols=(cols_per_batch,), data=values,
        out_size=O, in_size=N,
        batch_shape=(B,),
    )
    bcoo = ep.to_bcoo()
    assert bcoo.shape == (B, O, N)
    assert bcoo.n_batch == 1
    np.testing.assert_allclose(
        np.asarray(bcoo.todense()), np.asarray(ep.todense()),
    )


def test_batched_ellpack_to_bcoo_k2_and_sentinels():
    """k=2 bands plus `-1` sentinels. Batched BCOO requires uniform
    per-batch nse, so `_ellpack_to_bcoo_keep_batch` applies the
    min-shared-sentinel prune: for this case each batch has exactly
    1 sentinel → prune 1 slot from each → nse_per_batch = nrows*k - 1."""
    B, O, N = 2, 4, 6
    cols_b0 = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    cols_b1 = np.array([[1, -1, 3, 4], [2, 3, -1, 5]])  # 1 sentinel per batch
    values = jnp.arange(B * O * 2, dtype=jnp.float64).reshape(B, O, 2) + 1.0
    ep = BEllpack(
        start_row=0, end_row=O,
        in_cols=(cols_b0, cols_b1), data=values,
        out_size=O, in_size=N,
        batch_shape=(B,),
    )
    bcoo = ep.to_bcoo()
    assert bcoo.shape == (B, O, N)
    assert bcoo.n_batch == 1
    # nrows*k = 8; min_sentinels = 1; uniform_nse = 7 per batch.
    # Batched BCOO reports nse per-batch (not total).
    assert bcoo.nse == 7
    np.testing.assert_allclose(
        np.asarray(bcoo.todense()), np.asarray(ep.todense()),
    )


def test_batched_ellpack_to_bcoo_2d_batch():
    """n_batch=2 — batch_shape=(B1, B2)."""
    B1, B2, O, N = 2, 3, 4, 5
    cols = np.arange(O)
    values = jnp.arange(B1 * B2 * O, dtype=jnp.float64).reshape(B1, B2, O)
    ep = BEllpack(
        start_row=0, end_row=O,
        in_cols=(cols,), data=values,
        out_size=O, in_size=N,
        batch_shape=(B1, B2),
    )
    bcoo = ep.to_bcoo()
    assert bcoo.shape == (B1, B2, O, N)
    assert bcoo.n_batch == 2
    np.testing.assert_allclose(
        np.asarray(bcoo.todense()), np.asarray(ep.todense()),
    )
