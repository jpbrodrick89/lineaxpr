# Architecture

## Core idea

Given a linear callable `L: R^n -> R^m` (typically the output of
`jax.linearize(jax.grad(f), y)`), produce the matrix `M` such that
`L(v) = M @ v` for all `v`.

We trace `L` to a jaxpr and walk it, propagating a per-var "LinOp" that
describes how each intermediate depends linearly on the input.

## Public API

```python
# jax-like (preferred):
H  = lineaxpr.hessian(f)(y)         # dense Hessian
Hs = lineaxpr.bcoo_hessian(f)(y)    # BCOO Hessian

Jf  = lineaxpr.jacfwd(f)(y)         # dense forward-mode Jacobian
Jr  = lineaxpr.jacrev(f)(y)         # dense reverse-mode Jacobian
Jfs = lineaxpr.bcoo_jacfwd(f)(y)    # BCOO variants
Jrs = lineaxpr.bcoo_jacrev(f)(y)

# Core helper — when you already have a linearized callable:
H = lineaxpr.materialize(linear_fn, primal, format="dense")
S = lineaxpr.materialize(linear_fn, primal, format="bcoo")

# Primitive transform — explicit seed, returns a LinOp:
seed = lineaxpr.Identity(primal.size, dtype=primal.dtype)
linop = lineaxpr.sparsify(linear_fn)(seed)
linop.todense()    # jnp.ndarray
linop.to_bcoo()    # sparse.BCOO
```

Composition layers (outer → inner):

- `hessian(f)(y)` composes `jax.linearize(jax.grad(f), y)[1]` with
  `materialize(..., format="dense")`.
- `jacfwd(f)(y)` composes `jax.linearize(f, y)[1]` with `materialize`.
- `jacrev(f)(y)` composes `jax.linear_transpose(linearize(f, y)[1], y)`
  with `materialize`, then transposes so the output shape matches
  `jax.jacrev`.
- `materialize(linear_fn, primal, format=...)` composes `sparsify(...)
(Identity(primal.size, dtype=primal.dtype))` with `to_dense` / `to_bcoo`.
- `sparsify` is the primitive transform. Inspired by
  `jax.experimental.sparse.sparsify` but specialized for the
  linearize-of-grad jaxpr pattern with a richer format space
  (ConstantDiagonal / Diagonal / BEllpack / BCOO / ndarray).

## The walk

```
_walk_jaxpr(jaxpr, env, n):
    for eqn in jaxpr.eqns:
        entries = [env[v] for v in eqn.invars]   # (traced, value) tuples
        invals  = [e[1] for e in entries]
        traced  = [e[0] for e in entries]
        if not any(traced):
            # Constant-prop path: evaluate concretely, stash as closure.
            # Important for constant-H problems (DUAL, CMPC) — lets the
            # entire walk fold to a trace-time BCOO literal.
            out = eqn.primitive.bind(*invals, **eqn.params)
            env[outvar] = (False, out)
        else:
            out = materialize_rules[eqn.primitive](invals, traced, n, **eqn.params)
            env[outvar] = (True, out)
```

Each primitive has a rule that knows how to propagate LinOps.

### Closure shapes (post-vmap convention)

`materialize` traces `vmap(linear_fn, in_axes=-1, out_axes=0)`, so
the jaxpr the walker sees has every variable lifted by a leading
vmap-batch axis of size `n`. For traced LinOps that axis is encoded
implicitly (e.g. via `BEllpack.transposed`); for _closures_ it
appears explicitly when JAX inserts `broadcast_in_dim` to align a
non-batched constant with the batched program. Closures may then
reach a rule with shape `(n, *primal_shape)` instead of
`(*primal_shape,)`.

The walker passes closures through unmodified. Three rules
materially depend on the primal shape and peel the leading axis at
the consumption point:

- `_concatenate_rule` — `_primal_shape(v)` helper used in the
  `closures_1d` gate, the `left_total`/`right_total` arithmetic, and
  the dense-fallback zero-shape construction.
- `_select_n_rule` — peels `pred[0]` at rule entry. The branch
  decision is broadcast across the vmap batch, so taking the first
  slice is exact.
- `_scatter_add_rule` — peels operand (the closure zero-matrix to
  scatter into) when its leading axis is `n`.

Earlier the walker had a centralised "strip" that squeezed closures
back to primal shape before any rule saw them. It was removed in
commit `96d884c` (the strip was correctness coercion, not perf — the
optimisation was empirically perf-neutral and the rule-local peel
keeps responsibility with the rules that actually care).

## LinOp forms

Env values are `(traced: bool, value)`. For traced vars, `value` is one
of:

### `ConstantDiagonal(n, value)`

Represents `value · I_n`. `Identity(n, dtype=...)` is the standard seed
constructor for this form. Survives scalar multiplication.

### `Diagonal(values)`

Represents `diag(values)`. Emerges from `mul(closure_vec, ConstantDiagonal)`.

### `BEllpack(start_row, end_row, in_cols, values, out_size, in_size, batch_shape=())`

A banded sparse operator covering a contiguous row range
`[start_row, end_row)` with `k` bands. Each band has its own
`in_cols` (slice / np.ndarray / jnp.ndarray) and contributes one
nonzero per row. `values` has shape `(*batch_shape, nrows, k)` for
every `k` (including `k == 1`); `batch_shape` lifts the operator to
`(*batch_shape, out_size, in_size)` matching
`sparse.BCOO`/`BCSR`. `-1` in `in_cols` is a padding sentinel.

Emerges from `slice(Identity)`, `gather(Identity)`, and as the
survivor form through `mul`, `pad`, `add_any` (including
broadcast-add of a BEllpack row-vector linear form), and batched
`reduce_sum`.

**Key invariants**:

- Fresh slice/gather gives `start_row = 0, end_row = k, k=1, in_cols = (np.arange(k),)`.
- `pad_rows(before, after)` shifts `(start_row, end_row) → (start_row + before, end_row + before)` with clip.
- Same-range `add_any` widens bands (extend `in_cols` tuple + concat `values`
  on axis=1); same-cols fast path sums values directly.
- Mismatched ranges fall to BCOO concat.
- 1-row BEllpack (`end_row - start_row == 1`) carries a sparse linear
  form — the Jacobian of a scalar-aval variable, preserved through
  `_squeeze_rule` so that downstream broadcast-add can tile it to a
  column-constant BEllpack without densifying to `(n, n)`.

### `jax.experimental.sparse.BCOO`

Standard sparse matrix. Emerges when mixing forms that can't share a
compact representation. Used as the "lowest common denominator" for
structural intermediates.

### `jnp.ndarray`

Dense fallback when no structural form fits. Shape `(*out_shape, n)` —
the trailing axis is the input coordinate.

## LinOp methods

Each LinOp class defines:

- `.primal_aval() -> ShapedArray` — the input aval the walk should trace
  against when this LinOp is used as a seed.
- `.todense() -> jnp.ndarray` — densify to an (out_size, in_size) matrix.
- `.to_bcoo() -> sparse.BCOO` — convert to BCOO.
- `.negate()` — returns same form with negated values.
- `.scale_scalar(s)` — scale all entries by scalar `s`.
- `.scale_per_out_row(v)` — scale row `i` by `v[i]`.

`BEllpack` additionally has `.pad_rows(before, after)` for row-axis
padding/truncation.

`sparse.BCOO` is external, so the equivalents live as helper functions
(`_bcoo_negate`, `_bcoo_scale_scalar`, `_bcoo_scale_per_out_row`) in
`materialize.py`.

## Rule registry

```python
materialize_rules: dict[core.Primitive, Callable] = {}

def _mul_rule(invals, traced, n, **params):
    ...
materialize_rules[lax.mul_p] = _mul_rule
```

No decorator — direct assignment, mirroring
`jax.experimental.sparse.transform.sparse_rules_bcoo`. Rules receive:

- `invals` — list of values (LinOp for traced, concrete array for closure)
- `traced` — list of bool flags (True = LinOp / traced)
- `n` — size of flattened top-level input
- `**params` — the eqn's primitive parameters

They return a single LinOp (or list if `primitive.multiple_results`).

## File layout

- `lineaxpr/_base.py` — LinOp classes + densification helpers. Standard
  seed constructors (`Identity`). Mirrors `jax.experimental.sparse._base`.
- `lineaxpr/materialize.py` — the sparsify transform, rule registry, all
  rules (under `# ------ rules ------` section banner), public entry
  points. Single-file like sparsify's `transform.py`.

## The n<16 short-circuit

For tiny problems, `vmap(linear_fn)(jnp.eye(n))` emits cleaner HLO than
our structural walk (which has per-op dispatch overhead). We short-circuit
when `primal.size < _SMALL_N_VMAP_THRESHOLD` (default 16) in
`materialize` / `bcoo_jacobian`, NOT inside `sparsify` — the transform
should do exactly what it says.

## Why the walk stays ours (not sparsify's)

We considered migrating to `jax.experimental.sparse.sparsify`'s
framework — adding our LinOp forms as sparsify formats alongside
BCOO/BCSR — and rejected it. See `docs/RESEARCH_NOTES.md` §10 for full
reasoning. Short version: sparsify's format space is closed
(`SparsifyValue` is a NamedTuple encoding "BCOO vs BCSR" via
`indptr_ref`), upstream coordination cost is high, and our walk already
mirrors sparsify's structure where it matters (interpreter mode via
`make_jaxpr`, `dict[Primitive, Callable]` rule registry).

We do contribute to sparsify by upstreaming `add_any`/`pad`/`scatter-add`
rules to `sparse_rules_bcoo` — see `docs/TODO.md`.

## What we explicitly don't do

- **No coloring pass.** asdex does coloring + compressed HVP; we do
  structural walk + direct matrix emit. Different tradeoffs at different
  scales.
- **No cross-eqn pattern matching.** Each rule looks at one eqn. This
  means e.g. we can't recognise a whole `prod(y)^k` tree as a single
  rank-1 update — we process it level by level.
- **No pytree registration** of LinOp forms. They never leave the env
  during a walk.
- **No tracer mode** — `sparsify` uses `make_jaxpr` + walk. A
  `LineaxprTrace` that hooks `core.Trace.process_primitive` is a
  plausible follow-up (see `docs/TODO.md`).
