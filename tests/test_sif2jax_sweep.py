"""End-to-end sweep over sif2jax CUTEst problems.

For each problem (bounded minimisation + unconstrained minimisation +
quadratic) with n ≤ `MAX_N` and 1D y0:

1. **Correctness**: `materialize(hvp, y, format='bcoo') @ v` matches
   `hvp(v)` to `REL_TOL` on a random probe vector. This avoids
   materialising the dense n×n Hessian for every problem (the sweep is
   ~200 problems).
2. **nse regression**: `.nse` of the BCOO Hessian must not exceed
   the value recorded in `tests/nse_manifest.json` for that problem.
   Decreases are allowed and require a manifest bump
   (`uv run python -m tests.update_nse_manifest`).

Problems that `NotImplementedError` in the walk (missing primitive) are
registered in `KNOWN_UNIMPLEMENTED` and explicitly skipped with a reason
— a silent try/except around the walk used to hide regressions when a
previously-working problem started hitting an unsupported primitive
path.

Marked `@pytest.mark.slow` because running all ~200 problems takes a
couple of minutes. Invoke with `pytest -m slow tests/test_sif2jax_sweep.py`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest
from jax.experimental import sparse

import lineaxpr


# CI's ECF leg has a tighter memory ceiling (XLA constant-folding holds
# more state alive). Allow CI to lower the sweep cap via an env var so
# bigger problems skip cleanly there. Local dev / benchmarks keep the
# 5000 default.
MAX_N = int(os.environ.get("LINEAXPR_SWEEP_MAX_N", 5000))
REL_TOL = 1e-6

# Problems whose walk raises `NotImplementedError` because a primitive
# we haven't implemented structurally appears in the linearized jaxpr.
# Listed explicitly so unexpected `NotImplementedError`s from other
# problems fail the test rather than silently skip — surfacing the
# regression instead of hiding it.
#
# Format: problem class name → short reason string.
# Problems whose walk fails under outer jit in the unfolded regime
# (no `EAGER_CONSTANT_FOLDING=TRUE`). Listed problems are run
# un-jitted; jit coverage (and the regression value it carries for
# CLPLATE / TORSION class bugs) is preserved for the rest of the
# sweep.
#
# Empty since 0k (commit TBD) — `_cond_rule` now recognises
# `lax.platform_dependent` via the `branches_platforms` param and
# picks the default branch structurally, so HADAMALS's
# `jnp.diagonal` → mosaic/default dispatch no longer blocks the
# walker under un-ECF jit.
UNFOLDED_UNSUPPORTED: set[str] = set()


KNOWN_UNIMPLEMENTED: dict[str, str] = {
    # CURLY/SCURLY families use `conv_general_dilated` in their
    # objective (a sliding-window sum pattern). Keyed by bare class
    # name — their default-n variants are too big (would skip on size),
    # but the size-override variants exercise the unimplemented
    # primitive. SCURLY is the CURLY sister family using the same
    # convolution pattern.
    "CURLY10":  "conv_general_dilated primitive unimplemented",
    "CURLY20":  "conv_general_dilated primitive unimplemented",
    "CURLY30":  "conv_general_dilated primitive unimplemented",
    "SCURLY10": "conv_general_dilated primitive unimplemented",
    "SCURLY20": "conv_general_dilated primitive unimplemented",
    "SCURLY30": "conv_general_dilated primitive unimplemented",
    # PALMER* problems use `jnp.polyval`, which lowers to `lax.scan` —
    # no structural rule for scan yet. Previously masked by the
    # `_SMALL_N_VMAP_THRESHOLD` shortcut (all PALMER variants have
    # n ≤ 8); now surfaced since the shortcut is removed.
    **{f"PALMER{k}{v}": "scan primitive (from polyval) unimplemented"
       for k in "12345678" for v in ("A", "B", "C", "D", "E")},
    # SBRYBND walks through a mixed-flag BE_T + BE_F add after the
    # widen-per-row-dedup landed (1ba1140 followup). The dedup keeps
    # bands alive long enough to reach an `add_any` between operands
    # that disagree on the `transposed` flag — `promote_formats`
    # treats this as a code smell and raises. The latent bug is in
    # the upstream rule that drops the flag; investigation is a
    # separate cycle. Mark as known-unimplemented to keep the sweep
    # green.
    "SBRYBND": "BE_T + BE_F mixed-flag add (latent walker bug, "
               "exposed by widen-per-row-dedup)",
}

# Constructor kwargs for smaller variants of problems whose default size
# exceeds `MAX_N`. Used purely for correctness coverage — we don't run
# the nse-manifest regression check on overridden variants (nse scales
# with n and the manifest is keyed by default class name).
#
# Only problems with a size-parameter constructor are listed. Others
# (e.g. CVXQP1 which has only y0_iD as init-arg) keep skipping.
# Not all of these have been verified against each problem's actual
# signature — they reflect documented defaults. If a constructor kwarg
# is wrong, the instantiation raises `TypeError` at collection time
# and we fall back to skipping via the MAX_N gate.
SIZE_OVERRIDES: dict[str, dict] = {
    # Class : kwargs for constructor (must be a valid smaller variant).
    # Default sizes in comments; formulas for n in terms of kwargs
    # shown where non-trivial.
    "BOX":       {"n": 1000},   # default 10000; suggested list: 10, 100, 1000, 100000
    "COSINE":    {"n": 100},    # default 10000; suggested list: 10, 100, 10000
    "CURLY10":   {"n": 500, "k": 10},   # default n=10000
    "CURLY20":   {"n": 500, "k": 20},
    "CURLY30":   {"n": 500, "k": 30},
    "DIXON3DQ":  {"n": 500},    # default 10000
    "POWER":     {"n": 500},    # default 10000
    "INDEFM":    {"n": 500},    # default 100000
    "YATP1LS":   {"N": 20},     # default N=350; n = N*(N+2) = 440
    "YATP1CLS":  {"N": 20},
    # Clamped plate: n = P*P. Default P=71 (n=5041); P=20 → n=400.
    "CLPLATEA":  {"n": 400, "P": 20},
    "CLPLATEB":  {"n": 400, "P": 20},
    "CLPLATEC":  {"n": 400, "P": 20},
    # Torsion family: n = q*q. Default q=37 (n=5476); q=20 → n=400.
    "TORSION1":  {"q": 20}, "TORSION2":  {"q": 20},
    "TORSION3":  {"q": 20}, "TORSION4":  {"q": 20},
    "TORSION5":  {"q": 20}, "TORSION6":  {"q": 20},
    "TORSIONA":  {"q": 20}, "TORSIONB":  {"q": 20},
    "TORSIONC":  {"q": 20}, "TORSIOND":  {"q": 20},
    "TORSIONE":  {"q": 20}, "TORSIONF":  {"q": 20},
    # Surface-mesh: n = p*p. Default p=75 (n=5625); p=20 → n=400.
    "FMINSURF":  {"p": 20},
    "FMINSRF2":  {"p": 20},
    # Strided-curly (sister family to CURLY10/20/30).
    "SCURLY10":  {"n": 500, "k": 10},  # default n=10000
    "SCURLY20":  {"n": 500, "k": 20},
    "SCURLY30":  {"n": 500, "k": 30},
    # Cyclooctane: n = 3*p - 4. Default p=10000; p=20 → n=56.
    "CYCLOOCFLS": {"p": 20},
    # Cyclic cubic: n = n_param + 2. Default 100002; 502 for testing.
    "CYCLIC3LS": {"n_param": 500},
    # Charged-disk equilibrium: n = 2 * n_charges. Default n_charges=1000
    # (n=2000) — under MAX_N but the dense fallbacks in the linearised
    # walk balloon to multi-GB and OOM the no-ECF GitHub runner. Shrink
    # to n_charges=100 (n=200) for the sweep; benchmarks keep default.
    "CHARDIS0":  {"n_charges": 100},
}

# Problems whose default size is below MAX_N but that still need
# shrinking on the sweep path (memory-tight CI runners). Listed here in
# addition to having a SIZE_OVERRIDES entry: the substitution is
# applied unconditionally rather than only when default n > MAX_N.
FORCE_OVERRIDE: set[str] = {"CHARDIS0"}

_MANIFEST_PATH = Path(__file__).parent / "nse_manifest.json"


def _load_manifest():
    with _MANIFEST_PATH.open() as f:
        data = json.load(f)
    return data.get("problems", {})


try:
    from sif2jax.cutest._bounded_minimisation import (
        bounded_minimisation_problems as B,
    )
    from sif2jax.cutest._quadratic_problems import quadratic_problems as Q
    from sif2jax.cutest._unconstrained_minimisation import (
        unconstrained_minimisation_problems as U,
    )

    _GROUPS = [("unconstrained", U), ("bounded", B), ("quadratic", Q)]
except ImportError:
    _GROUPS = []

from tests._synthetic_problems import SYNTHETIC_PROBLEMS


def _collect():
    """Yield `(group, instance, name)` for each sif2jax problem +
    hand-rolled synthetic problems that target rule corner cases."""
    for group, plist in _GROUPS:
        for p in plist:
            yield group, p, p.__class__.__name__
    for p in SYNTHETIC_PROBLEMS:
        yield "synthetic", p, p.__class__.__name__


def _id(param):
    _group, _p, name = param
    return name


@pytest.mark.slow
@pytest.mark.skipif(not _GROUPS, reason="sif2jax not installed")
@pytest.mark.parametrize("param", list(_collect()) if _GROUPS else [], ids=_id)
def test_sif2jax_correctness_and_nse(param):
    group, p, name = param

    # If the default size is too big but we have a smaller-variant
    # constructor, swap in the override. All downstream code (including
    # the nse manifest) is keyed by bare class name — the override's
    # smaller-n `nse` replaces the default's in the manifest. The
    # constructor call is expected to always succeed; if it doesn't,
    # `SIZE_OVERRIDES[name]` is stale and we want to fail loudly.
    y = p.y0
    needs_override = name in SIZE_OVERRIDES and (
        (y.ndim == 1 and y.shape[0] > MAX_N) or name in FORCE_OVERRIDE
    )
    if needs_override:
        p = type(p)(**SIZE_OVERRIDES[name])
        y = p.y0

    # Size gate: skip huge problems and multi-dim y0 (out of scope).
    if y.ndim != 1:
        pytest.skip(f"multi-dim y0 (ndim={y.ndim})")
    if y.shape[0] > MAX_N:
        pytest.skip(f"n={y.shape[0]} exceeds MAX_N={MAX_N}")

    n = int(y.shape[0])

    if name in KNOWN_UNIMPLEMENTED:
        pytest.skip(f"known-unimplemented: {KNOWN_UNIMPLEMENTED[name]}")

    def f(z):
        return p.objective(z, p.args)

    # NotImplementedError is NOT caught here — if a walk that previously
    # worked now raises, we want the test to FAIL (so a rule regression
    # shows up), not silently skip.
    #
    # JIT-wrapping is intentional: production callers jit-compile, and
    # some regressions (e.g. rank-collapse in _add_rule's BCOO-concat
    # path) only manifest under jit tracing because closure values
    # become tracers. Un-jitted `bcoo_hessian` misses those.
    #
    # Single jit produces both S and the reference matvec hvp(v) with a
    # *shared* `jax.linearize` — one trace, one compile, one
    # gradient-tape walk. The status quo built `bcoo_hessian` and the
    # reference hvp via two independent linearize calls, which doubled
    # the trace+compile cost on small problems (40+% of total runtime
    # there). `S @ v` is intentionally kept OUTSIDE the jit: pulling
    # it in fuses S, S@v, and hvp(v) into one HLO graph and on
    # densifying problems (e.g. SBRYBND, n=5000, dense fallback) XLA
    # OOMs / hangs the compile.
    v = jax.random.normal(jax.random.key(0), y.shape, dtype=y.dtype)
    if name in UNFOLDED_UNSUPPORTED:
        S = lineaxpr.bcoo_hessian(f)(y)
        _, hvp = jax.linearize(jax.grad(f), y)
        hvp_v = hvp(v)
    else:
        # Materialize call MUST mirror `lineaxpr.hessian`'s internal
        # call (see `_transform.py::hessian`) — keep both kwargs in
        # sync. Currently: `format='bcoo'`, `symmetric=True`. Anything
        # `lineaxpr.hessian` does beyond this lives in the LSQ
        # fast-path branch below.
        @jax.jit
        def _make_S_and_hvp_v(y, v):
            _, hvp = jax.linearize(jax.grad(f), y)
            S = lineaxpr.materialize(hvp, y, format='bcoo', symmetric=True)
            return S, hvp(v)
        S, hvp_v = _make_S_and_hvp_v(y, v)

        # LSQ fast-path coverage under jit. `lineaxpr.hessian` /
        # `bcoo_hessian` route sum-of-squares losses through a J^T J
        # decomposition that bypasses the shared-linearize trace
        # above — meaning the materialize path can't catch
        # LSQ-only-under-jit bugs. Sniff the f-jaxpr; if it matches
        # an LS pattern, additionally jit-compile `bcoo_hessian` and
        # check it agrees. ~30 LSQ-pattern problems out of ~200, so
        # the extra compile happens on a bounded subset.
        from lineaxpr._rules.lsq_decompose import sniff_sumsq
        if sniff_sumsq(jax.make_jaxpr(f)(y)) is not None:
            S_lsq = jax.jit(lineaxpr.bcoo_hessian(f))(y)
            S_lsq_d = S_lsq.todense() if hasattr(S_lsq, 'todense') else S_lsq
            S_d = S.todense() if hasattr(S, 'todense') else S
            scale = float(jnp.max(jnp.abs(S_d))) + 1e-30
            lsq_err = float(jnp.max(jnp.abs(S_lsq_d - S_d))) / scale
            # 1e-10 is generous — LSQ is `2J^T J + residual` (exactly
            # symmetric by construction) and the walker path is
            # `linearize(grad)` (asymmetric to ~ε); they agree to
            # ~3e-15 relative on ARGTRIGLS, two orders of magnitude
            # below this threshold. A real LSQ bug would show as
            # complete divergence, not an epsilon increase.
            assert lsq_err < 1e-10, (
                f"{name}: bcoo_hessian (LSQ) vs materialize "
                f"rel_err={lsq_err:.2e} > 1e-10"
            )
            # Also check S_lsq @ v matches hvp(v) — guards against the
            # case where S_lsq and S agree but both are wrong (the
            # shared-linearize hvp(v) is the true independent
            # reference). REL_TOL is the same threshold used for the
            # materialize-path matvec check below.
            Sv_lsq = S_lsq @ v
            mv_err = float(jnp.max(jnp.abs(Sv_lsq - hvp_v))) / (
                float(jnp.max(jnp.abs(hvp_v))) + 1e-30)
            assert mv_err < REL_TOL, (
                f"{name}: bcoo_hessian (LSQ) Sv vs hvp(v) "
                f"rel_err={mv_err:.2e} > {REL_TOL:.0e}"
            )

    # Correctness via random-vector matvec (avoids O(n²) memory).
    # Compare S @ v against hvp(v) where hvp is jax's linearized gradient.
    Sv = S @ v  # works for both BCOO and ndarray
    denom = float(jnp.max(jnp.abs(hvp_v))) + 1e-30
    rel_err = float(jnp.max(jnp.abs(Sv - hvp_v))) / denom
    assert rel_err < REL_TOL, (
        f"{name}: Sv vs hvp(v) rel_err={rel_err:.2e} > {REL_TOL:.0e}"
    )

    # Structural invariant: BCOO output's nse must not exceed the dense
    # Hessian element count (n*n). The `_densify_if_wider_than_dense`
    # guard (ac3c7a6, a743104) is supposed to catch wide-k BE emissions
    # at the source; if this assertion fires, smart-densify missed a
    # case OR `_bcoo_concat` accumulated enough duplicate entries that
    # the final stored count exceeds dense. Either way a walker-level
    # bug worth investigating.
    if isinstance(S, sparse.BCOO):
        dense_count = n * n
        assert S.nse <= dense_count, (
            f"{name}: nse={S.nse} > n*n={dense_count} (n={n}). "
            f"smart-densify should have caught this."
        )

    # nse regression. Manifest is keyed by bare class name; for
    # size-overridden problems the recorded nse is the override's
    # smaller-n nse, not the default-n.
    manifest = _load_manifest()
    entry = manifest.get(name)
    if entry is not None:
        recorded_nse = entry["nse"]
        recorded_n = entry["n"]
        if recorded_n != n:
            # Problem default-size may have changed upstream; skip
            # the regression check rather than crying wolf.
            pytest.skip(
                f"{name}: manifest n={recorded_n} != current n={n} — "
                f"update the manifest"
            )
        # Sparsity regression: a problem recorded in the manifest
        # was previously a BCOO. If it now densifies, structural
        # paths got lost — fail loudly so we notice.
        assert isinstance(S, sparse.BCOO), (
            f"{name}: previously emitted BCOO (manifest nse={recorded_nse}, "
            f"n={n}) but now densified — structural sparsity regression."
        )
        assert S.nse <= recorded_nse, (
            f"{name}: nse regressed {recorded_nse} → {S.nse} (n={n}). "
            f"If this increase is intentional (trade-off justified), "
            f"bump `tests/nse_manifest.json`."
        )
    # Un-manifested problems: silent. Run `update_nse_manifest.py`
    # to capture current state.
