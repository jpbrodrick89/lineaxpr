"""GPU performance probe for the _add_be_dedup variant × extension grid
on NONCVX-class problems.

CPU (Mac M-series) finding: bare `single_gather` wins decisively (~50µs
faster than perfect_perm/perfect_match for NCXUN). HLO proves
perfect_perm and perfect_match are functionally identical; the bare path
keeps each dedup behind a concat+gather barrier that prevents XLA from
fusing across, yielding smaller per-kernel work that's better for CPU
caches.

Hypothesis for GPU: dispatch overhead may flip the trade — the fused
mega-kernel produced by perfect_perm/perfect_match should win, and bare
should be the worst because of N small kernels instead of one big one.

Run on Perlmutter (or any CUDA host) as:

    cd lineaxpr
    uv run python -m benchmarks.gpu_noncvx --reps 10

Toggle the grid:
    --variants single_gather gather_perband boundary_split ...
    --modes bare perfect_perm perfect_match
    --problems NONCVXUN NONCVXU2

Output: tab-separated rows with platform, problem, variant, mode,
best/median/worst µs over `--reps` repeats (each repeat is best of 50
inner iterations).

Recommended: capture the platform/device line from JAX at the top, then
the full table. Paste back into the conversation.
"""
from __future__ import annotations
import argparse, os, sys, subprocess

VARIANTS = ["", "single_gather", "gather_perband",
            "boundary_split", "boundary_split4", "boundary_gather"]
MODES = ["bare", "perfect_perm", "perfect_match"]
PROBLEMS = ["NONCVXUN", "NONCVXU2"]
OVERRIDES = {"YATP1LS": {"N": 20}}


def _mode_env(mode):
    env = {}
    if mode == "perfect_perm":
        env["LINEAXPR_PERFECT_PERM"] = "1"
    elif mode == "perfect_match":
        env["LINEAXPR_COLS_EQ_CONCRETE"] = "1"
    return env


def _bench_one(problem, variant, mode, reps, inner, warmup):
    """Spawn a subprocess so each (variant, mode) gets a fresh JAX cache.
    Avoids cross-config contamination from compile-time caches.
    """
    env = os.environ.copy()
    env.update({
        "EAGER_CONSTANT_FOLDING": "TRUE",
        "LINEAXPR_VARIANT": variant,
    })
    env.update(_mode_env(mode))
    env.pop("LINEAXPR_PERFECT_PERM", None) if mode != "perfect_perm" else None
    env.pop("LINEAXPR_COLS_EQ_CONCRETE", None) if mode != "perfect_match" else None
    code = (
        "import os, time, jax\n"
        "import sif2jax\n"
        "from lineaxpr import bcoo_hessian\n"
        "from jax._src import config\n"
        "jax.config.update('jax_enable_x64', True)\n"
        f"name = {problem!r}\n"
        f"OVERRIDES = {OVERRIDES!r}\n"
        "cls = next((type(p) for p in sif2jax.problems if p.name == name), None)\n"
        "assert cls is not None\n"
        "p = cls(**OVERRIDES.get(name, {}))\n"
        "def f(y):\n"
        "    return p.objective(y, p.args)\n"
        "with config.eager_constant_folding(True):\n"
        "    fn = jax.jit(bcoo_hessian(f)).lower(p.y0).compile()\n"
        "y = jax.device_put(p.y0)\n"
        "def block(o):\n"
        "    for l in jax.tree_util.tree_leaves(o):\n"
        "        jax.block_until_ready(l)\n"
        f"for _ in range({warmup}):\n"
        "    block(fn(y))\n"
        "mins = []\n"
        f"for _ in range({reps}):\n"
        "    t = time.perf_counter()\n"
        f"    for _ in range({inner}):\n"
        "        block(fn(y))\n"
        f"    mins.append((time.perf_counter() - t) * 1e6 / {inner})\n"
        "mins.sort()\n"
        "print('SAMPLES:' + ','.join(f'{m:.2f}' for m in mins))\n"
        "print('DEVICE:' + str(jax.devices()[0]))\n"
        "print('PLATFORM:' + jax.devices()[0].platform)\n"
        "print('N:' + str(p.y0.size))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    if proc.returncode != 0:
        return {"error": proc.stderr[-500:]}
    out = {}
    for line in proc.stdout.splitlines():
        if line.startswith("SAMPLES:"):
            out["mins"] = [float(x) for x in line[len("SAMPLES:"):].split(",")]
        elif line.startswith("DEVICE:"):
            out["device"] = line[len("DEVICE:"):]
        elif line.startswith("PLATFORM:"):
            out["platform"] = line[len("PLATFORM:"):]
        elif line.startswith("N:"):
            out["n"] = int(line[len("N:"):])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    ap.add_argument("--modes", nargs="+", default=MODES)
    ap.add_argument("--problems", nargs="+", default=PROBLEMS)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--inner", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    args = ap.parse_args()

    # Probe device once.
    probe = _bench_one(args.problems[0], "", "bare", reps=1, inner=1, warmup=1)
    platform = probe.get("platform", "?")
    device = probe.get("device", "?")
    print(f"# platform={platform} device={device}")
    print(f"# reps={args.reps}  inner_iters={args.inner}  warmup={args.warmup}")
    print("# columns: problem n variant mode best med p25 p75 worst")
    print()

    for prob in args.problems:
        for var in args.variants:
            for mode in args.modes:
                r = _bench_one(prob, var, mode,
                               reps=args.reps, inner=args.inner,
                               warmup=args.warmup)
                if "error" in r:
                    print(f"{prob}\t?\t{var or 'baseline':<16}\t{mode:<14}\tFAIL: {r['error'][:100]}")
                    continue
                m = r["mins"]
                n = r["n"]
                best = m[0]; worst = m[-1]
                med = m[len(m) // 2]
                p25 = m[len(m) // 4]
                p75 = m[3 * len(m) // 4]
                print(f"{prob}\t{n}\t{var or 'baseline':<16}\t{mode:<14}\t"
                      f"{best:8.1f}\t{med:8.1f}\t{p25:8.1f}\t{p75:8.1f}\t{worst:8.1f}")
                sys.stdout.flush()


if __name__ == "__main__":
    main()
