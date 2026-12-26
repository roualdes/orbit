"""One table across models comparing arms against a Stan baseline.

For each model and arm: the pooled error-implied ESS, 1 / mean_r(rms_z_r^2),
of the mean and of the second moment, and its ratio to the baseline arm per
gradient, with 95% bootstrap intervals over replications. Per gradient means
each side's pooled ESS divided by its mean total gradients per replication
(warmup included), bootstrapped together; in budget mode both arms spend
about the same gradients, so this is close to the plain ratio. "grads" is
the arm's median total gradients per replication relative to the
baseline's, and the per-second columns are ratios of pooled ESS per median
total second. Also the number of replications whose max R-hat exceeds
--rhat-cut ("stuck": typically a chain caught in a minor mode or not yet
mixed), the median max R-hat and divergences per replication. A few stuck
replications dominate the pooled error ESS; --converged drops them from
every arm before pooling, which measures efficiency given convergence
(report the stuck counts alongside).

Error metrics come from the run, or, for a replication run without a
reference that saved its draw moments (save_moments), from
<reference-dir>/<model>.json if it exists now. A model without error
metrics in every replication of both arms falls back to estimated ESS: the
mean over replications of hmean_ess_mean and hmean_ess_sd (harmonic means
over parameters of the estimated ESS of the mean and of the sd), marked
"est" in the "ESS" column. The last lines give each arm's geometric mean
over models of the per-gradient ratios, separately for "err" and "est".

The baseline is --baseline, or per model the first of stan-w1000 and
stan-default that it has.

Usage (from the project root):
  python3 experiments/overview.py output/stan-w1000 output/apogee-hybrid
      [--baseline stan-w1000] [--reference-dir reference]
      [--rhat-cut 1.05] [--converged] [--markdown]
"""
import argparse
import glob
import json
import math
import os
import random
import statistics
from collections import defaultdict

BASELINES = ["stan-w1000", "stan-default"]
HERE = os.path.dirname(os.path.abspath(__file__))


def quantile(v, p):
    v = sorted(v)
    h = (len(v) - 1) * p
    lo = int(h)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (h - lo) * (v[hi] - v[lo])


def load_reference(ref_dir, model, cache):
    if model not in cache:
        path = os.path.join(ref_dir, model + ".json")
        cache[model] = None
        if os.path.exists(path):
            with open(path) as f:
                cache[model] = json.load(f)
    return cache[model]


def fill_errors(rep, ref):
    """rms_z_mean and rms_z_sq from saved draw moments, as compute_metrics."""
    if rep.get("rms_z_mean") is not None or ref is None:
        return
    xbar, m2c = rep.get("draw_mean"), rep.get("draw_m2")
    if xbar is None or m2c is None or len(xbar) != len(ref["mean"]):
        return
    zm = zs = 0.0
    for x, m2, mu, sd, sd_sq in zip(xbar, m2c, ref["mean"], ref["sd"], ref["sd_sq"]):
        zm += ((x - mu) / sd) ** 2
        zs += ((m2 + (x - mu) ** 2 - sd * sd) / sd_sq) ** 2
    rep["rms_z_mean"] = math.sqrt(zm / len(xbar))
    rep["rms_z_sq"] = math.sqrt(zs / len(xbar))


def has_errors(reps):
    return all(r.get("rms_z_mean") is not None and r.get("rms_z_sq") is not None
               for r in reps)


def ess(reps, key, source):
    """Pooled ESS over replications: error-implied or mean estimated."""
    if source == "err":
        return 1.0 / statistics.fmean(r[key] ** 2 for r in reps)
    return statistics.fmean(r[key] for r in reps)


def per_grad(reps, key, source):
    return ess(reps, key, source) / statistics.fmean(r["total_grads"] for r in reps)


def ratio_ci(a, b, key, source, n=2000, seed=1):
    rng = random.Random(seed)
    r = [per_grad([rng.choice(a) for _ in a], key, source) /
         per_grad([rng.choice(b) for _ in b], key, source) for _ in range(n)]
    return quantile(r, 0.025), quantile(r, 0.975)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("output_dirs", nargs="+")
    ap.add_argument("--baseline", default=None,
                    help="baseline arm label (default: per model, the first "
                         "of " + ", ".join(BASELINES) + " present)")
    ap.add_argument("--reference-dir", default=os.path.join(HERE, "..", "reference"))
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--rhat-cut", type=float, default=1.05)
    ap.add_argument("--converged", action="store_true",
                    help="pool only replications with max R-hat <= --rhat-cut")
    args = ap.parse_args()

    runs = defaultdict(dict)
    refs = {}
    paths = [p for d in args.output_dirs
             for p in glob.glob(os.path.join(d, "*", "*_metrics.json"))]
    for path in paths:
        with open(path) as f:
            d = json.load(f)
        model = d["config"]["model_name"]
        for r in d["replications"]:
            fill_errors(r, load_reference(args.reference_dir, model, refs))
        # A model's arm may be split over several jobs (TIDE configs).
        runs[model].setdefault(d["label"], []).extend(d["replications"])

    header = ["model", "arm", "reps", "stuck", "ESS", "ESS mean", "ESS 2nd", "grads",
              "x mean / grad", "x 2nd / grad", "x mean / sec", "x 2nd / sec",
              "max R-hat", "div"]
    rows = []
    ratios = defaultdict(list)  # (arm, source, moment) -> per-grad ratios
    for model in sorted(runs, key=str.lower):
        arms = runs[model]
        baseline = args.baseline or next((b for b in BASELINES if b in arms), None)
        if baseline not in arms:
            continue

        def keep(reps):
            if not args.converged:
                return reps
            return [r for r in reps if r["max_rhat"] is not None
                    and r["max_rhat"] <= args.rhat_cut]

        base = keep(arms[baseline])
        if not base:
            continue
        source = "err" if all(has_errors(keep(reps)) for reps in arms.values()) else "est"
        keys = (("rms_z_mean", "rms_z_sq") if source == "err"
                else ("hmean_ess_mean", "hmean_ess_sd"))
        base_sec = statistics.median(r["total_seconds"] for r in base)
        base_grads = statistics.median(r["total_grads"] for r in base)
        order = [baseline] + sorted(a for a in arms if a != baseline)
        for arm in order:
            stuck = sum(r["max_rhat"] is None or r["max_rhat"] > args.rhat_cut
                        for r in arms[arm])
            reps = keep(arms[arm])
            name = model if arm == order[0] else ""
            if not reps:
                rows.append([name, arm, "0", str(stuck)] + [""] * (len(header) - 4))
                continue
            row = [name, arm, str(len(reps)), str(stuck), source]
            row += [f"{ess(reps, k, source):.0f}" for k in keys]
            if arm == baseline:
                row += [""] * 5
            else:
                row.append(f"{statistics.median(r['total_grads'] for r in reps) / base_grads:.2f}")
                for k, moment in zip(keys, ("mean", "2nd")):
                    v = per_grad(reps, k, source) / per_grad(base, k, source)
                    lo, hi = ratio_ci(reps, base, k, source)
                    row.append(f"{v:.2f} [{lo:.2f}, {hi:.2f}]")
                    ratios[(arm, source, moment)].append(v)
                sec = base_sec / statistics.median(r["total_seconds"] for r in reps)
                for k in keys:
                    row.append(f"{sec * ess(reps, k, source) / ess(base, k, source):.2f}")
            row.append(f"{statistics.median(r['max_rhat'] for r in reps):.3f}")
            row.append(f"{statistics.median(r['divergences'] for r in reps):.0f}")
            rows.append(row)

    if args.markdown:
        print("| " + " | ".join(header) + " |")
        print("|" + "|".join("---" for _ in header) + "|")
        for r in rows:
            print("| " + " | ".join(r) + " |")
    else:
        w = [max(len(r[i]) for r in [header] + rows) for i in range(len(header))]
        for r in [header] + rows:
            print("  ".join(c.ljust(w[i]) if i < 2 else c.rjust(w[i])
                            for i, c in enumerate(r)))
    if ratios:
        print()
    for (arm, source, moment), v in sorted(ratios.items()):
        gm = math.exp(statistics.fmean(math.log(x) for x in v))
        print(f"Geometric mean over {len(v)} models ({source}), {arm}, "
              f"x {moment} / grad: {gm:.2f} (min {min(v):.2f})"
              + ("  " if args.markdown else ""))


if __name__ == "__main__":
    main()
