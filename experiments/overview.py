"""One table across models for a budget-mode comparison.

For each model and arm: the pooled error-implied ESS, 1 / mean_r(rms_z_r^2),
of the mean and of the second moment, as a ratio to a baseline arm (default
stan-w1000) with 95% bootstrap intervals over replications. Every arm has
the same gradient budget, so these are ratios per gradient; the per-second
columns scale them by the ratio of median total seconds. Also the number of
replications whose max R-hat exceeds --rhat-cut ("stuck": typically a chain
caught in a minor mode or not yet mixed), the median max R-hat and
divergences per replication. A few stuck replications dominate the pooled
error ESS; --converged drops them from every arm before pooling, which
measures efficiency given convergence (report the stuck counts alongside).

Usage (from the project root):
  python3 experiments/overview.py output/stan-w1000 output/apogee-hybrid
      [--baseline stan-w1000]
      [--rhat-cut 1.05] [--converged] [--markdown]
"""
import argparse
import glob
import json
import os
import random
import statistics
from collections import defaultdict


def pooled(rms):
    return 1.0 / statistics.fmean(r * r for r in rms)


def quantile(v, p):
    v = sorted(v)
    h = (len(v) - 1) * p
    lo = int(h)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (h - lo) * (v[hi] - v[lo])


def ratio_ci(a, b, reps=2000, seed=1):
    rng = random.Random(seed)
    r = [pooled([rng.choice(a) for _ in a]) / pooled([rng.choice(b) for _ in b])
         for _ in range(reps)]
    return quantile(r, 0.025), quantile(r, 0.975)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("output_dirs", nargs="+")
    ap.add_argument("--baseline", default="stan-w1000")
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--rhat-cut", type=float, default=1.05)
    ap.add_argument("--converged", action="store_true",
                    help="pool only replications with max R-hat <= --rhat-cut")
    args = ap.parse_args()

    runs = defaultdict(dict)
    paths = [p for d in args.output_dirs
             for p in glob.glob(os.path.join(d, "*", "*_metrics.json"))]
    for path in paths:
        with open(path) as f:
            d = json.load(f)
        # A model's arm may be split over several jobs (TIDE configs).
        runs[d["config"]["model_name"]].setdefault(d["label"], []).extend(
            d["replications"])

    header = ["model", "arm", "reps", "stuck", "ESS mean", "ESS 2nd", "x mean / grad",
              "x 2nd / grad", "x mean / sec", "x 2nd / sec", "max R-hat", "div"]
    rows = []
    for model in sorted(runs, key=str.lower):
        arms = runs[model]
        if args.baseline not in arms:
            continue
        def keep(reps):
            if not args.converged:
                return reps
            return [r for r in reps if r["max_rhat"] <= args.rhat_cut]

        base = keep(arms[args.baseline])
        if not base:
            continue
        base_sec = statistics.median(r["total_seconds"] for r in base)
        order = [args.baseline] + sorted(a for a in arms if a != args.baseline)
        for arm in order:
            stuck = sum(r["max_rhat"] > args.rhat_cut for r in arms[arm])
            reps = keep(arms[arm])
            if not reps:
                rows.append([model if arm == order[0] else "", arm, "0",
                             str(stuck)] + [""] * (len(header) - 4))
                continue
            m = [r["rms_z_mean"] for r in reps]
            s = [r["rms_z_sq"] for r in reps]
            row = [model if arm == order[0] else "", arm, str(len(reps)),
                   str(stuck),
                   f"{pooled(m):.0f}", f"{pooled(s):.0f}"]
            if arm == args.baseline:
                row += ["", "", "", ""]
            else:
                sec = base_sec / statistics.median(r["total_seconds"] for r in reps)
                for key_a, key_b in ((m, [r["rms_z_mean"] for r in base]),
                                     (s, [r["rms_z_sq"] for r in base])):
                    lo, hi = ratio_ci(key_a, key_b)
                    row.append(f"{pooled(key_a) / pooled(key_b):.2f} [{lo:.2f}, {hi:.2f}]")
                for key_a, key_b in ((m, [r["rms_z_mean"] for r in base]),
                                     (s, [r["rms_z_sq"] for r in base])):
                    row.append(f"{sec * pooled(key_a) / pooled(key_b):.2f}")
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


if __name__ == "__main__":
    main()
