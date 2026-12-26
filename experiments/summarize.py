"""Summarize orbit-experiment output across replications.

Reads every <output-dir>/<index>/*_metrics.json (from one or more output
directories) and prints, per model, the
median and the 2.5% and 97.5% quantiles over replications of each metric for
each sampler, then the ratio of each sampler's median to the baseline's
(default stan-w1000) with a 95% bootstrap interval (replications resampled
independently within each sampler; runs are not paired).

Usage (from the project root):
  python3 experiments/summarize.py output/stan-w1000 output/apogee-hybrid
  python3 experiments/summarize.py output/stan-w1000 output/apogee-hybrid \
      --metrics ess_bulk_per_total_grad err_ess_mean_per_total_grad
  python3 experiments/summarize.py output/stan-w1000 output/apogee-hybrid --markdown > results.md
"""
import argparse
import glob
import json
import math
import os
import random
import statistics
from collections import defaultdict

DEFAULT_METRICS = [
    "ess_bulk", "ess_tail", "ess_mean", "ess_sd", "max_rhat",
    "err_ess_mean", "err_ess_sq", "hmean_ess_mean", "hmean_ess_sd",
    "rms_z_mean", "rms_z_sq", "rms_rel_err_sd",
    "ess_bulk_per_grad", "ess_tail_per_grad", "ess_mean_per_grad", "ess_sd_per_grad",
    "err_ess_mean_per_grad", "err_ess_sq_per_grad",
    "ess_bulk_per_total_grad", "ess_tail_per_total_grad", "ess_sd_per_total_grad",
    "err_ess_mean_per_total_grad", "err_ess_sq_per_total_grad",
    "ess_bulk_per_sec", "ess_tail_per_sec", "ess_sd_per_sec",
    "ess_bulk_per_total_sec", "ess_tail_per_total_sec", "ess_sd_per_total_sec",
    "warmup_grads", "sampling_grads", "total_grads",
    "warmup_seconds", "sampling_seconds", "total_seconds",
    "divergences", "mean_accept_stat", "min_bfmi", "mean_stepsize",
]
RATIO_METRICS = [
    "ess_bulk_per_grad", "ess_tail_per_grad", "ess_mean_per_grad", "ess_sd_per_grad",
    "err_ess_mean_per_grad", "err_ess_sq_per_grad",
    "ess_bulk_per_total_grad", "ess_tail_per_total_grad", "ess_sd_per_total_grad",
    "err_ess_mean_per_total_grad", "err_ess_sq_per_total_grad",
    "ess_bulk_per_sec", "ess_tail_per_sec", "ess_sd_per_sec",
    "ess_bulk_per_total_sec", "ess_sd_per_total_sec",
]


def quantile(v, p):
    v = sorted(v)
    h = (len(v) - 1) * p
    lo = math.floor(h)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (h - lo) * (v[hi] - v[lo])


def fmt(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "nan"
    a = abs(x)
    if a != 0 and (a >= 1e5 or a < 1e-3):
        return f"{x:.3g}"
    if a >= 100:
        return f"{x:.0f}"
    if a >= 1:
        return f"{x:.4g}"
    return f"{x:.4f}"


def values(rows, metric):
    return [r[metric] for r in rows if r.get(metric) is not None]


def load(output_dirs):
    runs = defaultdict(dict)  # model -> label -> (summary json)
    paths = [p for d in output_dirs for p in glob.glob(os.path.join(d, "*", "*_metrics.json"))]
    for path in sorted(paths):
        with open(path) as f:
            d = json.load(f)
        runs[d["config"]["model_name"]][d["label"]] = d
    return runs


def bootstrap_ratio(a, b, reps=2000, rng=random.Random(1)):
    est = statistics.median(a) / statistics.median(b)
    draws = []
    for _ in range(reps):
        ra = [rng.choice(a) for _ in a]
        rb = [rng.choice(b) for _ in b]
        mb = statistics.median(rb)
        if mb > 0:
            draws.append(statistics.median(ra) / mb)
    return est, quantile(draws, 0.025), quantile(draws, 0.975)


def table(header, rows, markdown):
    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    if markdown:
        lines = ["| " + " | ".join(header) + " |",
                 "|" + "|".join("---" for _ in header) + "|"]
        lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    else:
        def line(r):
            return "  ".join(str(c).ljust(widths[0]) if i == 0 else str(c).rjust(widths[i])
                             for i, c in enumerate(r))
        lines = [line(header)] + [line(r) for r in rows]
    print("\n".join(lines))
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("output_dirs", nargs="+")
    ap.add_argument("--metrics", nargs="*", default=DEFAULT_METRICS)
    ap.add_argument("--baseline", default="stan-w1000")
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args()

    runs = load(args.output_dirs)
    order = lambda labels: sorted(labels, key=lambda l: (l != args.baseline, l))
    for model, by_label in runs.items():
        labels = order(by_label)
        reps = {l: by_label[l]["replications"] for l in labels}
        head = f"## {model}" if args.markdown else f"=== {model}"
        print(head)
        def length(c):
            if "total_grads" in c:
                return f"budget {c['total_grads']} grads"
            return f"{c['iterations'] - c['warmup']} draws"
        print(", ".join(f"{l}: {len(reps[l])} replications x "
                        f"{by_label[l]['config'].get('chains', 4)} chains, "
                        f"{length(by_label[l]['config'])}"
                        for l in labels))
        ref = by_label[labels[0]].get("reference")
        print(f"reference: {ref}" if ref else "reference: none")
        print("median [2.5%, 97.5%] over replications\n")

        rows = []
        for m in args.metrics:
            row = [m]
            for l in labels:
                v = values(reps[l], m)
                row.append(f"{fmt(statistics.median(v))} [{fmt(quantile(v, 0.025))}, "
                           f"{fmt(quantile(v, 0.975))}]" if v else "nan")
            rows.append(row)
        rows.append(["pooled_err_ess_mean"] + [
            fmt(by_label[l]["summary"]["pooled"].get("pooled_err_ess_mean")) for l in labels])
        rows.append(["pooled_err_ess_sq"] + [
            fmt(by_label[l]["summary"]["pooled"].get("pooled_err_ess_sq")) for l in labels])
        table(["metric"] + labels, rows, args.markdown)

        if args.baseline in by_label and len(labels) > 1:
            print(f"ratio of medians to {args.baseline} [95% bootstrap interval]\n")
            rows = []
            base = reps[args.baseline]
            for m in RATIO_METRICS:
                b = values(base, m)
                if not b or statistics.median(b) <= 0:
                    continue
                row = [m]
                for l in labels[1:]:
                    a = values(reps[l], m)
                    if not a:
                        row.append("nan")
                        continue
                    est, lo, hi = bootstrap_ratio(a, b)
                    row.append(f"{est:.2f} [{lo:.2f}, {hi:.2f}]")
                rows.append(row)
            table(["metric"] + labels[1:], rows, args.markdown)


if __name__ == "__main__":
    main()
