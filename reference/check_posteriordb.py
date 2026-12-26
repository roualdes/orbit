"""Check reference/<model>.json files against posteriordb's reference draws.

posteriordb's reference posteriors are 10 chains x 1,000 thinned draws of
Stan's NUTS. For each parameter in both, compares the mean and the variance
with a z-score that combines both Monte Carlo errors: ours from the ESS
stored in our reference file, posteriordb's taking its 10,000 draws as
independent (they are thinned to near-zero autocorrelation). Under
agreement the z-scores are roughly standard normal, so with a few dozen
parameters a max |z| above about 4 deserves a look.

Usage (from the project root):
  python3 reference/check_posteriordb.py <posteriordb>/posterior_database [model ...]
      [--ref-dir reference]
"""
import argparse
import glob
import io
import json
import math
import os
import re
import statistics
import zipfile


def bridgestan_name(name):
    # posteriordb writes b[1] or a[1,2]; BridgeStan writes b.1 and a.1.2.
    m = re.fullmatch(r"([^\[]+)\[([^\]]+)\]", name)
    return name if m is None else m.group(1) + "." + m.group(2).replace(",", ".")


def load_draws(pdb, model):
    path = os.path.join(pdb, "reference_posteriors", "draws", "draws", model + ".json.zip")
    with zipfile.ZipFile(path) as z:
        chains = json.load(io.TextIOWrapper(z.open(z.namelist()[0])))
    draws = {}
    for chain in chains:
        for name, values in chain.items():
            draws.setdefault(bridgestan_name(name), []).extend(values)
    return draws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("posterior_database")
    ap.add_argument("models", nargs="*")
    ap.add_argument("--ref-dir", default="reference")
    args = ap.parse_args()

    models = args.models or sorted(
        os.path.basename(p)[:-5] for p in glob.glob(os.path.join(args.ref_dir, "*.json"))
        if "names" in json.load(open(p)))
    print(f"{'model':42s} {'matched':>8s} {'max|z| mean':>12s} {'max|z| var':>11s} "
          f"{'|z|>4':>6s}  worst")
    for model in models:
        ref = json.load(open(os.path.join(args.ref_dir, model + ".json")))
        draws = load_draws(args.posterior_database, model)
        zs_mean, zs_var, missing = [], [], []
        for i, name in enumerate(ref["names"]):
            x = draws.get(name)
            if x is None:
                missing.append(name)
                continue
            n = len(x)
            mu = statistics.fmean(x)
            var = statistics.fmean((v - mu) ** 2 for v in x)
            sd_sq = math.sqrt(statistics.fmean(((v - mu) ** 2 - var) ** 2 for v in x))
            se_mean = math.sqrt(ref["sd"][i] ** 2 / ref["ess_mean"][i] + var / n)
            se_var = math.sqrt(ref["sd_sq"][i] ** 2 / ref["ess_sq"][i] + sd_sq ** 2 / n)
            zs_mean.append(((ref["mean"][i] - mu) / se_mean, name))
            zs_var.append(((ref["sd"][i] ** 2 - var) / se_var, name))
        worst = max(zs_mean + zs_var, key=lambda t: abs(t[0]))
        over = sum(abs(z) > 4 for z, _ in zs_mean + zs_var)
        print(f"{model:42s} {len(zs_mean):3d}/{len(ref['names']):<4d} "
              f"{max(abs(z) for z, _ in zs_mean):12.2f} "
              f"{max(abs(z) for z, _ in zs_var):11.2f} {over:6d}  "
              f"{worst[1]} ({worst[0]:+.2f})")
        if missing:
            print(f"    not in posteriordb draws: {', '.join(missing)}")


if __name__ == "__main__":
    main()
