"""Write the configs for the tier 1 posteriordb comparison.

Step 1 writes experiments/config-posteriordb-pilot.json: Stan with its
defaults (1,000 warmup and 1,000 sampling iterations, 4 chains) on each
model, a few replications, to measure what a default Stan run costs.

Step 1 on TIDE (tide-pilot) writes experiments/config-<set>-pilot-tide.json
instead: both arms with Stan's defaults and no gradient budget (Orbit at
the same iterations, warmup and chains, with the hybrid's settings),
labelled stan-default and apogee-hybrid-default, --reps replications per
model and arm, one replication per job. No timings exist yet to size jobs
by, and one replication per job bounds what an eviction costs. Jobs are in
replication-major order, so the first replication of every model and arm
finishes first. Each job saves its per-parameter draw moments
(save_moments), so error metrics can be computed once reference moments
exist (experiments/overview.py does). Its stan-default arm is also the
pilot for the later steps.

Step 2 reads the pilot's output and writes two budget-mode configs, with each
model's budget per chain set to the median gradients per chain of the default
Stan run, so both arms have the same cost:
  experiments/config-stan-w1000.json     stan-w1000, Stan's defaults
  experiments/config-apogee-hybrid.json  apogee-hybrid-s128-wcap256-w1000
Replications per model are sized so one job takes about --job-minutes,
within [--min-reps, --max-reps].

Step 3 (TIDE) reads the same pilot and writes one config holding both arms,
experiments/config-tide.json (or config-<set>-tide.json): --reps
replications per model and arm, split into jobs of about --pod-minutes each
on TIDE, longest first. TIDE runs pods at the opportunistic priority, so a
pod can be evicted, and its job then restarts from its first replication;
short jobs bound what an eviction costs. A job's estimated time is the
pilot's seconds per replication x --slowdown (TIDE's cores against the pilot
machine's) x the arm's cost per second against Stan (APOGEE_SECONDS for the
hybrid). Every job has its own seed, and its chains' seeds also mix in its
index. experiments/overview.py pools a model's jobs by arm label.

Step 4 (references, TIDE) reads the same pilot and writes
experiments/config-<set>-references.json for orbit-reference-tide.yaml: one
entry per model without a reference/<model>.json (all with --redo), each a
long run of Stan's NUTS (orbit-reference run) sized so every parameter's
mean and sd reach about --target-ess. A model's ESS per iteration is the
pilot's smallest ESS (mean, sd or bulk, over parameters, median over
replications) per draw; draws are thinned to about half the autocorrelation
time this implies, or more when a model's draws would not fit in
--max-memory-mb, since `combine` holds them all. A model whose pilot
diverged gets target_accept 0.99, which is guessed to double its cost. A
model whose chains would run longer than --max-hours on TIDE is cut to fit,
and its expected ESS is reported.

The committed configs are the ones that produced output/stan-w1000 and
output/apogee-hybrid (the pilot's output was not kept). Rerunning step 2 on a
new pilot gives the same arms, but budgets, replications and the hybrid's
seeds and job order may differ.

Usage (from the project root):
  python3 experiments/make_config_posteriordb.py pilot
  for i in $(seq 0 10); do ./build/experiments/orbit-experiment \
      --config experiments/config-posteriordb-pilot.json --index $i \
      --output-dir output/posteriordb-pilot; done
  python3 experiments/make_config_posteriordb.py config output/posteriordb-pilot
  python3 experiments/make_config_posteriordb.py tide output/posteriordb-pilot
  python3 experiments/make_config_posteriordb.py references output/posteriordb-pilot
  python3 experiments/make_config_posteriordb.py --set fisher tide-pilot
Other model sets: --set curved or --set fisher before the step. The later
steps read only the pilot's stan-default jobs, pooled over jobs, so the
TIDE pilot's output works as <pilot-dir>.
"""
import argparse
import glob
import json
import math
import os
import statistics

MODELS = [
    "Rate_1_data-Rate_1_model",
    "sblri-blr",
    "sblrc-blr",
    "earnings-logearn_interaction",
    "diamonds-diamonds",
    "eight_schools-eight_schools_noncentered",
    "low_dim_gauss_mix-low_dim_gauss_mix",
    "gp_pois_regr-gp_pois_regr",
    "mcycle_gp-accel_gp",
    "hudson_lynx_hare-lotka_volterra",
    "arK-arK",
]


def read_list(path):
    """Posterior names in a list file, one per line, # comments."""
    with open(path) as f:
        return [s for s in (line.split("#")[0].strip() for line in f) if s]


# Curved-ridge models, where orbit's mean anchor is predicted to hurt.
# fisher: the 114 posteriors in the results of Seyboldt, Carlson & Carpenter
# (2026), arXiv:2603.18845; see the list file's header.
SETS = {"tier1": MODELS, "curved": ["rosenbrock", "garch", "arma11"],
        "fisher": read_list(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "posteriordb-fisher-hmc.txt"))}
CHAINS = 4
# Seconds per replication of the hybrid against stan-w1000 at the same
# gradient budget: the largest ratio in output/stan-w1000 vs
# output/apogee-hybrid was 1.63 (mcycle_gp).
APOGEE_SECONDS = 1.7
HYBRID = {"segments": 0, "anchor": "radial", "move": "shift",
          "warmup_anchor": "tracking", "max_length": 2048,
          "warmup_max_length": 256, "nuts_switch_length": 128,
          "nuts_switch_fraction": 0.5}
# (sampler, label, base seed, extra keys, seconds per replication vs Stan)
ARMS = [
    ("stan", "stan-w1000", 5000, {}, 1.0),
    ("apogee", "apogee-hybrid-s128-wcap256-w1000", 7000, HYBRID, APOGEE_SECONDS),
]


def config_path(args, name):
    """experiments/config-<name>.json, or config-<set>-<name>.json."""
    if args.set == "tier1":
        return f"experiments/config-{name}.json"
    return f"experiments/config-{args.set}-{name}.json"


def write(path, jobs, compact=False):
    """Write jobs as JSON; compact puts one job per line, for large TIDE
    configs (a ConfigMap holds at most 1 MiB)."""
    with open(path, "w") as f:
        if compact:
            f.write("[\n" + ",\n".join(json.dumps(j, separators=(",", ":"))
                                       for j in jobs) + "\n]\n")
        else:
            json.dump(jobs, f, indent=1)
            f.write("\n")
    print(f"wrote {path}: {len(jobs)} jobs")


def pilot(args):
    jobs = [{"model_name": m, "sampler": "stan", "label": "stan-default",
             "seed": 4000 + i, "warmup": 1000, "iterations": 2000,
             "chains": CHAINS, "replications": args.pilot_reps,
             "save_chains": False}
            for i, m in enumerate(SETS[args.set])]
    write(config_path(args, "posteriordb-pilot" if args.set == "tier1" else "pilot"),
          jobs)


PILOT_LABEL = "stan-default"


def read_pilot(pilot_dir):
    """Per model: the pilot's stan-default metrics files, pooled over jobs."""
    pilots = {}
    for path in glob.glob(os.path.join(pilot_dir, "*", "*_metrics.json")):
        with open(path) as f:
            d = json.load(f)
        if d["label"] == PILOT_LABEL:
            pilots.setdefault(d["config"]["model_name"], []).append(d)
    return pilots


def pilot_costs(args):
    """Per model: (budget in gradients per chain, pilot seconds per rep)."""
    costs = {}
    for model, files in read_pilot(args.pilot_dir).items():
        reps = [r for d in files for r in d["replications"]]
        grads = statistics.median(r["total_grads"] for r in reps) / CHAINS
        seconds = statistics.median(r["total_seconds"] for r in reps)
        # Round the budget up to two significant figures.
        scale = 10 ** max(0, math.floor(math.log10(grads)) - 1)
        costs[model] = (int(math.ceil(grads / scale) * scale), seconds)
    models = SETS[args.set]
    missing = [m for m in models if m not in costs]
    if missing:
        raise SystemExit(f"no pilot output for: {', '.join(missing)}")
    return models, costs


def make_job(model, budget, reps, sampler, label, seed, extra):
    job = {"model_name": model, "warmup": 1000, "total_grads": budget,
           "min_draws": 100, "chains": CHAINS, "replications": reps,
           "sampler": sampler, "label": label, "seed": seed,
           "save_chains": False}
    job.update(extra)
    return job


def tide_pilot(args):
    """Both arms at Stan's defaults, no budget, one replication per job."""
    jobs = []
    for j in range(args.reps):
        for i, model in enumerate(SETS[args.set]):
            for k, (sampler, label, extra) in enumerate(
                    [("stan", "stan-default", {}),
                     ("apogee", "apogee-hybrid-default", HYBRID)]):
                job = {"model_name": model, "sampler": sampler, "label": label,
                       "seed": 10_000_000 * (k + 1) + 1000 * i + j,
                       "warmup": 1000, "iterations": 2000, "chains": CHAINS,
                       "replications": 1, "save_chains": False,
                       "save_moments": True}
                job.update(extra)
                jobs.append(job)
    write(config_path(args, "pilot-tide"), jobs, compact=True)


def config(args):
    models, costs = pilot_costs(args)
    paths = [config_path(args, "stan-w1000"), config_path(args, "apogee-hybrid")]
    configs = {path: [] for path in paths}
    print(f"{'model':42s} {'grads/chain':>12s} {'s/rep':>8s} {'reps':>5s}")
    for i, model in enumerate(models):
        budget, seconds = costs[model]
        reps = int(min(args.max_reps,
                       max(args.min_reps, args.job_minutes * 60 / max(seconds, 1e-9))))
        print(f"{model:42s} {budget:12d} {seconds:8.2f} {reps:5d}")
        for path, (sampler, label, seed, extra, _) in zip(paths, ARMS):
            configs[path].append(make_job(
                model, budget, reps, sampler, label,
                seed + (10 * i if sampler == "stan" else i), extra))
    for path, jobs in configs.items():
        write(path, jobs)


def tide(args):
    models, costs = pilot_costs(args)
    jobs = []  # (estimated seconds, job)
    print(f"{'model':42s} {'arm':>7s} {'est s/rep':>10s} {'reps/job':>9s} {'jobs':>5s}")
    total_seconds = 0.0
    for i, model in enumerate(models):
        budget, seconds = costs[model]
        for k, (sampler, label, _, extra, factor) in enumerate(ARMS):
            per_rep = seconds * args.slowdown * factor
            chunk = max(1, min(args.reps,
                               int(args.pod_minutes * 60 // max(per_rep, 1e-9))))
            n_jobs = math.ceil(args.reps / chunk)
            print(f"{model:42s} {sampler:>7s} {per_rep:10.1f} {chunk:9d} {n_jobs:5d}")
            for j in range(n_jobs):
                reps = min(chunk, args.reps - j * chunk)
                jobs.append((per_rep * reps, make_job(
                    model, budget, reps, sampler, label,
                    1_000_000 * (k + 1) + 1000 * i + j, extra)))
            total_seconds += per_rep * args.reps
    jobs.sort(key=lambda t: -t[0])
    write(config_path(args, "tide"), [job for _, job in jobs])
    print(f"completions: {len(jobs)}; estimated {total_seconds / 3600:.1f} "
          f"core-hours, longest job {jobs[0][0] / 60:.0f} min")


def references(args):
    pilots = read_pilot(args.pilot_dir)
    models = [m for m in SETS[args.set]
              if args.redo or not os.path.exists(f"reference/{m}.json")]
    missing = [m for m in models if m not in pilots]
    if missing:
        raise SystemExit(f"no pilot output for: {', '.join(missing)}")
    cap = args.max_memory_mb * 2**20
    rows = []  # (hours, gb, note, job)
    for i, model in enumerate(models):
        reps, warmup_its = [], []
        for d in pilots[model]:
            reps += d["replications"]
            warmup_its += [d["config"]["warmup"]] * len(d["replications"])
        med = statistics.median
        per_draw = min(1.0, med(
            min(r[k] for k in ("ess_mean", "ess_sd", "ess_bulk") if r[k] is not None)
            / (r["chains"] * r["draws_per_chain"]) for r in reps))
        sec_draw = med(r["sampling_seconds"] / (r["chains"] * r["draws_per_chain"])
                       for r in reps)
        sec_warm = med(r["warmup_seconds"] / (r["chains"] * w)
                       for r, w in zip(reps, warmup_its))
        diverged = any(r["divergences"] > 0 for r in reps)
        factor = args.slowdown * (2.0 if diverged else 1.0)
        params = int(max(r["parameters"] for r in reps))

        iters = math.ceil(args.target_ess * args.margin / (args.chains * per_draw))
        notes = []
        budget = args.max_hours * 3600 / factor - sec_warm * args.warmup
        if sec_draw * iters > budget:
            iters = max(1000, int(budget / sec_draw))
            notes.append(f"time-capped, ESS ~{iters * args.chains * per_draw / args.margin:,.0f}")
        thin = max(1, math.floor(1 / (2 * per_draw)))
        if args.chains * params * math.ceil(iters / thin) * 8 > cap:
            thin = math.ceil(args.chains * params * iters * 8 / cap)
            notes.append("thinned for memory")
        draws = math.ceil(iters / thin)
        hours = (sec_warm * args.warmup + sec_draw * draws * thin) * factor / 3600
        gb = args.chains * params * draws * 8 / 2**30
        rows.append((hours, gb, "; ".join(notes), {
            "model_name": model, "chains": args.chains, "warmup": args.warmup,
            "draws": draws, "thin": thin,
            "target_accept": 0.99 if diverged else 0.9, "max_tree_depth": 10,
            "seed": 2_000_000 + 1000 * i}))
    rows.sort(key=lambda t: -t[0])
    print(f"{'model':52s} {'ESS/it':>7s} {'iters':>9s} {'thin':>5s} {'accept':>6s} "
          f"{'hours':>6s} {'GB':>5s}")
    for hours, gb, note, job in rows:
        per_it = args.target_ess * args.margin / (job["chains"] * job["draws"] * job["thin"])
        print(f"{job['model_name']:52s} {per_it:7.3f} {job['draws'] * job['thin']:9d} "
              f"{job['thin']:5d} {job['target_accept']:6.2f} {hours:6.2f} {gb:5.2f}  {note}")
    write(config_path(args, "references"), [job for *_, job in rows])
    if rows:
        print(f"completions: {len(rows)}; estimated "
              f"{sum(h for h, *_ in rows) * args.chains:.0f} core-hours, longest pod "
              f"{rows[0][0]:.1f} h, most draws held {max(g for _, g, *_ in rows):.2f} GB "
              f"(the pod's memory and scratch must exceed this)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=sorted(SETS), default="tier1",
                    help="model set; tier1 writes the committed config names")
    sub = ap.add_subparsers(dest="step", required=True)
    p = sub.add_parser("pilot")
    p.add_argument("--pilot-reps", type=int, default=3)
    c = sub.add_parser("config")
    c.add_argument("pilot_dir")
    c.add_argument("--job-minutes", type=float, default=10.0)
    c.add_argument("--min-reps", type=int, default=10)
    c.add_argument("--max-reps", type=int, default=100)
    tp = sub.add_parser("tide-pilot")
    tp.add_argument("--reps", type=int, default=10,
                    help="replications per model and arm (one job each)")
    t = sub.add_parser("tide")
    t.add_argument("pilot_dir")
    t.add_argument("--reps", type=int, default=100,
                   help="replications per model and arm")
    t.add_argument("--pod-minutes", type=float, default=45.0,
                   help="target estimated minutes per job on TIDE")
    t.add_argument("--slowdown", type=float, default=1.5,
                   help="TIDE seconds per pilot-machine second (a guess "
                        "until measured)")
    r = sub.add_parser("references")
    r.add_argument("pilot_dir")
    r.add_argument("--target-ess", type=float, default=100_000,
                   help="ESS wanted for every parameter's mean and sd")
    r.add_argument("--margin", type=float, default=1.25,
                   help="extra draws for error in the pilot's ESS")
    r.add_argument("--chains", type=int, default=8)
    r.add_argument("--warmup", type=int, default=2000)
    r.add_argument("--max-hours", type=float, default=12.0,
                   help="longest estimated pod on TIDE (evictions restart it)")
    r.add_argument("--max-memory-mb", type=float, default=2048,
                   help="most draws a model may hold (all chains)")
    r.add_argument("--slowdown", type=float, default=1.5,
                   help="TIDE seconds per pilot-machine second")
    r.add_argument("--redo", action="store_true",
                   help="include models that already have a reference")
    args = ap.parse_args()
    {"pilot": pilot, "tide-pilot": tide_pilot, "config": config, "tide": tide,
     "references": references}[args.step](args)


if __name__ == "__main__":
    main()
