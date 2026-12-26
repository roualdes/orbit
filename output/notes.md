# orbit: working notes

These notes were the README until 2026-12-26. They describe the samplers, the
code layout, how to build and run everything, and the current results; they
are kept up to date as the work changes. Paths are relative to the project
root, and commands run from there.

Orbit-window HMC, `orbit::ApogeeWindow`: a NUTS-like dynamic transition whose
window is start-invariant, so it needs no Metropolis-Hastings correction and
no U-turn checks (see "Orbit windows" below). Warmup is a hybrid: Stan's NUTS
until trajectories get long, then apogee windows.

The only comparison sampler is base Stan: diagonal-metric multinomial NUTS
(`include/stan.hpp`, from klhr). Both samplers run their warmup through one
class, `StanWarmup` (dual-averaged step size, windowed Welford diagonal
metric, step-size search after each metric update), and the hybrid warmup's
NUTS phase uses the same tree code as `orbit::Stan` (`include/nuts.hpp`), so
the samplers differ only in the transition.

On eleven posteriordb models at Stan's default gradient budget, the hybrid
apogee sampler has a geometric mean of about 1.95x Stan's bulk ESS per
gradient, with no model below Stan on bulk ESS. `output/summary.md` has the
error-implied ESS ratios (see "posteriordb models" below).

## Layout

- `include/`: the methods.
  - `apogee.hpp`: orbit-window HMC, `orbit::ApogeeWindow`.
  - `nuts.hpp`: Stan's NUTS tree, shared by `orbit::Stan` and the hybrid
    warmup of `orbit::ApogeeWindow`.
  - `stan.hpp`: base Stan NUTS, `orbit::Stan`.
  - `stan_warmup.hpp`: Stan's warmup, `StanWarmup`, shared by both.
  - `diagnostics.hpp`: bulk-, tail-, mean- and sd-ESS, rank-normalized split
    R-hat (Vehtari et al. 2021), and E-BFMI. Ported from ArviZ 1.4 and
    matching it to about 1e-15 relative.
  - `chain.hpp`: `run_chain` runs one chain and records its traces, plus
    gradients and seconds for warmup and sampling separately.
  - `metrics.hpp`: `compute_metrics` summarizes a set of chains and
    `summarize_replications` summarizes several sets (see below).
  - `reference.hpp`: loads known posterior moments for error metrics.
- `examples/`: local development: `apogee` and `stan` on one model.
- `experiments/`: `orbit-experiment` runs one job from a JSON array of jobs
  and writes HDF5. `orbit-reference` makes reference moments from long Stan
  runs (see "posteriordb models" below). `overview.py` and `summarize.py`
  summarize output; `make_config_posteriordb.py` writes the configs.
- `stan/`: Stan models and data: from klhr, plus the tier 1 and `fisher`
  posteriordb posteriors, named `<data>-<model>` as in posteriordb.
- `posteriordb/` (not tracked): posteriordb's posteriors, models, data and
  reference draws at the commit in `posteriordb/COMMIT`.
- `reference/`: means, sds and sds of `(x - mean)^2` for error metrics.
  `make_reference.py` writes the exact ones (`normal`, `one_normal`,
  `ill-normal`, `funnel`, `corr-normal`) and documents each formula; rerun it
  after changing a model's dimension. `make_posteriordb_references.sh` writes
  the posteriordb ones from long Stan runs.
- `output/`: the current results. `stan-w1000` and `apogee-hybrid` are the
  posteriordb comparison, `summary.md` its table, and `reference` the raw long
  Stan runs behind `reference/*.json`.
- `dynamic_trajectory_hmc.typ`: notes on dynamic stopping rules and detailed
  balance. `robust-hmc.typ`: the earlier one-trajectory method with a fixed
  `1/l²` length law, which is no longer in the code.

## Build

Needs CMake ≥ 3.14, a C++20 compiler, and HDF5 for the experiments
(`brew install hdf5`; pass `-DORBIT_BUILD_EXPERIMENTS=OFF` to skip them).
Other dependencies (Eigen, mcmcpp, dylib, CLI11, HighFive, nlohmann/json) are
fetched by CMake. `-DORBIT_S3=ON` adds `--s3-bucket` to `orbit-experiment`
and `orbit-reference run`, which upload their output to S3 (it downloads a
prebuilt minio-cpp); the TIDE image (`Dockerfile`, `orbit-tide.yaml`,
`orbit-reference-tide.yaml`) is built this way.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
```

```bash
cmake --build build -j8
```

Models are compiled with BridgeStan (a version with `bs_param_initialize`),
for example:

```bash
make -C ~/bridgestan $PWD/stan/normal_model.so $PWD/stan/funnel_model.so
```

Stan's ODE solvers do not support the nested autodiff that
`BRIDGESTAN_AD_HESSIAN=true` turns on, so build the Lotka-Volterra model
without it:

```bash
make -C ~/bridgestan BRIDGESTAN_AD_HESSIAN= $PWD/stan/hudson_lynx_hare-lotka_volterra_model.so
```

## Run

From the project root, since models are looked up as `./stan/<name>_model.so`:

```bash
./build/examples/apogee --model normal
```

```bash
./build/experiments/orbit-experiment --config experiments/config-apogee-hybrid.json --index 0 --output-dir output/apogee-hybrid
```

Experiment job keys: `model_name`, `sampler` (`stan` or `apogee`), `seed`,
`iterations` (per chain, warmup included), `warmup`, and optionally `chains`
(default 4), `replications` (default 1; each is a fresh set of chains),
`target_accept`, `label` (names the output; defaults to `stan` or
`apogee-<anchor>-<move>-K<segments>`), and `save_chains` (default true; false
skips writing per-chain traces, which are large for big models), and
`save_moments` (default false; true writes each replication's
per-parameter draw means and second central moments to the metrics JSON,
for error metrics against a reference made later). For
`apogee` also `segments`, `anchor` (`radial` or `potential`), `move`
(`multinomial`, `antithetic` or `shift`, default `shift`), `warmup_anchor`
(`tracking`, the default, or `metric_mean`), `shift_min`, `max_length` (the
cap on states in a window), `warmup_max_length` (the cap in warmup's metric
windows, default 256; 0 uses `max_length`), and `nuts_switch_length` and
`nuts_switch_fraction` (default 128 and 0.5; see the warmup paragraph below;
`nuts_switch_length` 0 runs apogee windows throughout warmup).

Budget mode replaces `iterations` with `total_grads`, a gradient budget per
chain with warmup included. A replication's chains run their warmups, then
each takes one draw per round until the chains together have spent
`chains * total_grads` gradients, so all chains keep the same number of
draws. `min_draws` (default 100) is a floor on sampling draws: a warmup that
uses up the budget on its own still gets 100 draws and goes over budget.
`max_draws` (default 10,000,000) is a cap.

Each job writes `<output-dir>/<index>/<model>_<label>.h5`, with every
chain's traces under `/<model>/<label>/rep<r>/chain<c>/`, each replication's
metrics as attributes of `/<model>/<label>/rep<r>/metrics`, and the summary
over replications as attributes of `/<model>/<label>/summary`. The same
metrics and summary go to `<model>_<label>_metrics.json`.

## Orbit windows

`orbit::ApogeeWindow` (`include/apogee.hpp`) makes a NUTS-like dynamic
transition start-invariant the way klhr's `kl_step_` centres its line fit on
the projection of the frozen adaptation mean. A fresh momentum fixes the
leapfrog orbit through the current state; the orbit is cut into segments at
the apogees of a function f along the path, which are the same from every
state of the orbit. The window is the current segment plus `segments` more
(placed uniformly ahead or behind), and the next state is chosen within it
by a move reversible with respect to `exp(-H)`, so no Metropolis-Hastings
correction remains. A transition costs the window plus one leapfrog step
past each end: no doubling and no U-turn checks.

A wall ends the orbit before a nonfinite state or between consecutive states
whose energies differ by more than `max_delta_H`; a window that needs a
segment beyond a wall leaves the state unchanged. A window of at least
`max_length` states is replaced by a sub-window of exactly `max_length`
states containing the current state at a uniform offset, which is used if it
lies inside the window and otherwise leaves the state unchanged. Walls and
the test for a long window are properties of the orbit, so every state of a
window reaches the same decision and the chain stays reversible, and a
transition costs at most about `2 * max_length` leapfrog steps. Without the
sub-window, a window over the cap could only stay put: early warmup then
returned a zero acceptance statistic, the step size shrank, windows grew,
and the chain never left its initial point on `sblrc-blr`.

With `anchor` `potential`, f is the potential and this is the Apogee to
Apogee Path Sampler (Sherlock, Urbas and Ludkin 2023). With `radial` (the
default), f is `|q - mu|^2 / 2` in the whitened coordinates, with `mu` the
mean of the warmup's last metric window (`StanWarmup::mean()`), frozen for
sampling. During warmup, exact reversibility is not needed (the step size and
metric change anyway), so by default (`warmup_anchor` `tracking`) `mu` is the
mean of the draws so far in the current warmup window, reset at each window
boundary, and the current state before a window's first draw;
`metric_mean` keeps the latest metric window's mean, which is zero until the
first metric update.

Warmup is a hybrid. It starts with Stan's NUTS transitions (`nuts.hpp`, the
same tree code `orbit::Stan` runs, so the same trees for the same random
numbers) and switches for good to apogee windows at the first metric-window
close at which at least `nuts_switch_fraction` of that window's trees took
more than `nuts_switch_length` leapfrog steps (a tree at maximum depth
counts; the initial buffer's trees are not counted). Under a poor metric,
far from the bulk, NUTS's U-turn checks stop trees after a few steps, so it
refreshes the momentum, the only way the energy can fall, far more often per
gradient than full apogee segments do; with apogee windows throughout,
warmup cost 2 to 3 times Stan's on `sblrc-blr`, `sblri-blr` and `Rate_1`.
Where the target wants long trajectories (`diamonds`, `mcycle_gp`,
`earnings`), NUTS's trees grow long anyway and apogee windows warm up for
about half Stan's gradients. After the switch, the metric windows use the
tracking anchor and the `warmup_max_length` cap. The terminal buffer always
runs apogee windows exactly as sampling does (the frozen anchor and
`max_length`), so the step size that dual averaging settles on there is
tuned for the sampling kernel. Stan's adaptation schedule is unchanged.

On a whitened Gaussian the two anchors coincide; under residual anisotropy
the potential's apogees follow the fast directions and the radial ones the
slow directions, as NUTS's distance from the start does. The moves are
`multinomial`, `antithetic` (`u' = 1 - u` on the window's CDF, the limit of
ordered overrelaxation) and `shift` (`u' = u + c mod 1`, `c ~ U(shift_min,
1 - shift_min)`, the default). The antithetic move reflects the state across
a segment that runs between apogees of f, roughly about its perigee, so f
barely changes: with the radial anchor the radius moves only through the
momentum refresh. On `normal`, `corr-normal` and `sblrc-blr` (4 seeds), shift
raised the smaller of mean and sd ESS per gradient above Stan's on all three,
while antithetic fell below Stan's on `normal` and `sblrc-blr`.

The current configuration, `apogee-hybrid-s128-wcap256-w1000` in
`experiments/config-apogee-hybrid.json`, is the radial anchor, the shift
move, no extra segments, `max_length` 2048, `warmup_max_length` 256, and the
NUTS switch at 128 steps for half of a window's trees.

## posteriordb models

Eleven posteriors from [posteriordb](https://github.com/stan-dev/posteriordb)
that have reference draws there, chosen to cover different shapes:
`Rate_1_data-Rate_1_model` (1-D, skewed), `sblri-blr` and `sblrc-blr` (one
regression with independent and with correlated predictors),
`earnings-logearn_interaction` (correlated), `diamonds-diamonds` (strongly
correlated, 26-D), `eight_schools-eight_schools_noncentered`,
`low_dim_gauss_mix-low_dim_gauss_mix` (mixture), `gp_pois_regr-gp_pois_regr`
(latent GP), `mcycle_gp-accel_gp` (GP with uneven curvature, 66-D),
`hudson_lynx_hare-lotka_volterra` (ODE: costly gradients) and `arK-arK`
(easy). Their models and data are copied unchanged into `stan/`.

posteriordb's own references are 10,000 draws. Their error alone caps the
error-implied ESS near 10,000 and lowers values in the thousands by 10–30%,
so the error metrics use longer references made here:

```bash
bash reference/make_posteriordb_references.sh
```

It runs 8 long chains of `orbit::Stan` per model, one process per chain
(BridgeStan models built without `STAN_THREADS` share one autodiff tape per
process), sized so each parameter reaches about 100k ESS for both its mean
and its second moment. It writes `reference/<model>.json`, which also
records each parameter's reference ESS and R-hat, plus divergences and
tree-depth hits. Then check them against posteriordb's draws:

```bash
python3 reference/check_posteriordb.py <posteriordb>/posterior_database
```

For `eight_schools` and `gp_pois_regr`, posteriordb stores transformed
parameters rather than the raw ones sampled here, so only their
hyperparameters can be compared.

The comparison runs in budget mode. Each model's budget per chain is what
Stan's defaults cost on it (1,000 warmup and 1,000 sampling iterations),
measured by a pilot. `experiments/make_config_posteriordb.py` documents how
the pilot was run and writes both configs from it;
`experiments/config-stan-w1000.json` (Stan's defaults) and
`experiments/config-apogee-hybrid.json` are the configs that produced
`output/`. Replications are sized so each job takes about ten minutes. Run
the jobs one at a time so timings are not distorted:

```bash
for i in $(seq 0 10); do ./build/experiments/orbit-experiment --config experiments/config-stan-w1000.json --index $i --output-dir output/stan-w1000; done
```

```bash
for i in $(seq 0 10); do ./build/experiments/orbit-experiment --config experiments/config-apogee-hybrid.json --index $i --output-dir output/apogee-hybrid; done
```

Then summarize:

```bash
python3 experiments/overview.py output/stan-w1000 output/apogee-hybrid --converged
```

```bash
python3 experiments/summarize.py output/stan-w1000 output/apogee-hybrid
```

`overview.py` gives one table across models: each arm's pooled
error-implied ESS of the mean and of the second moment as a ratio per
gradient to the Stan baseline (`stan-w1000`, else `stan-default`), with
bootstrap intervals, stuck replications (max R-hat over 1.05), and each
arm's geometric mean over models. Per gradient divides each arm's pooled
ESS by its mean total gradients, so runs without a budget compare fairly;
models without reference moments fall back to estimated ESS (marked
`est`). `summarize.py` prints, per model, the median and 95% range over
replications of every metric, and each arm's ratio of medians to the
baseline with bootstrap intervals (`--markdown` for Markdown tables,
`--metrics` to choose rows).

Without a budget (2026-12-26): Stan's defaults (`stan-default`) against the
hybrid at the same 1,000 + 1,000 iterations (`apogee-hybrid-default`), 10
replications on nine tier 1 models (all but `diamonds` and `mcycle_gp`;
`experiments/config-stan-default.json` and `config-apogee-default.json`,
output in `output/stan-default` and `output/apogee-default`). The hybrid
spent 0.81–1.37x Stan's gradients; per gradient its error-implied ESS had a
geometric mean of 2.27x Stan's for the mean (lowest 0.76,
`low_dim_gauss_mix`) and 1.25x for the second moment (lowest 0.47 on
`Rate_1`, interval up to 1.26). One stuck replication per arm.

### The `fisher` set on TIDE

`--set fisher` is the 114 posteriors that Seyboldt, Carlson & Carpenter
(2026, arXiv:2603.18845) report results for, listed in
`experiments/posteriordb-fisher-hmc.txt`; it leaves out the 21 that no
sampler configuration there ran without divergences and with ESS > 200. Its
models and data are copied unchanged from `posteriordb/` into `stan/`.
Reference moments for the 105 not in tier 1 are too costly for one machine,
so they run on TIDE, after a pilot that also sizes the comparison:

1. Pilot: `python3 experiments/make_config_posteriordb.py --set fisher
   tide-pilot` writes `experiments/config-fisher-pilot-tide.json`: both
   arms at Stan's defaults without a budget, 10 replications per model and
   arm, one per job (2,280 jobs). Run it with `orbit-tide.yaml` (an image
   built after `save_moments` was added) and copy its metrics home with
   rclone. Jobs save per-parameter draw moments, so `overview.py` computes
   error metrics once `reference/<model>.json` exists; until then it reports
   estimated ESS. Its `stan-default` jobs are the pilot for steps 2 and 3
   (`--set fisher pilot` is the older Stan-only pilot).
2. References: `python3 experiments/make_config_posteriordb.py --set fisher
   references <pilot-dir>` writes `experiments/config-fisher-references.json`
   (the step's docstring says how chains are sized and thinned); run it with
   `orbit-reference-tide.yaml`, copy the `<model>.json` files into
   `reference/`, and check the 54 that posteriordb has draws for with
   `reference/check_posteriordb.py`.
3. Comparison: `make_config_posteriordb.py --set fisher tide <pilot-dir>`,
   run with `orbit-tide.yaml`, and summarize with `orbit-analysis.yaml`.

## Metrics

`compute_metrics` reports, for one set of chains:

- minimum over parameters of bulk-ESS, tail-ESS, ESS for the mean and ESS
  for the sd, plus which parameter attains each;
- each of those per sampling gradient, per total gradient (warmup
  included), per sampling second and per total second;
- maximum rank-normalized split R-hat (needs at least two chains);
- gradients and seconds for warmup, sampling and in total, summed over
  chains (seconds cover the `draw()` calls only);
- divergences, mean acceptance statistic, minimum E-BFMI, and final step
  size;
- with a file in `reference/`, errors against the known moments. Per
  parameter, from all draws pooled over chains: `z_mean`, the error of the
  mean in posterior sds; `z_sq`, the error of the mean of `(x - mean)^2` in
  its own sds; and the relative error of the sd. Reported as RMS and
  maximum over parameters, and as ESS implied by the errors,
  `err_ess_mean = 1 / mean(z_mean^2)` and `err_ess_sq = 1 / mean(z_sq^2)`
  (also per gradient and per second). These should match the harmonic means
  of the estimated ESS, `hmean_ess_mean` and `hmean_ess_sd`, when the
  estimates are right, and they do not assume a time-homogeneous chain.

Over replications, the summary gives the median, minimum and maximum of
every metric, and the error-implied ESS pooled over replications: the
harmonic mean over parameters of `ESS_d = R / sum_r z_{r,d}^2`
(`pooled_err_ess_*`) and its minimum over parameters
(`min_param_err_ess_*`). The minimum is comparable to the minimum
estimated ESS but needs many replications to be stable.

Per-second numbers depend on the machine and include recording the traces.
Chains run one after another. Read them as relative costs: mostly NUTS's
tree-building overhead against the cost of a gradient.

The minimum over many parameters of a noisy ESS estimate is biased low,
especially with one chain or few draws, so compare minima at equal chain
counts and lengths.
