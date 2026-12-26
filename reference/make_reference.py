"""Write reference moments for models whose posteriors are known exactly.

Each file reference/<model>.json lists, per constrained parameter in Stan's
order: the mean, the sd, and sd_sq, the sd of (x - mean)^2. These are what
the error metrics in include/reference.hpp compare against. Dimensions come
from stan/<model>.json; rerun this script after changing them.

Run from the project root:  python3 reference/make_reference.py
"""
import json
import math


def data(model):
    with open(f"stan/{model}.json") as f:
        return json.load(f)


def write(model, mean, sd, sd_sq, source):
    out = {"model": model, "source": source, "mean": mean, "sd": sd, "sd_sq": sd_sq}
    with open(f"reference/{model}.json", "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")


SQRT2 = math.sqrt(2.0)

# y ~ normal(0, 1). For a normal, sd of (x - mu)^2 is sqrt(2) sigma^2.
D = data("normal")["D"]
write("normal", [0.0] * D, [1.0] * D, [SQRT2] * D,
      "y_d ~ normal(0, 1), independent")

# y_d ~ normal(0, d / sqrt(D)).
D = data("ill-normal")["D"]
s = [d / math.sqrt(D) for d in range(1, D + 1)]
write("ill-normal", [0.0] * D, s, [SQRT2 * v * v for v in s],
      "y_d ~ normal(0, d / sqrt(D)), independent")

# v ~ normal(0, 3), alpha_i | v ~ normal(0, exp(v / 2)). Marginally
# E[alpha^2] = E[e^v] = e^{9/2} and E[alpha^4] = 3 E[e^{2v}] = 3 e^{18}.
D = data("funnel")["D"]
sd_alpha = math.exp(9.0 / 4.0)
sd_sq_alpha = math.sqrt(3.0 * math.exp(18.0) - math.exp(9.0))
write("funnel", [0.0] * (D + 1), [3.0] + [sd_alpha] * D,
      [SQRT2 * 9.0] + [sd_sq_alpha] * D,
      "double_log_sigma ~ normal(0, 3), alpha_i ~ normal(0, exp(double_log_sigma / 2))")

# y ~ normal(0, 1), one dimension.
write("one_normal", [0.0], [1.0], [SQRT2], "y ~ normal(0, 1)")

# y ~ multi_normal(0, Sigma), Sigma_ij = rho^|i - j|: every marginal is
# normal(0, 1), whatever rho is. A diagonal metric cannot whiten it.
N = data("corr-normal")["N"]
write("corr-normal", [0.0] * N, [1.0] * N, [SQRT2] * N,
      "y ~ multi_normal(0, Sigma), Sigma_ij = rho^|i - j|, unit marginals")
