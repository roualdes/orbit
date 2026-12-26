#pragma once

#include <Eigen/Dense>
#include <unsupported/Eigen/FFT>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <numeric>
#include <vector>

// Convergence and efficiency diagnostics of Vehtari, Gelman, Simpson,
// Carpenter and Buerkner (2021), "Rank-normalization, folding, and
// localization: An improved R-hat for assessing convergence of MCMC".
// Ported from ArviZ (arviz_stats 1.x, base/diagnostics.py and base/core.py)
// and checked against it. Every function takes one scalar quantity as a
// matrix with one row per chain and one column per draw.
namespace orbit::diagnostics {

namespace detail {

// Acklam's rational approximation polished by one Halley step against the
// exact CDF (from klhr), accurate to near double precision.
inline double normal_quantile(const double p) {
  constexpr double a1 = -3.969683028665376e+01, a2 = 2.209460984245205e+02,
                   a3 = -2.759285104469687e+02, a4 = 1.383577518672690e+02,
                   a5 = -3.066479806614716e+01, a6 = 2.506628277459239e+00;
  constexpr double b1 = -5.447609879822406e+01, b2 = 1.615858368580409e+02,
                   b3 = -1.556989798598866e+02, b4 = 6.680131188771972e+01,
                   b5 = -1.328068155288572e+01;
  constexpr double c1 = -7.784894002430293e-03, c2 = -3.223964580411365e-01,
                   c3 = -2.400758277161838e+00, c4 = -2.549732539343734e+00,
                   c5 = 4.374664141464968e+00, c6 = 2.938163982698783e+00;
  constexpr double d1 = 7.784695709041462e-03, d2 = 3.224671290700398e-01,
                   d3 = 2.445134137142996e+00, d4 = 3.754408661907416e+00;
  constexpr double plow = 0.02425;
  double z;
  if (p < plow) {
    const double q = std::sqrt(-2.0 * std::log(p));
    z = (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
        ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
  } else if (p > 1.0 - plow) {
    const double q = std::sqrt(-2.0 * std::log(1.0 - p));
    z = -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
        ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
  } else {
    const double q = p - 0.5;
    const double r = q * q;
    z = (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
        (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
  }
  if (!std::isfinite(z)) {
    return z;
  }
  constexpr double sqrt_two_pi = 2.5066282746310002;
  const double error = 0.5 * std::erfc(-z / std::sqrt(2.0)) - p;
  const double slope = error * sqrt_two_pi * std::exp(0.5 * z * z);
  if (!std::isfinite(slope)) {
    return z;
  }
  const double refined = z - slope / (1.0 + 0.5 * z * slope);
  return std::isfinite(refined) ? refined : z;
}

inline double variance(const Eigen::Ref<const Eigen::VectorXd>& x) {
  const double n = static_cast<double>(x.size());
  return (x.array() - x.mean()).square().sum() / (n - 1.0);
}

// Biased autocovariance at every lag, by FFT with zero padding.
inline Eigen::VectorXd autocov(const Eigen::Ref<const Eigen::VectorXd>& x) {
  const Eigen::Index n = x.size();
  Eigen::Index m = 1;
  while (m < 2 * n) {
    m <<= 1;
  }
  std::vector<double> padded(static_cast<std::size_t>(m), 0.0);
  const double mean = x.mean();
  for (Eigen::Index i = 0; i < n; ++i) {
    padded[static_cast<std::size_t>(i)] = x(i) - mean;
  }
  Eigen::FFT<double> fft;
  std::vector<std::complex<double>> spectrum;
  fft.fwd(spectrum, padded);
  for (auto& s : spectrum) {
    s = std::complex<double>(std::norm(s), 0.0);
  }
  std::vector<double> back;
  fft.inv(back, spectrum);
  Eigen::VectorXd out(n);
  for (Eigen::Index i = 0; i < n; ++i) {
    out(i) = back[static_cast<std::size_t>(i)] / static_cast<double>(n);
  }
  return out;
}

// Geyer's initial positive sequence, made monotone pair by pair.
inline double geyer_tau(const Eigen::MatrixXd& acov,
                        const double chain_mean_term, bool& nan_found) {
  const Eigen::Index n_draw = acov.cols();
  const double nd = static_cast<double>(n_draw);
  const double mean_var = acov.col(0).mean() * nd / (nd - 1.0);
  const double var_plus = mean_var * (nd - 1.0) / nd + chain_mean_term;

  Eigen::VectorXd rho = Eigen::VectorXd::Zero(n_draw);
  double rho_even = 1.0;
  rho(0) = rho_even;
  double rho_odd = 1.0 - (mean_var - acov.col(1).mean()) / var_plus;
  rho(1) = rho_odd;

  Eigen::Index t = 1;
  while (t < n_draw - 3 && rho_even + rho_odd > 0.0) {
    rho_even = 1.0 - (mean_var - acov.col(t + 1).mean()) / var_plus;
    rho_odd = 1.0 - (mean_var - acov.col(t + 2).mean()) / var_plus;
    if (rho_even + rho_odd >= 0.0) {
      rho(t + 1) = rho_even;
      rho(t + 2) = rho_odd;
    }
    t += 2;
  }
  const Eigen::Index max_t = t - 2;
  if (rho_even > 0.0) {
    rho(max_t + 1) = rho_even;
  }

  const Eigen::Index pair_end = std::max<Eigen::Index>(max_t + 1, 0);
  double total = 0.0;
  double previous = std::numeric_limits<double>::infinity();
  for (Eigen::Index i = 0; i + 1 < pair_end; i += 2) {
    const double pair = rho(i) + rho(i + 1);
    if (!(pair >= 0.0)) {
      break;
    }
    previous = std::min(previous, pair);
    total += previous;
  }
  const double tail = max_t + 1 < n_draw ? rho(max_t + 1) : 0.0;
  nan_found = rho.hasNaN();
  return -1.0 + 2.0 * total + tail;
}

} // namespace detail

// First and last halves of every chain, as separate chains.
inline Eigen::MatrixXd split_chains(const Eigen::MatrixXd& x) {
  const Eigen::Index chains = x.rows();
  const Eigen::Index half = x.cols() / 2;
  Eigen::MatrixXd out(2 * chains, half);
  out.topRows(chains) = x.leftCols(half);
  out.bottomRows(chains) = x.rightCols(half);
  return out;
}

// Average ranks over all draws of all chains, mapped to normal scores with
// Blom's offset 3/8.
inline Eigen::MatrixXd z_scale(const Eigen::MatrixXd& x) {
  const Eigen::Index size = x.size();
  std::vector<Eigen::Index> order(static_cast<std::size_t>(size));
  std::iota(order.begin(), order.end(), 0);
  const double* v = x.data();
  std::sort(order.begin(), order.end(),
            [v](Eigen::Index a, Eigen::Index b) { return v[a] < v[b]; });
  Eigen::MatrixXd z(x.rows(), x.cols());
  double* out = z.data();
  const double denom = static_cast<double>(size) + 0.25;
  for (Eigen::Index i = 0; i < size;) {
    Eigen::Index j = i;
    while (j + 1 < size && v[order[j + 1]] == v[order[i]]) {
      ++j;
    }
    const double rank = 0.5 * static_cast<double>(i + j) + 1.0;
    const double score = detail::normal_quantile((rank - 0.375) / denom);
    for (Eigen::Index k = i; k <= j; ++k) {
      out[order[k]] = score;
    }
    i = j + 1;
  }
  return z;
}

// Sample quantile over all draws, NumPy's default ("linear", type 7).
inline double quantile(const Eigen::MatrixXd& x, const double p) {
  std::vector<double> v(x.data(), x.data() + x.size());
  std::sort(v.begin(), v.end());
  const double h = static_cast<double>(v.size() - 1) * p;
  const std::size_t lo = static_cast<std::size_t>(std::floor(h));
  const std::size_t hi = std::min(lo + 1, v.size() - 1);
  return v[lo] + (h - static_cast<double>(lo)) * (v[hi] - v[lo]);
}

// Effective sample size of x as given (no splitting or transformation).
inline double ess(const Eigen::MatrixXd& x) {
  const double size = static_cast<double>(x.size());
  const double spread = x.maxCoeff() - x.minCoeff();
  const double scale = x.cwiseAbs().maxCoeff();
  if (std::isfinite(spread) &&
      spread <= 1e-15 * scale) {  // NumPy's float resolution
    return size;
  }
  const Eigen::Index chains = x.rows();
  Eigen::MatrixXd acov(chains, x.cols());
  Eigen::VectorXd chain_mean(chains);
  for (Eigen::Index c = 0; c < chains; ++c) {
    acov.row(c) = detail::autocov(x.row(c).transpose()).transpose();
    chain_mean(c) = x.row(c).mean();
  }
  const double chain_mean_term =
    chains > 1 ? detail::variance(chain_mean) : 0.0;
  bool nan_found = false;
  double tau = detail::geyer_tau(acov, chain_mean_term, nan_found);
  tau = std::max(tau, 1.0 / std::log10(size));
  return nan_found ? std::numeric_limits<double>::quiet_NaN() : size / tau;
}

inline bool valid_(const Eigen::MatrixXd& x, const Eigen::Index min_chains) {
  return x.cols() >= 4 && x.rows() >= min_chains && x.allFinite();
}

// Bulk-ESS: rank-normalized split chains.
inline double ess_bulk(const Eigen::MatrixXd& x) {
  if (!valid_(x, 1)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  return ess(z_scale(split_chains(x)));
}

// ESS of the indicator x <= q_p, for the quantile q_p.
inline double ess_quantile(const Eigen::MatrixXd& x, const double p) {
  if (!valid_(x, 1)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  const double q = quantile(x, p);
  const Eigen::MatrixXd indicator = (x.array() <= q).cast<double>().matrix();
  return ess(split_chains(indicator));
}

// Tail-ESS: the smaller of the 5% and 95% quantile ESS.
inline double ess_tail(const Eigen::MatrixXd& x, const double prob = 0.05) {
  const double lo = std::min(prob, 1.0 - prob);
  return std::min(ess_quantile(x, lo), ess_quantile(x, 1.0 - lo));
}

// ESS for the mean: split chains.
inline double ess_mean(const Eigen::MatrixXd& x) {
  if (!valid_(x, 1)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  return ess(split_chains(x));
}

// ESS for the standard deviation: split chains of (x - mean)^2, with the
// mean pooled over chains.
inline double ess_sd(const Eigen::MatrixXd& x) {
  if (!valid_(x, 1)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  const Eigen::MatrixXd centered =
    (x.array() - x.mean()).square().matrix();
  return ess(split_chains(centered));
}

// Classic R-hat for chains as given.
inline double rhat_basic(const Eigen::MatrixXd& x) {
  const double n = static_cast<double>(x.cols());
  Eigen::VectorXd chain_mean(x.rows());
  Eigen::VectorXd chain_var(x.rows());
  for (Eigen::Index c = 0; c < x.rows(); ++c) {
    chain_mean(c) = x.row(c).mean();
    chain_var(c) = detail::variance(x.row(c).transpose());
  }
  const double between = n * detail::variance(chain_mean);
  const double within = chain_var.mean();
  return std::sqrt((between / within + n - 1.0) / n);
}

// Rank-normalized split R-hat: the larger of the bulk and folded (tail)
// versions. Needs at least two chains.
inline double rhat(const Eigen::MatrixXd& x) {
  if (!valid_(x, 2)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  const Eigen::MatrixXd split = split_chains(x);
  const double bulk = rhat_basic(z_scale(split));
  std::vector<double> v(split.data(), split.data() + split.size());
  const std::size_t mid = v.size() / 2;
  std::nth_element(v.begin(), v.begin() + mid, v.end());
  double median = v[mid];
  if (v.size() % 2 == 0) {
    median = 0.5 * (median + *std::max_element(v.begin(), v.begin() + mid));
  }
  const Eigen::MatrixXd folded = (split.array() - median).abs().matrix();
  const double tail = rhat_basic(z_scale(folded));
  return std::max(bulk, tail);
}

// Estimated Bayesian fraction of missing information of one chain's energy.
inline double bfmi(const Eigen::Ref<const Eigen::VectorXd>& energy) {
  const Eigen::Index n = energy.size();
  if (n < 3) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  const Eigen::VectorXd diff = energy.tail(n - 1) - energy.head(n - 1);
  return diff.squaredNorm() / static_cast<double>(n - 1) /
         detail::variance(energy);
}

} // namespace orbit::diagnostics
