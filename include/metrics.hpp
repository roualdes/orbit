#pragma once

#include "chain.hpp"
#include "diagnostics.hpp"
#include "reference.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace orbit {

namespace detail {
constexpr double nan = std::numeric_limits<double>::quiet_NaN();
} // namespace detail

// Summary of a set of chains run with the same sampler on the same model.
//
// Estimated ESS: the minimum over parameters (constrained scale) of the
// multi-chain estimates from the sampling draws, and the harmonic mean over
// parameters of ESS for the mean and for the sd. R-hat is the maximum of the
// rank-normalized split R-hat. Costs are summed over chains.
//
// Errors (only with a Reference): per parameter, from all sampling draws
// pooled over chains,
//   z_mean  = (mean estimate - mean) / sd,
//   z_sq    = (mean of (x - mean)^2 - sd^2) / sd_sq,
//   rel_sd  = (sd estimate - sd) / sd.
// Since E[z_mean^2] = 1 / ESS for the mean and E[z_sq^2] = 1 / ESS for the
// second central moment, err_ess_mean = 1 / mean_d z_mean^2 and
// err_ess_sq = 1 / mean_d z_sq^2 are ESS implied by the actual errors. They
// should agree with hmean_ess_mean and hmean_ess_sd when the ESS estimates
// are right, and they do not assume a time-homogeneous chain.
struct Metrics {
  std::size_t chains = 0;
  std::size_t draws_per_chain = 0;
  std::size_t parameters = 0;

  double min_ess_bulk = detail::nan;
  double min_ess_tail = detail::nan;
  double min_ess_mean = detail::nan;
  double min_ess_sd = detail::nan;
  double hmean_ess_mean = detail::nan;
  double hmean_ess_sd = detail::nan;
  double max_rhat = detail::nan;
  // Parameters reaching the minimum ESS and the maximum R-hat.
  std::size_t argmin_ess_bulk = 0;
  std::size_t argmin_ess_tail = 0;
  std::size_t argmin_ess_mean = 0;
  std::size_t argmin_ess_sd = 0;
  std::size_t argmax_rhat = 0;

  bool has_reference = false;
  double err_ess_mean = detail::nan;
  double err_ess_sq = detail::nan;
  double rms_z_mean = detail::nan;
  double max_abs_z_mean = detail::nan;
  double rms_z_sq = detail::nan;
  double max_abs_z_sq = detail::nan;
  double rms_rel_err_sd = detail::nan;
  double max_abs_rel_err_sd = detail::nan;
  std::size_t argmax_abs_z_mean = 0;
  std::size_t argmax_abs_z_sq = 0;
  Eigen::VectorXd z_mean;  // per parameter, for pooling over replications
  Eigen::VectorXd z_sq;
  // Per parameter, from all sampling draws pooled over chains: the mean and
  // the second central moment mean((x - mean)^2). With a reference (mu,
  // sigma) found later, z_mean = (draw_mean - mu) / sigma and the mean of
  // (x - mu)^2 is draw_m2 + (draw_mean - mu)^2, so the errors above can be
  // computed after the run (experiments/overview.py does).
  Eigen::VectorXd draw_mean;
  Eigen::VectorXd draw_m2;

  double warmup_grads = 0.0;
  double sampling_grads = 0.0;
  double warmup_seconds = 0.0;
  double sampling_seconds = 0.0;

  double divergences = 0.0;         // sampling only
  double mean_accept_stat = 0.0;    // sampling only
  double min_bfmi = detail::nan;
  double mean_stepsize = 0.0;       // final step size, averaged over chains

  double total_grads() const { return warmup_grads + sampling_grads; }
  double total_seconds() const { return warmup_seconds + sampling_seconds; }

  // Flat (name, value) list in a fixed order, for tables, JSON and HDF5.
  // "per_grad" and "per_sec" divide by the sampling phase only;
  // "per_total_grad" and "per_total_sec" include warmup.
  std::vector<std::pair<std::string, double>> table() const {
    std::vector<std::pair<std::string, double>> t;
    const std::vector<std::pair<std::string, double>> ess = {
      {"ess_bulk", min_ess_bulk}, {"ess_tail", min_ess_tail},
      {"ess_mean", min_ess_mean}, {"ess_sd", min_ess_sd},
      {"err_ess_mean", err_ess_mean}, {"err_ess_sq", err_ess_sq}};
    for (const auto& [name, value] : ess) {
      t.emplace_back(name, value);
    }
    t.emplace_back("hmean_ess_mean", hmean_ess_mean);
    t.emplace_back("hmean_ess_sd", hmean_ess_sd);
    t.emplace_back("max_rhat", max_rhat);
    t.emplace_back("rms_z_mean", rms_z_mean);
    t.emplace_back("max_abs_z_mean", max_abs_z_mean);
    t.emplace_back("rms_z_sq", rms_z_sq);
    t.emplace_back("max_abs_z_sq", max_abs_z_sq);
    t.emplace_back("rms_rel_err_sd", rms_rel_err_sd);
    t.emplace_back("max_abs_rel_err_sd", max_abs_rel_err_sd);
    const std::pair<const char*, double> denominators[] = {
      {"_per_grad", sampling_grads},
      {"_per_total_grad", total_grads()},
      {"_per_sec", sampling_seconds},
      {"_per_total_sec", total_seconds()}};
    for (const auto& [suffix, denominator] : denominators) {
      for (const auto& [name, value] : ess) {
        t.emplace_back(name + suffix, value / denominator);
      }
    }
    t.emplace_back("warmup_grads", warmup_grads);
    t.emplace_back("sampling_grads", sampling_grads);
    t.emplace_back("total_grads", total_grads());
    t.emplace_back("warmup_seconds", warmup_seconds);
    t.emplace_back("sampling_seconds", sampling_seconds);
    t.emplace_back("total_seconds", total_seconds());
    t.emplace_back("divergences", divergences);
    t.emplace_back("mean_accept_stat", mean_accept_stat);
    t.emplace_back("min_bfmi", min_bfmi);
    t.emplace_back("mean_stepsize", mean_stepsize);
    const double nan = detail::nan;
    t.emplace_back("argmin_ess_bulk", static_cast<double>(argmin_ess_bulk));
    t.emplace_back("argmin_ess_tail", static_cast<double>(argmin_ess_tail));
    t.emplace_back("argmin_ess_mean", static_cast<double>(argmin_ess_mean));
    t.emplace_back("argmin_ess_sd", static_cast<double>(argmin_ess_sd));
    t.emplace_back("argmax_rhat", static_cast<double>(argmax_rhat));
    t.emplace_back("argmax_abs_z_mean",
                   has_reference ? static_cast<double>(argmax_abs_z_mean) : nan);
    t.emplace_back("argmax_abs_z_sq",
                   has_reference ? static_cast<double>(argmax_abs_z_sq) : nan);
    t.emplace_back("chains", static_cast<double>(chains));
    t.emplace_back("draws_per_chain", static_cast<double>(draws_per_chain));
    t.emplace_back("parameters", static_cast<double>(parameters));
    return t;
  }
};

inline Metrics compute_metrics(const std::vector<ChainRecord>& records,
                               const Reference* reference = nullptr) {
  if (records.empty()) {
    throw std::invalid_argument("compute_metrics: no chains");
  }
  Metrics m;
  m.chains = records.size();
  m.draws_per_chain = records.front().num_draws();
  m.parameters = static_cast<std::size_t>(records.front().draws.cols());
  for (const auto& r : records) {
    if (r.num_draws() != m.draws_per_chain ||
        static_cast<std::size_t>(r.draws.cols()) != m.parameters) {
      throw std::invalid_argument(
        "compute_metrics: chains differ in draws or parameters");
    }
  }
  if (reference != nullptr &&
      static_cast<std::size_t>(reference->size()) != m.parameters) {
    throw std::invalid_argument(
      "compute_metrics: reference has " + std::to_string(reference->size()) +
      " parameters but the model has " + std::to_string(m.parameters) +
      "; rerun reference/make_reference.py");
  }

  const Eigen::Index C = static_cast<Eigen::Index>(m.chains);
  const Eigen::Index N = static_cast<Eigen::Index>(m.draws_per_chain);
  double bfmi = std::numeric_limits<double>::infinity();
  double accept = 0.0;
  for (const auto& r : records) {
    const Eigen::Index w = static_cast<Eigen::Index>(r.warmup);
    m.warmup_grads += static_cast<double>(r.warmup_grads);
    m.sampling_grads += static_cast<double>(r.sampling_grads);
    m.warmup_seconds += r.warmup_seconds;
    m.sampling_seconds += r.sampling_seconds;
    m.mean_stepsize += r.stepsize(r.stepsize.size() - 1) /
                       static_cast<double>(m.chains);
    if (N > 0) {
      m.divergences += r.divergent.tail(N).sum();
      accept += r.accept_stat.tail(N).sum();
      bfmi = std::min(bfmi, diagnostics::bfmi(r.energy.segment(w, N)));
    }
  }
  if (N == 0) {
    return m;
  }
  m.mean_accept_stat = accept / static_cast<double>(C * N);
  m.min_bfmi = bfmi;

  auto track_min = [](double value, std::size_t d, double& best,
                      std::size_t& arg) {
    if (std::isnan(best) || value < best) {
      best = value;
      arg = d;
    }
  };
  auto track_max = [](double value, std::size_t d, double& best,
                      std::size_t& arg) {
    if (std::isnan(best) || value > best) {
      best = value;
      arg = d;
    }
  };

  const Eigen::Index D = static_cast<Eigen::Index>(m.parameters);
  m.draw_mean.resize(D);
  m.draw_m2.resize(D);
  if (reference != nullptr) {
    m.has_reference = true;
    m.z_mean.resize(D);
    m.z_sq.resize(D);
  }
  double inv_ess_mean = 0.0;
  double inv_ess_sd = 0.0;
  double sum_z_mean = 0.0;
  double sum_z_sq = 0.0;
  double sum_rel_sd = 0.0;
  // Per-parameter diagnostics in parallel (they dominate the cost), then a
  // sequential reduction in parameter order, so results do not depend on
  // the number of threads.
  struct PerParameter {
    double bulk, tail, mean, sd, rhat, zm, zs, rs, xbar, m2c;
  };
  std::vector<PerParameter> per(static_cast<std::size_t>(D));
  auto work = [&](Eigen::Index begin, Eigen::Index end) {
    Eigen::MatrixXd x(C, N);
    for (Eigen::Index d = begin; d < end; ++d) {
      for (Eigen::Index c = 0; c < C; ++c) {
        x.row(c) = records[static_cast<std::size_t>(c)]
                     .draws.col(d)
                     .tail(N)
                     .transpose();
      }
      PerParameter& p = per[static_cast<std::size_t>(d)];
      p.bulk = diagnostics::ess_bulk(x);
      p.tail = diagnostics::ess_tail(x);
      p.mean = diagnostics::ess_mean(x);
      p.sd = diagnostics::ess_sd(x);
      p.rhat = C > 1 ? diagnostics::rhat(x) : detail::nan;
      p.zm = p.zs = p.rs = detail::nan;
      p.xbar = x.mean();
      p.m2c = (x.array() - p.xbar).square().mean();
      if (reference != nullptr) {
        const double mu = reference->mean(d);
        const double sigma = reference->sd(d);
        const double mean = p.xbar;
        const double sd = std::sqrt((x.array() - mean).square().sum() /
                                    static_cast<double>(x.size() - 1));
        const double m2 = (x.array() - mu).square().mean();
        p.zm = (mean - mu) / sigma;
        p.zs = (m2 - sigma * sigma) / reference->sd_sq(d);
        p.rs = (sd - sigma) / sigma;
      }
    }
  };
  const Eigen::Index threads = std::clamp<Eigen::Index>(
    static_cast<Eigen::Index>(std::thread::hardware_concurrency()), 1,
    std::max<Eigen::Index>(1, D / 4));
  {
    std::vector<std::thread> pool;
    const Eigen::Index chunk = (D + threads - 1) / threads;
    for (Eigen::Index t = 0; t < threads; ++t) {
      const Eigen::Index begin = t * chunk;
      const Eigen::Index end = std::min(D, begin + chunk);
      if (begin < end) {
        pool.emplace_back(work, begin, end);
      }
    }
    for (auto& th : pool) {
      th.join();
    }
  }

  for (Eigen::Index d = 0; d < D; ++d) {
    const std::size_t ud = static_cast<std::size_t>(d);
    const PerParameter& p = per[ud];
    track_min(p.bulk, ud, m.min_ess_bulk, m.argmin_ess_bulk);
    track_min(p.tail, ud, m.min_ess_tail, m.argmin_ess_tail);
    track_min(p.mean, ud, m.min_ess_mean, m.argmin_ess_mean);
    track_min(p.sd, ud, m.min_ess_sd, m.argmin_ess_sd);
    m.draw_mean(d) = p.xbar;
    m.draw_m2(d) = p.m2c;
    inv_ess_mean += 1.0 / p.mean;
    inv_ess_sd += 1.0 / p.sd;
    if (C > 1) {
      track_max(p.rhat, ud, m.max_rhat, m.argmax_rhat);
    }
    if (reference != nullptr) {
      m.z_mean(d) = p.zm;
      m.z_sq(d) = p.zs;
      sum_z_mean += p.zm * p.zm;
      sum_z_sq += p.zs * p.zs;
      sum_rel_sd += p.rs * p.rs;
      track_max(std::abs(p.zm), ud, m.max_abs_z_mean, m.argmax_abs_z_mean);
      track_max(std::abs(p.zs), ud, m.max_abs_z_sq, m.argmax_abs_z_sq);
      std::size_t ignored = 0;
      track_max(std::abs(p.rs), ud, m.max_abs_rel_err_sd, ignored);
    }
  }
  const double dD = static_cast<double>(D);
  m.hmean_ess_mean = dD / inv_ess_mean;
  m.hmean_ess_sd = dD / inv_ess_sd;
  if (reference != nullptr) {
    m.rms_z_mean = std::sqrt(sum_z_mean / dD);
    m.rms_z_sq = std::sqrt(sum_z_sq / dD);
    m.rms_rel_err_sd = std::sqrt(sum_rel_sd / dD);
    m.err_ess_mean = dD / sum_z_mean;
    m.err_ess_sq = dD / sum_z_sq;
  }
  return m;
}

// Metrics over replications (independent sets of chains): the median,
// minimum and maximum of every metric, and error-implied ESS pooled over
// replications. With R replications, parameter d has
// ESS_d = R / sum_r z_{r,d}^2; pooled_err_ess_* is the harmonic mean of ESS_d
// over parameters and min_param_err_ess_* their minimum, which is
// comparable to the minimum estimated ESS but needs many replications to be
// stable (each ESS_d is a chi-square with R degrees of freedom).
struct ReplicationSummary {
  std::size_t replications = 0;
  std::vector<std::string> names;
  std::vector<double> median, min, max;
  std::map<std::string, double> pooled;
};

inline ReplicationSummary summarize_replications(
  const std::vector<Metrics>& metrics) {
  ReplicationSummary s;
  s.replications = metrics.size();
  if (metrics.empty()) {
    return s;
  }
  std::vector<std::vector<std::pair<std::string, double>>> tables;
  for (const auto& m : metrics) {
    tables.push_back(m.table());
  }
  for (std::size_t i = 0; i < tables.front().size(); ++i) {
    std::vector<double> v;
    for (const auto& t : tables) {
      if (std::isfinite(t[i].second)) {
        v.push_back(t[i].second);
      }
    }
    s.names.push_back(tables.front()[i].first);
    if (v.empty()) {
      s.median.push_back(detail::nan);
      s.min.push_back(detail::nan);
      s.max.push_back(detail::nan);
      continue;
    }
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    s.median.push_back(n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]));
    s.min.push_back(v.front());
    s.max.push_back(v.back());
  }

  if (metrics.front().has_reference) {
    const double R = static_cast<double>(metrics.size());
    const Eigen::Index D = metrics.front().z_mean.size();
    for (const auto& [label, member] :
         {std::pair{"mean", &Metrics::z_mean}, std::pair{"sq", &Metrics::z_sq}}) {
      Eigen::VectorXd sum = Eigen::VectorXd::Zero(D);
      for (const auto& m : metrics) {
        sum += (m.*member).array().square().matrix();
      }
      const Eigen::VectorXd ess_d = R / sum.array();
      s.pooled[std::string("pooled_err_ess_") + label] =
        static_cast<double>(D) / (1.0 / ess_d.array()).sum();
      s.pooled[std::string("min_param_err_ess_") + label] = ess_d.minCoeff();
    }
  }
  return s;
}

} // namespace orbit
