#pragma once

#include <Eigen/Dense>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace orbit {

// Everything recorded from one chain: per-iteration traces over warmup and
// sampling, and the cost of each phase. Warmup gradients include those the
// constructor spends (initial evaluation and step-size search) and every
// later step-size search; times cover only the draw() calls, not model
// loading or the constructor.
struct ChainRecord {
  std::uint64_t seed = 0;
  std::size_t warmup = 0;
  Eigen::MatrixXd draws;  // iterations x parameters, constrained scale
  Eigen::VectorXd log_density, nfev, accept_stat, divergent, n_leapfrog,
    energy, stepsize;
  Eigen::VectorXd elapsed;            // cumulative seconds in draw()
  Eigen::VectorXd tree_depth;         // NUTS only
  Eigen::VectorXd trajectory_length;  // apogee only
  Eigen::VectorXd accepted;           // apogee only
  Eigen::VectorXd variance;           // final adapted diagonal
  std::size_t initial_grads = 0;      // spent by the constructor
  std::size_t warmup_grads = 0;
  std::size_t sampling_grads = 0;
  double warmup_seconds = 0.0;
  double sampling_seconds = 0.0;

  std::size_t iterations() const {
    return static_cast<std::size_t>(draws.rows());
  }
  std::size_t num_draws() const {
    return iterations() > warmup ? iterations() - warmup : 0;
  }

  // Keep the first `n` iterations and recompute the costs from the traces.
  void truncate(const std::size_t n) {
    if (n > iterations()) {
      throw std::invalid_argument("ChainRecord::truncate: bad length");
    }
    const Eigen::Index N = static_cast<Eigen::Index>(n);
    draws.conservativeResize(N, draws.cols());
    for (auto* v : {&log_density, &nfev, &accept_stat, &divergent,
                    &n_leapfrog, &energy, &stepsize, &elapsed}) {
      v->conservativeResize(N);
    }
    for (auto* v : {&tree_depth, &trajectory_length, &accepted}) {
      if (v->size() > 0) {
        v->conservativeResize(N);
      }
    }
    warmup = std::min(warmup, n);
    update_costs();
  }

  void update_costs() {
    const Eigen::Index W = static_cast<Eigen::Index>(warmup);
    const Eigen::Index N = static_cast<Eigen::Index>(iterations());
    warmup_grads =
      W > 0 ? static_cast<std::size_t>(nfev(W - 1)) : initial_grads;
    warmup_seconds = W > 0 ? elapsed(W - 1) : 0.0;
    const std::size_t total =
      N > 0 ? static_cast<std::size_t>(nfev(N - 1)) : initial_grads;
    sampling_grads = total - warmup_grads;
    sampling_seconds = (N > 0 ? elapsed(N - 1) : 0.0) - warmup_seconds;
  }
};

// Steps one sampler and records each iteration. Time is accumulated per
// draw() call, so chains can be interleaved without counting each other's
// time.
template <typename Sampler>
class ChainRunner {
public:
  static constexpr bool is_nuts = requires(Sampler& s) { s.tree_depth(); };
  static constexpr bool has_window = requires(Sampler& s) { s.trajectory_length(); };

  ChainRunner(Sampler& sampler, const std::size_t warmup) : sampler_(sampler) {
    r_.seed = sampler.seed();
    r_.warmup = warmup;
    r_.initial_grads = sampler.nfev_;
  }

  std::size_t iterations() const { return n_; }
  std::size_t nfev() const { return sampler_.nfev_; }
  const Sampler& sampler() const { return sampler_; }

  void step() {
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    const Eigen::VectorXd draw = sampler_.draw();
    seconds_ += std::chrono::duration<double>(clock::now() - t0).count();
    grow_(static_cast<Eigen::Index>(n_) + 1, draw.size());
    const Eigen::Index n = static_cast<Eigen::Index>(n_);
    r_.draws.row(n) = draw;
    r_.log_density(n) = sampler_.log_density_;
    r_.nfev(n) = static_cast<double>(sampler_.nfev_);
    r_.accept_stat(n) = sampler_.accept_stat();
    r_.divergent(n) = sampler_.divergent();
    r_.n_leapfrog(n) = static_cast<double>(sampler_.n_leapfrog());
    r_.energy(n) = sampler_.energy();
    r_.stepsize(n) = sampler_.stepsize();
    r_.elapsed(n) = seconds_;
    if constexpr (is_nuts) {
      r_.tree_depth(n) = static_cast<double>(sampler_.tree_depth());
    }
    if constexpr (has_window) {
      r_.trajectory_length(n) = static_cast<double>(sampler_.trajectory_length());
      r_.accepted(n) = sampler_.accepted();
    }
    ++n_;
  }

  ChainRecord finish() {
    r_.truncate(n_);
    r_.variance = sampler_.variance();
    return std::move(r_);
  }

private:
  Sampler& sampler_;
  ChainRecord r_;
  std::size_t n_ = 0;
  Eigen::Index capacity_ = 0;
  double seconds_ = 0.0;

  void grow_(const Eigen::Index needed, const Eigen::Index cols) {
    if (needed <= capacity_) {
      return;
    }
    capacity_ = std::max<Eigen::Index>(
      {needed, 2 * capacity_,
       static_cast<Eigen::Index>(r_.warmup) + 1024});
    r_.draws.conservativeResize(capacity_, cols);
    for (auto* v : {&r_.log_density, &r_.nfev, &r_.accept_stat, &r_.divergent,
                    &r_.n_leapfrog, &r_.energy, &r_.stepsize, &r_.elapsed}) {
      v->conservativeResize(capacity_);
    }
    if constexpr (is_nuts) {
      r_.tree_depth.conservativeResize(capacity_);
    }
    if constexpr (has_window) {
      r_.trajectory_length.conservativeResize(capacity_);
      r_.accepted.conservativeResize(capacity_);
    }
  }
};

// A fixed number of iterations, warmup included.
template <typename Sampler>
ChainRecord run_chain(Sampler& sampler, const std::size_t warmup,
                      const std::size_t iterations) {
  ChainRunner<Sampler> runner(sampler, std::min(warmup, iterations));
  while (runner.iterations() < iterations) {
    runner.step();
  }
  return runner.finish();
}

// A total gradient budget for a set of chains, constructors and warmup
// included: each chain runs its warmup, then the chains take one draw each
// per round until their gradients together reach chains * grads_per_chain
// (and each has at least min_draws draws). Every chain ends with the same
// number of draws, and the total overshoots the budget by at most one round.
template <typename Sampler>
std::vector<ChainRecord> run_chains_budget(
  std::vector<std::unique_ptr<Sampler>>& samplers, const std::size_t warmup,
  const std::size_t grads_per_chain, const std::size_t min_draws = 100,
  const std::size_t max_draws = std::numeric_limits<std::size_t>::max()) {
  std::vector<ChainRunner<Sampler>> runners;
  runners.reserve(samplers.size());
  for (auto& s : samplers) {
    runners.emplace_back(*s, warmup);
  }
  for (auto& r : runners) {
    while (r.iterations() < warmup) {
      r.step();
    }
  }
  const std::size_t budget = grads_per_chain * samplers.size();
  for (std::size_t draws = 0; draws < max_draws; ++draws) {
    std::size_t spent = 0;
    for (const auto& r : runners) {
      spent += r.nfev();
    }
    if (draws >= min_draws && spent >= budget) {
      break;
    }
    for (auto& r : runners) {
      r.step();
    }
  }
  std::vector<ChainRecord> records;
  for (auto& r : runners) {
    records.push_back(r.finish());
  }
  return records;
}

} // namespace orbit
