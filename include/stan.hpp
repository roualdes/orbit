#pragma once

#include "nuts.hpp"
#include "stan_warmup.hpp"

#include <Eigen/Dense>
#include <bridgestan.hpp>
#include <rng.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

namespace orbit {

struct StanOptions {
  std::uint64_t seed = 0;
  std::size_t warmup = 1'000;
  std::size_t initial_buffer = 75;
  std::size_t terminal_buffer = 50;
  std::size_t windowsize = 25;
  std::size_t windowscale = 2;
  double target_accept = 0.8;
  double initial_stepsize = 1.0;
  double min_stepsize = 1e-12;
  double max_stepsize = 1e7;
  double dual_gamma = 0.05;
  double dual_kappa = 0.75;
  double dual_t0 = 10.0;
  double variance_floor = 1e-12;
  double variance_ceiling = 1e12;
  std::size_t max_tree_depth = 10;
  double max_delta_H = 1'000.0;
};

// Standalone diagonal-metric multinomial NUTS sampler. The transition and
// step-size initialization follow stan-dev/stan's base_nuts and base_hmc.
class Stan {
public:
  std::size_t nfev_ = 0;
  double acceptance_rate_ = 0.0;
  double log_density_ = -std::numeric_limits<double>::infinity();

  double accept_stat_ = 0.0;
  bool divergent_ = false;
  std::size_t n_leapfrog_ = 0;
  std::size_t tree_depth_ = 0;
  double energy_ = std::numeric_limits<double>::infinity();

  Stan(std::string stan_file, std::string json_file,
       const StanOptions& options = StanOptions{}) :
    bsm_(std::move(stan_file), std::move(json_file)),
    rng_(options.seed),
    std_uniform_(0.0, 1.0),
    std_normal_(0.0, 1.0),
    opts_(normalized_options_(options)),
    warmup_(opts_, bsm_.dim(), "Stan") {

    if (opts_.seed == 0) {
      std::random_device rd;
      const std::uint64_t r1 = rd();
      const std::uint64_t r2 = rd();
      opts_.seed = (r1 << 32) ^ r2;
      if (opts_.seed == 0) {
        opts_.seed = 1;
      }
      rng_.seed(opts_.seed);
    }

    if (dim() <= 0) {
      throw std::invalid_argument(
        "Stan: NUTS requires a positive unconstrained dimension");
    }

    // Random inits, retried up to 100 times as Stan does: an ODE model can
    // fail to evaluate at a draw from uniform(-2, 2) on the unconstrained
    // scale. The first attempt consumes the RNG exactly as before.
    const Eigen::Index D = dim();
    grad_ = Eigen::VectorXd::Zero(D);
    std::uniform_int_distribution<unsigned int> uniform_uint;
    bool initialized = false;
    for (int attempt = 0; attempt < 100 && !initialized; ++attempt) {
      mcmcpp::bsrng bsrng = bsm_.make_rng(uniform_uint(rng_));
      try {
        theta_ = bsm_.param_initialize(bsrng);
      } catch (const mcmcpp::error&) {
        continue;
      }
      initialized = theta_.allFinite() &&
        evaluate_(theta_, log_density_, grad_);
    }
    if (!initialized) {
      throw std::runtime_error(
        "Stan: no finite initial position, density, and gradient "
        "in 100 attempts");
    }

    find_good_initial_stepsize(warmup_.stepsize());
  }

  Eigen::Index dim() const {
    return bsm_.dim();
  }

  std::uint64_t seed() const {
    return opts_.seed;
  }

  double stepsize() const {
    return warmup_.stepsize();
  }

  Eigen::VectorXd variance() const {
    return warmup_.variance();
  }

  const StanWarmup& warmup() const {
    return warmup_;
  }

  double accept_stat() const {
    return accept_stat_;
  }

  bool divergent() const {
    return divergent_;
  }

  std::size_t n_leapfrog() const {
    return n_leapfrog_;
  }

  std::size_t tree_depth() const {
    return tree_depth_;
  }

  double energy() const {
    return energy_;
  }

  Eigen::VectorXd draw() {
    ++draw_;
    transition_();

    const double delta = accept_stat_ - acceptance_rate_;
    acceptance_rate_ += delta / static_cast<double>(draw_);

    adapt_warmup_();
    return bsm_.param_constrain(theta_);
  }

  double find_good_initial_stepsize(double initial = 1.0) {
    return warmup_.find_good_initial_stepsize(
      initial, [this](const double e) { return trial_delta_H_(e); });
  }

  double find_good_stepsize(double initial = 1.0) {
    return find_good_initial_stepsize(initial);
  }

private:
  using PhasePoint = detail::PhasePoint;

  mcmcpp::bsmodel bsm_;
  mcmcpp::rng rng_;
  std::uniform_real_distribution<double> std_uniform_;
  std::normal_distribution<double> std_normal_;
  StanOptions opts_;
  StanWarmup warmup_;

  Eigen::VectorXd theta_;
  Eigen::VectorXd grad_;
  std::size_t draw_ = 0;

  static StanOptions normalized_options_(StanOptions options) {
    detail::normalize_warmup_options(options);
    options.max_tree_depth =
      std::max<std::size_t>(1, options.max_tree_depth);
    if (!(options.max_delta_H >= 0.0) ||
        !std::isfinite(options.max_delta_H)) {
      options.max_delta_H = 1'000.0;
    }
    return options;
  }

  static double hamiltonian_(const PhasePoint& z) {
    return detail::hamiltonian(z);
  }

  bool evaluate_(const Eigen::VectorXd& position,
                 double& log_density,
                 Eigen::VectorXd& gradient) {
    gradient.setZero(dim());
    ++nfev_;
    try {
      bsm_.log_density_gradient_noe(position, log_density, gradient);
    } catch (const mcmcpp::error&) {
      log_density = -std::numeric_limits<double>::infinity();
      gradient.setZero();
      return false;
    }
    if (!std::isfinite(log_density) || !gradient.allFinite()) {
      log_density = -std::numeric_limits<double>::infinity();
      gradient.setZero();
      return false;
    }
    return true;
  }

  bool leapfrog_(PhasePoint& z,
                 const Eigen::VectorXd& scaled_stepsize) {
    if (!scaled_stepsize.allFinite()) {
      return false;
    }

    z.momentum +=
      0.5 * scaled_stepsize.cwiseProduct(z.gradient);
    z.position += scaled_stepsize.cwiseProduct(z.momentum);
    if (!z.position.allFinite() || !z.momentum.allFinite() ||
        !evaluate_(z.position, z.log_density, z.gradient)) {
      return false;
    }
    z.momentum +=
      0.5 * scaled_stepsize.cwiseProduct(z.gradient);
    return z.momentum.allFinite();
  }

  // One NUTS transition (nuts.hpp), consuming random numbers in Stan's
  // order: the momentum, then the tree's direction and selection draws.
  void transition_() {
    PhasePoint z{
      .position = theta_,
      .momentum = normal_rng_(dim()),
      .gradient = grad_,
      .log_density = log_density_,
    };
    const Eigen::VectorXd scaled_stepsize =
      warmup_.stepsize() * warmup_.sqrt_variance();

    const detail::NutsResult result = detail::nuts_transition(
      z, scaled_stepsize, opts_.max_tree_depth, opts_.max_delta_H,
      [this](PhasePoint& point, const Eigen::VectorXd& step) {
        return leapfrog_(point, step);
      },
      [this]() { return std_uniform_(rng_); });

    n_leapfrog_ = result.n_leapfrog;
    tree_depth_ = result.tree_depth;
    divergent_ = result.divergent;
    accept_stat_ = result.accept_stat;

    energy_ = hamiltonian_(z);
    theta_ = std::move(z.position);
    grad_ = std::move(z.gradient);
    log_density_ = z.log_density;
  }

  double trial_delta_H_(const double epsilon) {
    PhasePoint trial{
      .position = theta_,
      .momentum = normal_rng_(dim()),
      .gradient = grad_,
      .log_density = log_density_,
    };
    const double H0 = hamiltonian_(trial);
    const Eigen::VectorXd scaled_stepsize =
      epsilon * warmup_.sqrt_variance();
    const bool valid = leapfrog_(trial, scaled_stepsize);
    double h = valid ? hamiltonian_(trial) :
      std::numeric_limits<double>::infinity();
    if (std::isnan(h)) {
      h = std::numeric_limits<double>::infinity();
    }
    const double delta_H = H0 - h;
    return std::isnan(delta_H) ?
      -std::numeric_limits<double>::infinity() : delta_H;
  }

  void adapt_warmup_() {
    warmup_.adapt(draw_, accept_stat_, theta_,
                  [this](const double e) { return trial_delta_H_(e); });
  }

  Eigen::VectorXd normal_rng_(const Eigen::Index D) {
    Eigen::VectorXd out(D);
    std::generate(
      out.data(), out.data() + D, [&](){ return std_normal_(rng_); });
    return out;
  }
};

} // namespace orbit
