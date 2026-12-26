#pragma once

#include <Eigen/Dense>
#include <welford.hpp>
#include <windowedadaptation.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace orbit {

namespace detail {

// Stan's warmup stages: an initial buffer for step size only, a run of
// doubling windows for the diagonal metric, and a terminal buffer for step
// size only.
template <typename Options>
std::size_t metric_start(const Options& options) {
  return std::min(options.initial_buffer, options.warmup);
}

template <typename Options>
std::size_t metric_end(const Options& options) {
  const std::size_t start = metric_start(options);
  if (options.warmup <= start || options.warmup <= options.terminal_buffer) {
    return start;
  }
  return std::max(start, options.warmup - options.terminal_buffer);
}

// Repair the warmup fields of an options struct the way Stan does.
template <typename Options>
void normalize_warmup_options(Options& options) {
  options.windowsize = std::max<std::size_t>(1, options.windowsize);
  options.windowscale = std::max<std::size_t>(1, options.windowscale);

  if (options.warmup < 20) {
    options.initial_buffer = options.warmup;
    options.terminal_buffer = 0;
  } else {
    const bool stages_fit =
      options.initial_buffer <= options.warmup &&
      options.windowsize <= options.warmup - options.initial_buffer &&
      options.terminal_buffer <=
        options.warmup - options.initial_buffer - options.windowsize;
    if (!stages_fit) {
      options.initial_buffer = static_cast<std::size_t>(
        0.15 * static_cast<double>(options.warmup));
      options.terminal_buffer = static_cast<std::size_t>(
        0.10 * static_cast<double>(options.warmup));
      options.windowsize =
        options.warmup - options.initial_buffer - options.terminal_buffer;
    }
  }

  if (!(options.target_accept > 0.0 && options.target_accept < 1.0) ||
      !std::isfinite(options.target_accept)) {
    options.target_accept = 0.8;
  }
  if (!(options.min_stepsize > 0.0) ||
      !std::isfinite(options.min_stepsize)) {
    options.min_stepsize = 1e-12;
  }
  if (!(options.max_stepsize >= options.min_stepsize) ||
      !std::isfinite(options.max_stepsize)) {
    options.max_stepsize = std::max(1e7, options.min_stepsize);
  }
  if (!(options.initial_stepsize > 0.0) ||
      !std::isfinite(options.initial_stepsize)) {
    options.initial_stepsize = 1.0;
  }
  options.initial_stepsize = std::clamp(
    options.initial_stepsize, options.min_stepsize, options.max_stepsize);
  if (!(options.dual_gamma > 0.0) ||
      !std::isfinite(options.dual_gamma)) {
    options.dual_gamma = 0.05;
  }
  if (!(options.dual_kappa > 0.0) ||
      !std::isfinite(options.dual_kappa)) {
    options.dual_kappa = 0.75;
  }
  if (!(options.dual_t0 > 0.0) ||
      !std::isfinite(options.dual_t0)) {
    options.dual_t0 = 10.0;
  }
  if (!(options.variance_floor > 0.0) ||
      !std::isfinite(options.variance_floor)) {
    options.variance_floor = 1e-12;
  }
  if (!(options.variance_ceiling >= options.variance_floor) ||
      !std::isfinite(options.variance_ceiling)) {
    options.variance_ceiling =
      std::max(1e12, options.variance_floor);
  }
}

} // namespace detail

// Stan's warmup, shared by every sampler here so that comparisons differ
// only in the transition: dual averaging of the step size towards
// target_accept, a Welford diagonal metric over doubling windows, and
// Stan's step-size search after each metric update. A sampler supplies its
// adaptation statistic each draw and a function returning the energy change
// H0 - H1 of one leapfrog step of a given size from the current state with
// fresh momentum (used by the step-size search).
class StanWarmup {
public:
  template <typename Options>
  StanWarmup(const Options& options, const Eigen::Index dim,
             std::string sampler_name) :
    name_(std::move(sampler_name)),
    warmup_(options.warmup),
    target_accept_(options.target_accept),
    initial_stepsize_(options.initial_stepsize),
    min_stepsize_(options.min_stepsize),
    max_stepsize_(options.max_stepsize),
    dual_gamma_(options.dual_gamma),
    dual_kappa_(options.dual_kappa),
    dual_t0_(options.dual_t0),
    variance_floor_(options.variance_floor),
    variance_ceiling_(options.variance_ceiling),
    metric_start_(detail::metric_start(options)),
    metric_end_(detail::metric_end(options)),
    metric_windowed_adaptation_(metric_end_ - metric_start_,
                                options.windowsize, options.windowscale),
    online_moments_(dim),
    variance_(Eigen::VectorXd::Ones(dim)),
    sqrt_variance_(Eigen::VectorXd::Ones(dim)),
    mean_(Eigen::VectorXd::Zero(dim)),
    stepsize_(options.initial_stepsize) {}

  double stepsize() const { return stepsize_; }
  const Eigen::VectorXd& variance() const { return variance_; }
  const Eigen::VectorXd& sqrt_variance() const { return sqrt_variance_; }
  // Mean of the window behind the latest metric update (zero before the
  // first). Changes only when the metric does, so it is frozen within a
  // transition and after warmup.
  const Eigen::VectorXd& mean() const { return mean_; }
  std::size_t warmup() const { return warmup_; }
  std::size_t metric_start() const { return metric_start_; }
  std::size_t metric_end() const { return metric_end_; }
  // Draw numbers (1-based) after which the metric was updated.
  const std::vector<std::size_t>& metric_updates() const {
    return metric_updates_;
  }

  // Stan's heuristic: double or halve until the acceptance probability of
  // one leapfrog step crosses 0.8, then restart dual averaging there. The
  // fixed 0.8 is Stan's, independent of target_accept.
  template <typename TrialDeltaH>
  double find_good_initial_stepsize(const double initial,
                                    TrialDeltaH&& trial_delta_H) {
    double epsilon = clamp_stepsize_(initial);
    const double log_target = std::log(0.8);
    const double initial_delta_H = trial_delta_H(epsilon);
    const int direction = initial_delta_H > log_target ? 1 : -1;

    while (true) {
      const double delta_H = trial_delta_H(epsilon);
      if ((direction == 1 && !(delta_H > log_target)) ||
          (direction == -1 && !(delta_H < log_target))) {
        break;
      }

      const double next = direction == 1 ? 2.0 * epsilon : 0.5 * epsilon;
      if (next > max_stepsize_ || !std::isfinite(next)) {
        throw std::runtime_error(
          name_ + ": step size exceeded its upper bound; "
          "the posterior may be improper");
      }
      if (next < min_stepsize_ || !(next > 0.0)) {
        throw std::runtime_error(
          name_ + ": no acceptably small step size could be found; "
          "the posterior may not be continuous");
      }
      epsilon = next;
    }

    set_stepsize_(epsilon);
    restart_stepsize_adaptation_();
    return stepsize_;
  }

  // Call once after draw number `draw` (1-based) with that transition's
  // adaptation statistic and the chain's current unconstrained position.
  template <typename TrialDeltaH>
  void adapt(const std::size_t draw, const double adapt_stat,
             const Eigen::VectorXd& theta, TrialDeltaH&& trial_delta_H) {
    if (draw > warmup_) {
      return;
    }

    update_stepsize_(adapt_stat);

    const bool in_metric = draw > metric_start_ && draw <= metric_end_;
    if (in_metric) {
      online_moments_.update(theta);
      const std::size_t metric_draw = draw - metric_start_;
      if (metric_windowed_adaptation_.window_closed(metric_draw) ||
          draw == metric_end_) {
        update_variance_();
        online_moments_.reset();
        metric_updates_.push_back(draw);
        find_good_initial_stepsize(stepsize_, trial_delta_H);
      }
    }

    if (draw == warmup_) {
      complete_stepsize_adaptation_();
    }
  }

private:
  std::string name_;
  std::size_t warmup_;
  double target_accept_;
  double initial_stepsize_;
  double min_stepsize_;
  double max_stepsize_;
  double dual_gamma_;
  double dual_kappa_;
  double dual_t0_;
  double variance_floor_;
  double variance_ceiling_;
  std::size_t metric_start_;
  std::size_t metric_end_;
  mcmcpp::WindowedAdaptation metric_windowed_adaptation_;
  mcmcpp::WelfordAccumulator online_moments_;
  std::vector<std::size_t> metric_updates_;

  Eigen::VectorXd variance_;
  Eigen::VectorXd sqrt_variance_;
  Eigen::VectorXd mean_;
  double stepsize_;

  std::size_t dual_counter_ = 0;
  double dual_s_bar_ = 0.0;
  double dual_x_bar_ = 0.0;
  double dual_mu_ = 0.0;

  void update_variance_() {
    // WelfordAccumulator::variance() includes Stan's n / (n + 5)
    // shrinkage and its 1e-3 regularization term.
    Eigen::VectorXd updated = online_moments_.variance();
    for (Eigen::Index d = 0; d < updated.size(); ++d) {
      if (!std::isfinite(updated(d))) {
        throw std::runtime_error(
          name_ + ": numerical overflow in metric adaptation");
      }
      updated(d) = std::clamp(updated(d), variance_floor_, variance_ceiling_);
    }
    Eigen::VectorXd mean = online_moments_.mean();
    if (!mean.allFinite()) {
      throw std::runtime_error(
        name_ + ": numerical overflow in metric adaptation");
    }
    variance_ = std::move(updated);
    sqrt_variance_ = variance_.cwiseSqrt();
    mean_ = std::move(mean);
  }

  void restart_stepsize_adaptation_() {
    dual_counter_ = 0;
    dual_s_bar_ = 0.0;
    dual_x_bar_ = 0.0;
    dual_mu_ = std::log(10.0 * stepsize_);
  }

  void update_stepsize_(double adapt_stat) {
    if (!std::isfinite(adapt_stat)) {
      adapt_stat = 0.0;
    }
    adapt_stat = std::min(1.0, adapt_stat);

    ++dual_counter_;
    const double counter = static_cast<double>(dual_counter_);
    const double eta = 1.0 / (counter + dual_t0_);
    dual_s_bar_ = (1.0 - eta) * dual_s_bar_ +
      eta * (target_accept_ - adapt_stat);

    const double x =
      dual_mu_ - dual_s_bar_ * std::sqrt(counter) / dual_gamma_;
    const double x_eta = std::pow(counter, -dual_kappa_);
    dual_x_bar_ = (1.0 - x_eta) * dual_x_bar_ + x_eta * x;
    set_stepsize_(std::exp(x));
  }

  void complete_stepsize_adaptation_() {
    if (dual_counter_ > 0) {
      set_stepsize_(std::exp(dual_x_bar_));
    }
  }

  void set_stepsize_(const double epsilon) {
    stepsize_ = clamp_stepsize_(epsilon);
  }

  double clamp_stepsize_(double epsilon) const {
    if (std::isnan(epsilon)) {
      epsilon = initial_stepsize_;
    } else if (!(epsilon > 0.0)) {
      epsilon = min_stepsize_;
    } else if (!std::isfinite(epsilon)) {
      epsilon = max_stepsize_;
    }
    return std::clamp(epsilon, min_stepsize_, max_stepsize_);
  }
};

} // namespace orbit
